from functools import partial

import jax
import jax.numpy as jnp

from gpe_kit.solvers.macro_bh import HardCoreBHSolver


class MicroBHSolver(HardCoreBHSolver):
    def __init__(self, grid, params, psi_bounds, phi_bounds, mu_macro):
        super().__init__(grid, params)
        self.mu_macro = mu_macro
        self.psi_bounds = psi_bounds
        self.phi_bounds = phi_bounds

        mask = jnp.zeros(grid.X.shape, dtype=bool)
        self.edge_mask = (
            mask.at[0, ...]
            .set(True)
            .at[-1, ...]
            .set(True)
            .at[:, 0, ...]
            .set(True)
            .at[:, -1, ...]
            .set(True)
            .at[:, :, 0]
            .set(True)
            .at[:, :, -1]
            .set(True)
        )

    @partial(jax.jit, static_argnums=(0,))
    def rotational_operator(self, psi, omega_field, dx):
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        d_phi_psi = self.grid.X * gy - self.grid.Y * gx
        return -1j * omega_field * d_phi_psi

    @partial(jax.jit, static_argnums=(0, 3))
    def crank_nicolson_rotation_step(self, psi, dt, n_iter=8):
        omega_field = self.Omega_field

        def iteration_body(_, p_current):
            return psi + 0.5 * dt * self.rotational_operator(
                p_current, omega_field, self.grid.dx
            )

        psi_mid = jax.lax.fori_loop(0, n_iter, iteration_body, psi)
        return psi + dt * self.rotational_operator(psi_mid, omega_field, self.grid.dx)

    @partial(jax.jit, static_argnums=(0,))
    def apply_A_operator(self, psi, dt):
        dx2 = self.grid.dx**2
        lap_psi = (
            jnp.roll(psi, 1, axis=0)
            + jnp.roll(psi, -1, axis=0)
            + jnp.roll(psi, 1, axis=1)
            + jnp.roll(psi, -1, axis=1)
            + jnp.roll(psi, 1, axis=2)
            + jnp.roll(psi, -1, axis=2)
            - 6.0 * psi
        ) / dx2
        A_psi = psi - 0.5 * dt * lap_psi
        return jnp.where(self.edge_mask, psi, A_psi)

    @partial(jax.jit, static_argnums=(0,))
    def apply_preconditioner(self, r, dt):
        propagator = 1.0 / (1.0 + 0.5 * dt * self.grid.K_sq)
        z_tilde = jnp.fft.ifftn(propagator * jnp.fft.fftn(r))
        return jnp.where(self.edge_mask, 0.0 + 0.0j, z_tilde)

    @partial(jax.jit, static_argnums=(0, 3, 4))
    def spcg_kinetic_step(self, psi_in, dt, max_iter=50, tol=1e-8):
        b = psi_in
        x = psi_in

        r = jnp.where(self.edge_mask, 0.0 + 0.0j, b - self.apply_A_operator(x, dt))
        z = self.apply_preconditioner(r, dt)
        p = z
        rs_old = jnp.real(jnp.vdot(r, z))

        def cond_fun(state):
            _, r, _, _, _, iteration = state
            res_norm = jnp.sqrt(jnp.real(jnp.vdot(r, r)))
            return jnp.logical_and(res_norm > tol, iteration < max_iter)

        def body_fun(state):
            x, r, _, p, rs_old, iteration = state
            Ap = self.apply_A_operator(p, dt)
            pAp = jnp.real(jnp.vdot(p, Ap))
            alpha = rs_old / jnp.maximum(pAp, 1e-20)

            x = x + alpha * p
            r = r - alpha * Ap
            r = jnp.where(self.edge_mask, 0.0 + 0.0j, r)
            z = self.apply_preconditioner(r, dt)

            rs_new = jnp.real(jnp.vdot(r, z))
            beta = rs_new / jnp.maximum(rs_old, 1e-20)
            p = z + beta * p
            return (x, r, z, p, rs_new, iteration + 1)

        init_state = (x, r, z, p, rs_old, 0)
        final_state = jax.lax.while_loop(cond_fun, body_fun, init_state)
        return self.enforce_dirichlet(final_state[0])

    @partial(jax.jit, static_argnums=(0,))
    def enforce_dirichlet(self, psi):
        psi = jnp.where(self.edge_mask, self.psi_bounds, psi)
        return self.force_singularity_bc(psi)

    @partial(jax.jit, static_argnums=(0,))
    def step_micro_itp(self, state, dt):
        psi, phi_dm = state
        rho = jnp.abs(psi) ** 2

        phi_dm = self.poisson.solve(rho, phi_guess=phi_dm)
        phi_dm = jnp.where(self.edge_mask, self.phi_bounds, phi_dm)

        V_real = self.V_BH_static + phi_dm + rho - self.mu_macro
        psi = psi * jnp.exp(-0.5 * dt * V_real)
        psi = self.enforce_dirichlet(psi)
        psi = self.spcg_kinetic_step(psi, dt / 2.0)
        psi = self.crank_nicolson_rotation_step(psi, dt, n_iter=8)
        psi = self.enforce_dirichlet(psi)
        psi = self.spcg_kinetic_step(psi, dt / 2.0)
        psi = psi * jnp.exp(-0.5 * dt * V_real)
        psi = self.enforce_dirichlet(psi)
        return (psi, phi_dm)

    @partial(jax.jit, static_argnums=(0,))
    def compute_boundary_flux(self, psi):
        dx = self.grid.dx
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        gz = (jnp.roll(psi, -1, axis=2) - jnp.roll(psi, 1, axis=2)) / (2.0 * dx)

        rho = jnp.abs(psi) ** 2
        jx = jnp.imag(jnp.conj(psi) * gx) + self.Omega_field * self.grid.Y * rho
        jy = jnp.imag(jnp.conj(psi) * gy) - self.Omega_field * self.grid.X * rho
        jz = jnp.imag(jnp.conj(psi) * gz)
        dA = dx**2

        flux_x_pos = jnp.sum(jx[-1, :, :]) * dA
        flux_x_neg = -jnp.sum(jx[0, :, :]) * dA
        flux_y_pos = jnp.sum(jy[:, -1, :]) * dA
        flux_y_neg = -jnp.sum(jy[:, 0, :]) * dA
        flux_z_pos = jnp.sum(jz[:, :, -1]) * dA
        flux_z_neg = -jnp.sum(jz[:, :, 0]) * dA
        return (
            flux_x_pos
            + flux_x_neg
            + flux_y_pos
            + flux_y_neg
            + flux_z_pos
            + flux_z_neg
        )

    @partial(jax.jit, static_argnums=(0,))
    def compute_micro_residual(self, psi, phi_dm):
        dx2 = self.grid.dx**2
        lap_psi = (
            jnp.roll(psi, 1, axis=0)
            + jnp.roll(psi, -1, axis=0)
            + jnp.roll(psi, 1, axis=1)
            + jnp.roll(psi, -1, axis=1)
            + jnp.roll(psi, 1, axis=2)
            + jnp.roll(psi, -1, axis=2)
            - 6.0 * psi
        ) / dx2
        T_psi = -0.5 * lap_psi

        rho = jnp.abs(psi) ** 2
        V_real = self.V_BH_static + phi_dm + rho - self.mu_macro
        V_psi = V_real * psi
        L_psi = self.rotational_operator(psi, self.Omega_field, self.grid.dx)
        res = T_psi + V_psi + L_psi
        res = jnp.where(self.edge_mask, 0.0 + 0.0j, res)
        return res, jnp.abs(res)
