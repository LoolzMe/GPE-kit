from functools import partial

import jax
import jax.numpy as jnp

from .poisson import MultigridPoissonSolver


class HardCoreBHSolver:
    def __init__(self, grid, params):
        self.grid = grid
        self.poisson = MultigridPoissonSolver(grid)
        self.G = params["G"]
        self.Omega = params["Omega"]
        self.RN = params["RN"]
        self.N_0 = params.get("N_0", 100.0)
        self.a_tilde = params.get("a_tilde", 0.99)
        self.R_cutoff = jnp.sqrt(self.Omega / (self.a_tilde * self.G))
        self.horizon_mask = jnp.where(self.grid.R < self.R_cutoff, 0.0, 1.0)
        self.V_BH_static = self._compute_hardcore_potential()
        self.Omega_field = self._compute_hardcore_omega()

    def _compute_hardcore_potential(self):
        R = self.grid.R
        R_safe = jnp.where(R == 0.0, 0.001, R)
        V = -self.G / R_safe - self.RN / (R_safe**2)
        return V * self.horizon_mask

    def _compute_hardcore_omega(self):
        R = self.grid.R
        R_safe = jnp.where(R == 0.0, 0.001, R)
        omega = self.Omega / (R_safe**3)
        return omega * self.horizon_mask

    @partial(jax.jit, static_argnums=(0,))
    def rotational_operator(self, psi, omega_field, dx):
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        d_phi_psi = self.grid.X * gy - self.grid.Y * gx
        return -1j * omega_field * d_phi_psi

    @partial(jax.jit, static_argnums=(0,))
    def rotational_operator_symmetric(self, psi, omega_field, dx):
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        term1 = omega_field * (self.grid.X * gy - self.grid.Y * gx)

        omega_psi = omega_field * psi
        gx_op = (jnp.roll(omega_psi, -1, axis=0) - jnp.roll(omega_psi, 1, axis=0)) / (2.0 * dx)
        gy_op = (jnp.roll(omega_psi, -1, axis=1) - jnp.roll(omega_psi, 1, axis=1)) / (2.0 * dx)
        term2 = self.grid.X * gy_op - self.grid.Y * gx_op

        return -1j * 0.5 * (term1 + term2)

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
    def laplacian_fd(self, psi):
        dx2 = self.grid.dx**2
        return (
            jnp.roll(psi, 1, axis=0)
            + jnp.roll(psi, -1, axis=0)
            + jnp.roll(psi, 1, axis=1)
            + jnp.roll(psi, -1, axis=1)
            + jnp.roll(psi, 1, axis=2)
            + jnp.roll(psi, -1, axis=2)
            - 6.0 * psi
        ) / dx2

    @partial(jax.jit, static_argnums=(0, 3))
    def crank_nicolson_kinetic_step(self, psi, dt, n_iter=15):
        def iteration_body(_, p_current):
            return psi + 0.25 * dt * self.laplacian_fd(p_current + psi)

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    def force_singularity_bc(self, psi):
        return psi * self.horizon_mask

    @partial(jax.jit, static_argnums=(0,))
    def spectral_kinetic_step(self, psi, dt):
        psi_k = jnp.fft.fftn(psi)
        propagator = jnp.exp(-0.5 * self.grid.K_sq * dt)
        return jnp.fft.ifftn(psi_k * propagator)

    @partial(jax.jit, static_argnums=(0,))
    def compute_spectral_grads(self, psi):
        psi_k = jnp.fft.fftn(psi)
        dx_psi = jnp.fft.ifftn(1j * self.grid.KX * psi_k)
        dy_psi = jnp.fft.ifftn(1j * self.grid.KY * psi_k)
        return dx_psi, dy_psi

    @partial(jax.jit, static_argnums=(0,))
    def step_itp(self, state, dt, N_target=None):
        if N_target is None:
            N_target = self.N_0

        psi, phi_dm = state
        rho = jnp.abs(psi) ** 2
        phi_dm = self.poisson.solve(rho, phi_guess=phi_dm)
        V_real = self.V_BH_static + phi_dm + rho

        psi = psi * jnp.exp(-0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_rotation_step(psi, dt, n_iter=8)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        psi = psi * jnp.exp(-0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)

        norm = jnp.sum(jnp.abs(psi) ** 2) * self.grid.dx**3
        norm = jnp.maximum(norm, 1e-20)
        psi = psi * jnp.sqrt(N_target / norm)
        return psi, phi_dm

    @partial(jax.jit, static_argnums=(0, 3))
    def crank_nicolson_rotation_step_rtp(self, psi, dt, n_iter=8):
        omega_field = self.Omega_field

        def iteration_body(_, p_current):
            return psi + 1j * 0.5 * dt * self.rotational_operator_symmetric(
                p_current + psi, omega_field, self.grid.dx
            )

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    @partial(jax.jit, static_argnums=(0, 3))
    def crank_nicolson_kinetic_step_rtp(self, psi, dt, n_iter=15):
        def iteration_body(_, p_current):
            return psi + 1j * 0.25 * dt * self.laplacian_fd(p_current + psi)

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    @partial(jax.jit, static_argnums=(0,))
    def step_rtp(self, state, dt):
        psi, phi_dm = state
        rho = jnp.abs(psi) ** 2
        phi_dm = self.poisson.solve(rho, phi_guess=phi_dm)
        V_real = self.V_BH_static + phi_dm + rho

        psi = psi * jnp.exp(-1j * 0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step_rtp(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        for _ in range(1):
            psi = self.crank_nicolson_rotation_step_rtp(psi, dt, n_iter=8)
            psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step_rtp(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        psi = psi * jnp.exp(-1j * 0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)
        return psi, phi_dm
