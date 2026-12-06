from functools import partial
import time
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as random

from .poisson import MultigridPoissonSolver
from gpe_kit.diagnostics.metrics import BHGPEResidualCalculator, calc_energy_and_mu_fd


class HardCoreBHSolver:
    def __init__(self, grid, params):
        self.grid = grid
        self.poisson = MultigridPoissonSolver(grid)
        self.G = params["G"]
        self.Omega = params["Omega"]
        self.RN = params["RN"]
        self.N_0 = float(params.get("N_0", 100.0))
        self.a_tilde = float(params.get("a_tilde", 0.99))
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

    @partial(jax.jit, static_argnums=(0, 3))
    def rotational_operator(self, psi, omega_field, dx):
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        d_phi_psi = self.grid.X * gy - self.grid.Y * gx
        return -1j * omega_field * d_phi_psi

    @partial(jax.jit, static_argnums=(0, 3))
    def rotational_operator_symmetric(self, psi, omega_field, dx):
        gx = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
        gy = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
        term1 = omega_field * (self.grid.X * gy - self.grid.Y * gx)

        omega_psi = omega_field * psi
        gx_op = (jnp.roll(omega_psi, -1, axis=0) - jnp.roll(omega_psi, 1, axis=0)) / (2.0 * dx)
        gy_op = (jnp.roll(omega_psi, -1, axis=1) - jnp.roll(omega_psi, 1, axis=1)) / (2.0 * dx)
        term2 = self.grid.X * gy_op - self.grid.Y * gx_op

        return -1j * 0.5 * (term1 + term2) * self.horizon_mask

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def crank_nicolson_rotation_step(self, psi, dt, n_iter=8):
        omega_field = self.Omega_field

        def iteration_body(_, p_current):
            return psi + 0.5 * dt * self.rotational_operator_symmetric(
                p_current, omega_field, self.grid.dx
            )

        psi_mid = jax.lax.fori_loop(0, n_iter, iteration_body, psi)
        return psi + dt * self.rotational_operator_symmetric(psi_mid, omega_field, self.grid.dx)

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
        ) / dx2 * self.horizon_mask

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def crank_nicolson_kinetic_step(self, psi, dt, n_iter=15):
        def iteration_body(_, p_current):
            return psi + 0.25 * dt * self.laplacian_fd(p_current + psi)

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    def force_singularity_bc(self, psi):
        return psi * self.horizon_mask

    @partial(jax.jit, static_argnums=(0, 2))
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

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def step_itp(self, state, dt, N_target=None):
        target = self.N_0 if N_target is None else N_target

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
        psi = psi * jnp.sqrt(target / norm)
        return psi, phi_dm

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def crank_nicolson_rotation_step_rtp(self, psi, dt, n_iter=8):
        omega_field = self.Omega_field

        def iteration_body(_, p_current):
            return psi + 1j * 0.5 * dt * self.rotational_operator_symmetric(
                p_current + psi, omega_field, self.grid.dx
            )

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    @partial(jax.jit, static_argnums=(0, 2, 3))
    def crank_nicolson_kinetic_step_rtp(self, psi, dt, n_iter=15):
        def iteration_body(_, p_current):
            return psi + 1j * 0.25 * dt * self.laplacian_fd(p_current + psi)

        return jax.lax.fori_loop(0, n_iter, iteration_body, psi)

    @partial(jax.jit, static_argnums=(0, 2))
    def step_rtp(self, state, dt):
        psi, phi_dm = state
        rho = jnp.abs(psi) ** 2
        phi_dm = self.poisson.solve(rho, phi_guess=phi_dm)
        V_real = self.V_BH_static + phi_dm + rho

        psi = psi * jnp.exp(-1j * 0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step_rtp(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_rotation_step_rtp(psi, dt, n_iter=8)
        psi = self.force_singularity_bc(psi)

        psi = self.crank_nicolson_kinetic_step_rtp(psi, dt / 2.0, n_iter=15)
        psi = self.force_singularity_bc(psi)

        psi = psi * jnp.exp(-1j * 0.5 * dt * V_real)
        psi = self.force_singularity_bc(psi)
        return psi, phi_dm

    def inject_symmetry_breaking_noise(self, state, noise_amp=0.2, seed=42):
        """Injects complex noise into the state to break O(2) symmetry."""
        psi, phi_dm = state
        kr, ki = random.split(random.PRNGKey(seed))
        noise_r = random.uniform(kr, shape=psi.shape, minval=-0.5, maxval=0.5)
        noise_i = random.uniform(ki, shape=psi.shape, minval=-0.5, maxval=0.5)
        complex_noise = noise_r + 1j * noise_i
        psi_noisy = psi + noise_amp * jnp.max(jnp.abs(psi)) * complex_noise
        psi_noisy = self.force_singularity_bc(psi_noisy)
        return (psi_noisy, phi_dm)

    def evolve_itp(
        self,
        state,
        dt=5.0e-5,
        n_steps=10000,
        log_every=200,
        N_target=None,
        reinject_noise_steps=(500,),
        noise_amp=0.2,
        seed=42,
    ):
        """
        Runs ITP evolution using fused jax.lax.scan chunks, logs convergence
        history (energy, chemical potential, bulk residuals), and prints 10% updates.
        """
        target = float(self.N_0 if N_target is None else N_target)
        dt_f = float(dt)
        bulk_mask = self.grid.R > (self.R_cutoff + 2.0 * self.grid.dx)

        @jax.jit
        def run_chunk(curr_state):
            def body_fn(s, _):
                return self.step_itp(s, dt_f, target), None
            final_s, _ = jax.lax.scan(body_fn, curr_state, None, length=log_every)
            return final_s

        history = {
            "step": [], "tau": [], "mu": [], "E_tot": [], "E_kin": [],
            "E_pot": [], "E_rot": [], "peak_rho": [],
            "res_bulk_max": [], "res_bulk_l2": [], "rel_dE": []
        }

        print(f"Starting ITP ({n_steps} steps, dt={dt_f:.1e}) — compiling GPU kernel on Step 1...")
        t0 = time.time()
        state = self.step_itp(state, dt_f, target)
        jax.block_until_ready(state[0])
        print(f"Kernel compiled in {time.time() - t0:.2f}s. Running {n_steps // log_every} fused chunks...")

        t0 = time.time()
        prev_E = None
        n_chunks = max(1, n_steps // log_every)
        log_10pct = max(1, n_chunks // 10)
        reinject_set = set(reinject_noise_steps or ())

        for c in range(1, n_chunks + 1):
            step = c * log_every
            state = run_chunk(state)

            if step in reinject_set:
                print(f" -> [Step {step}] Re-injecting complex symmetry-breaking noise into collapsed ring...")
                state = self.inject_symmetry_breaking_noise(state, noise_amp=noise_amp, seed=seed + step)

            psi_c, phi_c = state
            mu_v, E_tot, E_kin, E_bh, E_grav, E_int, E_rot = calc_energy_and_mu_fd(
                psi_c, phi_c, self.V_BH_static, self.Omega_field,
                self.grid.X, self.grid.Y, self.grid.dx, self.horizon_mask,
            )
            _, res_abs = BHGPEResidualCalculator.compute_residual(
                psi_c, phi_c, self.V_BH_static, self.Omega_field,
                self.grid.X, self.grid.Y, self.grid.dx, mu_v, self.horizon_mask,
            )

            res_bulk = jnp.where(bulk_mask, res_abs, 0.0)
            res_max = float(jnp.max(res_bulk))
            res_l2 = float(jnp.sqrt(jnp.sum(res_bulk**2) * self.grid.dx**3))
            rho = jnp.abs(psi_c) ** 2
            peak_rho = float(jnp.max(rho))
            E_tot_f = float(E_tot)
            rel_dE = abs(E_tot_f - prev_E) / max(abs(E_tot_f), 1e-30) if prev_E is not None else np.nan
            prev_E = E_tot_f

            history["step"].append(step)
            history["tau"].append(step * dt_f)
            history["mu"].append(float(mu_v))
            history["E_tot"].append(E_tot_f)
            history["E_kin"].append(float(E_kin))
            history["E_pot"].append(float(E_bh + E_grav + E_int))
            history["E_rot"].append(float(E_rot))
            history["peak_rho"].append(peak_rho)
            history["res_bulk_max"].append(res_max)
            history["res_bulk_l2"].append(res_l2)
            history["rel_dE"].append(rel_dE)

            if c == 1 or c % log_10pct == 0 or c == n_chunks:
                pct = (c / n_chunks) * 100.0
                print(
                    f"[{pct:5.1f}%] Step {step:05d}/{n_steps} | E_tot={E_tot_f:.2f} | "
                    f"E_rot={float(E_rot):.2f} | Bulk Res(L2)={res_l2:.2e} | "
                    f"Peak |ψ|²={peak_rho:.2f} | {time.time() - t0:.1f}s",
                    flush=True,
                )

        history = {k: np.asarray(v) for k, v in history.items()}
        return state, history
