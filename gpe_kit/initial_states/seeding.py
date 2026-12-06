from functools import partial

import jax
import jax.numpy as jnp

from gpe_kit import DTYPE_COMPLEX
from gpe_kit.grid.interpolation import (
    _target_coords,
    interp_complex,
    interp_real,
)


@partial(jax.jit, static_argnums=(1,))
def inject_azimuthal_modes(
    psi_bg, grid, alphas=(0.05, 0.05), modes=(1, 2), sigma_ratio=0.15
):
    r_sq = grid.X**2 + grid.Y**2 + grid.Z**2
    r_perp = jnp.sqrt(grid.X**2 + grid.Y**2) + 1e-12

    sigma = grid.box_size * sigma_ratio
    envelope = jnp.exp(-r_sq / (2.0 * sigma**2))
    psi_max = jnp.max(jnp.abs(psi_bg))
    delta_psi = jnp.zeros_like(psi_bg, dtype=DTYPE_COMPLEX)

    for alpha, mode in zip(alphas, modes):
        phase_factor = ((grid.X + 1j * grid.Y) / r_perp) ** mode
        delta_psi += alpha * psi_max * phase_factor * envelope

    return psi_bg + delta_psi


@partial(jax.jit, static_argnums=(1,))
def inject_topological_noise(
    psi_bg, grid, prng_key, noise_amplitude=1.0, sigma_ratio=0.3
):
    random_phase = jax.random.uniform(
        prng_key,
        shape=psi_bg.shape,
        minval=-jnp.pi,
        maxval=jnp.pi,
    )
    r_sq = grid.X**2 + grid.Y**2 + grid.Z**2
    sigma = grid.box_size * sigma_ratio
    envelope = jnp.exp(-r_sq / (2.0 * sigma**2))
    phase_factor = jnp.exp(1j * noise_amplitude * random_phase * envelope)
    return psi_bg * phase_factor


def create_initial_macro_state(
    grid,
    solver,
    k_charge=0,
    cloud_width=3.0,
    noise_amp=0.2,
    seed=42,
):
    if cloud_width <= 0:
        raise ValueError("cloud_width must be positive")

    psi = jnp.exp(-(grid.R**2) / (cloud_width**2))
    if k_charge:
        charge_sign = 1 if k_charge > 0 else -1
        vortex = grid.X + 1j * charge_sign * grid.Y
        psi = psi * vortex ** abs(k_charge)

    psi = psi.astype(DTYPE_COMPLEX)
    psi = psi / jnp.maximum(jnp.max(jnp.abs(psi)), 1e-20)

    key_r, key_i = jax.random.split(jax.random.PRNGKey(seed))
    noise_r = jax.random.uniform(
        key_r, shape=psi.shape, minval=-0.5, maxval=0.5
    )
    noise_i = jax.random.uniform(
        key_i, shape=psi.shape, minval=-0.5, maxval=0.5
    )
    complex_noise = noise_r + 1j * noise_i
    psi = psi + noise_amp * jnp.max(jnp.abs(psi)) * complex_noise
    psi = solver.force_singularity_bc(psi).astype(DTYPE_COMPLEX)
    return psi, jnp.zeros_like(psi.real)


def create_initial_state(
    grid,
    solver,
    k_charge=0,
    cloud_width=3.0,
    noise_amp=0.2,
    seed=42,
):
    """Create a Gaussian/noisy seed normalized to the solver's target particle number."""
    psi, phi_dm = create_initial_macro_state(
        grid,
        solver,
        k_charge=k_charge,
        cloud_width=cloud_width,
        noise_amp=noise_amp,
        seed=seed,
    )
    norm = jnp.sum(jnp.abs(psi) ** 2) * grid.dx**3
    psi = psi * jnp.sqrt(solver.N_0 / jnp.maximum(norm, 1e-20))
    return psi, phi_dm


def warm_start_state(state_src, N_src, solver_tgt, N_tgt, N_target):
    psi_src, phi_src = state_src
    coords = _target_coords(N_src, N_tgt)

    psi = interp_complex(psi_src, coords)
    psi = solver_tgt.force_singularity_bc(psi)

    norm = jnp.sum(jnp.abs(psi) ** 2) * solver_tgt.grid.dx**3
    psi = psi * jnp.sqrt(N_target / jnp.maximum(norm, 1e-20))

    rho = jnp.abs(psi) ** 2
    phi_guess = interp_real(phi_src, coords)
    phi_dm = solver_tgt.poisson.solve(rho, phi_guess=phi_guess)
    return (psi, phi_dm)
