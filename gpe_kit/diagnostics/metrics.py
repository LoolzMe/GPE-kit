from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _rotational_operator_symmetric(psi, omega, grid_X, grid_Y, dx, horizon_mask):
    dx_psi = (jnp.roll(psi, -1, axis=0) - jnp.roll(psi, 1, axis=0)) / (2.0 * dx)
    dy_psi = (jnp.roll(psi, -1, axis=1) - jnp.roll(psi, 1, axis=1)) / (2.0 * dx)
    term1 = omega * (grid_X * dy_psi - grid_Y * dx_psi)

    omega_psi = omega * psi
    dx_omega_psi = (
        jnp.roll(omega_psi, -1, axis=0) - jnp.roll(omega_psi, 1, axis=0)
    ) / (2.0 * dx)
    dy_omega_psi = (
        jnp.roll(omega_psi, -1, axis=1) - jnp.roll(omega_psi, 1, axis=1)
    ) / (2.0 * dx)
    term2 = grid_X * dy_omega_psi - grid_Y * dx_omega_psi

    return -0.5j * (term1 + term2) * horizon_mask


class BHGPEResidualCalculator:
    @staticmethod
    @partial(jax.jit, static_argnums=(6,))
    def compute_residual(
        psi, phi_dm, phi_bh, omega, grid_X, grid_Y, dx, mu, horizon_mask=None
    ):
        lap_psi = (
            jnp.roll(psi, 1, axis=0)
            + jnp.roll(psi, -1, axis=0)
            + jnp.roll(psi, 1, axis=1)
            + jnp.roll(psi, -1, axis=1)
            + jnp.roll(psi, 1, axis=2)
            + jnp.roll(psi, -1, axis=2)
            - 6.0 * psi
        ) / (dx**2)
        if horizon_mask is not None:
            lap_psi = lap_psi * horizon_mask
        T_psi = -0.5 * lap_psi

        if horizon_mask is None:
            horizon_mask = jnp.ones_like(psi.real)
        L_psi = _rotational_operator_symmetric(
            psi, omega, grid_X, grid_Y, dx, horizon_mask
        )

        rho = jnp.abs(psi) ** 2
        V_eff = phi_bh + phi_dm + rho
        H_psi = T_psi - L_psi + V_eff * psi
        residual = H_psi - mu * psi
        return residual, jnp.abs(residual)


def calc_energy_and_mu_fd(
    psi, phi_dm, phi_bh, omega, grid_X, grid_Y, dx, horizon_mask=None
):
    """Compute the finite-difference thermodynamic energy and chemical potential."""
    if horizon_mask is None:
        horizon_mask = jnp.ones_like(psi.real)

    lap_psi = (
        jnp.roll(psi, 1, axis=0)
        + jnp.roll(psi, -1, axis=0)
        + jnp.roll(psi, 1, axis=1)
        + jnp.roll(psi, -1, axis=1)
        + jnp.roll(psi, 1, axis=2)
        + jnp.roll(psi, -1, axis=2)
        - 6.0 * psi
    ) / (dx**2) * horizon_mask
    T_psi = -0.5 * lap_psi
    E_kin = jnp.sum(jnp.real(jnp.conj(psi) * T_psi)) * dx**3

    L_psi = _rotational_operator_symmetric(
        psi, omega, grid_X, grid_Y, dx, horizon_mask
    )
    E_rot = -jnp.sum(jnp.real(jnp.conj(psi) * L_psi)) * dx**3

    rho = jnp.abs(psi) ** 2
    norm = jnp.sum(rho) * dx**3
    E_pot_bh = jnp.sum(rho * phi_bh) * dx**3
    E_pot_self_gravity = 0.5 * jnp.sum(rho * phi_dm) * dx**3
    E_pot_self_interact = 0.5 * jnp.sum(rho * rho) * dx**3
    E_tot = E_kin + E_rot + E_pot_bh + E_pot_self_gravity + E_pot_self_interact
    mu = (
        E_kin
        + E_rot
        + E_pot_bh
        + 2.0 * E_pot_self_gravity
        + 2.0 * E_pot_self_interact
    ) / norm

    return (
        mu,
        E_tot,
        E_kin,
        E_pot_bh,
        E_pot_self_gravity,
        E_pot_self_interact,
        E_rot,
    )


def diagnose(state, solver):
    psi, phi_dm = state
    grid = solver.grid
    mu, E_tot, E_kin, E_pot_bh, E_grav, E_int, E_rot = calc_energy_and_mu_fd(
        psi,
        phi_dm,
        solver.V_BH_static,
        solver.Omega_field,
        grid.X,
        grid.Y,
        grid.dx,
        solver.horizon_mask,
    )
    _, res_abs = BHGPEResidualCalculator.compute_residual(
        psi,
        phi_dm,
        solver.V_BH_static,
        solver.Omega_field,
        grid.X,
        grid.Y,
        grid.dx,
        mu,
        solver.horizon_mask,
    )
    shell = (grid.R > solver.R_cutoff * 0.8) & (grid.R < solver.R_cutoff * 1.6)
    res_bulk = jnp.where(shell, 0.0, res_abs)
    return {
        "mu": float(mu),
        "E_tot": float(E_tot),
        "E_kin": float(E_kin),
        "E_rot": float(E_rot),
        "E_pot": float(E_pot_bh + E_grav + E_int),
        "res_max_raw": float(jnp.max(res_abs)),
        "res_max_bulk": float(jnp.max(res_bulk)),
        "peak_rho": float(jnp.max(jnp.abs(psi) ** 2)),
        "norm": float(jnp.sum(jnp.abs(psi) ** 2) * grid.dx**3),
    }


def radial_profile(rho, R, r_axis):
    """Return shell-averaged density sampled on a common radial axis."""
    r_flat = np.asarray(jax.device_get(R)).ravel()
    rho_flat = np.asarray(jax.device_get(rho)).ravel()
    r_axis = np.asarray(r_axis)
    step = r_axis[1] - r_axis[0]
    edges = np.concatenate([r_axis - 0.5 * step, [r_axis[-1] + 0.5 * step]])
    which = np.digitize(r_flat, edges) - 1
    profile = np.full(len(r_axis), np.nan)
    for bin_index in range(len(r_axis)):
        mask = which == bin_index
        if np.any(mask):
            profile[bin_index] = rho_flat[mask].mean()
    return profile
