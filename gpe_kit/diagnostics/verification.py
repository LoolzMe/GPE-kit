import gc
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from gpe_kit.diagnostics.metrics import diagnose, radial_profile
from gpe_kit.grid import RegularizedGrid3D
from gpe_kit.initial_states import warm_start_state


def run_verification_S0(solver_3d, state_3d_final, params, r_max_check=6.0):
    print("\n=== STARTING Omega=0 RADIAL VERIFICATION ===")
    psi_3d, _ = state_3d_final
    rho_3d = jnp.abs(psi_3d) ** 2
    r_3d = solver_3d.grid.R.flatten()
    rho_flat = rho_3d.flatten()
    sort_idx = jnp.argsort(r_3d)
    r_sorted = r_3d[sort_idx]
    rho_sorted = rho_flat[sort_idx]

    r_min = solver_3d.R_cutoff
    r_max = solver_3d.grid.box_size / 2.0
    nr = 1024
    dr = (r_max - r_min) / nr
    r_1d = jnp.linspace(r_min, r_max, nr)

    def get_potential_1d(r, physical_params, dx):
        r_safe = jnp.sqrt(r**2 + (0.01 * dx) ** 2)
        return -physical_params["G"] / r_safe - physical_params["RN"] / (r_safe**2)

    def solve_poisson_1d(u, r, radial_step):
        density_u = jnp.abs(u) ** 2
        mass_enc = jnp.cumsum(density_u) * radial_step
        term1 = -1.0 / r * mass_enc
        integrand2 = density_u / r
        term2 = -1.0 * jnp.cumsum(integrand2[::-1])[::-1] * radial_step
        return (term1 + term2) / (4.0 * jnp.pi)

    u = jnp.sin(jnp.pi * (r_1d - r_min) / (r_max - r_min))
    u = u.astype(jnp.complex128)
    N_target = solver_3d.N_0
    norm = jnp.sum(jnp.abs(u) ** 2) * dr
    u = u * jnp.sqrt(N_target / norm)
    dt_1d = 0.00005
    V_ext = get_potential_1d(r_1d, params, solver_3d.grid.dx)

    N_1d = nr
    L_1d = r_max - r_min
    j_idx = jnp.arange(1, N_1d + 1)
    DST = jnp.sqrt(2.0 / (N_1d + 1)) * jnp.sin(
        jnp.pi * j_idx[:, None] * j_idx[None, :] / (N_1d + 1)
    )
    k_n = j_idx * jnp.pi / L_1d
    T_evals = 0.5 * k_n**2
    prop_T = jnp.exp(-T_evals * dt_1d)

    print("Running 1D ITP...", end="")
    for i in range(1000):
        phi_self = solve_poisson_1d(u, r_1d, dr)
        V_int = jnp.abs(u) ** 2 / (4.0 * jnp.pi * r_1d**2)
        V_total = V_ext + phi_self + V_int
        u = u * jnp.exp(-0.5 * dt_1d * V_total)
        u_k = DST @ u
        u_k = u_k * prop_T
        u = DST @ u_k
        u = u * jnp.exp(-0.5 * dt_1d * V_total)
        norm = jnp.sum(jnp.abs(u) ** 2) * dr
        u = u * jnp.sqrt(N_target / norm)
        if i % 1000 == 0:
            print(".", end="")
    print(" Done.")

    phi_self_final = solve_poisson_1d(u, r_1d, dr)
    V_int_final = jnp.abs(u) ** 2 / (4.0 * jnp.pi * r_1d**2)
    V_total_final = V_ext + phi_self_final + V_int_final
    u_k_final = DST @ u
    T_u = DST @ (T_evals * u_k_final)
    H_u = T_u + V_total_final * u
    mu_1d = jnp.sum(jnp.conj(u) * H_u) * dr / (
        jnp.sum(jnp.abs(u) ** 2) * dr
    )
    mu_1d = jnp.real(mu_1d)
    res_1d = H_u - mu_1d * u
    res_3d_equiv = jnp.abs(res_1d) / jnp.sqrt(4.0 * jnp.pi * r_1d**2)
    rho_1d_final = jnp.abs(u) ** 2 / (4.0 * jnp.pi * r_1d**2)

    _, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(
        r_sorted[::100],
        rho_sorted[::100],
        "k.",
        alpha=0.1,
        label="3D Grid Points",
    )
    bins = jnp.linspace(r_min, r_max_check, 50)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])
    digitized = jnp.digitize(r_sorted, bins)
    rho_binned = [
        jnp.mean(rho_sorted[digitized == i]) for i in range(1, len(bins))
    ]
    ax1.plot(bin_centers, rho_binned, "ro", label="3D Binned Average")
    ax1.plot(
        r_1d,
        rho_1d_final,
        "c-",
        linewidth=2,
        label="1D High-Precision Reference",
    )
    ax1.set_xlim(r_min, r_max_check)
    ax1.set_xlabel("Radius r")
    ax1.set_ylabel(r"Density $|\psi|^2$")

    ax2 = ax1.twinx()
    ax2.plot(
        r_1d,
        res_3d_equiv,
        "m--",
        alpha=0.7,
        label="1D Residual $|(H-\\mu)\\psi|$",
    )
    ax2.set_ylabel("Residual Magnitude", color="m")
    ax2.tick_params(axis="y", labelcolor="m")
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")
    plt.title("Validation: Gibbs Phenomenon in 3D Spectral Solver")
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def run_convergence(
    state_ref,
    N_ref,
    params,
    L,
    N_list,
    n_steps=1500,
    dt_ref=2.5e-5,
    N_target=None,
    itp_burn=300,
    match_physical_time=False,
):
    from gpe_kit.solvers import HardCoreBHSolver
    """Warm-start, re-equilibrate, and compare diagnostics across grid sizes."""
    results = {}
    r_axis = np.linspace(0.0, L / 2.0, 120)

    for N in N_list:
        assert N % 2 == 1, "use odd N so a grid point sits exactly at r=0"
        dx = L / (N - 1)
        dt = dt_ref * ((N_ref - 1) / (N - 1)) ** 2
        steps = n_steps
        if match_physical_time:
            steps = int(round(n_steps * dt_ref / dt))

        print(f"\n=== N = {N}  dx = {dx:.5f}  dt = {dt:.3e}  steps = {steps} ===")
        grid = RegularizedGrid3D(N, L)
        solver = HardCoreBHSolver(grid, params)
        target_norm = solver.N_0 if N_target is None else N_target
        if N == N_ref:
            state = state_ref
        else:
            state = warm_start_state(state_ref, N_ref, solver, N, target_norm)

        t0 = time.time()
        for _ in range(itp_burn):
            state = solver.step_itp(state, dt, target_norm)
        for _ in range(steps):
            state = solver.step_rtp(state, dt)
        jax.block_until_ready(state[0])
        print(
            f"  burn-in {itp_burn} ITP + {steps} RTP steps "
            f"in {time.time() - t0:.1f}s"
        )

        diagnostics = diagnose(state, solver)
        diagnostics["profile"] = radial_profile(
            jnp.abs(state[0]) ** 2, grid.R, r_axis
        )
        diagnostics["dt"], diagnostics["dx"], diagnostics["steps"] = dt, dx, steps
        results[N] = diagnostics
        print(
            f"  mu={diagnostics['mu']:.5f}  "
            f"E_tot={diagnostics['E_tot']:.3f}  "
            f"E_rot={diagnostics['E_rot']:.3f}  "
            f"peak={diagnostics['peak_rho']:.3f}  "
            f"res_bulk={diagnostics['res_max_bulk']:.2e}  "
            f"norm={diagnostics['norm']:.4f}"
        )

        del state, solver, grid
        gc.collect()
        jax.clear_caches()

    print("\n=== N-CONVERGENCE SUMMARY ===")
    print(
        f"{'N':>5}{'dx':>10}{'mu':>13}{'E_tot':>13}"
        f"{'E_rot':>13}{'peak':>11}{'res_bulk':>11}"
    )
    for N in N_list:
        diagnostics = results[N]
        print(
            f"{N:>5}{diagnostics['dx']:>10.5f}{diagnostics['mu']:>13.5f}"
            f"{diagnostics['E_tot']:>13.3f}{diagnostics['E_rot']:>13.3f}"
            f"{diagnostics['peak_rho']:>11.3f}"
            f"{diagnostics['res_max_bulk']:>11.2e}"
        )

    N_fine = max(N_list)
    base = results[N_fine]
    print(f"\n  relative |Δmu|/|mu| and |ΔE_tot|/|E_tot| vs N={N_fine}:")
    for N in N_list:
        diagnostics = results[N]
        dmu = abs(diagnostics["mu"] - base["mu"]) / max(abs(base["mu"]), 1e-30)
        de = abs(diagnostics["E_tot"] - base["E_tot"]) / max(
            abs(base["E_tot"]), 1e-30
        )
        print(f"    N={N:>4}:  dmu={dmu:.2e}   dE={de:.2e}")

    r_cut = float(
        jnp.sqrt(params["Omega"] / (params.get("a_tilde", 0.99) * params["G"]))
    )
    plt.figure(figsize=(8, 5))
    for N in N_list:
        plt.plot(r_axis, results[N]["profile"], label=f"N={N}")
    plt.axvline(r_cut, color="k", ls=":", alpha=0.6, label="R_cutoff")
    plt.xlabel("radius r")
    plt.ylabel(r"shell-averaged $|\psi|^2$")
    plt.title("Radial density profile vs N (common axis)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergence_profiles.png", dpi=150, bbox_inches="tight")
    plt.show()
    return results, r_axis
