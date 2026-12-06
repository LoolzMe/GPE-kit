import jax.numpy as jnp
import jax.scipy.ndimage as ndimage
import matplotlib.pyplot as plt
import numpy as np


def plot_state_diagnostics(
    psi_final,
    res_abs,
    grid,
    title="Black-hole GPP state",
    r_cutoff=None,
    save_path=None,
    show=True,
):
    N = grid.N
    L = grid.box_size
    mid = N // 2
    rho = jnp.abs(psi_final) ** 2

    fig = plt.figure(figsize=(15, 5))
    plt.suptitle(title, fontsize=14)

    plt.subplot(131)
    plt.imshow(rho[:, :, mid], cmap="inferno", origin="lower", extent=[-L / 2, L / 2, -L / 2, L / 2])
    plt.title(r"Density $|\psi|^2$ ($z=0$)")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xlabel("x")
    plt.ylabel("y")

    plt.subplot(132)
    plt.imshow(jnp.angle(psi_final)[:, :, mid], cmap="hsv", origin="lower", extent=[-L / 2, L / 2, -L / 2, L / 2])
    plt.title(r"Phase $\arg(\psi)$ ($z=0$)")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.xlabel("x")

    plt.subplot(133)
    x_axis = np.asarray(grid.X[:, mid, mid])
    res_plot = np.asarray(res_abs[:, mid, mid], dtype=float).copy()
    if r_cutoff is not None:
        res_plot[np.abs(x_axis) <= (r_cutoff + 2.0 * float(grid.dx))] = np.nan
    else:
        res_plot[mid] = np.nan

    ax1 = plt.gca()
    line1 = ax1.plot(x_axis, rho[:, mid, mid], "k-", lw=2, label="Density")
    ax1.set_ylabel("Density", color="k")
    ax1.set_xlabel("x")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    line2 = ax2.semilogy(x_axis, res_plot, "r--", alpha=0.7, label="Log Residual")
    ax2.set_ylabel(r"$|(H-\mu)\psi|$ (log scale)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    lines = line1 + line2
    ax1.legend(lines, [l.get_label() for l in lines], loc="best", fontsize="small")
    plt.title("Cross Section ($y=0, z=0$)")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_convergence_history(history, title="ITP Convergence Proof", save_path=None, show=True):
    steps = history["step"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.suptitle(title, fontsize=14)

    # Panel 1: Total Energy & Chemical Potential
    ax1 = axes[0]
    l1 = ax1.plot(steps, history["E_tot"], "k-", lw=2, label=r"$E_{\rm tot}$")
    ax1.set_xlabel("ITP Step")
    ax1.set_ylabel(r"Total Energy $E_{\rm tot}$", color="k")
    ax1.grid(True, alpha=0.3)
    ax1_t = ax1.twinx()
    l2 = ax1_t.plot(steps, history["mu"], "b--", lw=1.8, label=r"$\mu$")
    ax1_t.set_ylabel(r"Chemical Potential $\mu$", color="b")
    ax1.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="best")
    ax1.set_title("Energy & Chemical Potential")

    # Panel 2: Rotational Energy & Peak Density
    ax2 = axes[1]
    l3 = ax2.plot(steps, history["E_rot"], "m-", lw=2, label=r"$E_{\rm rot}$ ($L_z$)")
    ax2.set_xlabel("ITP Step")
    ax2.set_ylabel(r"Rotational Energy $E_{\rm rot}$", color="m")
    ax2.grid(True, alpha=0.3)
    ax2_t = ax2.twinx()
    l4 = ax2_t.plot(steps, history["peak_rho"], "g-.", lw=1.8, label=r"$\max|\psi|^2$")
    ax2_t.set_ylabel(r"Peak Density $\max|\psi|^2$", color="g")
    ax2.legend(l3 + l4, [l.get_label() for l in l3 + l4], loc="best")
    ax2.set_title("Vortex Nucleation ($E_{\\rm rot}$ & Peak Density)")

    # Panel 3: Bulk Residuals & Relative Energy Drift
    ax3 = axes[2]
    ax3.semilogy(steps, history["res_bulk_l2"], "r-", lw=2, label=r"Bulk $L^2$ Residual $\|(H-\mu)\psi\|_2$")
    ax3.semilogy(steps, history["res_bulk_max"], "r:", lw=1.5, alpha=0.8, label=r"Bulk Max Residual")
    if len(steps) > 1:
        ax3.semilogy(steps[1:], history["rel_dE"][1:], "k--", lw=1.5, alpha=0.7, label=r"$|\Delta E_{\rm tot} / E_{\rm tot}|$")
    ax3.set_xlabel("ITP Step")
    ax3.set_ylabel("Residual / Error (Log Scale)")
    ax3.set_title("PDE Residual Convergence")
    ax3.grid(True, which="both", alpha=0.3)
    ax3.legend(loc="best", fontsize="small")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def get_arbitrary_slice(psi_3d, angle_deg, grid):
    N = grid.N
    L = grid.box_size
    dx = grid.dx
    u = jnp.linspace(-L / 2, L / 2, N)
    z = jnp.linspace(-L / 2, L / 2, N)
    U, Z = jnp.meshgrid(u, z)
    theta = jnp.deg2rad(angle_deg)

    idx_x = (U * jnp.cos(theta) / dx) + (N - 1) / 2.0
    idx_y = (U * jnp.sin(theta) / dx) + (N - 1) / 2.0
    idx_z = (Z / dx) + (N - 1) / 2.0
    coords = jnp.stack([idx_x, idx_y, idx_z], axis=0)

    psi_r = ndimage.map_coordinates(psi_3d.real, coords, order=1, mode="constant", cval=0.0)
    psi_i = ndimage.map_coordinates(psi_3d.imag, coords, order=1, mode="constant", cval=0.0)
    return psi_r + 1j * psi_i, U, Z


def plot_multi_angle_tomography(psi_3d, grid, slice_angle_deg=20.0, save_path=None, show=True):
    L = grid.box_size
    z_cut_idx = grid.N // 2
    psi_slice_1, _, _ = get_arbitrary_slice(psi_3d, slice_angle_deg, grid)
    psi_slice_2, _, _ = get_arbitrary_slice(psi_3d, slice_angle_deg + 90.0, grid)
    psi_xy = psi_3d[:, :, z_cut_idx]
    extent_slice = [-L / 2, L / 2, -L / 2, L / 2]

    fig_rho = plt.figure(figsize=(18, 6))
    plt.suptitle(f"Multi-Dimensional Tomography (Angle = {slice_angle_deg}°)", fontsize=16)

    ax1 = plt.subplot(131)
    im1 = ax1.imshow(jnp.abs(psi_xy) ** 2, origin="lower", extent=extent_slice, cmap="inferno")
    ax1.set_title("Reference: XY Plane (z=0)")
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    L_draw = L / 1.5
    t1, t2 = jnp.deg2rad(slice_angle_deg), jnp.deg2rad(slice_angle_deg + 90.0)
    ax1.plot([-L_draw * jnp.cos(t1), L_draw * jnp.cos(t1)], [-L_draw * jnp.sin(t1), L_draw * jnp.sin(t1)], "c-", lw=2, label=f"Slice 1 ({slice_angle_deg}°)")
    ax1.plot([-L_draw * jnp.cos(t2), L_draw * jnp.cos(t2)], [-L_draw * jnp.sin(t2), L_draw * jnp.sin(t2)], "m--", lw=2, label=f"Slice 2 ({slice_angle_deg+90}°)")
    ax1.legend(loc="upper right", fontsize="small")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = plt.subplot(132)
    im2 = ax2.imshow(jnp.abs(psi_slice_1) ** 2, origin="lower", extent=extent_slice, cmap="magma")
    ax2.set_title(f"Vertical Slice @ {slice_angle_deg}°")
    ax2.set_xlabel(f"Radial axis $r_{{{slice_angle_deg}}}$"); ax2.set_ylabel("z")
    for spine in ax2.spines.values():
        spine.set_edgecolor("cyan"); spine.set_linewidth(2)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    ax3 = plt.subplot(133)
    im3 = ax3.imshow(jnp.abs(psi_slice_2) ** 2, origin="lower", extent=extent_slice, cmap="magma")
    ax3.set_title(f"Orthogonal Slice @ {slice_angle_deg + 90}°")
    ax3.set_xlabel(f"Radial axis $r_{{{slice_angle_deg+90}}}$"); ax3.set_ylabel("z")
    for spine in ax3.spines.values():
        spine.set_edgecolor("magenta"); spine.set_linewidth(2)
    plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if show:
        plt.show()

    fig_phase = plt.figure(figsize=(12, 5))
    ax_p1 = plt.subplot(121)
    p1 = ax_p1.imshow(jnp.angle(psi_slice_1), origin="lower", cmap="hsv", extent=extent_slice)
    ax_p1.set_title(f"Phase @ {slice_angle_deg}°"); ax_p1.set_xlabel("r"); ax_p1.set_ylabel("z")
    plt.colorbar(p1, fraction=0.046, pad=0.04)

    ax_p2 = plt.subplot(122)
    p2 = ax_p2.imshow(jnp.angle(psi_slice_2), origin="lower", cmap="hsv", extent=extent_slice)
    ax_p2.set_title(f"Phase @ {slice_angle_deg + 90}°"); ax_p2.set_xlabel("r_perp"); ax_p2.set_ylabel("z")
    plt.colorbar(p2, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    return fig_rho, fig_phase
