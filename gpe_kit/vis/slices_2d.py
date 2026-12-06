import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax.scipy.ndimage import map_coordinates


def get_arbitrary_slice(psi_3d, angle_deg, grid):
    """Interpolate a vertical wavefunction slice at an azimuthal angle."""
    N = grid.N
    dx = grid.dx
    half_box = grid.box_size / 2.0
    u = jnp.linspace(-half_box, half_box, N)
    z = jnp.linspace(-half_box, half_box, N)
    U, Z = jnp.meshgrid(u, z, indexing="ij")

    theta = jnp.deg2rad(angle_deg)
    X_plane = U * jnp.cos(theta)
    Y_plane = U * jnp.sin(theta)
    index_offset = (N - 1) / 2.0
    idx_x = X_plane / dx + index_offset
    idx_y = Y_plane / dx + index_offset
    idx_z = Z / dx + index_offset
    coords = jnp.stack([idx_x, idx_y, idx_z], axis=0)

    psi_real = map_coordinates(
        jnp.real(psi_3d), coords, order=1, mode="constant", cval=0.0
    )
    psi_imag = map_coordinates(
        jnp.imag(psi_3d), coords, order=1, mode="constant", cval=0.0
    )
    return psi_real + 1j * psi_imag, U, Z


def _cross_section_residual(residual, x_axis, r_cutoff):
    residual = np.asarray(jax.device_get(residual))
    x_axis = np.asarray(jax.device_get(x_axis))
    r_cutoff = float(jax.device_get(r_cutoff))
    invalid = (np.abs(x_axis) < r_cutoff) | np.isclose(x_axis, 0.0) | (residual <= 0.0)
    return x_axis, np.where(invalid, np.nan, residual)


def plot_state_diagnostics(
    psi,
    residual_abs,
    grid,
    *,
    title="State diagnostics",
    r_cutoff=0.0,
    step=None,
    show=True,
):
    """Plot mid-plane density and phase with a masked logarithmic residual slice."""
    mid = grid.N // 2
    half_box = grid.box_size / 2.0
    extent = [-half_box, half_box, -half_box, half_box]
    rho = jnp.abs(psi) ** 2

    rho_slice = np.asarray(jax.device_get(rho[:, :, mid]))
    phase_slice = np.asarray(jax.device_get(jnp.angle(psi[:, :, mid])))
    x_axis, residual_line = _cross_section_residual(
        residual_abs[:, mid, mid], grid.X[:, mid, mid], r_cutoff
    )
    density_line = np.asarray(jax.device_get(rho[:, mid, mid]))
    density_max = np.max(density_line)
    if density_max > 0.0:
        density_line = density_line / density_max

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    image = axes[0].imshow(
        rho_slice, cmap="inferno", origin="lower", extent=extent
    )
    axes[0].set_title(r"Density $|\psi|^2$ ($z=0$)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    image = axes[1].imshow(
        phase_slice, cmap="hsv", origin="lower", extent=extent
    )
    axes[1].set_title(r"Phase $\arg(\psi)$ ($z=0$)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].plot(x_axis, density_line, "k-", lw=2, label="Normalized Density")
    residual_axis = axes[2].twinx()
    residual_axis.semilogy(
        x_axis, residual_line, "r--", alpha=0.7, label="Absolute Bulk Residual"
    )
    axes[2].set_title("Cross Section ($y=0, z=0$)")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel(r"Density $|\psi|^2 / \rho_{\max}$")
    residual_axis.set_ylabel(r"$|(H-\mu)\psi|$ (log scale)", color="r")
    axes[2].grid(True, alpha=0.3)
    lines, labels = axes[2].get_legend_handles_labels()
    residual_lines, residual_labels = residual_axis.get_legend_handles_labels()
    axes[2].legend(lines + residual_lines, labels + residual_labels, loc="best")

    if step is not None:
        fig.suptitle(f"{title} — step {step}")
    else:
        fig.suptitle(title)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, axes


def plot_tomography(
    psi_3d,
    grid,
    slice_angle_deg=20,
    *,
    save_path=None,
    show=True,
):
    """Plot an XY reference plane and two orthogonal vertical density/phase slices."""
    psi_slice_1, _, _ = get_arbitrary_slice(psi_3d, slice_angle_deg, grid)
    psi_slice_2, _, _ = get_arbitrary_slice(psi_3d, slice_angle_deg + 90.0, grid)
    mid = grid.N // 2
    half_box = grid.box_size / 2.0
    extent = [-half_box, half_box, -half_box, half_box]

    rho_xy = np.asarray(jax.device_get(jnp.abs(psi_3d[:, :, mid]) ** 2))
    rho_slice_1 = np.asarray(jax.device_get(jnp.abs(psi_slice_1) ** 2)).T
    rho_slice_2 = np.asarray(jax.device_get(jnp.abs(psi_slice_2) ** 2)).T
    phase_slice_1 = np.asarray(jax.device_get(jnp.angle(psi_slice_1))).T
    phase_slice_2 = np.asarray(jax.device_get(jnp.angle(psi_slice_2))).T

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Multi-Dimensional Tomography (Angle = {slice_angle_deg}°)")
    image = axes[0].imshow(
        rho_xy, origin="lower", extent=extent, cmap="inferno"
    )
    axes[0].set_title("Reference: XY Plane (z=0)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    angle = np.deg2rad(slice_angle_deg)
    line_extent = grid.box_size / 1.5
    axes[0].plot(
        [-line_extent * np.cos(angle), line_extent * np.cos(angle)],
        [-line_extent * np.sin(angle), line_extent * np.sin(angle)],
        "c-",
        lw=2,
        label=f"Slice 1 ({slice_angle_deg}°)",
    )
    orthogonal_angle = angle + np.pi / 2.0
    axes[0].plot(
        [
            -line_extent * np.cos(orthogonal_angle),
            line_extent * np.cos(orthogonal_angle),
        ],
        [
            -line_extent * np.sin(orthogonal_angle),
            line_extent * np.sin(orthogonal_angle),
        ],
        "m--",
        lw=2,
        label=f"Slice 2 ({slice_angle_deg + 90}°)",
    )
    axes[0].legend(loc="upper right", fontsize="small")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)

    for ax, density, angle_deg, color in (
        (axes[1], rho_slice_1, slice_angle_deg, "cyan"),
        (axes[2], rho_slice_2, slice_angle_deg + 90, "magenta"),
    ):
        image = ax.imshow(density, origin="lower", extent=extent, cmap="magma")
        ax.set_title(f"Vertical Slice @ {angle_deg}°")
        ax.set_xlabel(f"Radial axis $r_{{{angle_deg}}}$")
        ax.set_ylabel("z")
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()

    phase_fig, phase_axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, phase, angle_deg in (
        (phase_axes[0], phase_slice_1, slice_angle_deg),
        (phase_axes[1], phase_slice_2, slice_angle_deg + 90),
    ):
        image = ax.imshow(phase, origin="lower", cmap="hsv", extent=extent)
        ax.set_title(f"Phase @ {angle_deg}°")
        ax.set_xlabel("r")
        ax.set_ylabel("z")
        phase_fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    phase_fig.tight_layout()
    if save_path is not None:
        phase_fig.savefig(save_path)
    if show:
        plt.show()
    return fig, phase_fig
