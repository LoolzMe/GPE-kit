import gc

import jax
import numpy as np


def render_isosurface_static_headless(
    psi,
    dx=1.0,
    isovalue_fraction=0.2,
    r_cut_cells=3,
    stride=4,
    filename="UBDM_Topology.png",
    html_filename=None,
):
    """Render a decimated condensate isosurface to an image using off-screen PyVista."""
    if stride < 1:
        raise ValueError("stride must be a positive integer")

    import pyvista as pv

    gc.collect()

    psi_decimated = psi[::stride, ::stride, ::stride]
    psi_host = np.asarray(
        jax.device_get(psi_decimated), dtype=np.complex128
    )
    dx_eff = dx * stride
    Nx, Ny, Nz = psi_host.shape
    print(
        f"Virtual Framebuffer Active. Mesh geometry: "
        f"{Nx}x{Ny}x{Nz} | Generating render..."
    )

    psi_sq = np.abs(psi_host) ** 2
    x = (np.arange(Nx) - Nx // 2) * dx_eff
    y = (np.arange(Ny) - Ny // 2) * dx_eff
    z = (np.arange(Nz) - Nz // 2) * dx_eff
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    R = np.sqrt(X**2 + Y**2 + Z**2)

    physical_radius = r_cut_cells * dx
    bulk_mask = R > physical_radius
    if not np.any(bulk_mask):
        psi_sq_bulk_max = psi_sq.max()
    else:
        psi_sq_bulk_max = psi_sq[bulk_mask].max()
    iso_value = isovalue_fraction * psi_sq_bulk_max

    image_grid = pv.ImageData()
    image_grid.dimensions = np.array(psi_sq.shape)
    image_grid.spacing = (dx_eff, dx_eff, dx_eff)
    image_grid.origin = (-Nx // 2 * dx_eff, -Ny // 2 * dx_eff, -Nz // 2 * dx_eff)
    image_grid.point_data["psi_sq"] = psi_sq.flatten(order="F")

    raw_contour = image_grid.contour([iso_value], scalars="psi_sq")
    smoothed_surface = raw_contour.smooth(n_iter=20, relaxation_factor=0.1)
    pv.global_theme.font.family = "times"

    plotter = pv.Plotter(off_screen=True, window_size=[1920, 1080])
    try:
        plotter.add_mesh(
            smoothed_surface,
            color="red",
            opacity=0.8,
            smooth_shading=True,
            specular=0.5,
            specular_power=15,
        )
        plotter.show_bounds(
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
            font_size=20,
            grid="front",
            location="outer",
            all_edges=False,
        )
        plotter.enable_parallel_projection()
        plotter.view_isometric()
        plotter.screenshot(filename)
        if html_filename is not None:
            plotter.export_html(html_filename)
    finally:
        plotter.close()
    print(f"Topology successfully rendered and saved to {filename}")
