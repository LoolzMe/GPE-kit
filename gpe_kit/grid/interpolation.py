import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates

from gpe_kit import DTYPE_COMPLEX, DTYPE_REAL


def _target_coords(N_src, N_tgt):
    """Return fractional source indices for every target grid point."""
    scale = (N_src - 1) / (N_tgt - 1)
    idx = jnp.arange(N_tgt, dtype=DTYPE_REAL) * scale
    I, J, K = jnp.meshgrid(idx, idx, idx, indexing="ij")
    return [I, J, K]


def interp_real(field, coords):
    """Trilinearly interpolate a real-valued field."""
    return map_coordinates(field, coords, order=1, mode="nearest")


def interp_complex(field, coords):
    """Interpolate real and imaginary components separately to preserve vortex cores."""
    re = map_coordinates(jnp.real(field), coords, order=1, mode="nearest")
    im = map_coordinates(jnp.imag(field), coords, order=1, mode="nearest")
    return (re + 1j * im).astype(DTYPE_COMPLEX)
