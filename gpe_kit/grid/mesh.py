import jax.numpy as jnp

from gpe_kit import DTYPE_REAL


class RegularizedGrid3D:
    def __init__(self, N, box_size):
        self.N = N
        self.box_size = box_size
        self.dx = box_size / (N - 1)
        x = jnp.linspace(-box_size / 2, box_size / 2, N, dtype=DTYPE_REAL)
        self.X, self.Y, self.Z = jnp.meshgrid(x, x, x, indexing="ij")
        self.R2 = self.X**2 + self.Y**2 + self.Z**2
        self.R = jnp.sqrt(self.R2)
        self.center_idx = (N - 1) // 2
        kx = 2 * jnp.pi * jnp.fft.fftfreq(N, d=self.dx)
        self.KX, self.KY, self.KZ = jnp.meshgrid(kx, kx, kx, indexing="ij")
        self.K_sq = self.KX**2 + self.KY**2 + self.KZ**2
