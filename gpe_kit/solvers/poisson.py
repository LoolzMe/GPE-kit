from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.signal import convolve

from gpe_kit import DTYPE_REAL


class MultigridPoissonSolver:
    def __init__(self, grid):
        self.grid = grid
        self._init_kernels()
        self._v_cycle_jitted = jax.jit(self._iterative_v_cycle)

    def _init_kernels(self):
        jacobi_k = jnp.zeros((3, 3, 3), dtype=DTYPE_REAL)
        layer = jnp.array([[2, 3, 2], [3, 6, 3], [2, 3, 2]], dtype=DTYPE_REAL)
        center = jnp.array([[3, 6, 3], [6, 0, 6], [3, 6, 3]], dtype=DTYPE_REAL)
        jacobi_k = jacobi_k.at[0, :, :].set(layer).at[1, :, :].set(center).at[2, :, :].set(layer)
        self.jacobi_kernel = jacobi_k / 88.0
        self.jacobi_rhs_coef = 26.0 / 88.0
        ext_k = jnp.zeros((3, 3, 3), dtype=DTYPE_REAL)
        l_ext = jnp.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=DTYPE_REAL)
        c_ext = jnp.array([[2, 4, 2], [4, 8, 4], [2, 4, 2]], dtype=DTYPE_REAL)
        ext_k = ext_k.at[0, :, :].set(l_ext).at[1, :, :].set(c_ext).at[2, :, :].set(l_ext)
        self.ext_kernel = ext_k / 8.0

    def _compute_bc(self, density):
        dV = self.grid.dx**3
        M_tot = jnp.sum(density) * dV
        M_safe = M_tot + 1e-20
        rcm_x = jnp.sum(density * self.grid.X) * dV / M_safe
        rcm_y = jnp.sum(density * self.grid.Y) * dV / M_safe
        rcm_z = jnp.sum(density * self.grid.Z) * dV / M_safe
        Xp = self.grid.X - rcm_x
        Yp = self.grid.Y - rcm_y
        Zp = self.grid.Z - rcm_z
        R2_shifted = Xp**2 + Yp**2 + Zp**2
        dist = jnp.sqrt(R2_shifted) + 1e-10
        Qxx = jnp.sum(density * (3 * Xp**2 - R2_shifted)) * dV
        Qyy = jnp.sum(density * (3 * Yp**2 - R2_shifted)) * dV
        Qzz = jnp.sum(density * (3 * Zp**2 - R2_shifted)) * dV
        Qxy = jnp.sum(density * (3 * Xp * Yp)) * dV
        Qxz = jnp.sum(density * (3 * Xp * Zp)) * dV
        Qyz = jnp.sum(density * (3 * Yp * Zp)) * dV
        phi_bc = -M_tot / (4.0 * jnp.pi * dist)
        quad_term = (
            Qxx * Xp**2
            + Qyy * Yp**2
            + Qzz * Zp**2
            + 2.0 * (Qxy * Xp * Yp + Qxz * Xp * Zp + Qyz * Yp * Zp)
        )
        phi_bc -= 0.5 * quad_term / (4.0 * jnp.pi * dist**5)
        return phi_bc

    @partial(jax.jit, static_argnums=(0,))
    def _jacobi(self, u, f, h):
        rhs_term = (h**2) * f * self.jacobi_rhs_coef

        def scan_body(curr_u, _):
            u_smooth = convolve(curr_u, self.jacobi_kernel, mode="same")
            u_next = u_smooth - rhs_term
            u_next = u_next.at[0, :, :].set(u[0, :, :]).at[-1, :, :].set(u[-1, :, :])
            u_next = u_next.at[:, 0, :].set(u[:, 0, :]).at[:, -1, :].set(u[:, -1, :])
            u_next = u_next.at[:, :, 0].set(u[:, :, 0]).at[:, :, -1].set(u[:, :, -1])
            return u_next, None

        u_final, _ = jax.lax.scan(scan_body, u, None, length=4)
        p = u_final
        lap_u = (
            p[2:, 1:-1, 1:-1]
            + p[:-2, 1:-1, 1:-1]
            + p[1:-1, 2:, 1:-1]
            + p[1:-1, :-2, 1:-1]
            + p[1:-1, 1:-1, 2:]
            + p[1:-1, 1:-1, :-2]
            - 6 * p[1:-1, 1:-1, 1:-1]
        ) / h**2
        res_inner = f[1:-1, 1:-1, 1:-1] - lap_u
        residual = jnp.pad(res_inner, 1)
        return u_final, residual

    @partial(jax.jit, static_argnums=(0, 2))
    def _prolongate(self, coarse, fine_shape):
        fine = jnp.zeros(fine_shape, dtype=coarse.dtype)
        fine = fine.at[::2, ::2, ::2].set(coarse)
        return convolve(fine, self.ext_kernel, mode="same")

    def _iterative_v_cycle(self, u_fine, f_fine, h_fine):
        u_stack, f_stack, h_stack = [u_fine], [f_fine], [h_fine]
        curr_N = u_fine.shape[0]
        while curr_N > 5:
            h = h_stack[-1]
            u_smooth, residual = self._jacobi(u_stack[-1], f_stack[-1], h)
            u_stack[-1] = u_smooth
            f_coarse = residual[::2, ::2, ::2]
            f_stack.append(f_coarse)
            u_stack.append(jnp.zeros_like(f_coarse))
            h_stack.append(h * 2.0)
            curr_N = f_coarse.shape[0]
        u_coarse = u_stack[-1]
        u_coarse, _ = jax.lax.scan(
            lambda u, _: (self._jacobi(u, f_stack[-1], h_stack[-1])[0], None),
            u_coarse,
            None,
            length=40,
        )
        u_stack[-1] = u_coarse
        for i in range(len(u_stack) - 2, -1, -1):
            e_fine = self._prolongate(u_stack[i + 1], u_stack[i].shape)
            u_corrected = u_stack[i] + e_fine
            u_final, _ = self._jacobi(u_corrected, f_stack[i], h_stack[i])
            u_stack[i] = u_final
        return u_stack[0]

    def solve(self, density, phi_guess=None):
        phi_bc_grid = self._compute_bc(density)
        phi = jnp.zeros_like(density) if phi_guess is None else phi_guess
        mask = jnp.zeros_like(phi, dtype=bool)
        mask = (
            mask.at[0, ...]
            .set(True)
            .at[-1, ...]
            .set(True)
            .at[:, 0, ...]
            .set(True)
            .at[:, -1, ...]
            .set(True)
            .at[:, :, 0]
            .set(True)
            .at[:, :, -1]
            .set(True)
        )
        phi = jnp.where(mask, phi_bc_grid, phi)
        for _ in range(2):
            phi = self._v_cycle_jitted(phi, density, self.grid.dx)
        return phi
