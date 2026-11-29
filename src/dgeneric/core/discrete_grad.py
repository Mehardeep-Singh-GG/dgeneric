"""Discrete gradient operators with smooth AD-safe Taylor regularization."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from dgeneric.core.potentials import PotentialFn, eval_scalar_potential
from dgeneric.precision import assert_float64, enable_float64

PyTree = Any


def _validate_endpoints(z: Array, z_next: Array, params: PyTree) -> None:
    assert_float64(z, name="z")
    assert_float64(z_next, name="z_next")
    if z.ndim != 1 or z_next.ndim != 1 or z.shape != z_next.shape:
        raise ValueError(
            f"z and z_next must be matching 1D float64 vectors, got {z.shape} and {z_next.shape}."
        )
    if params is not None:
        assert_float64(params, name="params")


@runtime_checkable
class DiscreteGradient(Protocol):
    """Protocol for discrete gradients satisfying $\\bar{\\nabla} F(z, z')^\\top (z' - z) = F(z') - F(z)$."""

    def __call__(
        self,
        fn: PotentialFn,
        z: Array,
        z_next: Array,
        params: PyTree = None,
    ) -> Array:
        """Evaluate discrete gradient between ``z`` and ``z_next``."""
        ...


class GonzalezDiscreteGradient(eqx.Module):
    """Gonzalez midpoint discrete gradient with smooth AD-safe Taylor regularization.

    Uses the exact Gonzalez projection for macroscopic steps and exact directional third-derivative
    Taylor expansion around $z_{\\text{mid}} = \\tfrac{1}{2}(z + z')$ for microscopic steps so both
    primal values and arbitrary-order ``jax.grad`` / Newton Jacobians remain smooth and NaN-free
    all the way down to $\\|z' - z\\| = 0$.
    """

    tol: float = eqx.field(default=1e-12, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if self.tol < 0.0:
            raise ValueError(f"GonzalezDiscreteGradient.tol must be non-negative, got {self.tol}.")

    def __call__(
        self,
        fn: PotentialFn,
        z: Array,
        z_next: Array,
        params: PyTree = None,
    ) -> Array:
        _validate_endpoints(z, z_next, params)

        def f_scalar(x: Array) -> Array:
            return eval_scalar_potential(fn, x, params, name="potential")

        g_fn = jax.grad(f_scalar)
        dz = z_next - z
        z_mid = 0.5 * (z + z_next)
        g_mid = g_fn(z_mid)
        norm2 = jnp.dot(dz, dz)

        # Macroscopic threshold avoids catastrophic cancellation in f(z_next) - f(z) while
        # matching the exact 3rd-order Taylor term to O(||dz||^4) <= 1e-19 at 1e-4.
        macro_cut = max(self.tol, 1e-4)
        far = norm2 > (macro_cut * macro_cut)
        safe_norm2_far = jnp.where(far, norm2, 1.0)
        quot_corr = ((f_scalar(z_next) - f_scalar(z) - jnp.dot(g_mid, dz)) / safe_norm2_far) * dz

        # Exact AD 3rd-derivative directional Taylor term:
        # (1 / 24) * (D^3 F(z_mid)[u, u, dz]) * dz, smoothly zeroed when ||dz|| <= min(tol, 1e-15).
        micro_cut2 = min(self.tol * self.tol, 1e-30) if self.tol > 0.0 else 1e-30
        nonzero = norm2 > micro_cut2
        safe_norm = jnp.sqrt(jnp.where(nonzero, norm2, 1.0))
        u = jnp.where(nonzero, dz / safe_norm, jnp.zeros_like(dz))

        def hvp_u(x: Array) -> Array:
            _, out = jax.jvp(g_fn, (x,), (u,))
            return jnp.asarray(out, dtype=jnp.float64)

        _, d3_uu = jax.jvp(hvp_u, (z_mid,), (u,))
        d3_vec = jnp.asarray(d3_uu, dtype=jnp.float64)
        taylor_corr = jnp.where(nonzero, (jnp.dot(d3_vec, dz) / 24.0) * dz, jnp.zeros_like(dz))

        out: Array = jnp.asarray(g_mid + jnp.where(far, quot_corr, taylor_corr), dtype=jnp.float64)
        return assert_float64(out, name="gonzalez_discrete_gradient")


class AVFDiscreteGradient(eqx.Module):
    """Average Vector Field (AVF) Gauss--Legendre discrete gradient on $[0, 1]$."""

    num_quad: int = eqx.field(default=4, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if not isinstance(self.num_quad, int) or isinstance(self.num_quad, bool) or self.num_quad < 1:
            raise ValueError(
                f"AVFDiscreteGradient.num_quad must be a positive integer, got {self.num_quad!r}."
            )

    def __call__(
        self,
        fn: PotentialFn,
        z: Array,
        z_next: Array,
        params: PyTree = None,
    ) -> Array:
        _validate_endpoints(z, z_next, params)

        def f_scalar(x: Array) -> Array:
            return eval_scalar_potential(fn, x, params, name="potential")

        g_fn = jax.grad(f_scalar)
        raw_x, raw_w = np.polynomial.legendre.leggauss(self.num_quad)
        nodes = jnp.asarray(0.5 * (raw_x + 1.0), dtype=jnp.float64)
        weights = jnp.asarray(0.5 * raw_w, dtype=jnp.float64)

        dz = z_next - z
        pts = z[None, :] + nodes[:, None] * dz[None, :]
        grads: Array = jax.vmap(g_fn)(pts)
        out = jnp.einsum("q,qn->n", weights, grads)
        return assert_float64(out, name="avf_discrete_gradient")


class ItohAbeDiscreteGradient(eqx.Module):
    """Coordinate-incremental Itoh--Abe discrete gradient with smooth per-coordinate quadrature."""

    tol: float = eqx.field(default=1e-12, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if self.tol < 0.0:
            raise ValueError(f"ItohAbeDiscreteGradient.tol must be non-negative, got {self.tol}.")

    def __call__(
        self,
        fn: PotentialFn,
        z: Array,
        z_next: Array,
        params: PyTree = None,
    ) -> Array:
        _validate_endpoints(z, z_next, params)

        def f_scalar(x: Array) -> Array:
            return eval_scalar_potential(fn, x, params, name="potential")

        n = z.shape[0]
        dz = z_next - z

        # Intermediate coordinate vertices y^(0) = z, ..., y^(n) = z_next
        tril_mask = jnp.tril(jnp.ones((n + 1, n), dtype=jnp.bool_), k=-1)
        vertices = jnp.where(tril_mask, z_next[None, :], z[None, :])
        f_vals: Array = jax.vmap(f_scalar)(vertices)

        coord_cut = max(self.tol, 1e-5)
        far = jnp.abs(dz) > coord_cut
        safe_dz = jnp.where(far, dz, 1.0)
        quot_i = (f_vals[1:] - f_vals[:-1]) / safe_dz

        # Smooth 3-point Gauss-Legendre integral of dF/dz_i along [y^(i-1), y^(i)]
        # Exact to O(dz_i^6) <= 1e-34 for |dz_i| <= 1e-5 and exact dF/dz_i with zero 0/0 at dz_i == 0.
        s_shift = 0.5 * jnp.sqrt(0.6)
        nodes = jnp.array([0.5 - s_shift, 0.5, 0.5 + s_shift], dtype=jnp.float64)
        weights = jnp.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=jnp.float64)

        def coord_quad(idx: Array, y_prev: Array, z_i: Array, dz_i: Array) -> Array:
            def df_ds(s: Array) -> Array:
                g: Array = jax.grad(lambda val: f_scalar(y_prev.at[idx].set(val)))(s)
                return g

            s_nodes = z_i + nodes * dz_i
            derivs: Array = jax.vmap(df_ds)(s_nodes)
            return jnp.dot(weights, derivs)

        indices = jnp.arange(n)
        quad_i: Array = jax.vmap(coord_quad)(indices, vertices[:-1], z, dz)
        out: Array = jnp.asarray(jnp.where(far, quot_i, quad_i), dtype=jnp.float64)
        return assert_float64(out, name="itoh_abe_discrete_gradient")
