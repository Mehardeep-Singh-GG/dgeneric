"""Discrete gradient operators with adaptive residual-certified Taylor and quadrature regularization."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from dgeneric.core.potentials import PotentialFn, eval_scalar_potential
from dgeneric.precision import assert_float64, enable_float64

PyTree = Any


def _validate_tol(tol: float, cls_name: str) -> None:
    if (
        isinstance(tol, bool)
        or not isinstance(tol, (int, float))
        or not math.isfinite(tol)
        or tol < 0.0
    ):
        raise ValueError(f"{cls_name}.tol must be a finite non-negative float, got {tol!r}.")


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
    """Gonzalez midpoint discrete gradient with residual-certified 7th-order ray Taylor regularization.

    For $\\|\\Delta z\\| \\le \\text{tol}$ (including $\\|\\Delta z\\| = 0$), evaluates the smooth 7th-order
    directional AD Taylor expansion around $z_{\\text{mid}} = \\tfrac{1}{2}(z + z')$ with zero ``0/0``
    NaNs under arbitrary-order ``jax.grad``. For $\\|\\Delta z\\| > \\text{tol}$, selects the smooth
    Taylor expansion if and only if $\\|\\Delta z\\| \\le 0.12$ AND its discrete chain-rule residual
    already matches $F(z') - F(z)$ to ``float64`` roundoff ($\\le 4 \\times 10^{-15} \\cdot \\text{scale}$);
    otherwise uses the exact Gonzalez projection so steep or logarithmic potentials ($c \\ln c$ as
    $c \\to 0$, high-frequency modes) satisfy $|\\bar{\\nabla} F^\\top \\Delta z - \\Delta F| < 10^{-14}$
    everywhere without losing Jacobian smoothness near $\\Delta z = 0$.
    """

    tol: float = eqx.field(default=1e-12, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        _validate_tol(self.tol, "GonzalezDiscreteGradient")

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

        f_curr = f_scalar(z)
        f_next = f_scalar(z_next)
        df = f_next - f_curr
        g_dot_dz = jnp.dot(g_mid, dz)
        mismatch_exact = df - g_dot_dz

        micro_cut2 = min(float(self.tol) * float(self.tol), 1e-30) if self.tol > 0.0 else 1e-30
        nonzero = norm2 > micro_cut2
        safe_norm = jnp.sqrt(jnp.where(nonzero, norm2, 1.0))
        u = jnp.where(nonzero, dz / safe_norm, jnp.zeros_like(dz))

        def phi(s: Array) -> Array:
            return f_scalar(z_mid + s * u)

        one = jnp.asarray(1.0, dtype=jnp.float64)

        def d1(s: Array) -> Array:
            _, out = jax.jvp(phi, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d2(s: Array) -> Array:
            _, out = jax.jvp(d1, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d3(s: Array) -> Array:
            _, out = jax.jvp(d2, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d4(s: Array) -> Array:
            _, out = jax.jvp(d3, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d5(s: Array) -> Array:
            _, out = jax.jvp(d4, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d6(s: Array) -> Array:
            _, out = jax.jvp(d5, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        def d7(s: Array) -> Array:
            _, out = jax.jvp(d6, (s,), (one,))
            return jnp.asarray(out, dtype=jnp.float64)

        s0 = jnp.asarray(0.0, dtype=jnp.float64)
        c3: Array = d3(s0)
        c5: Array = d5(s0)
        c7: Array = d7(s0)

        r = jnp.where(nonzero, safe_norm, 0.0)
        coeff = r * (c3 / 24.0 + norm2 * (c5 / 1920.0 + norm2 * (c7 / 322560.0)))
        taylor_corr = jnp.where(nonzero, coeff * dz, jnp.zeros_like(dz))

        # Certify that Taylor residual is within float64 roundoff before substituting for quotient!
        f_scale = 1.0 + jnp.abs(f_curr) + jnp.abs(f_next) + jnp.abs(df) + jnp.abs(g_dot_dz)
        taylor_chain_err = jnp.abs(jnp.dot(taylor_corr, dz) - mismatch_exact)
        tol2 = float(self.tol) * float(self.tol)
        macro_cut = max(float(self.tol), 0.12)
        use_quot = (norm2 > tol2) & (
            (norm2 > (macro_cut * macro_cut)) | (taylor_chain_err > 4e-15 * f_scale)
        )

        safe_norm2_quot = jnp.where(use_quot, norm2, 1.0)
        quot_corr = (mismatch_exact / safe_norm2_quot) * dz

        out: Array = jnp.asarray(
            g_mid + jnp.where(use_quot, quot_corr, taylor_corr),
            dtype=jnp.float64,
        )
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
    """Coordinate-incremental Itoh--Abe discrete gradient with residual-certified 5-pt quadrature."""

    tol: float = eqx.field(default=1e-12, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        _validate_tol(self.tol, "ItohAbeDiscreteGradient")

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
        df_i = f_vals[1:] - f_vals[:-1]

        raw_x, raw_w = np.polynomial.legendre.leggauss(5)
        nodes = jnp.asarray(0.5 * (raw_x + 1.0), dtype=jnp.float64)
        weights = jnp.asarray(0.5 * raw_w, dtype=jnp.float64)

        def coord_quad(idx: Array, y_prev: Array, z_i: Array, dz_i: Array) -> Array:
            def df_ds(s: Array) -> Array:
                g: Array = jax.grad(lambda val: f_scalar(y_prev.at[idx].set(val)))(s)
                return g

            s_nodes = z_i + nodes * dz_i
            derivs: Array = jax.vmap(df_ds)(s_nodes)
            return jnp.dot(weights, derivs)

        indices = jnp.arange(n)
        quad_i: Array = jax.vmap(coord_quad)(indices, vertices[:-1], z, dz)

        # Use smooth 5-pt Gauss-Legendre when |dz_i| <= tol, or when |dz_i| <= 0.08 AND its
        # coordinate increment matches f(y^(i)) - f(y^(i-1)) to float64 roundoff!
        f_scale_i = 1.0 + jnp.abs(f_vals[:-1]) + jnp.abs(f_vals[1:]) + jnp.abs(df_i) + jnp.abs(quad_i * dz)
        quad_err_i = jnp.abs(quad_i * dz - df_i)
        abs_dz = jnp.abs(dz)
        coord_cut = max(float(self.tol), 0.08)
        use_quot = (abs_dz > float(self.tol)) & (
            (abs_dz > coord_cut) | (quad_err_i > (5e-16 / max(1, n)) * f_scale_i)
        )

        safe_dz = jnp.where(use_quot, dz, 1.0)
        quot_i = df_i / safe_dz
        out: Array = jnp.asarray(jnp.where(use_quot, quot_i, quad_i), dtype=jnp.float64)
        return assert_float64(out, name="itoh_abe_discrete_gradient")
