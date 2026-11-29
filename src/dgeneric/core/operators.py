"""Geometric Poisson brackets and thermodynamically certified Onsager operators."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from dgeneric.core.potentials import wrap_pytree_callable
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any

MatrixFn = Callable[[Array, PyTree], Array]
GradFn = Callable[[Array, PyTree], Array]


def _wrap_grad_tuple(fns: Sequence[GradFn]) -> tuple[GradFn, ...]:
    return tuple(wrap_pytree_callable(fn) for fn in fns)


def orthonormalize_columns(cols: Sequence[Array], tol: float = 1e-30) -> list[Array]:
    """Two-pass Modified Gram--Schmidt orthonormalization with AD-safe zero-norm handling.

    Given $K$ vectors in $\\mathbb{R}^m$, returns $K$ vectors $(u_1, \\dots, u_K)$ where independent
    directions have unit norm and mutual orthogonality to $< 10^{-15}$, while zero or collinear
    directions are smoothly mapped to the zero vector without ``0/0`` NaNs under ``jax.grad``.
    """
    basis: list[Array] = []
    for v in cols:
        q = v
        # Pass 1 & Pass 2 ("twice is enough" Hoffmann-Parlett reorthogonalization)
        for u in basis:
            q = q - u * jnp.dot(u, q)
        for u in basis:
            q = q - u * jnp.dot(u, q)

        v_norm2 = jnp.dot(v, v)
        q_norm2 = jnp.dot(q, q)
        thresh = jnp.maximum(tol, 1e-28 * v_norm2)
        active = q_norm2 > thresh
        safe_norm = jnp.sqrt(jnp.where(active, q_norm2, 1.0))
        u_new = jnp.where(active, q / safe_norm, jnp.zeros_like(q))
        basis.append(u_new)
    return basis


def project_orthogonal(vec: Array, basis: Sequence[Array]) -> Array:
    """Apply $\\Pi_\\perp v = v - \\sum_k u_k (u_k^\\top v)$ using an orthonormal/zero-padded basis."""
    out = vec
    for u in basis:
        out = out - u * jnp.dot(u, out)
    return out


@runtime_checkable
class PoissonOperator(Protocol):
    """Protocol for skew-symmetric reversible Poisson operators $L(z)$."""

    @property
    def is_canonical_jacobi(self) -> bool:
        """True if $L(z)$ satisfies the Jacobi identity structurally; False for projected QuasiPoisson."""
        ...

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        """Compute matrix-vector product $L(z; g_S)\\,v$."""
        ...

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        """Materialize dense $(N, N)$ matrix representation of $L(z; g_S)$."""
        ...


class ZeroPoissonOperator(eqx.Module):
    """Matrix-free identically zero Poisson operator ($L \\equiv 0$, purely dissipative limit)."""

    is_canonical_jacobi: bool = eqx.field(default=True, static=True)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.ndim != 1 or v.shape != z.shape:
            raise ValueError(f"z and v must be matching 1D vectors, got {z.shape} and {v.shape}.")
        return jnp.zeros_like(v)

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        n = z.shape[0]
        return jnp.zeros((n, n), dtype=jnp.float64)


class ExplicitPoissonOperator(eqx.Module):
    """Poisson operator backed by an explicit $(N, N)$ matrix function $L(z, \\theta)$."""

    matrix_fn: MatrixFn = eqx.field(converter=wrap_pytree_callable)
    is_canonical_jacobi: bool = eqx.field(default=True, static=True)
    enforce_skew: bool = eqx.field(default=True, static=True)

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got shape {z.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_s is not None:
            assert_float64(grad_s, name="grad_s")

        raw = self.matrix_fn(z, params)
        assert_float64(raw, name="poisson_matrix")
        mat = as_f64(raw)
        n = z.shape[0]
        if mat.shape != (n, n):
            raise ValueError(f"Poisson matrix must have shape ({n}, {n}), got {mat.shape}.")
        if self.enforce_skew:
            mat = 0.5 * (mat - mat.T)
        return assert_float64(mat, name="poisson_dense")

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(v, name="v")
        if v.shape != z.shape:
            raise ValueError(f"v shape {v.shape} must match z shape {z.shape}.")
        mat = self.dense(z, params=params, grad_s=grad_s)
        return assert_float64(mat @ v, name="poisson_mv")


class _ConstantStructureFn(eqx.Module):
    """PyTree-transparent constant structure tensor wrapper for ``eqx.filter_grad``."""

    constants: Array

    def __call__(self, _z: Array, _params: PyTree) -> Array:
        return self.constants


class LiePoissonOperator(eqx.Module):
    """Lie--Poisson operator $L_{ij}(z) = \\sum_k c_{ij}^k z_k$ on the dual of a Lie algebra $\\mathfrak{g}^*$.

    ``structure_fn(z, params)`` may return either:
    - a 3D structure-constant tensor ``c`` of shape ``(N, N, N)`` with $L_{ij}(z) = \\sum_k c_{ij}^k z_k$, or
    - a 2D Lie--Poisson matrix $L(z)$ of shape ``(N, N)`` directly.
    """

    structure_fn: MatrixFn = eqx.field(converter=wrap_pytree_callable)
    is_canonical_jacobi: bool = eqx.field(default=True, static=True)

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_s is not None:
            assert_float64(grad_s, name="grad_s")

        raw = self.structure_fn(z, params)
        assert_float64(raw, name="lie_structure")
        arr = as_f64(raw)
        n = z.shape[0]
        if arr.ndim == 3:
            if arr.shape != (n, n, n):
                raise ValueError(
                    f"Lie structure constants must have shape ({n}, {n}, {n}), got {arr.shape}."
                )
            mat = jnp.einsum("ijk,k->ij", arr, z)
        elif arr.ndim == 2:
            if arr.shape != (n, n):
                raise ValueError(f"Lie-Poisson matrix must have shape ({n}, {n}), got {arr.shape}.")
            mat = arr
        else:
            raise ValueError(
                f"structure_fn must return a 2D (N, N) or 3D (N, N, N) array, got shape {arr.shape}."
            )
        mat = 0.5 * (mat - mat.T)
        return assert_float64(mat, name="lie_poisson_dense")

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(v, name="v")
        if v.shape != z.shape:
            raise ValueError(f"v shape {v.shape} must match z shape {z.shape}.")
        return assert_float64(self.dense(z, params=params, grad_s=grad_s) @ v, name="lie_poisson_mv")

    @classmethod
    def from_structure_constants(
        cls,
        constants: Array,
        is_canonical_jacobi: bool = True,
    ) -> LiePoissonOperator:
        """Construct a Lie--Poisson bracket from constant structure tensor $c_{ij}^k$."""
        assert_float64(constants, name="constants")
        c_f64 = as_f64(constants)
        if c_f64.ndim != 3 or c_f64.shape[0] != c_f64.shape[1] or c_f64.shape[0] != c_f64.shape[2]:
            raise ValueError(f"constants must have cubic shape (N, N, N), got {c_f64.shape}.")
        return cls(structure_fn=_ConstantStructureFn(c_f64), is_canonical_jacobi=is_canonical_jacobi)

    @classmethod
    def so3(cls, sign: float = -1.0) -> LiePoissonOperator:
        """Canonical $\\mathfrak{so}(3)^*$ rigid-body Lie--Poisson operator ($L(m)v = m \\times v$ for ``sign=-1``)."""
        enable_float64()
        if isinstance(sign, bool) or not isinstance(sign, (int, float)) or not math.isfinite(sign):
            raise ValueError(f"sign must be a finite float, got {sign!r}.")
        eps = jnp.zeros((3, 3, 3), dtype=jnp.float64)
        eps = eps.at[0, 1, 2].set(1.0)
        eps = eps.at[1, 2, 0].set(1.0)
        eps = eps.at[2, 0, 1].set(1.0)
        eps = eps.at[0, 2, 1].set(-1.0)
        eps = eps.at[2, 1, 0].set(-1.0)
        eps = eps.at[1, 0, 2].set(-1.0)
        return cls.from_structure_constants(as_f64(sign) * eps, is_canonical_jacobi=True)


class SkewProjectionPoissonOperator(eqx.Module):
    """Quasi-Poisson operator projecting $L_{\\text{raw}}(z)$ onto $\\text{span}(\\nabla S, \\nabla C_k)^\\perp$.

    Applies $L = P\\,L_{\\text{raw}}\\,P$ so $L^\\top = -L$ and $L\\nabla S \\equiv 0$ hold identically.
    Following ADR-003, ``is_canonical_jacobi`` defaults to ``False`` because state-dependent
    orthogonal projection generally introduces a non-zero Schouten--Nijenhuis torsion.
    """

    raw_skew_fn: MatrixFn = eqx.field(converter=wrap_pytree_callable)
    is_canonical_jacobi: bool = eqx.field(default=False, static=True)
    casimir_grad_fns: tuple[GradFn, ...] = eqx.field(default=(), converter=_wrap_grad_tuple)
    tol: float = eqx.field(default=1e-30, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if isinstance(self.tol, bool) or not isinstance(self.tol, (int, float)) or not math.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError(
                f"SkewProjectionPoissonOperator.tol must be a finite non-negative float, got {self.tol!r}."
            )

    def _null_basis(
        self,
        z: Array,
        params: PyTree,
        grad_s: Array | None,
    ) -> list[Array]:
        vecs: list[Array] = []
        if grad_s is not None:
            assert_float64(grad_s, name="grad_s")
            if grad_s.shape != z.shape:
                raise ValueError(f"grad_s shape {grad_s.shape} must match z shape {z.shape}.")
            vecs.append(as_f64(grad_s))
        for idx, fn in enumerate(self.casimir_grad_fns):
            g = as_f64(assert_float64(fn(z, params), name=f"casimir_grad[{idx}]"))
            if g.shape != z.shape:
                raise ValueError(f"casimir_grad[{idx}] shape {g.shape} must match z shape {z.shape}.")
            vecs.append(g)
        if not vecs:
            return []
        return orthonormalize_columns(vecs, tol=self.tol)

    def _raw_skew(self, z: Array, params: PyTree) -> Array:
        raw = self.raw_skew_fn(z, params)
        assert_float64(raw, name="raw_skew_matrix")
        mat = as_f64(raw)
        n = z.shape[0]
        if mat.shape != (n, n):
            raise ValueError(f"raw_skew_fn must return shape ({n}, {n}), got {mat.shape}.")
        return 0.5 * (mat - mat.T)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.ndim != 1 or v.shape != z.shape:
            raise ValueError(f"z and v must be matching 1D vectors, got {z.shape} and {v.shape}.")
        if params is not None:
            assert_float64(params, name="params")

        l_raw = self._raw_skew(z, params)
        basis = self._null_basis(z, params, grad_s)
        pv = project_orthogonal(v, basis)
        lpv = l_raw @ pv
        out = project_orthogonal(lpv, basis)
        return assert_float64(out, name="skew_proj_mv")

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        if params is not None:
            assert_float64(params, name="params")

        l_raw = self._raw_skew(z, params)
        basis = self._null_basis(z, params, grad_s)
        if not basis:
            return assert_float64(l_raw, name="skew_proj_dense")

        u_mat = jnp.stack(basis, axis=1)  # (N, K)
        # Apply P from left and right: P A P = (I - U U^T) A (I - U U^T)
        a_right = l_raw - (l_raw @ u_mat) @ u_mat.T
        proj = a_right - u_mat @ (u_mat.T @ a_right)
        proj = 0.5 * (proj - proj.T)
        return assert_float64(proj, name="skew_proj_dense")


@runtime_checkable
class OnsagerOperator(Protocol):
    """Protocol for symmetric positive semi-definite dissipative Onsager operators $M(z)$."""

    @property
    def noise_dim(self) -> int:
        """Dimension of driving Wiener vector $\\mathrm{d}W$ ($0$ if deterministic-only)."""
        ...

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        """Compute matrix-vector product $M(z; g_E)\\,v$."""
        ...

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        """Materialize dense $(N, N)$ matrix representation of $M(z; g_E)$."""
        ...

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        """Apply factored fluctuation operator $B(z; g_E)\\,\\mathrm{d}W$ satisfying $B B^\\top = M$."""
        ...


class ZeroOnsagerOperator(eqx.Module):
    """Matrix-free identically zero Onsager operator ($M \\equiv 0$, purely reversible limit)."""

    noise_dim: int = eqx.field(default=0, static=True)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.ndim != 1 or v.shape != z.shape:
            raise ValueError(f"z and v must be matching 1D vectors, got {z.shape} and {v.shape}.")
        return jnp.zeros_like(v)

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        n = z.shape[0]
        return jnp.zeros((n, n), dtype=jnp.float64)

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(dW, name="dW")
        if dW.shape != (self.noise_dim,):
            raise ValueError(f"Expected dW shape ({self.noise_dim},), got {dW.shape}.")
        return jnp.zeros_like(z)


class ExplicitOnsagerOperator(eqx.Module):
    """Onsager operator backed by an explicit PSD factor $B(z, \\theta)$ ($M = B B^\\top$) or dense $M$."""

    matrix_fn: MatrixFn = eqx.field(converter=wrap_pytree_callable)
    noise_factor_fn: MatrixFn | None = eqx.field(
        default=None,
        converter=lambda fn: None if fn is None else wrap_pytree_callable(fn),
    )
    noise_dim: int = eqx.field(default=0, static=True)
    enforce_symmetric: bool = eqx.field(default=True, static=True)

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_e is not None:
            assert_float64(grad_e, name="grad_e")
        raw = self.matrix_fn(z, params)
        assert_float64(raw, name="onsager_matrix")
        mat = as_f64(raw)
        n = z.shape[0]
        if mat.shape != (n, n):
            raise ValueError(f"Onsager matrix must have shape ({n}, {n}), got {mat.shape}.")
        if self.enforce_symmetric:
            mat = 0.5 * (mat + mat.T)
        return assert_float64(mat, name="onsager_dense")

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(v, name="v")
        if v.shape != z.shape:
            raise ValueError(f"v shape {v.shape} must match z shape {z.shape}.")
        return assert_float64(self.dense(z, params=params, grad_e=grad_e) @ v, name="onsager_mv")

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(dW, name="dW")
        if dW.shape != (self.noise_dim,):
            raise ValueError(f"Expected dW shape ({self.noise_dim},), got {dW.shape}.")
        if self.noise_dim == 0 or self.noise_factor_fn is None:
            return jnp.zeros_like(z)
        b_mat = as_f64(assert_float64(self.noise_factor_fn(z, params), name="noise_factor"))
        if b_mat.shape != (z.shape[0], self.noise_dim):
            raise ValueError(
                f"noise_factor must have shape ({z.shape[0]}, {self.noise_dim}), got {b_mat.shape}."
            )
        return assert_float64(b_mat @ dW, name="onsager_noise_mv")


class FourBracketOnsager(eqx.Module):
    """Morrison--Updike Kulkarni--Nomizu 4-bracket Onsager operator $M_4(z; g_E)$.

    Given metric factor $B(z, \\theta) \\in \\mathbb{R}^{N \\times r}$ with $G = B B^\\top \\succeq 0$
    and invariant gradients $Q = [g_E, \\nabla C_1, \\dots, \\nabla C_{K-1}]$, constructs:
    $$M_4(z; Q) = \\|B^\\top Q\\|_F^2\\, B \\Pi_\\perp B^\\top, \\qquad B_{\\text{eff}} = \\|B^\\top Q\\|_F\\, B \\Pi_\\perp$$
    where $\\Pi_\\perp$ projects orthogonally onto $\\text{range}(B^\\top Q)^\\perp$.
    For a single vector $Q = [g_E]$, this equals $(g_E^\\top G g_E) G - (G g_E)(G g_E)^\\top$
    identically while guaranteeing $M = M^\\top \\succeq 0$, $M q_k \\equiv 0$, $B_{\\text{eff}} B_{\\text{eff}}^\\top \\equiv M$,
    and pathwise $q_k^\\top (B_{\\text{eff}}\\,\\mathrm{d}W) \\equiv 0$ in every realization.
    """

    metric_factor_fn: MatrixFn = eqx.field(converter=wrap_pytree_callable)
    casimir_grad_fns: tuple[GradFn, ...] = eqx.field(default=(), converter=_wrap_grad_tuple)
    tol: float = eqx.field(default=1e-30, static=True)
    noise_dim: int = eqx.field(default=0, static=True)
    energy_grad_fn: GradFn | None = eqx.field(
        default=None,
        converter=lambda fn: None if fn is None else wrap_pytree_callable(fn),
    )

    def __check_init__(self) -> None:
        enable_float64()
        if isinstance(self.tol, bool) or not isinstance(self.tol, (int, float)) or not math.isfinite(self.tol) or self.tol < 0.0:
            raise ValueError(f"FourBracketOnsager.tol must be a finite non-negative float, got {self.tol!r}.")
        if not isinstance(self.noise_dim, int) or isinstance(self.noise_dim, bool) or self.noise_dim < 0:
            raise ValueError(f"FourBracketOnsager.noise_dim must be >= 0, got {self.noise_dim!r}.")

    def _eval_b_and_constraints(
        self,
        z: Array,
        params: PyTree,
        grad_e: Array | None,
    ) -> tuple[Array, list[Array]]:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        if params is not None:
            assert_float64(params, name="params")

        raw_b = self.metric_factor_fn(z, params)
        assert_float64(raw_b, name="metric_factor")
        b_mat = as_f64(raw_b)
        n = z.shape[0]
        if b_mat.ndim != 2 or b_mat.shape[0] != n:
            raise ValueError(
                f"metric_factor_fn must return shape ({n}, r), got {b_mat.shape}."
            )

        q_cols: list[Array] = []
        resolved_ge = grad_e
        if resolved_ge is None and self.energy_grad_fn is not None:
            resolved_ge = self.energy_grad_fn(z, params)
        if resolved_ge is not None:
            assert_float64(resolved_ge, name="grad_e")
            ge_f64 = as_f64(resolved_ge)
            if ge_f64.shape != (n,):
                raise ValueError(f"grad_e must have shape ({n},), got {ge_f64.shape}.")
            q_cols.append(ge_f64)

        for idx, fn in enumerate(self.casimir_grad_fns):
            gc = as_f64(assert_float64(fn(z, params), name=f"casimir_grad[{idx}]"))
            if gc.shape != (n,):
                raise ValueError(f"casimir_grad[{idx}] must have shape ({n},), got {gc.shape}.")
            q_cols.append(gc)

        if not q_cols:
            raise ValueError(
                "FourBracketOnsager requires grad_e (or energy_grad_fn / casimir_grad_fns) to define degeneracy."
            )
        return b_mat, q_cols

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(v, name="v")
        if v.shape != z.shape:
            raise ValueError(f"v shape {v.shape} must match z shape {z.shape}.")

        b_mat, q_cols = self._eval_b_and_constraints(z, params, grad_e)
        bv = b_mat.T @ v
        u_cols = [b_mat.T @ q for q in q_cols]
        scale2 = sum((jnp.dot(u, u) for u in u_cols), start=jnp.asarray(0.0, dtype=jnp.float64))
        basis = orthonormalize_columns(u_cols, tol=self.tol)
        # Double projection eliminates float64 cancellation when v is parallel to grad_e
        bv_perp = project_orthogonal(project_orthogonal(bv, basis), basis)
        return assert_float64(scale2 * (b_mat @ bv_perp), name="four_bracket_mv")

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        b_mat, q_cols = self._eval_b_and_constraints(z, params, grad_e)
        u_cols = [b_mat.T @ q for q in q_cols]
        scale2 = sum((jnp.dot(u, u) for u in u_cols), start=jnp.asarray(0.0, dtype=jnp.float64))
        basis = orthonormalize_columns(u_cols, tol=self.tol)
        u_hat = jnp.stack(basis, axis=1)  # (r, K)
        b_perp = b_mat - (b_mat @ u_hat) @ u_hat.T
        b_perp = b_perp - (b_perp @ u_hat) @ u_hat.T
        m_mat = scale2 * (b_perp @ b_perp.T)
        m_mat = 0.5 * (m_mat + m_mat.T)
        return assert_float64(m_mat, name="four_bracket_dense")

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(dW, name="dW")
        if dW.ndim != 1:
            raise ValueError(f"dW must be a 1D vector, got shape {dW.shape}.")

        b_mat, q_cols = self._eval_b_and_constraints(z, params, grad_e)
        r = b_mat.shape[1]
        if self.noise_dim != 0 and dW.shape != (self.noise_dim,):
            raise ValueError(f"Expected dW of shape ({self.noise_dim},), got {dW.shape}.")
        if dW.shape != (r,):
            if dW.shape == (0,) and self.noise_dim == 0:
                return jnp.zeros_like(z)
            raise ValueError(
                f"FourBracketOnsager metric factor has {r} columns; expected dW of shape ({r},), got {dW.shape}."
            )

        u_cols = [b_mat.T @ q for q in q_cols]
        scale2 = sum((jnp.dot(u, u) for u in u_cols), start=jnp.asarray(0.0, dtype=jnp.float64))
        active = scale2 > self.tol
        safe_scale = jnp.sqrt(jnp.where(active, scale2, 1.0))
        scale = jnp.where(active, safe_scale, 0.0)

        basis = orthonormalize_columns(u_cols, tol=self.tol)
        dw_perp = project_orthogonal(project_orthogonal(as_f64(dW), basis), basis)
        out = scale * (b_mat @ dw_perp)
        return assert_float64(out, name="four_bracket_noise_mv")


class OnsagerChannel(eqx.Module):
    """Base Equinox module for a single dissipative channel $C_\\alpha^\\top \\Gamma_\\alpha C_\\alpha$.

    Subclasses define ``noise_dim: int`` (as a field or property) and implement ``apply_c``,
    ``apply_c_adj``, ``apply_gamma``, and ``apply_gamma_sqrt`` strictly matrix-free. Direct
    callable-based instantiation is also provided via ``OnsagerChannel.from_functions(...)``
    and ``FunctionalOnsagerChannel``.
    """

    if TYPE_CHECKING:
        noise_dim: int

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        """Map state co-vector ``v`` of shape ``(N,)`` to channel thermodynamic force ``(m,)``."""
        raise NotImplementedError

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        """Exact adjoint $C_\\alpha(z; g_E)^\\top q$ mapping channel flux ``(m,)`` back to ``(N,)``."""
        raise NotImplementedError

    def apply_gamma(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
    ) -> Array:
        """Apply symmetric PSD channel mobility $\\Gamma_\\alpha(z)\\,q$."""
        raise NotImplementedError

    def apply_gamma_sqrt(
        self,
        z: Array,
        dw_alpha: Array,
        params: PyTree = None,
    ) -> Array:
        """Apply mobility square-root $\\Gamma_\\alpha(z)^{1/2}\\,\\mathrm{d}W_\\alpha$."""
        raise NotImplementedError

    @classmethod
    def from_functions(
        cls,
        *,
        noise_dim: int,
        apply_c_fn: Callable[[Array, Array, PyTree, Array | None], Array],
        apply_gamma_fn: Callable[[Array, Array, PyTree], Array],
        apply_c_adj_fn: Callable[[Array, Array, PyTree, Array | None], Array] | None = None,
        apply_gamma_sqrt_fn: Callable[[Array, Array, PyTree], Array] | None = None,
    ) -> FunctionalOnsagerChannel:
        """Construct an ``OnsagerChannel`` directly from matrix-free callables.

        If ``apply_c_adj_fn`` is omitted, the exact linear transpose is derived automatically
        via ``jax.linear_transpose``.
        """
        return FunctionalOnsagerChannel(
            noise_dim=noise_dim,
            c_fn=apply_c_fn,
            gamma_fn=apply_gamma_fn,
            c_adj_fn=apply_c_adj_fn,
            gamma_sqrt_fn=apply_gamma_sqrt_fn,
        )


class FunctionalOnsagerChannel(OnsagerChannel):
    """Concrete ``OnsagerChannel`` parameterized by matrix-free operator callables."""

    noise_dim: int = eqx.field(static=True)
    c_fn: Callable[[Array, Array, PyTree, Array | None], Array] = eqx.field(
        converter=wrap_pytree_callable
    )
    gamma_fn: Callable[[Array, Array, PyTree], Array] = eqx.field(
        converter=wrap_pytree_callable
    )
    c_adj_fn: Callable[[Array, Array, PyTree, Array | None], Array] | None = eqx.field(
        default=None,
        converter=lambda fn: None if fn is None else wrap_pytree_callable(fn),
    )
    gamma_sqrt_fn: Callable[[Array, Array, PyTree], Array] | None = eqx.field(
        default=None,
        converter=lambda fn: None if fn is None else wrap_pytree_callable(fn),
    )

    def __check_init__(self) -> None:
        enable_float64()
        if not isinstance(self.noise_dim, int) or isinstance(self.noise_dim, bool) or self.noise_dim < 0:
            raise ValueError(f"noise_dim must be a non-negative integer, got {self.noise_dim!r}.")

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        out = self.c_fn(z, v, params, grad_e)
        return as_f64(assert_float64(out, name="channel_c"))

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(q, name="q")
        if self.c_adj_fn is not None:
            out = self.c_adj_fn(z, q, params, grad_e)
            return as_f64(assert_float64(out, name="channel_c_adj"))
        transpose_fn = jax.linear_transpose(
            lambda vec: self.apply_c(z, vec, params, grad_e),
            z,
        )
        (adj_vec,) = transpose_fn(as_f64(q))
        return as_f64(assert_float64(adj_vec, name="channel_c_adj"))

    def apply_gamma(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
    ) -> Array:
        out = self.gamma_fn(z, q, params)
        return as_f64(assert_float64(out, name="channel_gamma"))

    def apply_gamma_sqrt(
        self,
        z: Array,
        dw_alpha: Array,
        params: PyTree = None,
    ) -> Array:
        if self.gamma_sqrt_fn is None:
            if self.noise_dim == 0 and dw_alpha.shape == (0,):
                return jnp.zeros((0,), dtype=jnp.float64)
            raise ValueError("gamma_sqrt_fn must be provided when noise_dim > 0.")
        out = self.gamma_sqrt_fn(z, dw_alpha, params)
        return as_f64(assert_float64(out, name="channel_gamma_sqrt"))


def _to_channel_tuple(channels: Sequence[OnsagerChannel]) -> tuple[OnsagerChannel, ...]:
    return tuple(channels)


class ChannelSumOnsager(eqx.Module):
    """Matrix-free sum of factored dissipative channels $M = \\sum_\\alpha C_\\alpha^\\top \\Gamma_\\alpha C_\\alpha$."""

    channels: tuple[OnsagerChannel, ...] = eqx.field(default=(), converter=_to_channel_tuple)

    @property
    def noise_dim(self) -> int:
        return sum(ch.noise_dim for ch in self.channels)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.ndim != 1 or v.shape != z.shape:
            raise ValueError(f"z and v must be matching 1D vectors, got {z.shape} and {v.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_e is not None:
            assert_float64(grad_e, name="grad_e")

        acc = jnp.zeros_like(z)
        for ch in self.channels:
            q = ch.apply_c(z, v, params, grad_e)
            gq = ch.apply_gamma(z, q, params)
            acc = acc + ch.apply_c_adj(z, gq, params, grad_e)
        return assert_float64(acc, name="channel_sum_mv")

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        n = z.shape[0]
        basis = jnp.eye(n, dtype=jnp.float64)
        mat: Array = jax.vmap(
            lambda e_col: self.mv(z, e_col, params=params, grad_e=grad_e),
            out_axes=1,
        )(basis)
        mat = 0.5 * (mat + mat.T)
        return assert_float64(mat, name="channel_sum_dense")

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(dW, name="dW")
        if z.ndim != 1:
            raise ValueError(f"z must be 1D, got {z.shape}.")
        total_noise = self.noise_dim
        if dW.shape != (total_noise,):
            raise ValueError(f"Expected dW of shape ({total_noise},), got {dW.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_e is not None:
            assert_float64(grad_e, name="grad_e")

        acc = jnp.zeros_like(z)
        offset = 0
        dw_f64 = as_f64(dW)
        for ch in self.channels:
            m = ch.noise_dim
            dw_alpha = dw_f64[offset : offset + m]
            offset += m
            if m > 0:
                sq = ch.apply_gamma_sqrt(z, dw_alpha, params)
                acc = acc + ch.apply_c_adj(z, sq, params, grad_e)
        return assert_float64(acc, name="channel_sum_noise_mv")
