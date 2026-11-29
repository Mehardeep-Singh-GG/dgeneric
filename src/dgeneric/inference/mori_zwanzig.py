"""Differentiable Mori--Zwanzig GENERIC parameterization and IFT trajectory fitting.

Provides :class:`StructuredGenericModel`, a strictly ``float64`` Equinox module
parameterizing:
  - Strictly concave entropy :math:`S_\\theta(z)` (Input-Convex Neural Network +
    SPD quadratic concavity + optional positive-orthant ideal-gas log entropy,
    guaranteeing :math:`\\nabla^2 S_\\theta(z) \\prec 0` everywhere by construction);
  - Smooth learnable energy :math:`E_\\theta(z)` (optional prior + quadratic + smooth MLP);
  - Strictly PSD, energy/Casimir-orthogonal Onsager operator :math:`M_\\theta(z)` via
    either :class:`~dgeneric.core.operators.ChannelSumOnsager` (positive transport
    parameters + invariant-orthogonal projection) or
    :class:`~dgeneric.core.operators.FourBracketOnsager` (:math:`B_\\theta B_\\theta^\\top`);
  - Skew-symmetric, entropy/Casimir-orthogonal Poisson operator :math:`L_\\theta(z)` via
    :class:`~dgeneric.core.operators.SkewProjectionPoissonOperator` (or a supplied
    canonical Poisson bracket).

Also provides :func:`fit_generic_model` to train ``StructuredGenericModel``, any
``GenericSystem`` / ``PortGenericSystem``, or a parameterizable system builder using
``optax`` and exact Phase 2 Implicit Function Theorem (``custom_vjp``) adjoints.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array, ArrayLike

from dgeneric.core.operators import (
    ChannelSumOnsager,
    FourBracketOnsager,
    OnsagerChannel,
    OnsagerOperator,
    PoissonOperator,
    SkewProjectionPoissonOperator,
    ZeroPoissonOperator,
    orthonormalize_columns,
    project_orthogonal,
)
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials, wrap_pytree_callable
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64

if TYPE_CHECKING:
    from dgeneric.integrators.base import Integrator

PyTree: TypeAlias = Any
AnySystem: TypeAlias = GenericSystem | GeneralizedGenericSystem | PortGenericSystem
PortInputFnT: TypeAlias = Callable[[Array], Any]
OnsagerMode: TypeAlias = Literal["channel_sum", "four_bracket"]
PoissonMode: TypeAlias = Literal["skew_projection", "fixed", "zero"]


def _softplus_inv(y: float) -> float:
    """Inverse of softplus(x) = log(1 + exp(x)) for y > 0."""
    if y <= 0.0:
        raise ValueError(f"Expected positive target for softplus inverse, got {y!r}.")
    if y > 30.0:
        return y
    return math.log(math.expm1(y))


def _resolve_state_space(state_space_or_dim: StateSpace | int) -> StateSpace:
    if isinstance(state_space_or_dim, StateSpace):
        return state_space_or_dim
    if isinstance(state_space_or_dim, int) and not isinstance(state_space_or_dim, bool):
        return StateSpace.vector(state_space_or_dim)
    raise TypeError(
        "state_space_or_dim must be a StateSpace or positive int, "
        f"got {type(state_space_or_dim)!r}."
    )


def _wrap_optional_potential(fn: PotentialFn | None) -> PotentialFn | None:
    return None if fn is None else wrap_pytree_callable(fn)


def _wrap_potential_tuple(fns: Sequence[PotentialFn]) -> tuple[PotentialFn, ...]:
    return tuple(wrap_pytree_callable(fn) for fn in fns)


def _zero_anchored_mlp(
    dz: Array,
    weights: tuple[Array, ...],
    biases: tuple[Array, ...],
    act_fn: Callable[[Array], Array],
) -> Array:
    """Evaluate a bias-propagated MLP difference ``phi(dz) - phi(0)``."""
    h = dz
    h0 = jnp.zeros_like(dz)
    for w, b in zip(weights, biases, strict=True):
        h = act_fn(w @ h + b)
        h0 = act_fn(w @ h0 + b)
    return h - h0


class _EnergyGradWrapper(eqx.Module):
    """Differentiable gradient callable wrapping an energy potential module."""

    energy_fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)

    def __call__(self, z: Array, params: PyTree = None) -> Array:
        g: Array = jax.grad(lambda zz: self.energy_fn(zz, params))(z)
        return assert_float64(g, name="energy_grad")


class _CasimirGradWrapper(eqx.Module):
    """Differentiable gradient callable wrapping a Casimir potential."""

    casimir_fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)

    def __call__(self, z: Array, params: PyTree = None) -> Array:
        g: Array = jax.grad(lambda zz: self.casimir_fn(zz, params))(z)
        return assert_float64(g, name="casimir_grad")


class StrictlyConcaveEntropy(eqx.Module):
    """Algebraically strictly concave entropy potential $S_\\theta(z)$ in float64.

    Constructed as:

    .. math::

        S_\\theta(z) = S_{\\text{prior}}(z) - \\phi_{\\text{ICNN}}(z - z_{\\text{ref}})
            - \\tfrac{1}{2}\\|Q_\\theta (z - z_{\\text{ref}})\\|^2
            - \\tfrac{1}{2}\\varepsilon_{\\text{conc}}\\|z - z_{\\text{ref}}\\|^2
            - \\sum_{i \\in \\mathcal{P}} \\alpha_i \\Big(z_i (\\ln(z_i/z_{\\text{ref},i}) - 1) + z_{\\text{ref},i}\\Big)
            + s_{\\text{lin}}^\\top (z - z_{\\text{ref}}) + s_0,

    where $\\phi_{\\text{ICNN}}$ is a smooth Input-Convex Neural Network using ``softplus``
    activations and non-negative hidden weights ($\\operatorname{softplus}(W^{(u)})$),
    $\\alpha_i = \\operatorname{softplus}(a_i) \\ge 0$ on positive coordinates, and
    $\\varepsilon_{\\text{conc}} \\ge 0$. Provided ``prior_fn`` is concave (or ``None``),
    $\\nabla^2 S_\\theta(z) \\preceq -\\varepsilon_{\\text{conc}} I$ holds identically everywhere.
    """

    dim: int = eqx.field(static=True)
    z_ref: Array
    positive_mask: Array
    icnn_w_z: tuple[Array, ...]
    icnn_w_u: tuple[Array, ...]
    icnn_b: tuple[Array, ...]
    icnn_out_w: Array
    icnn_out_z: Array
    quad_factor: Array
    linear_bias: Array
    scalar_offset: Array
    raw_log_weights: Array
    strict_concavity: float = eqx.field(static=True)
    use_icnn: bool = eqx.field(static=True)
    use_log_entropy: bool = eqx.field(static=True)
    prior_fn: PotentialFn | None = eqx.field(default=None, converter=_wrap_optional_potential)

    @classmethod
    def create(
        cls,
        dim: int,
        *,
        key: Array,
        z_ref: ArrayLike | None = None,
        positive_mask: Array | None = None,
        hidden_width: int = 16,
        hidden_depth: int = 2,
        strict_concavity: float = 1e-6,
        init_quad_scale: float = 1.0,
        use_icnn: bool = True,
        use_log_entropy: bool = False,
        prior_fn: PotentialFn | None = None,
    ) -> StrictlyConcaveEntropy:
        """Construct a strictly concave entropy module with deterministic float64 initialization."""
        enable_float64()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        if strict_concavity < 0.0 or not math.isfinite(strict_concavity):
            raise ValueError(f"strict_concavity must be finite and >= 0, got {strict_concavity!r}.")
        if hidden_depth < 0 or hidden_width < 0:
            raise ValueError("hidden_depth and hidden_width must be >= 0.")

        z_ref_arr = (
            jnp.zeros((dim,), dtype=jnp.float64)
            if z_ref is None
            else as_f64(assert_float64(z_ref, name="z_ref"))
        )
        if z_ref_arr.shape != (dim,):
            raise ValueError(f"z_ref must have shape ({dim},), got {z_ref_arr.shape}.")

        if positive_mask is None:
            pos_mask = jnp.zeros((dim,), dtype=jnp.bool_)
        else:
            pos_mask = jnp.asarray(positive_mask, dtype=jnp.bool_)
            if pos_mask.shape != (dim,):
                raise ValueError(f"positive_mask must have shape ({dim},), got {pos_mask.shape}.")

        w_z_list: list[Array] = []
        w_u_list: list[Array] = []
        b_list: list[Array] = []
        active_icnn = bool(use_icnn and hidden_depth >= 1 and hidden_width >= 1)

        if active_icnn:
            keys = jax.random.split(key, 3 * hidden_depth + 3)
            k_idx = 0
            w_z0 = (0.1 / math.sqrt(dim)) * jax.random.normal(
                keys[k_idx], (hidden_width, dim), dtype=jnp.float64
            )
            k_idx += 1
            b0 = jnp.zeros((hidden_width,), dtype=jnp.float64)
            w_z_list.append(w_z0)
            b_list.append(b0)

            for _ in range(1, hidden_depth):
                w_z_k = (0.1 / math.sqrt(dim)) * jax.random.normal(
                    keys[k_idx], (hidden_width, dim), dtype=jnp.float64
                )
                k_idx += 1
                w_u_k = jnp.full(
                    (hidden_width, hidden_width),
                    _softplus_inv(0.1 / max(1, hidden_width)),
                    dtype=jnp.float64,
                )
                b_k = jnp.zeros((hidden_width,), dtype=jnp.float64)
                w_z_list.append(w_z_k)
                w_u_list.append(w_u_k)
                b_list.append(b_k)

            out_w = jnp.full(
                (hidden_width,),
                _softplus_inv(0.05 / max(1, hidden_width)),
                dtype=jnp.float64,
            )
            out_z = jnp.zeros((dim,), dtype=jnp.float64)
        else:
            out_w = jnp.zeros((0,), dtype=jnp.float64)
            out_z = jnp.zeros((dim,), dtype=jnp.float64)

        quad_factor = math.sqrt(max(0.0, init_quad_scale)) * jnp.eye(dim, dtype=jnp.float64)
        linear_bias = jnp.zeros((dim,), dtype=jnp.float64)
        scalar_offset = jnp.asarray(0.0, dtype=jnp.float64)
        raw_log_weights = jnp.full((dim,), _softplus_inv(1.0), dtype=jnp.float64)

        return cls(
            dim=dim,
            z_ref=z_ref_arr,
            positive_mask=pos_mask,
            icnn_w_z=tuple(w_z_list),
            icnn_w_u=tuple(w_u_list),
            icnn_b=tuple(b_list),
            icnn_out_w=out_w,
            icnn_out_z=out_z,
            quad_factor=quad_factor,
            linear_bias=linear_bias,
            scalar_offset=scalar_offset,
            raw_log_weights=raw_log_weights,
            strict_concavity=float(strict_concavity),
            use_icnn=active_icnn,
            use_log_entropy=bool(use_log_entropy),
            prior_fn=prior_fn,
        )

    def _icnn_convex_part(self, dz: Array) -> Array:
        if not self.use_icnn or not self.icnn_w_z:
            return jnp.asarray(0.0, dtype=jnp.float64)

        # Layer 0: u = softplus(W_z0 @ dz + b_0)
        u = jax.nn.softplus(self.icnn_w_z[0] @ dz + self.icnn_b[0])
        for w_z, w_u, b in zip(
            self.icnn_w_z[1:], self.icnn_w_u, self.icnn_b[1:], strict=True
        ):
            # Non-negative weights preserve convexity and monotonicity of softplus composition.
            pos_wu = jax.nn.softplus(w_u)
            u = jax.nn.softplus(pos_wu @ u + w_z @ dz + b)

        pos_out = jax.nn.softplus(self.icnn_out_w)
        # Subtract evaluation at dz=0 so convex residual vanishes at z_ref.
        u0 = jax.nn.softplus(self.icnn_b[0])
        for w_u, b in zip(self.icnn_w_u, self.icnn_b[1:], strict=True):
            u0 = jax.nn.softplus(jax.nn.softplus(w_u) @ u0 + b)

        val = jnp.dot(pos_out, u - u0) + jnp.dot(self.icnn_out_z, dz)
        return jnp.asarray(val, dtype=jnp.float64)

    def __call__(self, z: Array, params: PyTree = None) -> Array:
        assert_float64(z, name="z")
        dz = z - self.z_ref
        q_dz = self.quad_factor @ dz
        s_val = (
            -0.5 * jnp.dot(q_dz, q_dz)
            - 0.5 * self.strict_concavity * jnp.dot(dz, dz)
            - self._icnn_convex_part(dz)
            + jnp.dot(self.linear_bias, dz)
            + self.scalar_offset
        )

        if self.use_log_entropy:
            safe_z = jnp.where(self.positive_mask, z, 1.0)
            safe_ref = jnp.where(self.positive_mask, jnp.maximum(self.z_ref, 1e-12), 1.0)
            alpha = jax.nn.softplus(self.raw_log_weights)
            ideal_term = alpha * (safe_z * (jnp.log(safe_z / safe_ref) - 1.0) + safe_ref)
            s_val = s_val - jnp.sum(jnp.where(self.positive_mask, ideal_term, 0.0))

        if self.prior_fn is not None:
            s_val = s_val + as_f64(self.prior_fn(z, params))

        return assert_float64(jnp.asarray(s_val, dtype=jnp.float64), name="entropy")


class LearnableEnergy(eqx.Module):
    """Smooth learnable energy potential $E_\\theta(z)$ in float64."""

    dim: int = eqx.field(static=True)
    z_ref: Array
    quad_raw: Array
    linear_bias: Array
    scalar_offset: Array
    mlp_w: tuple[Array, ...]
    mlp_b: tuple[Array, ...]
    mlp_out_w: Array
    use_mlp: bool = eqx.field(static=True)
    prior_fn: PotentialFn | None = eqx.field(default=None, converter=_wrap_optional_potential)

    @classmethod
    def create(
        cls,
        dim: int,
        *,
        key: Array,
        z_ref: ArrayLike | None = None,
        hidden_width: int = 16,
        hidden_depth: int = 2,
        init_quad_scale: float = 1.0,
        use_mlp: bool = True,
        prior_fn: PotentialFn | None = None,
    ) -> LearnableEnergy:
        """Construct a smooth learnable energy module."""
        enable_float64()
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}.")
        z_ref_arr = (
            jnp.zeros((dim,), dtype=jnp.float64)
            if z_ref is None
            else as_f64(assert_float64(z_ref, name="z_ref"))
        )
        if z_ref_arr.shape != (dim,):
            raise ValueError(f"z_ref must have shape ({dim},), got {z_ref_arr.shape}.")

        active_mlp = bool(use_mlp and hidden_depth >= 1 and hidden_width >= 1)
        w_list: list[Array] = []
        b_list: list[Array] = []
        if active_mlp:
            keys = jax.random.split(key, hidden_depth + 2)
            in_dim = dim
            for layer_idx in range(hidden_depth):
                scale = 0.1 / math.sqrt(in_dim)
                w_list.append(
                    scale * jax.random.normal(keys[layer_idx], (hidden_width, in_dim), dtype=jnp.float64)
                )
                b_list.append(jnp.zeros((hidden_width,), dtype=jnp.float64))
                in_dim = hidden_width
            out_w = 0.01 * jax.random.normal(keys[-1], (hidden_width,), dtype=jnp.float64)
        else:
            out_w = jnp.zeros((0,), dtype=jnp.float64)

        quad_raw = init_quad_scale * jnp.eye(dim, dtype=jnp.float64)
        return cls(
            dim=dim,
            z_ref=z_ref_arr,
            quad_raw=quad_raw,
            linear_bias=jnp.zeros((dim,), dtype=jnp.float64),
            scalar_offset=jnp.asarray(0.0, dtype=jnp.float64),
            mlp_w=tuple(w_list),
            mlp_b=tuple(b_list),
            mlp_out_w=out_w,
            use_mlp=active_mlp,
            prior_fn=prior_fn,
        )

    def _mlp_val(self, dz: Array) -> Array:
        if not self.use_mlp or not self.mlp_w:
            return jnp.asarray(0.0, dtype=jnp.float64)
        diff = _zero_anchored_mlp(dz, self.mlp_w, self.mlp_b, jax.nn.silu)
        return jnp.asarray(jnp.dot(self.mlp_out_w, diff), dtype=jnp.float64)

    def __call__(self, z: Array, params: PyTree = None) -> Array:
        assert_float64(z, name="z")
        dz = z - self.z_ref
        k_sym = 0.5 * (self.quad_raw + self.quad_raw.T)
        e_val = (
            0.5 * jnp.dot(dz, k_sym @ dz)
            + jnp.dot(self.linear_bias, dz)
            + self.scalar_offset
            + self._mlp_val(dz)
        )
        if self.prior_fn is not None:
            e_val = e_val + as_f64(self.prior_fn(z, params))
        return assert_float64(jnp.asarray(e_val, dtype=jnp.float64), name="energy")


class LearnableSkewMatrix(eqx.Module):
    """State-dependent learnable skew-symmetric raw matrix $L_{\\text{raw},\\theta}(z)$."""

    dim: int = eqx.field(static=True)
    z_ref: Array
    base_raw: Array
    mlp_w: tuple[Array, ...]
    mlp_b: tuple[Array, ...]
    mlp_out_w: Array
    use_mlp: bool = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        dim: int,
        *,
        key: Array,
        z_ref: ArrayLike | None = None,
        hidden_width: int = 16,
        hidden_depth: int = 1,
        init_scale: float = 0.25,
        use_mlp: bool = True,
    ) -> LearnableSkewMatrix:
        """Construct a learnable raw matrix for ``SkewProjectionPoissonOperator``."""
        enable_float64()
        z_ref_arr = (
            jnp.zeros((dim,), dtype=jnp.float64)
            if z_ref is None
            else as_f64(assert_float64(z_ref, name="z_ref"))
        )
        k1, k2 = jax.random.split(key)
        base_raw = init_scale * jax.random.normal(k1, (dim, dim), dtype=jnp.float64)

        active_mlp = bool(use_mlp and hidden_depth >= 1 and hidden_width >= 1 and dim >= 2)
        w_list: list[Array] = []
        b_list: list[Array] = []
        if active_mlp:
            subkeys = jax.random.split(k2, hidden_depth + 1)
            in_dim = dim
            for idx in range(hidden_depth):
                w_list.append(
                    (0.1 / math.sqrt(in_dim))
                    * jax.random.normal(subkeys[idx], (hidden_width, in_dim), dtype=jnp.float64)
                )
                b_list.append(jnp.zeros((hidden_width,), dtype=jnp.float64))
                in_dim = hidden_width
            out_w = 0.01 * jax.random.normal(subkeys[-1], (dim * dim, hidden_width), dtype=jnp.float64)
        else:
            out_w = jnp.zeros((0, 0), dtype=jnp.float64)

        return cls(
            dim=dim,
            z_ref=z_ref_arr,
            base_raw=base_raw,
            mlp_w=tuple(w_list),
            mlp_b=tuple(b_list),
            mlp_out_w=out_w,
            use_mlp=active_mlp,
        )

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        mat = self.base_raw
        if self.use_mlp and self.mlp_w:
            diff = _zero_anchored_mlp(z - self.z_ref, self.mlp_w, self.mlp_b, jnp.tanh)
            delta = (self.mlp_out_w @ diff).reshape((self.dim, self.dim))
            mat = mat + delta
        return assert_float64(0.5 * (mat - mat.T), name="learnable_skew_raw")


class LearnableMetricFactor(eqx.Module):
    """Learnable metric factor $B_\\theta(z) \\in \\mathbb{R}^{N \\times r}$."""

    dim: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    z_ref: Array
    base_b: Array
    mlp_w: tuple[Array, ...]
    mlp_b: tuple[Array, ...]
    mlp_out_w: Array
    use_mlp: bool = eqx.field(static=True)

    @classmethod
    def create(
        cls,
        dim: int,
        rank: int,
        *,
        key: Array,
        z_ref: ArrayLike | None = None,
        hidden_width: int = 16,
        hidden_depth: int = 1,
        init_scale: float = 0.5,
        use_mlp: bool = True,
    ) -> LearnableMetricFactor:
        """Construct a learnable metric factor $B_\\theta(z)$ of shape ``(dim, rank)``."""
        enable_float64()
        z_ref_arr = (
            jnp.zeros((dim,), dtype=jnp.float64)
            if z_ref is None
            else as_f64(assert_float64(z_ref, name="z_ref"))
        )
        k1, k2 = jax.random.split(key)
        eye_part = init_scale * jnp.eye(dim, rank, dtype=jnp.float64)
        base_b = eye_part + (0.05 * init_scale) * jax.random.normal(k1, (dim, rank), dtype=jnp.float64)

        active_mlp = bool(use_mlp and hidden_depth >= 1 and hidden_width >= 1)
        w_list: list[Array] = []
        b_list: list[Array] = []
        if active_mlp:
            subkeys = jax.random.split(k2, hidden_depth + 1)
            in_dim = dim
            for idx in range(hidden_depth):
                w_list.append(
                    (0.1 / math.sqrt(in_dim))
                    * jax.random.normal(subkeys[idx], (hidden_width, in_dim), dtype=jnp.float64)
                )
                b_list.append(jnp.zeros((hidden_width,), dtype=jnp.float64))
                in_dim = hidden_width
            out_w = 0.01 * jax.random.normal(subkeys[-1], (dim * rank, hidden_width), dtype=jnp.float64)
        else:
            out_w = jnp.zeros((0, 0), dtype=jnp.float64)

        return cls(
            dim=dim,
            rank=rank,
            z_ref=z_ref_arr,
            base_b=base_b,
            mlp_w=tuple(w_list),
            mlp_b=tuple(b_list),
            mlp_out_w=out_w,
            use_mlp=active_mlp,
        )

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        b_mat = self.base_b
        if self.use_mlp and self.mlp_w:
            diff = _zero_anchored_mlp(z - self.z_ref, self.mlp_w, self.mlp_b, jnp.tanh)
            delta = (self.mlp_out_w @ diff).reshape((self.dim, self.rank))
            b_mat = b_mat + delta
        return assert_float64(b_mat, name="learnable_metric_factor")


class LearnableOnsagerChannel(OnsagerChannel):
    """Energy- and Casimir-orthogonal learnable Onsager channel with positive transport rates.

    Implements :math:`M_\\theta(z; g_E) = \\Pi_\\perp B_\\theta(z) \\operatorname{diag}(\\gamma_\\theta(z)) B_\\theta(z)^\\top \\Pi_\\perp`,
    where :math:`\\gamma_\\theta(z) = \\operatorname{softplus}(\\text{raw\\_rates}) + \\gamma_{\\min} > 0`
    and :math:`\\Pi_\\perp` projects orthogonally onto :math:`\\operatorname{span}(g_E, \\nabla C_1, \\dots)^\\perp`.
    """

    metric_factor_fn: LearnableMetricFactor
    raw_rates: Array
    min_rate: float = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)
    energy_grad_fn: _EnergyGradWrapper
    casimir_grad_fns: tuple[_CasimirGradWrapper, ...] = ()
    tol: float = eqx.field(default=1e-30, static=True)

    def _null_basis(
        self,
        z: Array,
        params: PyTree,
        grad_e: Array | None,
    ) -> list[Array]:
        ge = self.energy_grad_fn(z, params) if grad_e is None else as_f64(grad_e)
        cols: list[Array] = [ge]
        for fn in self.casimir_grad_fns:
            cols.append(fn(z, params))
        return orthonormalize_columns(cols, tol=self.tol)

    def _positive_rates(self) -> Array:
        return jax.nn.softplus(self.raw_rates) + self.min_rate

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        basis = self._null_basis(z, params, grad_e)
        v_perp = project_orthogonal(project_orthogonal(v, basis), basis)
        b_mat = self.metric_factor_fn(z, params)
        return assert_float64(b_mat.T @ v_perp, name="learnable_channel_c")

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        basis = self._null_basis(z, params, grad_e)
        b_mat = self.metric_factor_fn(z, params)
        bq = b_mat @ q
        out = project_orthogonal(project_orthogonal(bq, basis), basis)
        return assert_float64(out, name="learnable_channel_c_adj")

    def apply_gamma(
        self,
        _z: Array,
        q: Array,
        _params: PyTree = None,
    ) -> Array:
        rates = self._positive_rates()
        return assert_float64(rates * q, name="learnable_channel_gamma")

    def apply_gamma_sqrt(
        self,
        _z: Array,
        dw_alpha: Array,
        _params: PyTree = None,
    ) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((self.metric_factor_fn.rank,), dtype=jnp.float64)
        rates = self._positive_rates()
        return assert_float64(jnp.sqrt(rates) * dw_alpha, name="learnable_channel_gamma_sqrt")


class StructuredGenericModel(eqx.Module):
    """Learnable Mori--Zwanzig GENERIC model guaranteeing 1st/2nd Laws and degeneracy by construction.

    Encapsulates strictly concave entropy :math:`S_\\theta(z)`, learnable energy
    :math:`E_\\theta(z)`, strictly PSD energy/Casimir-orthogonal Onsager operator
    :math:`M_\\theta(z)`, and skew-symmetric entropy/Casimir-orthogonal Poisson
    operator :math:`L_\\theta(z)`. Every learnable parameter is stored once in the
    Equinox PyTree so ``eqx.filter_grad`` updates potentials and operator constraints
    coherently.
    """

    state_space: StateSpace
    energy_module: LearnableEnergy
    entropy_module: StrictlyConcaveEntropy
    metric_factor: LearnableMetricFactor
    raw_rates: Array
    raw_skew: LearnableSkewMatrix | None = None
    fixed_poisson: PoissonOperator | None = None
    casimir_fns: tuple[PotentialFn, ...] = eqx.field(default=(), converter=_wrap_potential_tuple)
    onsager_mode: OnsagerMode = eqx.field(default="channel_sum", static=True)
    poisson_mode: PoissonMode = eqx.field(default="skew_projection", static=True)
    min_rate: float = eqx.field(default=1e-8, static=True)
    stochastic: bool = eqx.field(default=True, static=True)

    @classmethod
    def create(
        cls,
        state_space_or_dim: StateSpace | int,
        *,
        key: Array | None = None,
        rank: int | None = None,
        hidden_width: int = 16,
        hidden_depth: int = 2,
        onsager_mode: OnsagerMode = "channel_sum",
        poisson_mode: PoissonMode = "skew_projection",
        fixed_poisson: PoissonOperator | None = None,
        energy_prior_fn: PotentialFn | None = None,
        entropy_prior_fn: PotentialFn | None = None,
        casimir_fns: Sequence[PotentialFn] = (),
        strict_concavity: float = 1e-6,
        init_entropy_quad_scale: float = 1.0,
        init_energy_quad_scale: float = 1.0,
        init_rate: float = 0.25,
        min_rate: float = 1e-8,
        use_icnn: bool = True,
        use_energy_mlp: bool = True,
        use_operator_mlp: bool = True,
        use_log_entropy: bool = False,
        z_ref: ArrayLike | None = None,
        stochastic: bool = True,
    ) -> StructuredGenericModel:
        """Create a randomly initialized float64 ``StructuredGenericModel``."""
        enable_float64()
        space = _resolve_state_space(state_space_or_dim)
        dim = space.dim
        r = dim if rank is None else int(rank)
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {r}.")
        if onsager_mode not in ("channel_sum", "four_bracket"):
            raise ValueError(
                f"onsager_mode must be 'channel_sum' or 'four_bracket', got {onsager_mode!r}."
            )
        if poisson_mode not in ("skew_projection", "fixed", "zero"):
            raise ValueError(
                f"poisson_mode must be 'skew_projection', 'fixed', or 'zero', got {poisson_mode!r}."
            )
        if poisson_mode == "fixed" and fixed_poisson is None:
            raise ValueError("fixed_poisson must be provided when poisson_mode='fixed'.")

        prng = jax.random.PRNGKey(0) if key is None else key
        k_e, k_s, k_l, k_m = jax.random.split(prng, 4)

        energy_mod = LearnableEnergy.create(
            dim,
            key=k_e,
            z_ref=z_ref,
            hidden_width=hidden_width,
            hidden_depth=hidden_depth,
            init_quad_scale=init_energy_quad_scale,
            use_mlp=use_energy_mlp,
            prior_fn=energy_prior_fn,
        )
        entropy_mod = StrictlyConcaveEntropy.create(
            dim,
            key=k_s,
            z_ref=z_ref,
            positive_mask=space.positive_mask,
            hidden_width=hidden_width,
            hidden_depth=hidden_depth,
            strict_concavity=strict_concavity,
            init_quad_scale=init_entropy_quad_scale,
            use_icnn=use_icnn,
            use_log_entropy=use_log_entropy,
            prior_fn=entropy_prior_fn,
        )

        raw_skew: LearnableSkewMatrix | None = None
        if poisson_mode == "skew_projection":
            raw_skew = LearnableSkewMatrix.create(
                dim,
                key=k_l,
                z_ref=z_ref,
                hidden_width=hidden_width,
                hidden_depth=min(1, hidden_depth),
                use_mlp=use_operator_mlp,
            )

        metric_factor = LearnableMetricFactor.create(
            dim,
            r,
            key=k_m,
            z_ref=z_ref,
            hidden_width=hidden_width,
            hidden_depth=min(1, hidden_depth),
            use_mlp=use_operator_mlp,
        )
        raw_rates = jnp.full(
            (r,),
            _softplus_inv(max(1e-6, init_rate - min_rate)),
            dtype=jnp.float64,
        )

        return cls(
            state_space=space,
            energy_module=energy_mod,
            entropy_module=entropy_mod,
            metric_factor=metric_factor,
            raw_rates=raw_rates,
            raw_skew=raw_skew,
            fixed_poisson=fixed_poisson,
            casimir_fns=_wrap_potential_tuple(casimir_fns),
            onsager_mode=onsager_mode,
            poisson_mode=poisson_mode,
            min_rate=float(min_rate),
            stochastic=bool(stochastic),
        )

    @property
    def potentials(self) -> ThermodynamicPotentials:
        """Thermodynamic potentials $(E_\\theta, S_\\theta, C_k)$."""
        return ThermodynamicPotentials(
            energy_fn=self.energy_module,
            entropy_fn=self.entropy_module,
            casimir_fns=self.casimir_fns,
        )

    @property
    def poisson(self) -> PoissonOperator:
        """Certified skew-symmetric Poisson operator $L_\\theta(z)$."""
        cas_grad_fns = tuple(_CasimirGradWrapper(c_fn) for c_fn in self.casimir_fns)
        if self.poisson_mode == "fixed":
            assert self.fixed_poisson is not None
            return self.fixed_poisson
        if self.poisson_mode == "zero":
            return ZeroPoissonOperator()
        assert self.raw_skew is not None
        return SkewProjectionPoissonOperator(
            raw_skew_fn=self.raw_skew,
            is_canonical_jacobi=False,
            casimir_grad_fns=cas_grad_fns,
        )

    @property
    def onsager(self) -> OnsagerOperator:
        """Certified PSD energy/Casimir-orthogonal Onsager operator $M_\\theta(z)$."""
        cas_grad_fns = tuple(_CasimirGradWrapper(c_fn) for c_fn in self.casimir_fns)
        energy_grad_fn = _EnergyGradWrapper(self.energy_module)
        r = self.metric_factor.rank
        if self.onsager_mode == "four_bracket":
            return FourBracketOnsager(
                metric_factor_fn=self.metric_factor,
                casimir_grad_fns=cas_grad_fns,
                noise_dim=r if self.stochastic else 0,
                energy_grad_fn=energy_grad_fn,
            )
        channel = LearnableOnsagerChannel(
            metric_factor_fn=self.metric_factor,
            raw_rates=self.raw_rates,
            min_rate=self.min_rate,
            noise_dim=r if self.stochastic else 0,
            energy_grad_fn=energy_grad_fn,
            casimir_grad_fns=cas_grad_fns,
        )
        return ChannelSumOnsager(channels=(channel,))

    def to_generic_system(self) -> GenericSystem:
        """Compile this model into a certified :class:`~dgeneric.core.system.GenericSystem`."""
        return GenericSystem(
            potentials=self.potentials,
            poisson=self.poisson,
            onsager=self.onsager,
            state_space=self.state_space,
        )

    def energy(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate learned energy $E_\\theta(z)$."""
        return self.energy_module(z, params)

    def entropy(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate learned strictly concave entropy $S_\\theta(z)$."""
        return self.entropy_module(z, params)

    def rhs(self, z: Array, params: PyTree = None) -> Array:
        """Evaluate closed GENERIC vector field $L_\\theta \\nabla E_\\theta + M_\\theta \\nabla S_\\theta$."""
        return self.to_generic_system().rhs(z, params=params)

    def entropy_hessian_max_eig(self, z: Array, params: PyTree = None) -> Array:
        """Return maximum eigenvalue of $\\nabla^2 S_\\theta(z)$ (strictly negative when concave)."""
        hess = jax.hessian(lambda zz: self.entropy(zz, params))(z)
        sym_h = 0.5 * (hess + hess.T)
        eigs = jnp.linalg.eigvalsh(sym_h)
        return assert_float64(jnp.max(eigs), name="entropy_hessian_max_eig")

    def trainable_filter_spec(self) -> PyTree:
        """Return an Equinox boolean filter PyTree selecting learnable float64 arrays."""
        spec = jax.tree_util.tree_map(eqx.is_inexact_array, self)
        spec = eqx.tree_at(
            lambda s: (
                s.energy_module.z_ref,
                s.entropy_module.z_ref,
                s.metric_factor.z_ref,
            ),
            spec,
            (False, False, False),
        )
        if spec.raw_skew is not None:
            spec = eqx.tree_at(lambda s: s.raw_skew.z_ref, spec, False)
        if self.onsager_mode == "four_bracket":
            spec = eqx.tree_at(lambda s: s.raw_rates, spec, False)
        return spec


@dataclass(frozen=True)
class TrajectoryObservation:
    """Single trajectory dataset for differentiable GENERIC system identification."""

    ts: Array
    zs_obs: Array
    z0: Array | None = None
    u_ext_fn: PortInputFnT | None = None
    weights: Array | None = None

    def __post_init__(self) -> None:
        enable_float64()
        assert_float64(self.ts, name="TrajectoryObservation.ts")
        assert_float64(self.zs_obs, name="TrajectoryObservation.zs_obs")
        ts_arr = as_f64(self.ts)
        zs_arr = as_f64(self.zs_obs)
        ts_np = np.asarray(ts_arr, dtype=np.float64)
        zs_np = np.asarray(zs_arr, dtype=np.float64)
        if ts_arr.ndim != 1 or ts_arr.shape[0] < 2:
            raise ValueError(f"ts must be 1D with length >= 2, got {ts_arr.shape}.")
        if not bool(np.all(np.isfinite(ts_np))):
            raise ValueError("TrajectoryObservation.ts contains NaN or Inf.")
        if not bool(np.all(np.diff(ts_np) > 0.0)):
            raise ValueError("TrajectoryObservation.ts must be strictly increasing.")
        if zs_arr.ndim != 2 or zs_arr.shape[0] != ts_arr.shape[0] or zs_arr.shape[1] < 1:
            raise ValueError(
                f"zs_obs must have shape ({ts_arr.shape[0]}, obs_dim) with obs_dim >= 1, got {zs_arr.shape}."
            )
        if not bool(np.all(np.isfinite(zs_np))):
            raise ValueError("TrajectoryObservation.zs_obs contains NaN or Inf.")
        object.__setattr__(self, "ts", ts_arr)
        object.__setattr__(self, "zs_obs", zs_arr)

        if self.z0 is not None:
            assert_float64(self.z0, name="TrajectoryObservation.z0")
            z0_arr = as_f64(self.z0)
            z0_np = np.asarray(z0_arr, dtype=np.float64)
            if z0_arr.ndim != 1 or z0_arr.shape[0] < 1:
                raise ValueError(f"z0 must be a non-empty 1D vector, got {z0_arr.shape}.")
            if not bool(np.all(np.isfinite(z0_np))):
                raise ValueError("TrajectoryObservation.z0 contains NaN or Inf.")
            object.__setattr__(self, "z0", z0_arr)

        if self.weights is not None:
            assert_float64(self.weights, name="TrajectoryObservation.weights")
            w_arr = as_f64(self.weights)
            w_np = np.asarray(w_arr, dtype=np.float64)
            if not bool(np.all(np.isfinite(w_np))):
                raise ValueError("TrajectoryObservation.weights contains NaN or Inf.")
            if not bool(np.all(w_np >= 0.0)):
                raise ValueError("TrajectoryObservation.weights must be non-negative.")
            try:
                np.broadcast_shapes(w_arr.shape, zs_arr.shape)
            except ValueError as exc:
                raise ValueError(
                    f"TrajectoryObservation.weights shape {w_arr.shape} is not broadcastable to zs_obs shape {zs_arr.shape}."
                ) from exc
            object.__setattr__(self, "weights", w_arr)


@dataclass(frozen=True)
class FitResult:
    """Result of :func:`fit_generic_model` optimization via IFT adjoints."""

    model: Any
    params: PyTree
    loss_history: tuple[float, ...]
    grad_norm_history: tuple[float, ...]
    final_loss: float
    num_steps: int
    converged: bool
    system: AnySystem


def _resolve_system_from_model(model: Any, params: PyTree) -> AnySystem:
    if isinstance(model, (GenericSystem, GeneralizedGenericSystem, PortGenericSystem)):
        return model
    if hasattr(model, "to_generic_system") and callable(model.to_generic_system):
        sys = model.to_generic_system()
        return cast(AnySystem, sys)
    if callable(model):
        sys = model(params)
        return cast(AnySystem, sys)
    raise TypeError(
        "model must be a StructuredGenericModel, GenericSystem, GeneralizedGenericSystem, "
        f"PortGenericSystem, or a callable builder(params) -> AnySystem; got {type(model)!r}."
    )


def _normalize_observations(
    observations: TrajectoryObservation | Sequence[TrajectoryObservation] | tuple[ArrayLike, ArrayLike],
) -> tuple[TrajectoryObservation, ...]:
    if isinstance(observations, TrajectoryObservation):
        return (observations,)
    if (
        isinstance(observations, tuple)
        and len(observations) == 2
        and not isinstance(observations[0], TrajectoryObservation)
    ):
        ts_raw, zs_raw = observations
        return (TrajectoryObservation(ts=as_f64(ts_raw), zs_obs=as_f64(zs_raw)),)
    obs_list = tuple(observations)
    if not obs_list:
        raise ValueError("observations must not be empty.")
    for item in obs_list:
        if not isinstance(item, TrajectoryObservation):
            raise TypeError(f"Expected TrajectoryObservation items, got {type(item)!r}.")
    return obs_list


def _predict_observations_grouped(
    integ: Integrator,
    sys: AnySystem,
    obs_tuple: tuple[TrajectoryObservation, ...],
    *,
    pass_params: PyTree,
    obs_fn: Callable[[Array], Array] | None,
) -> tuple[Array, ...]:
    """Roll out observations, automatically batching compatible grids with ``jax.vmap``."""
    groups: dict[tuple[bytes, int | None], list[int]] = {}
    for idx, ob in enumerate(obs_tuple):
        key = (
            np.asarray(ob.ts, dtype=np.float64).tobytes(),
            None if ob.u_ext_fn is None else id(ob.u_ext_fn),
        )
        groups.setdefault(key, []).append(idx)

    preds_by_idx: list[Array | None] = [None] * len(obs_tuple)
    for idxs in groups.values():
        ob0 = obs_tuple[idxs[0]]
        ts_ref = ob0.ts
        u_ref = ob0.u_ext_fn
        if len(idxs) == 1:
            z0 = ob0.zs_obs[0] if ob0.z0 is None else ob0.z0
            traj = integ.integrate(sys, z0, ts_ref, params=pass_params, u_ext_fn=u_ref)
            preds_by_idx[idxs[0]] = traj.zs if obs_fn is None else jax.vmap(obs_fn)(traj.zs)
        else:
            z0_batch = jnp.stack(
                [
                    obs_tuple[i].zs_obs[0]
                    if obs_tuple[i].z0 is None
                    else cast(Array, obs_tuple[i].z0)
                    for i in idxs
                ],
                axis=0,
            )

            def _single(zz: Array, _ts: Array = ts_ref, _u: PortInputFnT | None = u_ref) -> Array:
                tr = integ.integrate(sys, zz, _ts, params=pass_params, u_ext_fn=_u)
                return tr.zs if obs_fn is None else jax.vmap(obs_fn)(tr.zs)

            preds_batch = jax.vmap(_single)(z0_batch)
            for k_pos, orig_i in enumerate(idxs):
                preds_by_idx[orig_i] = preds_batch[k_pos]

    return tuple(cast(Array, p) for p in preds_by_idx)


def fit_generic_model(
    model: StructuredGenericModel | AnySystem | Callable[[PyTree], AnySystem],
    observations: TrajectoryObservation | Sequence[TrajectoryObservation] | tuple[ArrayLike, ArrayLike],
    *,
    integrator: Integrator | None = None,
    params: PyTree = None,
    optimizer: optax.GradientTransformation | None = None,
    num_steps: int = 200,
    learning_rate: float = 1e-2,
    filter_spec: PyTree | Callable[[Any], bool] | None = None,
    optimize_model: bool | None = None,
    obs_fn: Callable[[Array], Array] | None = None,
    regularization_fn: Callable[[Any, PyTree], Array] | None = None,
    grad_clip_norm: float | None = 10.0,
    tol: float = 1e-10,
    patience: int | None = None,
) -> FitResult:
    """Fit a GENERIC model or physical parameters through Phase 2 IFT adjoints.

    Supports three seamless workflows:
      1. Training a :class:`StructuredGenericModel` (or any ``eqx.Module`` system) via
         ``eqx.filter_value_and_grad`` (``params=None``);
      2. Identifying explicit ``params`` PyTrees on a fixed ``GenericSystem`` /
         ``PortGenericSystem`` (``params != None``, ``optimize_model=False``);
      3. Training a pure-JAX parametric builder ``builder_fn(params) -> AnySystem``.
    """
    enable_float64()
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError(f"num_steps must be an integer >= 1, got {num_steps!r}.")
    if learning_rate <= 0.0 or not math.isfinite(learning_rate):
        raise ValueError(f"learning_rate must be finite and positive, got {learning_rate!r}.")

    if integrator is None:
        from dgeneric.integrators.discrete_gradient import DiscreteGradientIntegrator

        integ: Integrator = DiscreteGradientIntegrator()
    else:
        integ = integrator
    obs_tuple = _normalize_observations(observations)
    if params is not None:
        assert_float64(params, name="params")

    is_builder = callable(model) and not isinstance(
        model, (StructuredGenericModel, GenericSystem, GeneralizedGenericSystem, PortGenericSystem)
    )
    if optimize_model is None:
        opt_model = (params is None) and (not is_builder)
    else:
        opt_model = bool(optimize_model) and (not is_builder)

    if opt_model:
        if filter_spec is None:
            if isinstance(model, StructuredGenericModel):
                resolved_spec = model.trainable_filter_spec()
            else:
                resolved_spec = eqx.is_inexact_array
        else:
            resolved_spec = filter_spec
        dyn_model, static_model = eqx.partition(model, resolved_spec)
    else:
        dyn_model, static_model = None, model

    opt_target_init = (dyn_model, params) if opt_model else params
    leaves_init = jax.tree_util.tree_leaves(opt_target_init)
    if not any(eqx.is_inexact_array(x) for x in leaves_init):
        raise ValueError(
            "No differentiable float64 parameters found to optimize. "
            "Provide learnable module leaves or a float64 'params' PyTree."
        )

    if optimizer is None:
        tx: optax.GradientTransformation
        if grad_clip_norm is not None:
            tx = optax.chain(
                optax.clip_by_global_norm(float(grad_clip_norm)),
                optax.adam(float(learning_rate)),
            )
        else:
            tx = optax.adam(float(learning_rate))
    else:
        tx = optimizer

    opt_state = tx.init(opt_target_init)

    def _loss_from_target(opt_target: Any) -> Array:
        if opt_model:
            d_mod, p_curr = opt_target
            curr_model = eqx.combine(d_mod, static_model)
        else:
            curr_model = static_model
            p_curr = opt_target

        sys = _resolve_system_from_model(curr_model, p_curr)
        total_mse = jnp.asarray(0.0, dtype=jnp.float64)
        total_weight = jnp.asarray(0.0, dtype=jnp.float64)
        pass_params = None if is_builder else p_curr

        preds_tuple = _predict_observations_grouped(
            integ, sys, obs_tuple, pass_params=pass_params, obs_fn=obs_fn
        )
        for ob, preds in zip(obs_tuple, preds_tuple, strict=True):
            diff = preds - ob.zs_obs
            if ob.weights is not None:
                sq = ob.weights * (diff * diff)
                w_sum = jnp.sum(jnp.broadcast_to(ob.weights, diff.shape))
            else:
                sq = diff * diff
                w_sum = jnp.asarray(float(diff.size), dtype=jnp.float64)
            total_mse = total_mse + jnp.sum(sq)
            total_weight = total_weight + w_sum

        loss = total_mse / jnp.maximum(total_weight, 1.0)
        if regularization_fn is not None:
            loss = loss + as_f64(regularization_fn(curr_model, p_curr))
        return assert_float64(loss, name="fit_loss")

    @eqx.filter_jit
    def _train_step(
        opt_target: Any,
        state: optax.OptState,
    ) -> tuple[Any, optax.OptState, Array, Array]:
        loss_val, grads = eqx.filter_value_and_grad(_loss_from_target)(opt_target)
        grad_leaves = [
            jnp.ravel(g) for g in jax.tree_util.tree_leaves(grads) if eqx.is_inexact_array(g)
        ]
        grad_norm = (
            jnp.linalg.norm(jnp.concatenate(grad_leaves))
            if grad_leaves
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        updates, new_state = tx.update(grads, state, opt_target)
        new_target = optax.apply_updates(opt_target, updates)
        return new_target, new_state, loss_val, grad_norm

    curr_target = opt_target_init
    loss_hist: list[float] = []
    gnorm_hist: list[float] = []
    best_loss = float("inf")
    best_target = curr_target
    stale_steps = 0
    converged = False
    _eval_loss = eqx.filter_jit(_loss_from_target)

    for _step in range(num_steps):
        prev_target = curr_target
        curr_target, opt_state, loss_arr, gnorm_arr = _train_step(prev_target, opt_state)
        l_val = float(loss_arr)
        g_val = float(gnorm_arr)
        loss_hist.append(l_val)
        gnorm_hist.append(g_val)

        # _train_step evaluates loss_arr at prev_target prior to applying the update.
        if math.isfinite(l_val) and l_val < best_loss:
            best_loss = l_val
            best_target = prev_target
            stale_steps = 0
        else:
            stale_steps += 1

        if math.isfinite(g_val) and g_val <= tol:
            converged = True
            break
        if patience is not None and stale_steps >= patience:
            break

    # Evaluate final post-update iterate so an improved last step is retained and final_loss matches best_target.
    final_eval = float(_eval_loss(curr_target))
    if math.isfinite(final_eval) and final_eval < best_loss:
        best_loss = final_eval
        best_target = curr_target

    # Restore best-loss parameters seen during optimization
    final_target = best_target
    if opt_model:
        d_fin, final_params = final_target
        final_model = eqx.combine(d_fin, static_model)
    else:
        final_model = static_model
        final_params = final_target

    final_sys = _resolve_system_from_model(final_model, final_params)

    return FitResult(
        model=final_model,
        params=final_params,
        loss_history=tuple(loss_hist),
        grad_norm_history=tuple(gnorm_hist),
        final_loss=best_loss,
        num_steps=len(loss_hist),
        converged=converged,
        system=final_sys,
    )


__all__ = [
    "FitResult",
    "LearnableEnergy",
    "LearnableMetricFactor",
    "LearnableOnsagerChannel",
    "LearnableSkewMatrix",
    "OnsagerMode",
    "PoissonMode",
    "StrictlyConcaveEntropy",
    "StructuredGenericModel",
    "TrajectoryObservation",
    "fit_generic_model",
]
