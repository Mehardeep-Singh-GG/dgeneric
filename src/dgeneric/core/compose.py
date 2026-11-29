"""Thermodynamically and geometrically certified composition of Port-GENERIC systems."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Sequence
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from dgeneric.core.operators import (
    OnsagerChannel,
    OnsagerOperator,
    PoissonOperator,
    orthonormalize_columns,
)
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials, wrap_pytree_callable
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GeneralizedGenericSystem, GenericSystem, PortGenericSystem
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any

# Either (z_a, z_b, params) -> (N_a, N_b) or (z_full, params) -> (N_a, N_b)
CouplingLFn = Callable[..., Array]


def _extract_sub_item(
    container: PyTree,
    idx: int,
    num_systems: int,
    *,
    broadcast_fallback: bool,
) -> PyTree:
    """Extract per-subsystem parameter or port input slice from a composite container."""
    if container is None:
        return None
    if isinstance(container, dict):
        key_str = f"sys_{idx}"
        if key_str in container:
            return container[key_str]
        if idx in container:
            return container[idx]
        return container if broadcast_fallback else None
    if isinstance(container, (tuple, list)) and len(container) == num_systems:
        return container[idx]
    return container if broadcast_fallback else None


def _detect_coupling_arity(fn: CouplingLFn | None) -> int:
    """Return 0 if None, 3 for ``(z_a, z_b, params)``, or 2 for ``(z_full, params)``."""
    if fn is None:
        return 0
    if not callable(fn):
        raise TypeError(f"coupling_L_fn must be callable or None, got {type(fn)!r}.")

    target: Any = fn.func if isinstance(fn, jax.tree_util.Partial) else fn
    sig = inspect.signature(target)
    pos_params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return 3 if (has_varargs or len(pos_params) >= 3) else 2


class _ThermalExchangeChannel(OnsagerChannel):
    """PyTree-transparent energy-conserving thermal exchange channel for ``eqx.filter_grad``."""

    conductance: Array
    dir_a: Array
    dir_b: Array
    na: int = eqx.field(static=True)
    nb: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _c_vec(self, grad_e_ab: Array | None) -> Array:
        if grad_e_ab is None:
            raise ValueError("thermal_exchange channel requires grad_e to enforce energy balance.")
        ge_a = grad_e_ab[: self.na]
        ge_b = grad_e_ab[self.na : self.na + self.nb]
        return jnp.concatenate(
            [jnp.dot(ge_b, self.dir_b) * self.dir_a, -jnp.dot(ge_a, self.dir_a) * self.dir_b],
            axis=0,
        )

    def apply_c(
        self,
        _z: Array,
        v: Array,
        _params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        c = self._c_vec(grad_e)
        return jnp.asarray([jnp.dot(c, v)], dtype=jnp.float64)

    def apply_c_adj(
        self,
        _z: Array,
        q: Array,
        _params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        c = self._c_vec(grad_e)
        return as_f64(q)[0] * c

    def apply_gamma(
        self,
        _z: Array,
        q: Array,
        _params: PyTree = None,
    ) -> Array:
        return as_f64(self.conductance) * as_f64(q)

    def apply_gamma_sqrt(
        self,
        _z: Array,
        dw_alpha: Array,
        _params: PyTree = None,
    ) -> Array:
        if self.noise_dim == 0 and dw_alpha.shape == (0,):
            return jnp.zeros((0,), dtype=jnp.float64)
        return jnp.sqrt(as_f64(self.conductance)) * as_f64(dw_alpha)


class PortCoupling(eqx.Module):
    """Interconnection coupling two subsystems via skew-reversible and/or dissipative exchange ports.

    Attributes:
        sys_a_idx: Index of first subsystem $a$.
        sys_b_idx: Index of second subsystem $b$ ($b \\ne a$).
        coupling_L_fn: Optional off-diagonal skew block $L_{ab}(z_a, z_b, \\theta) \\in \\mathbb{R}^{N_a \\times N_b}$
            (or $L_{ab}(z, \\theta)$), embedded as $+L_{ab}$ on $(a, b)$ and $-L_{ab}^\\top$ on $(b, a)$.
        exchange_channel: Optional ``OnsagerChannel`` acting on pair state $[z_a; z_b] \\in \\mathbb{R}^{N_a + N_b}$.
        project_entropy: If True (default), projects $L_{ab}$ onto $\\nabla S_a^\\perp \\times \\nabla S_b^\\perp$
            so $L_{\\text{coup}} \\nabla S \\equiv 0$ holds identically.
        is_canonical_jacobi: Whether a non-None ``coupling_L_fn`` is proven to preserve the Jacobi identity.
    """

    sys_a_idx: int = eqx.field(static=True)
    sys_b_idx: int = eqx.field(static=True)
    coupling_L_fn: CouplingLFn | None
    exchange_channel: OnsagerChannel | None
    project_entropy: bool = eqx.field(static=True)
    is_canonical_jacobi: bool = eqx.field(static=True)
    l_arity: int = eqx.field(static=True)

    def __init__(
        self,
        sys_a_idx: int,
        sys_b_idx: int,
        coupling_L_fn: CouplingLFn | None = None,
        exchange_channel: OnsagerChannel | None = None,
        *,
        project_entropy: bool = True,
        is_canonical_jacobi: bool = False,
    ) -> None:
        enable_float64()
        if (
            not isinstance(sys_a_idx, int)
            or isinstance(sys_a_idx, bool)
            or not isinstance(sys_b_idx, int)
            or isinstance(sys_b_idx, bool)
        ):
            raise TypeError("sys_a_idx and sys_b_idx must be integers.")
        if sys_a_idx < 0 or sys_b_idx < 0:
            raise ValueError(f"Subsystem indices must be >= 0, got ({sys_a_idx}, {sys_b_idx}).")
        if sys_a_idx == sys_b_idx:
            raise ValueError(f"PortCoupling requires distinct subsystems, got both = {sys_a_idx}.")

        arity = _detect_coupling_arity(coupling_L_fn)
        self.sys_a_idx = sys_a_idx
        self.sys_b_idx = sys_b_idx
        self.coupling_L_fn = (
            wrap_pytree_callable(coupling_L_fn) if coupling_L_fn is not None else None
        )
        self.exchange_channel = exchange_channel
        self.project_entropy = project_entropy
        self.is_canonical_jacobi = True if coupling_L_fn is None else is_canonical_jacobi
        self.l_arity = arity

    @classmethod
    def thermal_exchange(
        cls,
        sys_a_idx: int,
        sys_b_idx: int,
        conductance: float,
        dir_a: Array,
        dir_b: Array,
        *,
        stochastic: bool = True,
    ) -> PortCoupling:
        """Construct an exact energy-conserving, entropy-producing exchange coupling between $a$ and $b$.

        Defines $c_{ab}(g_E) = [(g_{E,b}^\\top d_b)\\,d_a;\\;-(g_{E,a}^\\top d_a)\\,d_b]$ so
        $c_{ab}^\\top [g_{E,a}; g_{E,b}] \\equiv 0$ identically and $\\dot{S} = \\kappa (c_{ab}^\\top \\nabla S)^2 \\ge 0$.
        """
        enable_float64()
        if (
            isinstance(conductance, bool)
            or not isinstance(conductance, (int, float))
            or not math.isfinite(conductance)
            or conductance < 0.0
        ):
            raise ValueError(
                f"conductance must be a finite non-negative float, got {conductance!r}."
            )
        da = as_f64(assert_float64(dir_a, name="dir_a"))
        db = as_f64(assert_float64(dir_b, name="dir_b"))
        if da.ndim != 1 or db.ndim != 1:
            raise ValueError("dir_a and dir_b must be 1D vectors.")

        channel = _ThermalExchangeChannel(
            conductance=as_f64(conductance),
            dir_a=da,
            dir_b=db,
            na=da.shape[0],
            nb=db.shape[0],
            noise_dim=1 if stochastic else 0,
        )
        return cls(sys_a_idx=sys_a_idx, sys_b_idx=sys_b_idx, exchange_channel=channel)


class CompositePoissonOperator(eqx.Module):
    """Composite Poisson operator combining block-diagonal subsystem brackets and skew couplings."""

    sub_poissons: tuple[PoissonOperator, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)
    total_dim: int = eqx.field(static=True)
    couplings: tuple[PortCoupling, ...]
    is_canonical_jacobi: bool = eqx.field(static=True)

    def _eval_coupling_block(
        self,
        coupling: PortCoupling,
        z: Array,
        params: PyTree,
        grad_s: Array | None,
    ) -> Array:
        assert coupling.coupling_L_fn is not None
        a = coupling.sys_a_idx
        b = coupling.sys_b_idx
        sl_a = slice(self.offsets[a], self.offsets[a] + self.dims[a])
        sl_b = slice(self.offsets[b], self.offsets[b] + self.dims[b])
        z_a = z[sl_a]
        z_b = z[sl_b]
        if coupling.l_arity == 3:
            raw_lab = coupling.coupling_L_fn(z_a, z_b, params)
        else:
            raw_lab = coupling.coupling_L_fn(z, params)
        assert_float64(raw_lab, name="coupling_L")
        lab = as_f64(raw_lab)
        expected = (self.dims[a], self.dims[b])
        if lab.shape != expected:
            raise ValueError(f"coupling_L_fn returned shape {lab.shape}, expected {expected}.")

        if coupling.project_entropy and grad_s is not None:
            gs_a = grad_s[sl_a]
            gs_b = grad_s[sl_b]
            basis_a = orthonormalize_columns([gs_a])
            basis_b = orthonormalize_columns([gs_b])
            if basis_a:
                ua = basis_a[0]
                lab = lab - jnp.outer(ua, ua @ lab)
            if basis_b:
                ub = basis_b[0]
                lab = lab - jnp.outer(lab @ ub, ub)
        return lab

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.shape != (self.total_dim,) or v.shape != (self.total_dim,):
            raise ValueError(
                f"Expected z and v of shape ({self.total_dim},), got {z.shape} and {v.shape}."
            )
        if params is not None:
            assert_float64(params, name="params")
        if grad_s is not None:
            assert_float64(grad_s, name="grad_s")

        m_sys = len(self.sub_poissons)
        parts: list[Array] = []
        for idx, sub_l in enumerate(self.sub_poissons):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, m_sys, broadcast_fallback=True)
            gs_sub = grad_s[sl] if grad_s is not None else None
            parts.append(sub_l.mv(z[sl], v[sl], params=sub_p, grad_s=gs_sub))
        out = jnp.concatenate(parts, axis=0)

        for coupling in self.couplings:
            if coupling.coupling_L_fn is not None:
                a = coupling.sys_a_idx
                b = coupling.sys_b_idx
                sl_a = slice(self.offsets[a], self.offsets[a] + self.dims[a])
                sl_b = slice(self.offsets[b], self.offsets[b] + self.dims[b])
                lab = self._eval_coupling_block(coupling, z, params, grad_s)
                out = out.at[sl_a].add(lab @ v[sl_b])
                out = out.at[sl_b].add(-(lab.T @ v[sl_a]))

        return assert_float64(out, name="composite_poisson_mv")

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.shape != (self.total_dim,):
            raise ValueError(f"Expected z of shape ({self.total_dim},), got {z.shape}.")
        basis = jnp.eye(self.total_dim, dtype=jnp.float64)
        mat: Array = jax.vmap(
            lambda e_col: self.mv(z, e_col, params=params, grad_s=grad_s),
            out_axes=1,
        )(basis)
        mat = 0.5 * (mat - mat.T)
        return assert_float64(mat, name="composite_poisson_dense")


class CompositeOnsagerOperator(eqx.Module):
    """Composite Onsager operator summing subsystem Onsager blocks and exchange channels."""

    sub_onsagers: tuple[OnsagerOperator, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)
    total_dim: int = eqx.field(static=True)
    couplings: tuple[PortCoupling, ...]

    @property
    def noise_dim(self) -> int:
        sub_n = sum(op.noise_dim for op in self.sub_onsagers)
        coup_n = sum(
            c.exchange_channel.noise_dim for c in self.couplings if c.exchange_channel is not None
        )
        return sub_n + coup_n

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        if z.shape != (self.total_dim,) or v.shape != (self.total_dim,):
            raise ValueError(
                f"Expected z and v of shape ({self.total_dim},), got {z.shape} and {v.shape}."
            )
        if params is not None:
            assert_float64(params, name="params")
        if grad_e is not None:
            assert_float64(grad_e, name="grad_e")

        m_sys = len(self.sub_onsagers)
        parts: list[Array] = []
        for idx, sub_m in enumerate(self.sub_onsagers):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, m_sys, broadcast_fallback=True)
            ge_sub = grad_e[sl] if grad_e is not None else None
            parts.append(sub_m.mv(z[sl], v[sl], params=sub_p, grad_e=ge_sub))
        out = jnp.concatenate(parts, axis=0)

        for coupling in self.couplings:
            ch = coupling.exchange_channel
            if ch is not None:
                a = coupling.sys_a_idx
                b = coupling.sys_b_idx
                na = self.dims[a]
                nb = self.dims[b]
                sl_a = slice(self.offsets[a], self.offsets[a] + na)
                sl_b = slice(self.offsets[b], self.offsets[b] + nb)
                z_ab = jnp.concatenate([z[sl_a], z[sl_b]], axis=0)
                v_ab = jnp.concatenate([v[sl_a], v[sl_b]], axis=0)
                ge_ab = (
                    jnp.concatenate([grad_e[sl_a], grad_e[sl_b]], axis=0)
                    if grad_e is not None
                    else None
                )
                q = ch.apply_c(z_ab, v_ab, params, ge_ab)
                gq = ch.apply_gamma(z_ab, q, params)
                adj_ab = ch.apply_c_adj(z_ab, gq, params, ge_ab)
                if adj_ab.shape != (na + nb,):
                    raise ValueError(
                        f"exchange_channel.apply_c_adj returned shape {adj_ab.shape}, expected ({na + nb},)."
                    )
                out = out.at[sl_a].add(adj_ab[:na])
                out = out.at[sl_b].add(adj_ab[na:])

        return assert_float64(out, name="composite_onsager_mv")

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        if z.shape != (self.total_dim,):
            raise ValueError(f"Expected z of shape ({self.total_dim},), got {z.shape}.")
        basis = jnp.eye(self.total_dim, dtype=jnp.float64)
        mat: Array = jax.vmap(
            lambda e_col: self.mv(z, e_col, params=params, grad_e=grad_e),
            out_axes=1,
        )(basis)
        mat = 0.5 * (mat + mat.T)
        return assert_float64(mat, name="composite_onsager_dense")

    def noise_mv(
        self,
        z: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        assert_float64(dW, name="dW")
        total_noise = self.noise_dim
        if z.shape != (self.total_dim,):
            raise ValueError(f"Expected z of shape ({self.total_dim},), got {z.shape}.")
        if dW.shape != (total_noise,):
            raise ValueError(f"Expected dW of shape ({total_noise},), got {dW.shape}.")
        if params is not None:
            assert_float64(params, name="params")
        if grad_e is not None:
            assert_float64(grad_e, name="grad_e")

        dw_f64 = as_f64(dW)
        m_sys = len(self.sub_onsagers)
        noise_offset = 0
        parts: list[Array] = []
        for idx, sub_m in enumerate(self.sub_onsagers):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, m_sys, broadcast_fallback=True)
            ge_sub = grad_e[sl] if grad_e is not None else None
            nd = sub_m.noise_dim
            dw_sub = dw_f64[noise_offset : noise_offset + nd]
            noise_offset += nd
            parts.append(sub_m.noise_mv(z[sl], dw_sub, params=sub_p, grad_e=ge_sub))
        out = jnp.concatenate(parts, axis=0)

        for coupling in self.couplings:
            ch = coupling.exchange_channel
            if ch is not None:
                nd = ch.noise_dim
                dw_ch = dw_f64[noise_offset : noise_offset + nd]
                noise_offset += nd
                if nd > 0:
                    a = coupling.sys_a_idx
                    b = coupling.sys_b_idx
                    na = self.dims[a]
                    nb = self.dims[b]
                    sl_a = slice(self.offsets[a], self.offsets[a] + na)
                    sl_b = slice(self.offsets[b], self.offsets[b] + nb)
                    z_ab = jnp.concatenate([z[sl_a], z[sl_b]], axis=0)
                    ge_ab = (
                        jnp.concatenate([grad_e[sl_a], grad_e[sl_b]], axis=0)
                        if grad_e is not None
                        else None
                    )
                    sq = ch.apply_gamma_sqrt(z_ab, dw_ch, params)
                    adj_ab = ch.apply_c_adj(z_ab, sq, params, ge_ab)
                    out = out.at[sl_a].add(adj_ab[:na])
                    out = out.at[sl_b].add(adj_ab[na:])

        return assert_float64(out, name="composite_onsager_noise_mv")


class _CompositeEnergyFn(eqx.Module):
    """PyTree-transparent additive energy evaluator for ``compose_systems``."""

    sub_potentials: tuple[ThermodynamicPotentials, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, z: Array, params: PyTree) -> Array:
        num_sys = len(self.sub_potentials)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for idx, pot in enumerate(self.sub_potentials):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
            total = total + pot.energy(z[sl], sub_p)
        return total


class _CompositeEntropyFn(eqx.Module):
    """PyTree-transparent additive entropy evaluator for ``compose_systems``."""

    sub_potentials: tuple[ThermodynamicPotentials, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, z: Array, params: PyTree) -> Array:
        num_sys = len(self.sub_potentials)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for idx, pot in enumerate(self.sub_potentials):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
            total = total + pot.entropy(z[sl], sub_p)
        return total


class _LiftedCasimirFn(eqx.Module):
    """PyTree-transparent lifted subsystem Casimir evaluator."""

    casimir_fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)
    sub_idx: int = eqx.field(static=True)
    sub_slice: slice = eqx.field(static=True)
    num_sys: int = eqx.field(static=True)

    def __call__(self, z: Array, params: PyTree) -> Array:
        sub_p = _extract_sub_item(params, self.sub_idx, self.num_sys, broadcast_fallback=True)
        return self.casimir_fn(z[self.sub_slice], sub_p)


class _CompositeDissipationFn(eqx.Module):
    """PyTree-transparent composite dual dissipation potential $\\Psi^*(z, \\xi)$."""

    comp_potentials: ThermodynamicPotentials
    bases: tuple[GenericSystem | GeneralizedGenericSystem, ...]
    couplings: tuple[PortCoupling, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, z: Array, xi: Array, params: PyTree) -> Array:
        num_sys = len(self.bases)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        ge_full = self.comp_potentials.grad_energy(z, params)
        for idx, b_sys in enumerate(self.bases):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
            if isinstance(b_sys, GenericSystem):
                m_xi = b_sys.onsager.mv(z[sl], xi[sl], params=sub_p, grad_e=ge_full[sl])
                total = total + 0.5 * jnp.dot(xi[sl], m_xi)
            else:
                total = total + b_sys.dissipation_potential(z[sl], xi[sl], sub_p)
        for c in self.couplings:
            ch = c.exchange_channel
            if ch is not None:
                a, b = c.sys_a_idx, c.sys_b_idx
                sl_a = slice(self.offsets[a], self.offsets[a] + self.dims[a])
                sl_b = slice(self.offsets[b], self.offsets[b] + self.dims[b])
                z_ab = jnp.concatenate([z[sl_a], z[sl_b]], axis=0)
                xi_ab = jnp.concatenate([xi[sl_a], xi[sl_b]], axis=0)
                ge_ab = jnp.concatenate([ge_full[sl_a], ge_full[sl_b]], axis=0)
                q = ch.apply_c(z_ab, xi_ab, params, ge_ab)
                gq = ch.apply_gamma(z_ab, q, params)
                total = total + 0.5 * jnp.dot(q, gq)
        return total


class _CompositePortOperatorFn(eqx.Module):
    """PyTree-transparent external boundary port operator for ``compose_systems``."""

    ports: tuple[PortGenericSystem | None, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        params: PyTree,
        grad_e: Array,
        grad_s: Array,
    ) -> Array:
        if u_ext is None:
            return jnp.zeros_like(z)
        num_sys = len(self.ports)
        parts: list[Array] = []
        for idx, p_sys in enumerate(self.ports):
            sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
            if p_sys is None:
                parts.append(jnp.zeros((self.dims[idx],), dtype=jnp.float64))
            else:
                sub_u = _extract_sub_item(u_ext, idx, num_sys, broadcast_fallback=False)
                sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
                parts.append(
                    p_sys.port_rhs(
                        z[sl],
                        u_ext=sub_u,
                        params=sub_p,
                        grad_e=grad_e[sl],
                        grad_s=grad_s[sl],
                    )
                )
        return jnp.concatenate(parts, axis=0)


class _CompositePortPowerFn(eqx.Module):
    """PyTree-transparent additive boundary port power evaluator."""

    ports: tuple[PortGenericSystem | None, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, params: PyTree) -> Array:
        if u_ext is None:
            return jnp.asarray(0.0, dtype=jnp.float64)
        num_sys = len(self.ports)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for idx, p_sys in enumerate(self.ports):
            if p_sys is not None:
                sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
                sub_u = _extract_sub_item(u_ext, idx, num_sys, broadcast_fallback=False)
                sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
                total = total + p_sys.port_power(z[sl], u_ext=sub_u, params=sub_p)
        return total


class _CompositePortEntropyFluxFn(eqx.Module):
    """PyTree-transparent additive boundary port entropy-flux evaluator."""

    ports: tuple[PortGenericSystem | None, ...]
    offsets: tuple[int, ...] = eqx.field(static=True)
    dims: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, params: PyTree) -> Array:
        if u_ext is None:
            return jnp.asarray(0.0, dtype=jnp.float64)
        num_sys = len(self.ports)
        total = jnp.asarray(0.0, dtype=jnp.float64)
        for idx, p_sys in enumerate(self.ports):
            if p_sys is not None:
                sl = slice(self.offsets[idx], self.offsets[idx] + self.dims[idx])
                sub_u = _extract_sub_item(u_ext, idx, num_sys, broadcast_fallback=False)
                sub_p = _extract_sub_item(params, idx, num_sys, broadcast_fallback=True)
                total = total + p_sys.port_entropy_flux(z[sl], u_ext=sub_u, params=sub_p)
        return total


def compose_systems(
    systems: Sequence[GenericSystem | PortGenericSystem],
    couplings: Sequence[PortCoupling] = (),
    *,
    preserve_casimirs: bool = False,
    extra_casimir_fns: Sequence[PotentialFn] = (),
) -> PortGenericSystem:
    """Compose multiple ``GenericSystem`` or ``PortGenericSystem`` instances via ``PortCoupling``s.

    Preserves additive total energy $E = \\sum_a E_a$, additive total entropy $S = \\sum_a S_a$,
    skew-symmetry and entropy degeneracy of $L$, symmetry/PSD/energy-degeneracy/noise-factorization
    of $M$, external boundary port power/entropy balances, and full Equinox PyTree transparency
    for ``eqx.filter_grad`` across all subsystem and coupling modules.
    """
    enable_float64()
    sys_tuple = tuple(systems)
    coup_tuple = tuple(couplings)
    num_sys = len(sys_tuple)
    if num_sys < 1:
        raise ValueError("compose_systems requires at least one subsystem.")

    for c in coup_tuple:
        if c.sys_a_idx >= num_sys or c.sys_b_idx >= num_sys:
            raise IndexError(
                f"PortCoupling indices ({c.sys_a_idx}, {c.sys_b_idx}) out of range for {num_sys} systems."
            )

    dims_list: list[int] = []
    offsets_list: list[int] = []
    pos_masks: list[Array] = []
    comp_slices: dict[str, slice] = {}
    example_trees: list[PyTree] = []

    offset = 0
    for idx, sys_item in enumerate(sys_tuple):
        sp = sys_item.state_space
        dims_list.append(sp.dim)
        offsets_list.append(offset)
        pos_masks.append(sp.positive_mask)
        example_trees.append(sp.example_tree)
        sys_key = f"sys_{idx}"
        comp_slices[sys_key] = slice(offset, offset + sp.dim)
        for sub_name, sub_sl in sp.slices.items():
            s_start, s_stop, _ = sub_sl.indices(sp.dim)
            comp_slices[f"{sys_key}.{sub_name}"] = slice(offset + s_start, offset + s_stop)
        offset += sp.dim

    total_dim = offset
    dims = tuple(dims_list)
    offsets = tuple(offsets_list)
    comp_state_space = StateSpace(
        example_tree=tuple(example_trees),
        dim=total_dim,
        positive_mask=jnp.concatenate(pos_masks, axis=0),
        slices=comp_slices,
    )

    bases: list[GenericSystem | GeneralizedGenericSystem] = []
    port_wrappers: list[PortGenericSystem | None] = []
    for sys_item in sys_tuple:
        if isinstance(sys_item, PortGenericSystem):
            bases.append(sys_item.base)
            port_wrappers.append(sys_item)
        else:
            bases.append(sys_item)
            port_wrappers.append(None)

    bases_tuple = tuple(bases)
    ports_tuple = tuple(port_wrappers)
    sub_potentials = tuple(b_sys.potentials for b_sys in bases_tuple)

    casimir_list: list[PotentialFn] = []
    if preserve_casimirs:
        for idx, b_sys in enumerate(bases_tuple):
            sl = slice(offsets[idx], offsets[idx] + dims[idx])
            for c_fn in b_sys.potentials.casimir_fns:
                casimir_list.append(
                    _LiftedCasimirFn(
                        casimir_fn=c_fn,
                        sub_idx=idx,
                        sub_slice=sl,
                        num_sys=num_sys,
                    )
                )
    casimir_list.extend(extra_casimir_fns)

    comp_potentials = ThermodynamicPotentials(
        energy_fn=_CompositeEnergyFn(sub_potentials=sub_potentials, offsets=offsets, dims=dims),
        entropy_fn=_CompositeEntropyFn(sub_potentials=sub_potentials, offsets=offsets, dims=dims),
        casimir_fns=tuple(casimir_list),
    )

    sub_poissons = tuple(b_sys.poisson for b_sys in bases_tuple)
    jacobi_ok = all(p.is_canonical_jacobi for p in sub_poissons) and all(
        c.is_canonical_jacobi for c in coup_tuple
    )
    comp_poisson = CompositePoissonOperator(
        sub_poissons=sub_poissons,
        offsets=offsets,
        dims=dims,
        total_dim=total_dim,
        couplings=coup_tuple,
        is_canonical_jacobi=jacobi_ok,
    )

    if all(isinstance(b_sys, GenericSystem) for b_sys in bases_tuple):
        sub_onsagers = tuple(cast(GenericSystem, b_sys).onsager for b_sys in bases_tuple)
        comp_onsager = CompositeOnsagerOperator(
            sub_onsagers=sub_onsagers,
            offsets=offsets,
            dims=dims,
            total_dim=total_dim,
            couplings=coup_tuple,
        )
        comp_base: GenericSystem | GeneralizedGenericSystem = GenericSystem(
            potentials=comp_potentials,
            poisson=comp_poisson,
            onsager=comp_onsager,
            state_space=comp_state_space,
        )
    else:
        comp_base = GeneralizedGenericSystem(
            potentials=comp_potentials,
            poisson=comp_poisson,
            dissipation_potential_fn=_CompositeDissipationFn(
                comp_potentials=comp_potentials,
                bases=bases_tuple,
                couplings=coup_tuple,
                offsets=offsets,
                dims=dims,
            ),
            state_space=comp_state_space,
        )

    return PortGenericSystem(
        base=comp_base,
        port_operator_fn=_CompositePortOperatorFn(ports=ports_tuple, offsets=offsets, dims=dims),
        port_power_fn=_CompositePortPowerFn(ports=ports_tuple, offsets=offsets, dims=dims),
        port_entropy_flux_fn=_CompositePortEntropyFluxFn(
            ports=ports_tuple, offsets=offsets, dims=dims
        ),
    )
