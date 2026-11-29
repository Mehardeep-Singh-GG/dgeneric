"""Thermodynamically certified DEC phase separation and multicomponent reactive transport.

Implements:
1. ``CahnHilliardCook``: 1D/2D/3D non-isothermal Cahn-Hilliard-Cook phase separation
   on ``StaggeredDECComplex`` as a closed ``GenericSystem`` with exact order-parameter
   conservation (Casimir), exact total energy conservation (interfacial + double-well +
   thermal latent heating), exact non-negative entropy production, and strictly
   matrix-free conservative flux ``noise_mv`` for stochastic Cahn-Hilliard-Cook.
2. ``ReactiveTransport``: 1D/2D/3D multicomponent Fickian or Stefan-Maxwell diffusion
   plus Fourier thermal conduction coupled to ``dgeneric.chemistry.ReactionNetwork``
   via ``dgeneric.core.compose_systems`` and ``PortCoupling`` DEC edge channels,
   preserving exact total energy, global stoichiometric moieties, non-negative entropy
   production, and exact factored ``noise_mv``.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.chemistry.kinetics import ReactionNetwork
from dgeneric.chemistry.logmean import log_mean
from dgeneric.chemistry.thermodynamics import MixtureThermo
from dgeneric.core.compose import PortCoupling, compose_systems
from dgeneric.core.operators import (
    ChannelSumOnsager,
    OnsagerChannel,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GenericSystem, PortGenericSystem
from dgeneric.dec.complex import Form, StaggeredDECComplex
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any
DiffusionMode = Literal["fickian", "stefan_maxwell"]


def _validate_positive(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"'{name}' must be finite and strictly positive, got {val!r}.")
    return float(val)


def _validate_nonneg(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"'{name}' must be finite and non-negative, got {val!r}.")
    return float(val)


def _check_positive_concrete(arr: Array, name: str) -> None:
    if isinstance(arr, jax.core.Tracer):
        return
    arr_np = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"'{name}' must be finite and strictly positive.")


def _as_form1_tuple(form: Form, ndim: int) -> tuple[Array, ...]:
    if ndim == 1:
        return form if isinstance(form, tuple) else (form,)
    return cast(tuple[Array, ...], form)


def _pack_form1(comps: tuple[Array, ...], ndim: int) -> Form:
    return comps[0] if ndim == 1 else comps


def _edge_geom_prod(dec: StaggeredDECComplex, field: Array, axis: int) -> Array:
    """Product of adjacent 0-cell temperatures ``T_i * T_{i+1}`` on 1-cell edges."""
    if dec.bc == "periodic":
        return field * jnp.roll(field, -1, axis=axis)
    sl_l = [slice(None)] * field.ndim
    sl_r = [slice(None)] * field.ndim
    sl_l[axis] = slice(None, -1)
    sl_r[axis] = slice(1, None)
    return field[tuple(sl_l)] * field[tuple(sl_r)]


# ======================================================================
# 1. Cahn-Hilliard-Cook Non-Isothermal Phase Separation
# ======================================================================


class _CHEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    double_well_a: Array
    kappa_grad: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        phi: Array = tree["phi"]
        u: Array = tree["u"]
        w0 = cast(Array, self.dec.volume_weights(0))

        f_dw = 0.25 * self.double_well_a * ((phi * phi - 1.0) ** 2)
        d0_phi = self.dec.d0(phi)
        e_grad = 0.5 * self.kappa_grad * self.dec.inner(1, d0_phi, d0_phi)
        return jnp.sum(w0 * (u + f_dw)) + e_grad


class _CHEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    cv: Array
    u_ref: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.cv * jnp.log(tree["u"] / self.u_ref))


class _CHOrderCasimirFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.space.unflatten(z)["phi"])


class _CahnHilliardDiffusiveChannel(OnsagerChannel):
    """Matrix-free Cahn-Hilliard-Cook conservative mobility channel with latent heating.

    Enforces ``C(z; g_E) g_E == 0`` and ``C(z; g_E) nabla(int phi dV) == 0`` identically
    for both deterministic drift and stochastic ``noise_mv``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    mobility: Array
    cv: Array
    noise_dim: int = eqx.field(static=True)
    edge_sizes: tuple[int, ...] = eqx.field(static=True)

    def _mu_eff(self, z: Array, params: PyTree, grad_e: Array | None) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        return cast(Array, ge_tree["phi"]) / cast(Array, ge_tree["u"])

    def _pack_edges(self, edges: tuple[Array, ...]) -> Array:
        return jnp.concatenate([jnp.ravel(e) for e in edges], axis=0)

    def _unpack_edges(self, q: Array) -> tuple[Array, ...]:
        parts: list[Array] = []
        offset = 0
        for a, sz in enumerate(self.edge_sizes):
            parts.append(q[offset : offset + sz].reshape(self.dec._axis_shape((a,))))
            offset += sz
        return tuple(parts)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        mu_eff = self._mu_eff(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        pot_diff = (v_tree["phi"] - mu_eff * v_tree["u"]) / w0
        g_edges = _as_form1_tuple(self.dec.grad(pot_diff), self.dec.ndim)
        return self._pack_edges(g_edges)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        mu_eff = self._mu_eff(z, params, grad_e)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        r_edges = self._unpack_edges(q)
        scaled = _pack_form1(
            tuple(r / w for r, w in zip(r_edges, w1, strict=True)),
            self.dec.ndim,
        )
        div_r = self.dec.div_dual(scaled)
        return self.space.flatten({"phi": -div_r, "u": mu_eff * div_r})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        T_st = self.space.unflatten(z)["u"] / self.cv
        T_edges = _as_form1_tuple(self.dec.interp_0_to_1(T_st), self.dec.ndim)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        q_edges = self._unpack_edges(q)
        out = tuple(
            w1[a] * self.mobility * T_edges[a] * q_edges[a] for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((sum(self.edge_sizes),), dtype=jnp.float64)
        T_st = self.space.unflatten(z)["u"] / self.cv
        T_edges = _as_form1_tuple(self.dec.interp_0_to_1(T_st), self.dec.ndim)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        dw_edges = self._unpack_edges(dw_alpha)
        out = tuple(
            jnp.sqrt(jnp.maximum(w1[a] * self.mobility * T_edges[a], 0.0)) * dw_edges[a]
            for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)


class _CHThermalChannel(OnsagerChannel):
    """Matrix-free Fourier heat conduction channel for Cahn-Hilliard-Cook."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    kappa_th: Array
    cv: Array
    noise_dim: int = eqx.field(static=True)
    edge_sizes: tuple[int, ...] = eqx.field(static=True)

    def _ge_u_hat(self, z: Array, params: PyTree, grad_e: Array | None) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["u"]) / w0

    def _pack_edges(self, edges: tuple[Array, ...]) -> Array:
        return jnp.concatenate([jnp.ravel(e) for e in edges], axis=0)

    def _unpack_edges(self, q: Array) -> tuple[Array, ...]:
        parts: list[Array] = []
        offset = 0
        for a, sz in enumerate(self.edge_sizes):
            parts.append(q[offset : offset + sz].reshape(self.dec._axis_shape((a,))))
            offset += sz
        return tuple(parts)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge_u_hat = self._ge_u_hat(z, params, grad_e)
        w0 = cast(Array, self.dec.volume_weights(0))
        vu_hat = self.space.unflatten(v)["u"] / w0
        return self._pack_edges(_as_form1_tuple(self.dec.grad(vu_hat / ge_u_hat), self.dec.ndim))

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge_u_hat = self._ge_u_hat(z, params, grad_e)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        r_edges = self._unpack_edges(q)
        scaled = _pack_form1(
            tuple(r / w for r, w in zip(r_edges, w1, strict=True)),
            self.dec.ndim,
        )
        out_u = -self.dec.div_dual(scaled) / ge_u_hat
        return self.space.flatten({"phi": jnp.zeros(self.dec.shape, dtype=jnp.float64), "u": out_u})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        T_st = self.space.unflatten(z)["u"] / self.cv
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        q_edges = self._unpack_edges(q)
        out = tuple(
            w1[a] * self.kappa_th * _edge_geom_prod(self.dec, T_st, a) * q_edges[a]
            for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((sum(self.edge_sizes),), dtype=jnp.float64)
        T_st = self.space.unflatten(z)["u"] / self.cv
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        dw_edges = self._unpack_edges(dw_alpha)
        out = tuple(
            jnp.sqrt(jnp.maximum(w1[a] * self.kappa_th * _edge_geom_prod(self.dec, T_st, a), 0.0))
            * dw_edges[a]
            for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)


class CahnHilliardCook(eqx.Module):
    """Non-isothermal Cahn-Hilliard-Cook phase-separation builder on ``StaggeredDECComplex``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    mobility: Array
    double_well_a: Array
    kappa_grad: Array
    cv: Array
    u_ref: Array
    kappa_th: Array

    def __init__(
        self,
        dec: StaggeredDECComplex,
        *,
        mobility: float = 1.0,
        double_well_a: float = 1.0,
        kappa_grad: float = 0.05,
        cv: float = 10.0,
        u_ref: float = 10.0,
        kappa_th: float = 0.1,
    ) -> None:
        enable_float64()
        if dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                f"CahnHilliardCook requires bc in ('periodic', 'reflective'); got {dec.bc!r}."
            )
        self.dec = dec
        self.mobility = as_f64(_validate_positive(mobility, "mobility"))
        self.double_well_a = as_f64(_validate_positive(double_well_a, "double_well_a"))
        self.kappa_grad = as_f64(_validate_positive(kappa_grad, "kappa_grad"))
        self.cv = as_f64(_validate_positive(cv, "cv"))
        self.u_ref = as_f64(_validate_positive(u_ref, "u_ref"))
        self.kappa_th = as_f64(_validate_nonneg(kappa_th, "kappa_th"))

    def state_space(self) -> StateSpace:
        return StateSpace.from_pytree(
            {
                "phi": jnp.zeros(self.dec.shape, dtype=jnp.float64),
                "u": jnp.full(self.dec.shape, self.u_ref, dtype=jnp.float64),
            },
            positive_paths=("u",),
        )

    def initial_state(self, phi: ArrayLike, temperature: ArrayLike) -> Array:
        phi_arr = as_f64(assert_float64(phi, name="phi"))
        T_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(T_arr, "temperature")
        return self.state_space().flatten({"phi": phi_arr, "u": self.cv * T_arr})

    def free_energy(self, phi: ArrayLike) -> Array:
        """Evaluate Ginzburg-Landau interfacial + double-well energy ``F[phi]``."""
        phi_arr = as_f64(assert_float64(phi, name="phi"))
        w0 = cast(Array, self.dec.volume_weights(0))
        f_dw = 0.25 * self.double_well_a * ((phi_arr * phi_arr - 1.0) ** 2)
        d0_phi = self.dec.d0(phi_arr)
        return jnp.sum(w0 * f_dw) + 0.5 * self.kappa_grad * self.dec.inner(1, d0_phi, d0_phi)

    def compile_generic(
        self,
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> GenericSystem:
        """Compile to a certified closed ``GenericSystem`` with matrix-free channels & ``noise_mv``."""
        space = self.state_space()
        casimirs = (_CHOrderCasimirFn(dec=self.dec, space=space),) if include_casimirs else ()
        potentials = ThermodynamicPotentials(
            energy_fn=_CHEnergyFn(
                dec=self.dec,
                space=space,
                double_well_a=self.double_well_a,
                kappa_grad=self.kappa_grad,
            ),
            entropy_fn=_CHEntropyFn(
                dec=self.dec, space=space, cv=self.cv, u_ref=self.u_ref
            ),
            casimir_fns=casimirs,
        )
        edge_sizes = tuple(math.prod(self.dec._axis_shape((a,))) for a in range(self.dec.ndim))
        total_edges = sum(edge_sizes)
        channels: list[OnsagerChannel] = [
            _CahnHilliardDiffusiveChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                mobility=self.mobility,
                cv=self.cv,
                noise_dim=total_edges if stochastic else 0,
                edge_sizes=edge_sizes,
            ),
            _CHThermalChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                kappa_th=self.kappa_th,
                cv=self.cv,
                noise_dim=total_edges if stochastic else 0,
                edge_sizes=edge_sizes,
            ),
        ]
        return GenericSystem(
            potentials=potentials,
            poisson=ZeroPoissonOperator(),
            onsager=ChannelSumOnsager(channels=tuple(channels)),
            state_space=space,
        )


# ======================================================================
# 2. Multicomponent Reactive Transport via compose_systems + DEC Edges
# ======================================================================


class _VolumeScaledPotentialFn(eqx.Module):
    base_fn: PotentialFn
    vol: Array

    def __call__(self, z: Array, params: PyTree = None) -> Array:
        return self.vol * self.base_fn(z, params)


class _VolumeScaledOnsagerChannel(OnsagerChannel):
    """Extensive volume scaling of a local chemical ``OnsagerChannel`` by dual cell volume ``W_i``."""

    base: OnsagerChannel
    vol: Array
    inv_vol: Array
    noise_dim: int = eqx.field(static=True)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge_scaled = None if grad_e is None else grad_e * self.inv_vol
        return self.base.apply_c(z, v * self.inv_vol, params, ge_scaled)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge_scaled = None if grad_e is None else grad_e * self.inv_vol
        return self.base.apply_c_adj(z, q, params, ge_scaled) * self.inv_vol

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        return self.base.apply_gamma(z, q, params) * self.vol

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        return self.base.apply_gamma_sqrt(z, dw_alpha, params) * jnp.sqrt(self.vol)


def _scale_cell_generic_system(cell_sys: GenericSystem, vol: float) -> GenericSystem:
    """Scale an intensive cell ``GenericSystem`` to extensive dual-cell volume ``vol``."""
    vol_arr = as_f64(vol)
    inv_vol_arr = as_f64(1.0 / vol)
    pots = ThermodynamicPotentials(
        energy_fn=_VolumeScaledPotentialFn(base_fn=cell_sys.potentials.energy_fn, vol=vol_arr),
        entropy_fn=_VolumeScaledPotentialFn(base_fn=cell_sys.potentials.entropy_fn, vol=vol_arr),
        casimir_fns=(),
    )
    assert isinstance(cell_sys.onsager, ChannelSumOnsager)
    scaled_channels = tuple(
        _VolumeScaledOnsagerChannel(
            base=ch,
            vol=vol_arr,
            inv_vol=inv_vol_arr,
            noise_dim=ch.noise_dim,
        )
        for ch in cell_sys.onsager.channels
    )
    return GenericSystem(
        potentials=pots,
        poisson=cell_sys.poisson,
        onsager=ChannelSumOnsager(channels=scaled_channels),
        state_space=cell_sys.state_space,
    )


class _EdgeTransportChannel(OnsagerChannel):
    """Matrix-free DEC edge channel for multicomponent Fickian/Stefan-Maxwell + Fourier transport.

    Acts on a pair of adjacent cell states ``z_ab = [c_a, u_a, c_b, u_b]`` connected by a
    1-cell edge of length ``h_e`` and support volume ``W_edge = A_e * h_e``.
    Enforces exact energy conservation ``C_e g_E == 0``, exact species mass conservation
    (plus exact Stefan-Maxwell zero net mass flux ``sum_k M_k J_k == 0``), and exact
    factored ``noise_mv`` without eigendecomposition.
    """

    thermo: MixtureThermo
    n_species: int = eqx.field(static=True)
    vol_a: Array
    vol_b: Array
    h_edge: Array
    w_edge: Array
    diffusion_mode: DiffusionMode = eqx.field(static=True)
    diffusivities: Array  # (K,) for fickian, (K, K) for stefan_maxwell
    molar_masses: Array  # (K,)
    kappa_th: Array
    n_pairs: int = eqx.field(static=True)
    pair_i: tuple[int, ...] = eqx.field(static=True)
    pair_j: tuple[int, ...] = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _split_ab(self, vec: Array) -> tuple[Array, Array, Array, Array]:
        k = self.n_species
        stride = k + 1
        ca = vec[:k]
        ua = vec[k]
        cb = vec[stride : stride + k]
        ub = vec[stride + k]
        return ca, ua, cb, ub

    def _resolve_ge(self, z_ab: Array, grad_e: Array | None) -> tuple[Array, Array, Array, Array]:
        if grad_e is None:
            k = self.n_species
            return (
                jnp.zeros((k,), dtype=jnp.float64),
                self.vol_a,
                jnp.zeros((k,), dtype=jnp.float64),
                self.vol_b,
            )
        return self._split_ab(grad_e)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        del params
        vca, vua, vcb, vub = self._split_ab(v)
        ge_ca, ge_ua, ge_cb, ge_ub = self._resolve_ge(z, grad_e)

        # Energy-orthogonal species driving force: (v_c/W - (ge_c/ge_u)*(v_u/W))
        fa = (vca - (ge_ca / ge_ua) * vua) / self.vol_a
        fb = (vcb - (ge_cb / ge_ub) * vub) / self.vol_b
        diff_c = (fb - fa) / self.h_edge  # (K,)

        # Fourier heat driving force: ((v_ub / ge_ub) - (v_ua / ge_ua)) / h_e
        q_heat = (vub / ge_ub - vua / ge_ua) / self.h_edge

        if self.diffusion_mode == "fickian":
            return jnp.concatenate([diff_c, jnp.asarray([q_heat], dtype=jnp.float64)], axis=0)

        # Stefan-Maxwell: project species force onto zero-mass-flux binary pair modes e_kl
        # e_kl has +1/M_k at k, -1/M_l at l so M^T e_kl == 0 identically!
        if self.n_pairs == 0:
            return jnp.asarray([q_heat], dtype=jnp.float64)
        idx_i = jnp.asarray(self.pair_i, dtype=jnp.int32)
        idx_j = jnp.asarray(self.pair_j, dtype=jnp.int32)
        pair_forces = diff_c[idx_i] / self.molar_masses[idx_i] - diff_c[idx_j] / self.molar_masses[idx_j]
        return jnp.concatenate([pair_forces, jnp.asarray([q_heat], dtype=jnp.float64)], axis=0)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        del params
        ge_ca, ge_ua, ge_cb, ge_ub = self._resolve_ge(z, grad_e)
        q_heat = q[-1]

        if self.diffusion_mode == "fickian":
            q_sp = q[: self.n_species]
        else:
            q_sp = jnp.zeros((self.n_species,), dtype=jnp.float64)
            if self.n_pairs > 0:
                q_pairs = q[: self.n_pairs]
                idx_i = jnp.asarray(self.pair_i, dtype=jnp.int32)
                idx_j = jnp.asarray(self.pair_j, dtype=jnp.int32)
                q_sp = q_sp.at[idx_i].add(q_pairs / self.molar_masses[idx_i])
                q_sp = q_sp.at[idx_j].add(-q_pairs / self.molar_masses[idx_j])

        # Exact transpose of diff_c = (fb - fa) / h_edge and q_heat
        inv_h = 1.0 / self.h_edge
        out_ca = -(inv_h / self.vol_a) * q_sp
        out_cb = (inv_h / self.vol_b) * q_sp
        out_ua = (inv_h / self.vol_a) * jnp.dot(ge_ca / ge_ua, q_sp) - (inv_h / ge_ua) * q_heat
        out_ub = -(inv_h / self.vol_b) * jnp.dot(ge_cb / ge_ub, q_sp) + (inv_h / ge_ub) * q_heat

        return jnp.concatenate(
            [
                out_ca,
                jnp.asarray([out_ua], dtype=jnp.float64),
                out_cb,
                jnp.asarray([out_ub], dtype=jnp.float64),
            ],
            axis=0,
        )

    def _diag_mobilities(self, z: Array) -> Array:
        ca, ua, cb, ub = self._split_ab(z)
        c_lm = log_mean(ca, cb)
        Ta = self.thermo.temperature(ca, ua)
        Tb = self.thermo.temperature(cb, ub)
        g_heat = self.w_edge * self.kappa_th * Ta * Tb

        if self.diffusion_mode == "fickian":
            g_sp = self.w_edge * (self.diffusivities / self.thermo.R) * c_lm
            return jnp.concatenate([g_sp, jnp.asarray([g_heat], dtype=jnp.float64)], axis=0)

        if self.n_pairs == 0:
            return jnp.asarray([g_heat], dtype=jnp.float64)
        c_tot = jnp.sum(c_lm)
        idx_i = jnp.asarray(self.pair_i, dtype=jnp.int32)
        idx_j = jnp.asarray(self.pair_j, dtype=jnp.int32)
        d_ij = self.diffusivities[idx_i, idx_j]
        m_ij = self.molar_masses[idx_i] * self.molar_masses[idx_j]
        g_pairs = self.w_edge * (d_ij / self.thermo.R) * (c_lm[idx_i] * c_lm[idx_j] / c_tot) * m_ij
        return jnp.concatenate([g_pairs, jnp.asarray([g_heat], dtype=jnp.float64)], axis=0)

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        return self._diag_mobilities(z) * q

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            m_dim = (self.n_species if self.diffusion_mode == "fickian" else self.n_pairs) + 1
            return jnp.zeros((m_dim,), dtype=jnp.float64)
        return jnp.sqrt(jnp.maximum(self._diag_mobilities(z), 0.0)) * dw_alpha


class _GlobalMoietyCasimirFn(eqx.Module):
    """Spatially integrated stoichiometric moiety conservation Casimir across all grid cells."""

    weights_c: Array  # (n_species,)
    cell_vols: Array  # (n_cells,)
    n_cells: int = eqx.field(static=True)
    n_species: int = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        reshaped = z.reshape((self.n_cells, self.n_species + 1))
        c_all = reshaped[:, : self.n_species]
        cell_moieties = jnp.einsum("ni,i->n", c_all, self.weights_c)
        return jnp.sum(self.cell_vols * cell_moieties)


def _enumerate_dec_edges(dec: StaggeredDECComplex) -> list[tuple[int, int, int, float]]:
    """Return list of ``(cell_a_flat, cell_b_flat, axis, w_edge)`` for every 1-cell edge."""
    w1_tuple = _as_form1_tuple(dec.volume_weights(1), dec.ndim)
    shape = dec.shape
    edges: list[tuple[int, int, int, float]] = []
    for axis in range(dec.ndim):
        w1_np = np.asarray(w1_tuple[axis], dtype=np.float64)
        it = np.ndindex(w1_np.shape)
        for idx in it:
            idx_a = list(idx)
            idx_b = list(idx)
            idx_b[axis] = (idx[axis] + 1) % shape[axis]
            flat_a = int(np.ravel_multi_index(idx_a, shape))
            flat_b = int(np.ravel_multi_index(idx_b, shape))
            edges.append((flat_a, flat_b, axis, float(w1_np[idx])))
    return edges


class ReactiveTransport(eqx.Module):
    """Multicomponent reactive transport coupling DEC diffusion to ``ReactionNetwork`` via ``compose_systems``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    network: ReactionNetwork
    diffusion_mode: DiffusionMode = eqx.field(static=True)
    diffusivities: Array
    molar_masses: Array
    kappa_th: Array

    def __init__(
        self,
        dec: StaggeredDECComplex,
        network: ReactionNetwork,
        diffusivities: ArrayLike,
        *,
        diffusion_mode: DiffusionMode = "fickian",
        molar_masses: ArrayLike | None = None,
        kappa_th: float = 0.05,
    ) -> None:
        enable_float64()
        if dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                f"ReactiveTransport requires bc in ('periodic', 'reflective'); got {dec.bc!r}."
            )
        if any(n < 2 for n in dec.shape):
            raise ValueError(
                f"ReactiveTransport requires at least 2 cells per axis, got shape={dec.shape}."
            )
        if not network.detailed_balanced:
            raise ValueError(
                "ReactiveTransport requires a detailed-balanced closed ReactionNetwork."
            )
        if diffusion_mode not in ("fickian", "stefan_maxwell"):
            raise ValueError(
                f"diffusion_mode must be 'fickian' or 'stefan_maxwell', got {diffusion_mode!r}."
            )

        k = network.n_species
        d_arr = as_f64(assert_float64(diffusivities, name="diffusivities"))
        if diffusion_mode == "fickian":
            if d_arr.ndim == 0:
                d_arr = jnp.full((k,), d_arr, dtype=jnp.float64)
            if d_arr.shape != (k,):
                raise ValueError(f"Fickian diffusivities must have shape ({k},), got {d_arr.shape}.")
        else:
            if d_arr.ndim == 0:
                d_arr = jnp.full((k, k), d_arr, dtype=jnp.float64)
            elif d_arr.ndim == 1 and d_arr.shape == (k,):
                d_arr = jnp.sqrt(jnp.outer(d_arr, d_arr))
            elif d_arr.shape != (k, k):
                raise ValueError(
                    f"Stefan-Maxwell diffusivities must have shape ({k}, {k}) or ({k},), got {d_arr.shape}."
                )
            d_arr = 0.5 * (d_arr + d_arr.T)

        d_np = np.asarray(d_arr)
        if not bool(np.all(np.isfinite(d_np))) or bool(np.any(d_np < 0.0)):
            raise ValueError("diffusivities must be finite and non-negative.")

        if molar_masses is None:
            m_arr = jnp.ones((k,), dtype=jnp.float64)
        else:
            m_arr = as_f64(assert_float64(molar_masses, name="molar_masses"))
            if m_arr.shape != (k,):
                raise ValueError(f"molar_masses must have shape ({k},), got {m_arr.shape}.")
            m_np = np.asarray(m_arr)
            if not bool(np.all(np.isfinite(m_np))) or bool(np.any(m_np <= 0.0)):
                raise ValueError("molar_masses must be finite and strictly positive.")

        self.dec = dec
        self.network = network
        self.diffusion_mode = diffusion_mode
        self.diffusivities = d_arr
        self.molar_masses = m_arr
        self.kappa_th = as_f64(_validate_nonneg(kappa_th, "kappa_th"))

    def initial_state(self, concentrations: ArrayLike, temperature: ArrayLike) -> Array:
        """Pack spatial fields ``c`` (shape ``(*dec.shape, K)``) and ``T`` (shape ``dec.shape``) into composed flat ``z``."""
        c_arr = as_f64(assert_float64(concentrations, name="concentrations"))
        t_arr = as_f64(assert_float64(temperature, name="temperature"))
        k = self.network.n_species
        if c_arr.shape != (*self.dec.shape, k):
            raise ValueError(
                f"concentrations must have shape {(*self.dec.shape, k)}, got {c_arr.shape}."
            )
        if t_arr.shape != self.dec.shape:
            raise ValueError(f"temperature must have shape {self.dec.shape}, got {t_arr.shape}.")
        _check_positive_concrete(c_arr, "concentrations")
        _check_positive_concrete(t_arr, "temperature")

        n_cells = math.prod(self.dec.shape)
        c_flat = c_arr.reshape((n_cells, k))
        t_flat = t_arr.reshape((n_cells,))
        u_flat = self.network.thermo.internal_energy(c_flat, t_flat)
        packed = jnp.concatenate([c_flat, u_flat[:, None]], axis=-1)
        return jnp.ravel(packed)

    def unpack_fields(self, z: Array) -> dict[str, Array]:
        """Unpack composed state ``z`` into ``concentrations``, ``u``, and ``temperature``."""
        k = self.network.n_species
        n_cells = math.prod(self.dec.shape)
        reshaped = z.reshape((n_cells, k + 1))
        c_grid = reshaped[:, :k].reshape((*self.dec.shape, k))
        u_grid = reshaped[:, k].reshape(self.dec.shape)
        t_grid = self.network.thermo.temperature(c_grid, u_grid)
        return {"concentrations": c_grid, "u": u_grid, "temperature": t_grid}

    def compile_composed(
        self,
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> PortGenericSystem:
        """Compile via ``compose_systems`` from per-cell ``ReactionNetwork`` systems + DEC edge ``PortCoupling``s."""
        w0_flat = np.asarray(cast(Array, self.dec.volume_weights(0)), dtype=np.float64).ravel()
        n_cells = int(w0_flat.size)
        base_cell = self.network.compile_generic(
            state_var="u",
            stochastic=stochastic,
            include_casimirs=False,
        )
        cell_systems = [
            _scale_cell_generic_system(base_cell, float(w0_flat[i])) for i in range(n_cells)
        ]

        k = self.network.n_species
        pair_i_list: list[int] = []
        pair_j_list: list[int] = []
        for i in range(k):
            for j in range(i + 1, k):
                pair_i_list.append(i)
                pair_j_list.append(j)
        pair_i = tuple(pair_i_list)
        pair_j = tuple(pair_j_list)
        n_pairs = len(pair_i)
        edge_noise = (k if self.diffusion_mode == "fickian" else n_pairs) + 1

        couplings: list[PortCoupling] = []
        for idx_a, idx_b, axis, w_edge in _enumerate_dec_edges(self.dec):
            ch = _EdgeTransportChannel(
                thermo=self.network.thermo,
                n_species=k,
                vol_a=as_f64(float(w0_flat[idx_a])),
                vol_b=as_f64(float(w0_flat[idx_b])),
                h_edge=as_f64(self.dec.spacing[axis]),
                w_edge=as_f64(w_edge),
                diffusion_mode=self.diffusion_mode,
                diffusivities=self.diffusivities,
                molar_masses=self.molar_masses,
                kappa_th=self.kappa_th,
                n_pairs=n_pairs,
                pair_i=pair_i,
                pair_j=pair_j,
                noise_dim=edge_noise if stochastic else 0,
            )
            couplings.append(PortCoupling(sys_a_idx=idx_a, sys_b_idx=idx_b, exchange_channel=ch))

        extra_casimirs: list[PotentialFn] = []
        if include_casimirs:
            moieties = self.network.conservation_laws()
            cell_vols = as_f64(w0_flat)
            for m_idx in range(moieties.shape[0]):
                extra_casimirs.append(
                    _GlobalMoietyCasimirFn(
                        weights_c=moieties[m_idx],
                        cell_vols=cell_vols,
                        n_cells=n_cells,
                        n_species=k,
                    )
                )

        return compose_systems(
            cell_systems,
            couplings,
            preserve_casimirs=False,
            extra_casimir_fns=extra_casimirs,
        )


__all__ = [
    "CahnHilliardCook",
    "DiffusionMode",
    "ReactiveTransport",
]
