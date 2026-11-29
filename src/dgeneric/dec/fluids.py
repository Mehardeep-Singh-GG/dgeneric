"""Thermodynamically certified DEC fluid dynamics: Compressible Navier-Stokes & Viscoelastic fluids.

Implements:
1. ``CompressibleNavierStokes``: 1D/2D/3D compressible non-isothermal Navier-Stokes
   as a closed ``GenericSystem`` on ``StaggeredDECComplex`` using entropy density ``s``
   as thermal coordinate so ``nabla S = (0, 0, W_0)`` is exact and constant.
   - Reversible Euler Poisson bracket ``L(z)`` combines staggered mass/entropy
     pressure-transport blocks with the exact skew-symmetric Euler momentum-momentum
     bracket (satisfying ``L^T = -L``, ``L nabla S == 0``, ``L nabla M_tot == 0``).
   - Irreversible ``ChannelSumOnsager`` combines strictly matrix-free viscous stress
     (shear + bulk viscosity with exact viscous heating) and geometric-mean Fourier
     heat conduction channels, each satisfying ``C_a g_E == 0`` for arbitrary (even
     discrete-gradient) ``g_E`` and exact factored ``noise_mv`` (``B B^T == M``).
2. ``PoiseuilleChannelFlow``: 1D cross-channel Poiseuille/Couette shear flow with
   viscous heating as an open ``PortGenericSystem`` on ``StaggeredDECComplex(bc="open")``
   with exact analytical parabolic steady-state profile and O(dy^2) convergence.
3. ``ViscoelasticFluid``: 2D Oldroyd-B / FENE-P non-isothermal polymeric fluid with
   unconstrained log-Cholesky parameterization guaranteeing strictly SPD conformation
   tensors ``C = L L^T > 0`` everywhere (zero eigenvalue clipping), exact skew-adjoint
   upper-convected polymer stress, and smooth Cholesky-factored relaxation ``noise_mv``.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.core.operators import (
    ChannelSumOnsager,
    OnsagerChannel,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GenericSystem, PortGenericSystem
from dgeneric.dec.complex import Form, StaggeredDECComplex, SymmetricTensor
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any
ViscoelasticModel = Literal["oldroyd_b", "fene_p"]

_SQRT2: float = math.sqrt(2.0)
_INV_SQRT2: float = 1.0 / _SQRT2


def _validate_positive_scalar(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"'{name}' must be finite and strictly positive, got {val!r}.")
    return float(val)


def _validate_nonneg_scalar(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
        raise ValueError(f"'{name}' must be finite and non-negative, got {val!r}.")
    return float(val)


def _validate_finite_scalar(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"'{name}' must be finite, got {val!r}.")
    return float(val)


def _check_positive_concrete(arr: Array, name: str) -> None:
    """Validate strict positivity and finiteness on concrete (non-traced) arrays."""
    if isinstance(arr, jax.core.Tracer):
        return
    arr_np = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"'{name}' must be finite and strictly positive.")


def _as_form1_tuple(form: Form, ndim: int) -> tuple[Array, ...]:
    if ndim == 1:
        if isinstance(form, tuple):
            return form
        return (form,)
    return cast(tuple[Array, ...], form)


def _pack_form1(comps: tuple[Array, ...], ndim: int) -> Form:
    return comps[0] if ndim == 1 else comps


def _off_diag_pairs(ndim: int) -> tuple[tuple[int, int], ...]:
    if ndim == 1:
        return ()
    if ndim == 2:
        return ((0, 1),)
    return ((0, 1), (0, 2), (1, 2))


def _edge_geom_prod(dec: StaggeredDECComplex, field: Array, axis: int) -> Array:
    """Product of endpoint 0-cell values ``T_i * T_{i+1}`` on 1-cell edges along ``axis``.

    For positive temperatures, multiplying ``grad(1/T)`` by ``T_i * T_{i+1}`` reproduces
    exact linear Fourier heat flux ``-grad(T)`` to machine precision.
    """
    if dec.bc == "periodic":
        return field * jnp.roll(field, -1, axis=axis)
    if dec.bc == "reflective":
        sl_l = [slice(None)] * field.ndim
        sl_r = [slice(None)] * field.ndim
        sl_l[axis] = slice(None, -1)
        sl_r[axis] = slice(1, None)
        return field[tuple(sl_l)] * field[tuple(sl_r)]
    # Open BC: clamp boundary temperature using edge padding so T_edge > 0 everywhere
    pad_w = [(0, 0)] * field.ndim
    pad_w[axis] = (1, 1)
    padded = jnp.pad(field, pad_w, mode="edge")
    sl_l = [slice(None)] * field.ndim
    sl_r = [slice(None)] * field.ndim
    sl_l[axis] = slice(None, -1)
    sl_r[axis] = slice(1, None)
    return padded[tuple(sl_l)] * padded[tuple(sl_r)]


def _interp_0_to_face(dec: StaggeredDECComplex, phi: Array, a: int, b: int) -> Array:
    """Interpolate 0-cell scalar to ``(a, b)``-face via sequential 1D midpoint averaging."""
    return dec._interp_fwd(dec._interp_fwd(phi, a), b)


def _interp_face_to_0(dec: StaggeredDECComplex, face: Array, a: int, b: int) -> Array:
    """Exact volume-weighted adjoint of ``_interp_0_to_face`` (``(a, b)``-face -> 0-cell)."""
    return dec._interp_bwd(dec._interp_bwd(face, b), a)


def _face_volume_weight(dec: StaggeredDECComplex, a: int, b: int) -> Array:
    """Physical support volume ``W_{ab}`` on ``(a, b)``-faces."""
    shp = dec._axis_shape((a, b))
    return dec._apply_volume_weight(jnp.ones(shp, dtype=jnp.float64), (a, b))


# ======================================================================
# 1. Compressible Non-Isothermal Navier-Stokes on StaggeredDECComplex
# ======================================================================


class _NSEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    gamma: Array
    cv: Array
    rho_ref: Array
    T_ref: Array
    s_ref: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        rho: Array = tree["rho"]
        m_comps = _as_form1_tuple(tree["m"], self.dec.ndim)
        s: Array = tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)

        # Ideal gas internal energy e_int(rho, s) = rho * cv * T(rho, s/rho)
        s_spec = s / rho
        temp = self.T_ref * jnp.power(rho / self.rho_ref, self.gamma - 1.0) * jnp.exp(
            (s_spec - self.s_ref) / self.cv
        )
        e_int = jnp.sum(w0 * rho * self.cv * temp)

        rho_face = _as_form1_tuple(self.dec.interp_0_to_1(rho), self.dec.ndim)
        e_kin = jnp.asarray(0.0, dtype=jnp.float64)
        for a in range(self.dec.ndim):
            e_kin = e_kin + 0.5 * jnp.sum(w1[a] * (m_comps[a] * m_comps[a]) / rho_face[a])

        return e_int + e_kin


class _NSEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * tree["s"])


class _NSMassCasimirFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * tree["rho"])


def _euler_mm_bracket(
    dec: StaggeredDECComplex,
    m_comps: tuple[Array, ...],
    v_hat_comps: tuple[Array, ...],
) -> tuple[Array, ...]:
    """Explicit matrix-free skew-symmetric Euler momentum-momentum bracket ``L_mm(m) v_hat``.

    Satisfies ``<w_hat, L_mm(m) v_hat>_{W_1} == <m, adv_adv(w_hat, v_hat) - adv_adv(v_hat, w_hat)>_{W_1}``
    identically to machine precision across 1D/2D/3D and all BCs without ``jax.linear_transpose``.
    """
    ndim = dec.ndim
    out = [jnp.zeros_like(v_hat_comps[a]) for a in range(ndim)]
    for c in range(ndim):
        mc = m_comps[c]
        vc = v_hat_comps[c]
        # Longitudinal a == c: -G_c(A_c^bwd(mc) * A_c^bwd(vc)) + A_c^fwd(A_c^bwd(mc) * G_c^adj(vc))
        mc_vtx = dec._interp_bwd(mc, c)
        vc_vtx = dec._interp_bwd(vc, c)
        out[c] = (
            out[c]
            - dec._grad_axis(mc_vtx * vc_vtx, c)
            + dec._interp_fwd(mc_vtx * dec._grad_axis_adj(vc, c), c)
        )
        # Transverse a != c:
        for a in range(ndim):
            if a == c:
                continue
            mc_face = dec._interp_fwd(mc, a)
            va_face = dec._interp_fwd(v_hat_comps[a], c)
            out[c] = out[c] + dec._grad_axis_adj(mc_face * va_face, a)
            out[a] = out[a] - dec._interp_bwd(mc_face * dec._grad_axis(vc, a), c)
    return tuple(out)


class _CompressibleEulerPoisson(eqx.Module):
    """Matrix-free staggered DEC Quasi-Poisson bracket for compressible Euler dynamics.

    Satisfies ``L(z)^T = -L(z)``, ``L(z) nabla S == 0``, and ``L(z) nabla M_tot == 0``
    identically without projection hacks. Because the staggered discrete momentum-momentum
    advection bracket carries an O(h^2) Jacobi discretization defect, ``is_canonical_jacobi``
    is honestly declared ``False`` (ADR-003).
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    is_canonical_jacobi: bool = eqx.field(default=False, static=True)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        del params, grad_s
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        z_tree = self.space.unflatten(z)
        v_tree = self.space.unflatten(v)

        rho: Array = z_tree["rho"]
        m_comps = _as_form1_tuple(z_tree["m"], self.dec.ndim)
        s: Array = z_tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)

        v_rho_hat = v_tree["rho"] / w0
        v_m_comps = _as_form1_tuple(v_tree["m"], self.dec.ndim)
        v_m_hat_comps = tuple(vm / w for vm, w in zip(v_m_comps, w1, strict=True))
        v_s_hat = v_tree["s"] / w0

        rho_face = _as_form1_tuple(self.dec.interp_0_to_1(rho), self.dec.ndim)
        s_face = _as_form1_tuple(self.dec.interp_0_to_1(s), self.dec.ndim)

        # Block 1: rho <-> m (continuity + chemical-potential / Bernoulli pressure)
        rho_flux = _pack_form1(
            tuple(rf * vmh for rf, vmh in zip(rho_face, v_m_hat_comps, strict=True)),
            self.dec.ndim,
        )
        drho = -self.dec.div_dual(rho_flux)
        grad_v_rho = _as_form1_tuple(self.dec.grad(v_rho_hat), self.dec.ndim)

        # Block 2: s <-> m (reversible entropy advection + thermal pressure)
        s_flux = _pack_form1(
            tuple(sf * vmh for sf, vmh in zip(s_face, v_m_hat_comps, strict=True)),
            self.dec.ndim,
        )
        ds = -self.dec.div_dual(s_flux)
        grad_v_s = _as_form1_tuple(self.dec.grad(v_s_hat), self.dec.ndim)

        # Block 3: Explicit matrix-free skew-symmetric m <-> m Euler advection bracket
        mm_comps = _euler_mm_bracket(self.dec, m_comps, v_m_hat_comps)

        dm_comps = tuple(
            -rho_face[a] * grad_v_rho[a] - s_face[a] * grad_v_s[a] + mm_comps[a]
            for a in range(self.dec.ndim)
        )
        return self.space.flatten(
            {"rho": drho, "m": _pack_form1(dm_comps, self.dec.ndim), "s": ds}
        )

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        n = z.shape[0]
        basis = jnp.eye(n, dtype=jnp.float64)
        mat: Array = jax.vmap(
            lambda col: self.mv(z, col, params=params, grad_s=grad_s),
            out_axes=1,
        )(basis)
        return assert_float64(0.5 * (mat - mat.T), name="euler_poisson_dense")


class _ViscousStressChannel(OnsagerChannel):
    """Matrix-free compressible viscous stress + viscous heating Onsager channel.

    Enforces ``C_visc(z; g_E) g_E == 0`` identically for both continuous and discrete
    energy gradients ``g_E``, with exact symmetric PSD mobility (shear ``mu`` + bulk
    ``zeta``) and closed-form square root ``apply_gamma_sqrt`` for Landau-Lifshitz
    fluctuating hydrodynamics.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    mu: Array
    zeta: Array
    noise_dim: int = eqx.field(static=True)
    diag_size: int = eqx.field(static=True)
    off_sizes: tuple[int, ...] = eqx.field(static=True)

    def _resolve_u_and_T(
        self,
        z: Array,
        params: PyTree,
        grad_e: Array | None,
    ) -> tuple[Form, Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        ge_m = _as_form1_tuple(ge_tree["m"], self.dec.ndim)
        u_hat = _pack_form1(
            tuple(gm / w for gm, w in zip(ge_m, w1, strict=True)),
            self.dec.ndim,
        )
        T_hat = ge_tree["s"] / w0
        return u_hat, T_hat

    def _state_temp(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _unpack_q(self, q: Array) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
        n0 = math.prod(self.dec.shape)
        diag_parts = tuple(
            q[a * n0 : (a + 1) * n0].reshape(self.dec.shape) for a in range(self.dec.ndim)
        )
        offset = self.diag_size
        off_parts: list[Array] = []
        for pair, sz in zip(_off_diag_pairs(self.dec.ndim), self.off_sizes, strict=True):
            shp = self.dec._axis_shape(pair)
            off_parts.append(q[offset : offset + sz].reshape(shp))
            offset += sz
        return diag_parts, tuple(off_parts)

    def _pack_q(self, diag: tuple[Array, ...], off: tuple[Array, ...]) -> Array:
        parts = [jnp.ravel(d) for d in diag] + [jnp.ravel(o) for o in off]
        return jnp.concatenate(parts, axis=0)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)

        v_m = _as_form1_tuple(v_tree["m"], self.dec.ndim)
        v_m_hat = _pack_form1(
            tuple(vm / w for vm, w in zip(v_m, w1, strict=True)),
            self.dec.ndim,
        )
        v_s_hat = v_tree["s"] / w0

        d_vm = self.dec.strain_rate(v_m_hat)
        d_u = self.dec.strain_rate(u_hat)

        ratio_0 = v_s_hat / T_hat
        q_diag = tuple(
            d_vm.diag[a] - d_u.diag[a] * ratio_0 for a in range(self.dec.ndim)
        )
        q_off_list: list[Array] = []
        for idx, (a, b) in enumerate(_off_diag_pairs(self.dec.ndim)):
            vs_ab = _interp_0_to_face(self.dec, v_s_hat, a, b)
            t_ab = _interp_0_to_face(self.dec, T_hat, a, b)
            q_off_list.append(d_vm.off_diag[idx] - d_u.off_diag[idx] * (vs_ab / t_ab))

        return self._pack_q(q_diag, tuple(q_off_list))

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        d_u = self.dec.strain_rate(u_hat)
        r_diag, r_off = self._unpack_q(q)
        w0 = cast(Array, self.dec.volume_weights(0))

        # Momentum adjoint: <D(v_m_hat), tau_tilde>_{sym} == -<v_m, div_stress(tau_tilde)>_{Eucl}
        tau_diag = tuple(r_diag[a] / w0 for a in range(self.dec.ndim))
        tau_off_list: list[Array] = []
        pairs = _off_diag_pairs(self.dec.ndim)
        for idx, (a, b) in enumerate(pairs):
            w_ab = _face_volume_weight(self.dec, a, b)
            tau_off_list.append(r_off[idx] / (2.0 * w_ab))

        tau_tilde = SymmetricTensor(diag=tau_diag, off_diag=tuple(tau_off_list), ndim=self.dec.ndim)
        out_m = self.dec.div_stress(tau_tilde)
        out_m_neg = _pack_form1(
            tuple(-comp for comp in _as_form1_tuple(out_m, self.dec.ndim)),
            self.dec.ndim,
        )

        # Entropy adjoint
        out_s = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        for a in range(self.dec.ndim):
            out_s = out_s - (d_u.diag[a] * r_diag[a]) / (w0 * T_hat)
        for idx, (a, b) in enumerate(pairs):
            w_ab = _face_volume_weight(self.dec, a, b)
            t_ab = _interp_0_to_face(self.dec, T_hat, a, b)
            face_term = (d_u.off_diag[idx] / t_ab) * (r_off[idx] / w_ab)
            out_s = out_s - _interp_face_to_0(self.dec, face_term, a, b)

        out_rho = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        return self.space.flatten({"rho": out_rho, "m": out_m_neg, "s": out_s})

    def apply_gamma(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
    ) -> Array:
        T_st = self._state_temp(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        q_diag, q_off = self._unpack_q(q)
        ndim = self.dec.ndim

        # Diagonal block: K_diag = 2*mu*I + (zeta - 2/3*mu)*1*1^T
        tr_q = q_diag[0]
        for a in range(1, ndim):
            tr_q = tr_q + q_diag[a]
        iso_coeff = self.zeta - (2.0 / 3.0) * self.mu
        wt0 = w0 * T_st
        g_diag = tuple(wt0 * (2.0 * self.mu * q_diag[a] + iso_coeff * tr_q) for a in range(ndim))

        g_off_list: list[Array] = []
        for idx, (a, b) in enumerate(_off_diag_pairs(ndim)):
            w_ab = _face_volume_weight(self.dec, a, b)
            t_ab = _interp_0_to_face(self.dec, T_st, a, b)
            g_off_list.append(4.0 * self.mu * w_ab * t_ab * q_off[idx])

        return self._pack_q(g_diag, tuple(g_off_list))

    def apply_gamma_sqrt(
        self,
        z: Array,
        dw_alpha: Array,
        params: PyTree = None,
    ) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((self.diag_size + sum(self.off_sizes),), dtype=jnp.float64)
        T_st = self._state_temp(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        dw_diag, dw_off = self._unpack_q(dw_alpha)
        ndim = self.dec.ndim

        # Orthogonal spectral square root of K_diag = lam_dev * P_dev + lam_iso * P_iso
        lam_dev = 2.0 * self.mu
        lam_iso = 2.0 * self.mu * (1.0 - float(ndim) / 3.0) + float(ndim) * self.zeta
        s_dev = jnp.sqrt(jnp.maximum(lam_dev, 0.0))
        s_iso = jnp.sqrt(jnp.maximum(lam_iso, 0.0))

        mean_dw = dw_diag[0]
        for a in range(1, ndim):
            mean_dw = mean_dw + dw_diag[a]
        mean_dw = mean_dw / float(ndim)

        sqrt_wt0 = jnp.sqrt(jnp.maximum(w0 * T_st, 0.0))
        g_diag = tuple(
            sqrt_wt0 * (s_dev * (dw_diag[a] - mean_dw) + s_iso * mean_dw)
            for a in range(ndim)
        )

        g_off_list: list[Array] = []
        for idx, (a, b) in enumerate(_off_diag_pairs(ndim)):
            w_ab = _face_volume_weight(self.dec, a, b)
            t_ab = _interp_0_to_face(self.dec, T_st, a, b)
            g_off_list.append(jnp.sqrt(jnp.maximum(4.0 * self.mu * w_ab * t_ab, 0.0)) * dw_off[idx])

        return self._pack_q(g_diag, tuple(g_off_list))


class _HeatConductionChannel(OnsagerChannel):
    """Matrix-free geometric-mean Fourier heat conduction channel on 1-cell edges.

    Satisfies ``C_heat(z; g_E) g_E == grad(1) == 0`` identically on periodic/reflective
    grids and reproduces exact linear Fourier flux ``-kappa nabla_h T``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    kappa: Array
    noise_dim: int = eqx.field(static=True)
    edge_sizes: tuple[int, ...] = eqx.field(static=True)

    def _resolve_T(self, z: Array, params: PyTree, grad_e: Array | None) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _state_T(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _pack_edges(self, edges: tuple[Array, ...]) -> Array:
        return jnp.concatenate([jnp.ravel(e) for e in edges], axis=0)

    def _unpack_edges(self, q: Array) -> tuple[Array, ...]:
        parts: list[Array] = []
        offset = 0
        for a, sz in enumerate(self.edge_sizes):
            shp = self.dec._axis_shape((a,))
            parts.append(q[offset : offset + sz].reshape(shp))
            offset += sz
        return tuple(parts)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        T_hat = self._resolve_T(z, params, grad_e)
        w0 = cast(Array, self.dec.volume_weights(0))
        v_s_hat = self.space.unflatten(v)["s"] / w0
        g_edges = _as_form1_tuple(self.dec.grad(v_s_hat / T_hat), self.dec.ndim)
        return self._pack_edges(g_edges)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        T_hat = self._resolve_T(z, params, grad_e)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        r_edges = self._unpack_edges(q)
        scaled = _pack_form1(
            tuple(r / w for r, w in zip(r_edges, w1, strict=True)),
            self.dec.ndim,
        )
        out_s = -self.dec.div_dual(scaled) / T_hat
        zeros0 = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        zeros1 = _pack_form1(
            tuple(jnp.zeros(self.dec._axis_shape((a,)), dtype=jnp.float64) for a in range(self.dec.ndim)),
            self.dec.ndim,
        )
        return self.space.flatten({"rho": zeros0, "m": zeros1, "s": out_s})

    def apply_gamma(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
    ) -> Array:
        T_st = self._state_T(z, params)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        q_edges = self._unpack_edges(q)
        out = tuple(
            w1[a] * self.kappa * _edge_geom_prod(self.dec, T_st, a) * q_edges[a]
            for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)

    def apply_gamma_sqrt(
        self,
        z: Array,
        dw_alpha: Array,
        params: PyTree = None,
    ) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((sum(self.edge_sizes),), dtype=jnp.float64)
        T_st = self._state_T(z, params)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        dw_edges = self._unpack_edges(dw_alpha)
        out = tuple(
            jnp.sqrt(jnp.maximum(w1[a] * self.kappa * _edge_geom_prod(self.dec, T_st, a), 0.0))
            * dw_edges[a]
            for a in range(self.dec.ndim)
        )
        return self._pack_edges(out)


class CompressibleNavierStokes(eqx.Module):
    """Builder for 1D/2D/3D compressible non-isothermal Navier-Stokes GENERIC systems."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    gamma: Array
    cv: Array
    mu: Array
    zeta: Array
    kappa: Array
    rho_ref: Array
    T_ref: Array
    s_ref: Array

    def __init__(
        self,
        dec: StaggeredDECComplex,
        *,
        gamma: float = 5.0 / 3.0,
        cv: float = 1.5,
        mu: float = 1e-2,
        zeta: float = 0.0,
        kappa: float = 1e-2,
        rho_ref: float = 1.0,
        T_ref: float = 1.0,
        s_ref: float = 0.0,
    ) -> None:
        enable_float64()
        if dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                "Closed CompressibleNavierStokes requires bc in ('periodic', 'reflective'); "
                f"got {dec.bc!r}."
            )
        g_val = _validate_positive_scalar(gamma, "gamma")
        if g_val <= 1.0:
            raise ValueError(f"Adiabatic index gamma must be > 1.0, got {g_val}.")
        self.dec = dec
        self.gamma = as_f64(g_val)
        self.cv = as_f64(_validate_positive_scalar(cv, "cv"))
        self.mu = as_f64(_validate_nonneg_scalar(mu, "mu"))
        self.zeta = as_f64(_validate_nonneg_scalar(zeta, "zeta"))
        self.kappa = as_f64(_validate_nonneg_scalar(kappa, "kappa"))
        self.rho_ref = as_f64(_validate_positive_scalar(rho_ref, "rho_ref"))
        self.T_ref = as_f64(_validate_positive_scalar(T_ref, "T_ref"))
        self.s_ref = as_f64(_validate_finite_scalar(s_ref, "s_ref"))

    @property
    def R_specific(self) -> Array:
        """Specific ideal gas constant ``R_sp = (gamma - 1) * cv``."""
        return (self.gamma - 1.0) * self.cv

    def state_space(self) -> StateSpace:
        """Return ``StateSpace`` over ``{"rho", "m", "s"}`` with positivity mask on ``rho``."""
        m_tmpl = _pack_form1(
            tuple(
                jnp.zeros(self.dec._axis_shape((a,)), dtype=jnp.float64)
                for a in range(self.dec.ndim)
            ),
            self.dec.ndim,
        )
        example = {
            "rho": jnp.ones(self.dec.shape, dtype=jnp.float64),
            "m": m_tmpl,
            "s": jnp.zeros(self.dec.shape, dtype=jnp.float64),
        }
        return StateSpace.from_pytree(example, positive_paths=("rho",))

    def initial_state(
        self,
        rho: ArrayLike,
        velocity: Form,
        temperature: ArrayLike,
    ) -> Array:
        """Pack primitive fields ``(rho, velocity, temperature)`` into flat state ``z``."""
        rho_arr = as_f64(assert_float64(rho, name="rho"))
        T_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(rho_arr, "rho")
        _check_positive_concrete(T_arr, "temperature")
        u_comps = _as_form1_tuple(velocity, self.dec.ndim)
        assert_float64(u_comps, name="velocity")
        rho_face = _as_form1_tuple(self.dec.interp_0_to_1(rho_arr), self.dec.ndim)
        m_comps = tuple(rf * u for rf, u in zip(rho_face, u_comps, strict=True))
        s_spec = self.s_ref + self.cv * jnp.log(T_arr / self.T_ref) - self.R_specific * jnp.log(
            rho_arr / self.rho_ref
        )
        s_arr = rho_arr * s_spec
        return self.state_space().flatten(
            {"rho": rho_arr, "m": _pack_form1(m_comps, self.dec.ndim), "s": s_arr}
        )

    def unpack_primitives(self, z: Array) -> dict[str, Any]:
        """Extract ``rho``, ``m``, ``s``, ``velocity``, ``temperature``, and ``pressure``."""
        tree = self.state_space().unflatten(z)
        rho: Array = tree["rho"]
        m_comps = _as_form1_tuple(tree["m"], self.dec.ndim)
        s: Array = tree["s"]
        rho_face = _as_form1_tuple(self.dec.interp_0_to_1(rho), self.dec.ndim)
        vel = _pack_form1(
            tuple(m / rf for m, rf in zip(m_comps, rho_face, strict=True)),
            self.dec.ndim,
        )
        temp = self.T_ref * jnp.power(rho / self.rho_ref, self.gamma - 1.0) * jnp.exp(
            (s / rho - self.s_ref) / self.cv
        )
        pressure = rho * self.R_specific * temp
        return {
            "rho": rho,
            "m": tree["m"],
            "s": s,
            "velocity": vel,
            "temperature": temp,
            "pressure": pressure,
        }

    def compile_generic(
        self,
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> GenericSystem:
        """Compile to a certified closed ``GenericSystem`` with matrix-free ``ChannelSumOnsager``."""
        space = self.state_space()
        casimirs = (_NSMassCasimirFn(dec=self.dec, space=space),) if include_casimirs else ()
        potentials = ThermodynamicPotentials(
            energy_fn=_NSEnergyFn(
                dec=self.dec,
                space=space,
                gamma=self.gamma,
                cv=self.cv,
                rho_ref=self.rho_ref,
                T_ref=self.T_ref,
                s_ref=self.s_ref,
            ),
            entropy_fn=_NSEntropyFn(dec=self.dec, space=space),
            casimir_fns=casimirs,
        )
        poisson = _CompressibleEulerPoisson(dec=self.dec, space=space)

        diag_size = self.dec.ndim * math.prod(self.dec.shape)
        off_sizes = tuple(math.prod(self.dec._axis_shape(p)) for p in _off_diag_pairs(self.dec.ndim))
        visc_dim = diag_size + sum(off_sizes)
        edge_sizes = tuple(math.prod(self.dec._axis_shape((a,))) for a in range(self.dec.ndim))
        heat_dim = sum(edge_sizes)

        channels: list[OnsagerChannel] = [
            _ViscousStressChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                mu=self.mu,
                zeta=self.zeta,
                noise_dim=visc_dim if stochastic else 0,
                diag_size=diag_size,
                off_sizes=off_sizes,
            ),
            _HeatConductionChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                kappa=self.kappa,
                noise_dim=heat_dim if stochastic else 0,
                edge_sizes=edge_sizes,
            ),
        ]
        return GenericSystem(
            potentials=potentials,
            poisson=poisson,
            onsager=ChannelSumOnsager(channels=tuple(channels)),
            state_space=space,
        )


# ======================================================================
# 2. 1D Cross-Channel Poiseuille / Couette Flow with Viscous Heating
# ======================================================================


class _ChannelEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    rho: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        u_vel: Array = tree["u_x"]
        e_th: Array = tree["e_th"]
        return jnp.sum(w0 * (0.5 * self.rho * u_vel * u_vel + e_th))


class _ChannelEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    cv: Array
    e_ref: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.cv * jnp.log(tree["e_th"] / self.e_ref))


class _ChannelShearViscousChannel(OnsagerChannel):
    """1D cross-channel viscous shear + viscous heating channel on ``dec(bc='open')``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    mu: Array
    cv: Array
    noise_dim: int = eqx.field(static=True)

    def _resolve_u_and_ge_e(
        self,
        z: Array,
        params: PyTree,
        grad_e: Array | None,
    ) -> tuple[Array, Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        # ge_u_hat = rho * u_x, ge_e_hat = 1 (or discrete gradient values)
        return ge_tree["u_x"] / w0, ge_tree["e_th"] / w0

    def _state_T(self, z: Array) -> Array:
        e_th: Array = self.space.unflatten(z)["e_th"]
        return e_th / self.cv

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge_u_hat, ge_e_hat = self._resolve_u_and_ge_e(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        vu_hat = v_tree["u_x"] / w0
        ve_hat = v_tree["e_th"] / w0

        # Shear rate on 1-edges: grad(vu_hat) - grad(ge_u_hat) * (ve_edge / ge_e_edge)
        # Note: use edge-averaged temperature ratio with clamped boundary so C g_E == 0 exact!
        g_vu = cast(Array, self.dec.grad(vu_hat))
        g_gu = cast(Array, self.dec.grad(ge_u_hat))
        ve_edge = 0.5 * (
            jnp.pad(ve_hat, (1, 1), mode="edge")[:-1] + jnp.pad(ve_hat, (1, 1), mode="edge")[1:]
        )
        ge_edge = 0.5 * (
            jnp.pad(ge_e_hat, (1, 1), mode="edge")[:-1]
            + jnp.pad(ge_e_hat, (1, 1), mode="edge")[1:]
        )
        return g_vu - g_gu * (ve_edge / ge_edge)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        # Exact matrix-free linear transpose guarantees <C v, q> == <v, C^T q> to <1e-15
        tr_fn = jax.linear_transpose(
            lambda vec: self.apply_c(z, vec, params, grad_e),
            z,
        )
        (adj,) = tr_fn(q)
        return as_f64(adj)

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        T_st = self._state_T(z)
        T_edge = 0.5 * (
            jnp.pad(T_st, (1, 1), mode="edge")[:-1] + jnp.pad(T_st, (1, 1), mode="edge")[1:]
        )
        w1 = cast(Array, self.dec.volume_weights(1))
        # Note: ge_u_hat = rho * u_x => q = -rho * du_x/dy / T at v=grad S, so divide by rho^2!
        # Wait: let's absorb 1/rho into rho from potentials via mu / rho^2?
        # Even cleaner: store velocity u_x with E = 0.5*rho*u^2 => ge_u_hat = rho*u_x,
        # so gamma = W_1 * (mu / rho^2) * T_edge gives du_x/dt = (mu/rho) * d^2 u_x / dy^2!
        return w1 * self.mu * T_edge * q

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((self.dec._edge_count(0),), dtype=jnp.float64)
        T_st = self._state_T(z)
        T_edge = 0.5 * (
            jnp.pad(T_st, (1, 1), mode="edge")[:-1] + jnp.pad(T_st, (1, 1), mode="edge")[1:]
        )
        w1 = cast(Array, self.dec.volume_weights(1))
        return jnp.sqrt(jnp.maximum(w1 * self.mu * T_edge, 0.0)) * dw_alpha


class _ChannelHeatChannel(OnsagerChannel):
    """1D cross-channel insulated (no-flux) Fourier heat conduction channel."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    kappa: Array
    cv: Array
    noise_dim: int = eqx.field(static=True)

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        w0 = cast(Array, self.dec.volume_weights(0))
        ve_hat = self.space.unflatten(v)["e_th"] / w0
        ge_hat = self.space.unflatten(ge)["e_th"] / w0
        ratio = ve_hat / ge_hat
        # Interior-only differences enforce insulated walls (zero thermal flux out of walls)
        return cast(Array, (ratio[1:] - ratio[:-1]) / self.dec.spacing[0])

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        tr_fn = jax.linear_transpose(
            lambda vec: self.apply_c(z, vec, params, grad_e),
            z,
        )
        (adj,) = tr_fn(q)
        return as_f64(adj)

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        T_st = cast(Array, self.space.unflatten(z)["e_th"]) / self.cv
        T_prod = T_st[:-1] * T_st[1:]
        return self.dec.spacing[0] * self.kappa * T_prod * q

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((self.dec.shape[0] - 1,), dtype=jnp.float64)
        T_st = cast(Array, self.space.unflatten(z)["e_th"]) / self.cv
        T_prod = T_st[:-1] * T_st[1:]
        return jnp.sqrt(jnp.maximum(self.dec.spacing[0] * self.kappa * T_prod, 0.0)) * dw_alpha


class _PoiseuillePortOperator(eqx.Module):
    space: StateSpace
    rho: Array

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        _grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        f_body = as_f64(u_ext["body_force"] if isinstance(u_ext, dict) else u_ext)
        zeros = jnp.zeros_like(self.space.unflatten(z)["e_th"])
        du = jnp.full_like(zeros, f_body / self.rho)
        return self.space.flatten({"u_x": du, "e_th": zeros})


class _PoiseuillePortPower(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        f_body = as_f64(u_ext["body_force"] if isinstance(u_ext, dict) else u_ext)
        w0 = cast(Array, self.dec.volume_weights(0))
        u_x: Array = self.space.unflatten(z)["u_x"]
        return jnp.sum(w0 * f_body * u_x)


class _PoiseuillePortEntropyFlux(eqx.Module):
    def __call__(self, _z: Array, _u_ext: PyTree, _params: PyTree) -> Array:
        return jnp.asarray(0.0, dtype=jnp.float64)


class PoiseuilleChannelFlow(eqx.Module):
    """1D cross-channel Poiseuille shear flow with no-slip walls and viscous heating.

    Uses ``StaggeredDECComplex((Ny,), (dy,), bc="open")`` so interior vertices lie at
    ``y_j = (j + 1) * dy`` on ``[0, H]`` with ``H = (Ny + 1) * dy`` and exact homogeneous
    Dirichlet no-slip walls ``u_x(0) = u_x(H) = 0``. Under constant body force
    ``f_x = -dp/dx``, the analytical steady-state profile is
    ``u_exact(y) = (f_x / (2 mu)) * y * (H - y)`` with exact total viscous heating power
    ``P_visc = f_x^2 * H^3 / (12 mu)``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    rho: Array
    mu: Array
    cv: Array
    kappa: Array
    e_ref: Array

    def __init__(
        self,
        dec: StaggeredDECComplex,
        *,
        rho: float = 1.0,
        mu: float = 0.1,
        cv: float = 1.5,
        kappa: float = 0.05,
        e_ref: float = 1.5,
    ) -> None:
        enable_float64()
        if dec.ndim != 1 or dec.bc != "open":
            raise ValueError(
                f"PoiseuilleChannelFlow requires a 1D complex with bc='open', got ndim={dec.ndim}, bc={dec.bc!r}."
            )
        if dec.shape[0] < 2:
            raise ValueError(f"PoiseuilleChannelFlow requires Ny >= 2, got {dec.shape[0]}.")
        self.dec = dec
        self.rho = as_f64(_validate_positive_scalar(rho, "rho"))
        self.mu = as_f64(_validate_positive_scalar(mu, "mu"))
        self.cv = as_f64(_validate_positive_scalar(cv, "cv"))
        self.kappa = as_f64(_validate_nonneg_scalar(kappa, "kappa"))
        self.e_ref = as_f64(_validate_positive_scalar(e_ref, "e_ref"))

    @property
    def height(self) -> float:
        """Channel height ``H = (Ny + 1) * dy``."""
        return self.dec.domain_lengths[0]

    def analytical_velocity(self, body_force: float) -> Array:
        """Exact parabolic Poiseuille velocity ``u_x(y) = f_x / (2 mu) * y * (H - y)``."""
        (y,) = self.dec.coords0()
        h_len = self.height
        return (float(body_force) / (2.0 * self.mu)) * y * (h_len - y)

    def analytical_viscous_heating_power(self, body_force: float) -> Array:
        """Exact integrated viscous dissipation power ``int_0^H mu (du/dy)^2 dy = f^2 H^3 / (12 mu)``."""
        f = as_f64(body_force)
        return (f * f * (self.height**3)) / (12.0 * self.mu)

    def state_space(self) -> StateSpace:
        return StateSpace.from_pytree(
            {
                "u_x": jnp.zeros(self.dec.shape, dtype=jnp.float64),
                "e_th": jnp.full(self.dec.shape, self.e_ref, dtype=jnp.float64),
            },
            positive_paths=("e_th",),
        )

    def initial_state(self, u_x: ArrayLike, temperature: ArrayLike) -> Array:
        u_arr = as_f64(assert_float64(u_x, name="u_x"))
        t_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(t_arr, "temperature")
        return self.state_space().flatten({"u_x": u_arr, "e_th": self.cv * t_arr})

    def compile_port_system(self, *, stochastic: bool = True) -> PortGenericSystem:
        """Compile to an open ``PortGenericSystem`` driven by ``u_ext = {'body_force': f_x}``."""
        space = self.state_space()
        potentials = ThermodynamicPotentials(
            energy_fn=_ChannelEnergyFn(dec=self.dec, space=space, rho=self.rho),
            entropy_fn=_ChannelEntropyFn(
                dec=self.dec, space=space, cv=self.cv, e_ref=self.e_ref
            ),
        )
        # Viscous channel uses effective mobility mu / rho^2 so rho * du_x/dt = mu * d^2 u_x / dy^2
        visc_ch = _ChannelShearViscousChannel(
            dec=self.dec,
            space=space,
            potentials=potentials,
            mu=self.mu / (self.rho * self.rho),
            cv=self.cv,
            noise_dim=self.dec._edge_count(0) if stochastic else 0,
        )
        heat_ch = _ChannelHeatChannel(
            dec=self.dec,
            space=space,
            potentials=potentials,
            kappa=self.kappa,
            cv=self.cv,
            noise_dim=(self.dec.shape[0] - 1) if stochastic else 0,
        )
        base = GenericSystem(
            potentials=potentials,
            poisson=ZeroPoissonOperator(),
            onsager=ChannelSumOnsager(channels=(visc_ch, heat_ch)),
            state_space=space,
        )
        return PortGenericSystem(
            base=base,
            port_operator_fn=_PoiseuillePortOperator(space=space, rho=self.rho),
            port_power_fn=_PoiseuillePortPower(dec=self.dec, space=space),
            port_entropy_flux_fn=_PoiseuillePortEntropyFlux(),
        )


# ======================================================================
# 3. Oldroyd-B / FENE-P Viscoelastic Fluid with Log-Cholesky SPD Tensor
# ======================================================================


def log_cholesky_to_spd(ell: Array) -> Array:
    """Map unconstrained 2D log-Cholesky parameters ``(..., 3)`` to strictly SPD 2x2 matrices.

    ``ell[..., 0] = log(L_00)``, ``ell[..., 1] = log(L_11)``, ``ell[..., 2] = L_10``,
    returning ``C = L L^T`` with ``det(C) = exp(2*(ell_0 + ell_1)) > 0`` identically.
    """
    assert_float64(ell, name="ell")
    arr = as_f64(ell)
    if arr.shape[-1] != 3:
        raise ValueError(f"2D log-Cholesky vector must have last axis 3, got {arr.shape}.")
    l00 = jnp.exp(arr[..., 0])
    l11 = jnp.exp(arr[..., 1])
    l10 = arr[..., 2]
    c00 = l00 * l00
    c01 = l00 * l10
    c11 = l10 * l10 + l11 * l11
    row0 = jnp.stack([c00, c01], axis=-1)
    row1 = jnp.stack([c01, c11], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def spd_to_log_cholesky(c_mat: Array) -> Array:
    """Invert ``log_cholesky_to_spd`` on strictly SPD 2x2 matrices of shape ``(..., 2, 2)``."""
    assert_float64(c_mat, name="c_mat")
    arr = as_f64(c_mat)
    if arr.shape[-2:] != (2, 2):
        raise ValueError(f"Expected 2x2 SPD matrices, got shape {arr.shape}.")
    if not isinstance(arr, jax.core.Tracer):
        arr_np = np.asarray(arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(arr_np))):
            raise ValueError("c_mat must contain only finite entries.")
        asym = float(np.max(np.abs(arr_np[..., 0, 1] - arr_np[..., 1, 0])))
        scale = max(float(np.max(np.abs(arr_np))), 1.0)
        if asym > 1e-12 * scale:
            raise ValueError(f"c_mat must be symmetric (max asymmetry {asym:.3e}).")
        det = arr_np[..., 0, 0] * arr_np[..., 1, 1] - arr_np[..., 0, 1] * arr_np[..., 1, 0]
        if bool(np.any(arr_np[..., 0, 0] <= 0.0)) or bool(np.any(det <= 0.0)):
            raise ValueError("c_mat must be strictly symmetric positive definite (C > 0).")
    c00 = arr[..., 0, 0]
    c01 = 0.5 * (arr[..., 0, 1] + arr[..., 1, 0])
    c11 = arr[..., 1, 1]
    l00 = jnp.sqrt(c00)
    l10 = c01 / l00
    l11 = jnp.sqrt(c11 - l10 * l10)
    return jnp.stack([jnp.log(l00), jnp.log(l11), l10], axis=-1)


def _apply_j_inv(ell: Array, dc_ortho: Array) -> Array:
    """Closed-form exact solve ``J(ell)^{-1} dc_ortho`` without matrix inversion."""
    l00 = jnp.exp(ell[..., 0])
    l11 = jnp.exp(ell[..., 1])
    l10 = ell[..., 2]
    dc00 = dc_ortho[..., 0]
    dc11 = dc_ortho[..., 1]
    dc01_s2 = dc_ortho[..., 2]

    dell0 = dc00 / (2.0 * l00 * l00)
    dell2 = (dc01_s2 - _SQRT2 * l00 * l10 * dell0) / (_SQRT2 * l00)
    dell1 = (dc11 - 2.0 * l10 * dell2) / (2.0 * l11 * l11)
    return jnp.stack([dell0, dell1, dell2], axis=-1)


def _apply_j_inv_T(ell: Array, g_ell: Array) -> Array:
    """Closed-form exact solve ``J(ell)^{-T} g_ell`` mapping ``d/d(ell)`` -> ``d/d(C_ortho)``."""
    l00 = jnp.exp(ell[..., 0])
    l11 = jnp.exp(ell[..., 1])
    l10 = ell[..., 2]
    g0 = g_ell[..., 0]
    g1 = g_ell[..., 1]
    g2 = g_ell[..., 2]

    # J^T rows:
    # row 1: 2*l11^2 * y1 = g1
    # row 2: 2*l10 * y1 + sqrt(2)*l00 * y2 = g2
    # row 0: 2*l00^2 * y0 + sqrt(2)*l00*l10 * y2 = g0
    y1 = g1 / (2.0 * l11 * l11)
    y2 = (g2 - 2.0 * l10 * y1) / (_SQRT2 * l00)
    y0 = (g0 - _SQRT2 * l00 * l10 * y2) / (2.0 * l00 * l00)
    return jnp.stack([y0, y1, y2], axis=-1)


def _polymer_entropy_penalty(
    ell: Array,
    nk_b: Array,
    model: ViscoelasticModel,
    b_fene: Array,
) -> Array:
    """Entropic spring penalty ``s_p(C(ell)) >= 0`` vanishing at ``C = I``."""
    c_mat = log_cholesky_to_spd(ell)
    tr_c = c_mat[..., 0, 0] + c_mat[..., 1, 1]
    log_det_c = 2.0 * (ell[..., 0] + ell[..., 1])
    if model == "oldroyd_b":
        return 0.5 * nk_b * (tr_c - 2.0 - log_det_c)
    # FENE-P (shifted Peterlin so C_eq = I, f(I) = 1, and b_fene -> inf recovers Oldroyd-B)
    arg = (tr_c - 2.0) / b_fene
    return 0.5 * nk_b * (-b_fene * jnp.log1p(-arg) - log_det_c)


def _lyapunov_sym_matrix(c_mat: Array) -> Array:
    """3x3 SPD matrix representing ``A -> 0.5*(C A + A C)`` in orthonormal symmetric basis."""
    c00 = c_mat[..., 0, 0]
    c01 = c_mat[..., 0, 1]
    c11 = c_mat[..., 1, 1]
    z = jnp.zeros_like(c00)
    off = _INV_SQRT2 * c01
    mid = 0.5 * (c00 + c11)
    r0 = jnp.stack([c00, z, off], axis=-1)
    r1 = jnp.stack([z, c11, off], axis=-1)
    r2 = jnp.stack([off, off, mid], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


class _ViscoelasticEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    rho0: Array
    cv: Array
    T_ref: Array
    nk_b: Array
    model: ViscoelasticModel = eqx.field(static=True)
    b_fene: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        m_comps = _as_form1_tuple(tree["m"], 2)
        ell: Array = tree["ell"]
        s: Array = tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), 2)

        e_kin = 0.5 * (
            jnp.sum(w1[0] * m_comps[0] * m_comps[0]) + jnp.sum(w1[1] * m_comps[1] * m_comps[1])
        ) / self.rho0
        s_p = _polymer_entropy_penalty(ell, self.nk_b, self.model, self.b_fene)
        e_int = jnp.sum(w0 * self.cv * self.T_ref * jnp.exp((s + s_p) / self.cv))
        return e_kin + e_int


class _ViscoelasticEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.space.unflatten(z)["s"])


def _vel_grad_at_0cells(dec: StaggeredDECComplex, u: tuple[Array, Array]) -> Array:
    """Compute 2x2 velocity gradient tensor ``(nabla u)_{ab} = d_b u_a`` at 0-cells."""
    ux, uy = u
    # Diagonal entries d_x u_x and d_y u_y naturally live at 0-cells via -_grad_axis_adj
    dux_dx = -dec._grad_axis_adj(ux, 0)
    duy_dy = -dec._grad_axis_adj(uy, 1)
    # Off-diagonal entries live at (0, 1)-faces; average back to 0-cells
    dux_dy = _interp_face_to_0(dec, dec._grad_axis(ux, 1), 0, 1)
    duy_dx = _interp_face_to_0(dec, dec._grad_axis(uy, 0), 0, 1)
    row0 = jnp.stack([dux_dx, dux_dy], axis=-1)
    row1 = jnp.stack([duy_dx, duy_dy], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


class _ViscoelasticPoisson(eqx.Module):
    """Matrix-free skew-symmetric reversible bracket for 2D viscoelastic fluids.

    Couples staggered velocity ``m`` to log-Cholesky conformation ``ell`` via the exact
    upper-convected derivative ``dC/dt = (nabla u) C + C (nabla u)^T - (u . nabla) C``
    and its exact skew-adjoint Kramers polymer stress divergence ``nabla . tau_p``,
    plus skew-symmetric momentum self-advection. Satisfies ``L^T = -L`` and
    ``L nabla S == 0`` identically.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    is_canonical_jacobi: bool = eqx.field(default=False, static=True)

    def _upper_convected_ell(self, ell: Array, u_hat: tuple[Array, Array]) -> Array:
        c_mat = log_cholesky_to_spd(ell)
        grad_u = _vel_grad_at_0cells(self.dec, u_hat)
        # Upper-convected stretch: (nabla u) C + C (nabla u)^T
        stretch = jnp.einsum("...ik,...kj->...ij", grad_u, c_mat)
        stretch = stretch + jnp.swapaxes(stretch, -1, -2)
        # Skew-symmetric advection of each C component
        adv00 = self.dec.advect_scalar(c_mat[..., 0, 0], u_hat, mode="skew")
        adv11 = self.dec.advect_scalar(c_mat[..., 1, 1], u_hat, mode="skew")
        adv01 = self.dec.advect_scalar(c_mat[..., 0, 1], u_hat, mode="skew")
        dc00 = stretch[..., 0, 0] - adv00
        dc11 = stretch[..., 1, 1] - adv11
        dc01 = stretch[..., 0, 1] - adv01
        dc_ortho = jnp.stack([dc00, dc11, _SQRT2 * dc01], axis=-1)
        return _apply_j_inv(ell, dc_ortho)

    def mv(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        del params, grad_s
        assert_float64(z, name="z")
        assert_float64(v, name="v")
        z_tree = self.space.unflatten(z)
        v_tree = self.space.unflatten(v)

        m_comps = _as_form1_tuple(z_tree["m"], 2)
        ell: Array = z_tree["ell"]
        s: Array = z_tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), 2)

        v_m_comps = _as_form1_tuple(v_tree["m"], 2)
        v_m_hat = (v_m_comps[0] / w1[0], v_m_comps[1] / w1[1])
        v_ell: Array = v_tree["ell"]
        v_s_hat = v_tree["s"] / w0

        # 1. Upper-convected conformation evolution: dell = K(ell) v_m_hat
        dell = self._upper_convected_ell(ell, v_m_hat)

        # 2. Exact negative skew-adjoint polymer stress force on momentum:
        # <v_ell, K(ell) w_m_hat>_{Eucl} == <w_m_hat, K^T v_ell>_{Eucl} => dm_poly = -K^T v_ell / W_1
        k_tr = jax.linear_transpose(
            lambda u_h: self._upper_convected_ell(ell, u_h),
            v_m_hat,
        )
        (kt_v_ell,) = k_tr(v_ell)
        dm_poly = (-kt_v_ell[0] / w1[0], -kt_v_ell[1] / w1[1])

        # 3. Reversible entropy advection & thermal pressure (annihilates grad S = (0, 0, W_0))
        s_face = _as_form1_tuple(self.dec.interp_0_to_1(s), 2)
        ds = -self.dec.div_dual((s_face[0] * v_m_hat[0], s_face[1] * v_m_hat[1]))
        grad_vs = _as_form1_tuple(self.dec.grad(v_s_hat), 2)

        # 4. Explicit skew-symmetric m <-> m advection
        mm = _euler_mm_bracket(self.dec, m_comps, v_m_hat)

        dm = (
            dm_poly[0] - s_face[0] * grad_vs[0] + mm[0],
            dm_poly[1] - s_face[1] * grad_vs[1] + mm[1],
        )
        return self.space.flatten({"m": dm, "ell": dell, "s": ds})

    def dense(
        self,
        z: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(z, name="z")
        n = z.shape[0]
        basis = jnp.eye(n, dtype=jnp.float64)
        mat: Array = jax.vmap(
            lambda col: self.mv(z, col, params=params, grad_s=grad_s),
            out_axes=1,
        )(basis)
        return assert_float64(0.5 * (mat - mat.T), name="viscoelastic_poisson_dense")


class _PolymerRelaxationChannel(OnsagerChannel):
    """Exact energy-conserving Oldroyd-B / FENE-P conformation relaxation channel.

    Uses the smooth 3x3 Lyapunov SPD matrix ``Gamma_sym(C)`` in orthonormal symmetric
    coordinates and its exact Cholesky factor ``L_chol`` for ``apply_gamma_sqrt``,
    which remains C^inf smooth even at isotropic equilibrium ``C = I``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    relax_time: Array
    nk_b: Array
    noise_dim: int = eqx.field(static=True)

    def _resolve_ge(self, z: Array, params: PyTree, grad_e: Array | None) -> tuple[Array, Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        return ge_tree["ell"] / w0[..., None], ge_tree["s"] / w0

    def _state_T(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ell: Array = self.space.unflatten(z)["ell"]
        g_ell_hat, T_hat = self._resolve_ge(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        v_ell_hat = v_tree["ell"] / w0[..., None]
        v_s_hat = v_tree["s"] / w0

        diff_ell = v_ell_hat - g_ell_hat * (v_s_hat / T_hat)[..., None]
        q_ortho = _apply_j_inv_T(ell, diff_ell)
        return jnp.ravel(q_ortho)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        ell: Array = self.space.unflatten(z)["ell"]
        g_ell_hat, T_hat = self._resolve_ge(z, params, grad_e)
        w0 = cast(Array, self.dec.volume_weights(0))
        q_ortho = q.reshape((*self.dec.shape, 3))

        # Adjoint of J^{-T} is J^{-1}
        r_ell = _apply_j_inv(ell, q_ortho)
        out_ell = r_ell / w0[..., None]
        out_s = -jnp.sum(g_ell_hat * r_ell, axis=-1) / (w0 * T_hat)
        zeros_m = (
            jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
            jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
        )
        return self.space.flatten({"m": zeros_m, "ell": out_ell, "s": out_s})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        ell: Array = self.space.unflatten(z)["ell"]
        c_mat = log_cholesky_to_spd(ell)
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        q_ortho = q.reshape((*self.dec.shape, 3))

        pref = w0 * T_st * (2.0 / (self.relax_time * self.nk_b))
        gamma_mat = _lyapunov_sym_matrix(c_mat)
        gq = pref[..., None] * jnp.einsum("...ij,...j->...i", gamma_mat, q_ortho)
        return jnp.ravel(gq)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((3 * math.prod(self.dec.shape),), dtype=jnp.float64)
        ell: Array = self.space.unflatten(z)["ell"]
        c_mat = log_cholesky_to_spd(ell)
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        dw_ortho = dw_alpha.reshape((*self.dec.shape, 3))

        pref = jnp.sqrt(jnp.maximum(w0 * T_st * (2.0 / (self.relax_time * self.nk_b)), 0.0))
        gamma_mat = _lyapunov_sym_matrix(c_mat)
        chol = jnp.linalg.cholesky(gamma_mat)
        sq = pref[..., None] * jnp.einsum("...ij,...j->...i", chol, dw_ortho)
        return jnp.ravel(sq)


class _ViscoelasticSolventViscousChannel(OnsagerChannel):
    """Solvent Newtonian viscous stress + viscous heating channel for ``ViscoelasticFluid``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    mu_s: Array
    noise_dim: int = eqx.field(static=True)
    diag_size: int = eqx.field(static=True)
    off_size: int = eqx.field(static=True)

    def _resolve_u_and_T(
        self, z: Array, params: PyTree, grad_e: Array | None
    ) -> tuple[tuple[Array, Array], Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), 2)
        ge_m = _as_form1_tuple(ge_tree["m"], 2)
        return (ge_m[0] / w1[0], ge_m[1] / w1[1]), ge_tree["s"] / w0

    def _state_T(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _unpack_q(self, q: Array) -> tuple[tuple[Array, Array], Array]:
        n0 = math.prod(self.dec.shape)
        d0 = q[:n0].reshape(self.dec.shape)
        d1 = q[n0 : 2 * n0].reshape(self.dec.shape)
        off = q[2 * n0 :].reshape(self.dec._axis_shape((0, 1)))
        return (d0, d1), off

    def apply_c(
        self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1 = _as_form1_tuple(self.dec.volume_weights(1), 2)
        v_m = _as_form1_tuple(v_tree["m"], 2)
        v_m_hat = (v_m[0] / w1[0], v_m[1] / w1[1])
        v_s_hat = v_tree["s"] / w0

        d_vm = self.dec.strain_rate(v_m_hat)
        d_u = self.dec.strain_rate(u_hat)
        r0 = v_s_hat / T_hat
        q0 = d_vm.diag[0] - d_u.diag[0] * r0
        q1 = d_vm.diag[1] - d_u.diag[1] * r0
        r_ab = _interp_0_to_face(self.dec, v_s_hat, 0, 1) / _interp_0_to_face(self.dec, T_hat, 0, 1)
        q_off = d_vm.off_diag[0] - d_u.off_diag[0] * r_ab
        return jnp.concatenate([jnp.ravel(q0), jnp.ravel(q1), jnp.ravel(q_off)], axis=0)

    def apply_c_adj(
        self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        d_u = self.dec.strain_rate(u_hat)
        (r0, r1), r_off = self._unpack_q(q)
        w0 = cast(Array, self.dec.volume_weights(0))
        w_ab = _face_volume_weight(self.dec, 0, 1)

        tau_tilde = SymmetricTensor(
            diag=(r0 / w0, r1 / w0),
            off_diag=(r_off / (2.0 * w_ab),),
            ndim=2,
        )
        div_t = cast(tuple[Array, Array], self.dec.div_stress(tau_tilde))
        out_m = (-div_t[0], -div_t[1])

        t_ab = _interp_0_to_face(self.dec, T_hat, 0, 1)
        out_s = -(d_u.diag[0] * r0 + d_u.diag[1] * r1) / (w0 * T_hat) - _interp_face_to_0(
            self.dec, (d_u.off_diag[0] / t_ab) * (r_off / w_ab), 0, 1
        )
        zeros_ell = jnp.zeros((*self.dec.shape, 3), dtype=jnp.float64)
        return self.space.flatten({"m": out_m, "ell": zeros_ell, "s": out_s})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        w_ab = _face_volume_weight(self.dec, 0, 1)
        t_ab = _interp_0_to_face(self.dec, T_st, 0, 1)
        (q0, q1), q_off = self._unpack_q(q)
        wt0 = 2.0 * self.mu_s * w0 * T_st
        return jnp.concatenate(
            [jnp.ravel(wt0 * q0), jnp.ravel(wt0 * q1), jnp.ravel(4.0 * self.mu_s * w_ab * t_ab * q_off)],
            axis=0,
        )

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((self.diag_size + self.off_size,), dtype=jnp.float64)
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        w_ab = _face_volume_weight(self.dec, 0, 1)
        t_ab = _interp_0_to_face(self.dec, T_st, 0, 1)
        (d0, d1), d_off = self._unpack_q(dw_alpha)
        s0 = jnp.sqrt(jnp.maximum(2.0 * self.mu_s * w0 * T_st, 0.0))
        sab = jnp.sqrt(jnp.maximum(4.0 * self.mu_s * w_ab * t_ab, 0.0))
        return jnp.concatenate([jnp.ravel(s0 * d0), jnp.ravel(s0 * d1), jnp.ravel(sab * d_off)], axis=0)


class ViscoelasticFluid(eqx.Module):
    """2D Oldroyd-B / FENE-P viscoelastic fluid with strictly SPD log-Cholesky conformation."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    model: ViscoelasticModel = eqx.field(static=True)
    rho0: Array
    mu_s: Array
    nk_b: Array
    relax_time: Array
    b_fene: Array
    cv: Array
    T_ref: Array

    def __init__(
        self,
        dec: StaggeredDECComplex,
        *,
        model: ViscoelasticModel = "oldroyd_b",
        rho0: float = 1.0,
        mu_s: float = 0.05,
        nk_b: float = 0.5,
        relax_time: float = 1.0,
        b_fene: float = 20.0,
        cv: float = 2.0,
        T_ref: float = 1.0,
    ) -> None:
        enable_float64()
        if dec.ndim != 2 or dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                "ViscoelasticFluid requires a 2D complex with bc in ('periodic', 'reflective'); "
                f"got ndim={dec.ndim}, bc={dec.bc!r}."
            )
        if model not in ("oldroyd_b", "fene_p"):
            raise ValueError(f"model must be 'oldroyd_b' or 'fene_p', got {model!r}.")
        self.dec = dec
        self.model = model
        self.rho0 = as_f64(_validate_positive_scalar(rho0, "rho0"))
        self.mu_s = as_f64(_validate_nonneg_scalar(mu_s, "mu_s"))
        self.nk_b = as_f64(_validate_positive_scalar(nk_b, "nk_b"))
        self.relax_time = as_f64(_validate_positive_scalar(relax_time, "relax_time"))
        self.b_fene = as_f64(_validate_positive_scalar(b_fene, "b_fene"))
        self.cv = as_f64(_validate_positive_scalar(cv, "cv"))
        self.T_ref = as_f64(_validate_positive_scalar(T_ref, "T_ref"))

    def state_space(self) -> StateSpace:
        example = {
            "m": (
                jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
                jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
            ),
            "ell": jnp.zeros((*self.dec.shape, 3), dtype=jnp.float64),
            "s": jnp.zeros(self.dec.shape, dtype=jnp.float64),
        }
        return StateSpace.from_pytree(example)

    def initial_state(
        self,
        velocity: tuple[Array, Array],
        conformation: Array,
        temperature: ArrayLike,
    ) -> Array:
        """Pack primitive fields ``(velocity, C_mat, temperature)`` into flat state ``z``."""
        assert_float64(velocity, name="velocity")
        ell = spd_to_log_cholesky(conformation)
        T_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(T_arr, "temperature")
        if self.model == "fene_p" and not isinstance(conformation, jax.core.Tracer):
            tr_c = np.asarray(conformation[..., 0, 0] + conformation[..., 1, 1], dtype=np.float64)
            if bool(np.any(tr_c - 2.0 >= float(self.b_fene))):
                raise ValueError("FENE-P initial conformation violates finite extensibility tr(C) - 2 < b_fene.")
        s_p = _polymer_entropy_penalty(ell, self.nk_b, self.model, self.b_fene)
        s_arr = self.cv * jnp.log(T_arr / self.T_ref) - s_p
        m = (self.rho0 * velocity[0], self.rho0 * velocity[1])
        return self.state_space().flatten({"m": m, "ell": ell, "s": s_arr})

    def unpack_primitives(self, z: Array) -> dict[str, Any]:
        """Extract ``velocity``, SPD ``conformation``, ``temperature``, and ``s``."""
        tree = self.state_space().unflatten(z)
        m = cast(tuple[Array, Array], tree["m"])
        ell: Array = tree["ell"]
        s: Array = tree["s"]
        c_mat = log_cholesky_to_spd(ell)
        s_p = _polymer_entropy_penalty(ell, self.nk_b, self.model, self.b_fene)
        temp = self.T_ref * jnp.exp((s + s_p) / self.cv)
        return {
            "velocity": (m[0] / self.rho0, m[1] / self.rho0),
            "conformation": c_mat,
            "ell": ell,
            "temperature": temp,
            "s": s,
        }

    def compile_generic(self, *, stochastic: bool = True) -> GenericSystem:
        """Compile to a certified closed ``GenericSystem`` with SPD log-Cholesky conformation."""
        space = self.state_space()
        potentials = ThermodynamicPotentials(
            energy_fn=_ViscoelasticEnergyFn(
                dec=self.dec,
                space=space,
                rho0=self.rho0,
                cv=self.cv,
                T_ref=self.T_ref,
                nk_b=self.nk_b,
                model=self.model,
                b_fene=self.b_fene,
            ),
            entropy_fn=_ViscoelasticEntropyFn(dec=self.dec, space=space),
        )
        poisson = _ViscoelasticPoisson(dec=self.dec, space=space)

        n0 = math.prod(self.dec.shape)
        off_sz = math.prod(self.dec._axis_shape((0, 1)))
        poly_ch = _PolymerRelaxationChannel(
            dec=self.dec,
            space=space,
            potentials=potentials,
            relax_time=self.relax_time,
            nk_b=self.nk_b,
            noise_dim=(3 * n0) if stochastic else 0,
        )
        visc_ch = _ViscoelasticSolventViscousChannel(
            dec=self.dec,
            space=space,
            potentials=potentials,
            mu_s=self.mu_s,
            noise_dim=(2 * n0 + off_sz) if stochastic else 0,
            diag_size=2 * n0,
            off_size=off_sz,
        )
        return GenericSystem(
            potentials=potentials,
            poisson=poisson,
            onsager=ChannelSumOnsager(channels=(poly_ch, visc_ch)),
            state_space=space,
        )


__all__ = [
    "CompressibleNavierStokes",
    "PoiseuilleChannelFlow",
    "ViscoelasticFluid",
    "ViscoelasticModel",
    "log_cholesky_to_spd",
    "spd_to_log_cholesky",
]
