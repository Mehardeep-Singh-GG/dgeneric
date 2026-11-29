"""Thermodynamically certified 1D/2D Poisson-Nernst-Planck (PNP) electrolyte with Butler-Volmer ports.

Implements ``PNPElectrolyteCell`` on ``StaggeredDECComplex`` (1D or 2D) featuring:
- Exact separable spectral DEC Poisson solver satisfying discrete Gauss's Law
  ``||eps * d0_adj(d0(phi)) - rho_eff||_inf < 1e-14`` at every time step in 1D and 2D,
  with exact symmetric electrostatic Green's operator ``E_elec = 0.5 * <rho_eff, phi>_{W_0}``
  so ``dE_elec / dc_k == W_0 * F * z_k * phi`` under ``jax.grad``.
- Strictly matrix-free Nernst-Planck ion diffusion + electromigration + Joule heating
  channel (using ``log_mean`` concentrations so ideal diffusion reduces exactly to
  ``-D_k nabla_h c_k - (D_k F z_k / (R T)) Lambda(c_i, c_j) nabla_h phi``) and geometric-mean
  Fourier heat conduction channel, both with exact factored ``noise_mv``.
- Exact nonlinear ``ButlerVolmerElectrode`` interface channels (left & right electrodes with
  Stern double-layer capacitances ``C_L, C_R``) formulated via the exact logarithmic-mean
  identity ``I_0 (e^{alpha xi} - e^{-(1-alpha) xi}) == Lambda(I^+, I^-) * xi``, yielding an
  exact PSD ``OnsagerChannel`` with zero linearization error, exact global electroneutrality,
  and exact Port-GENERIC electrical/thermal balance ``P_ext = V_cell * I_ext + Q_ext``.
"""

from __future__ import annotations

import math
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.chemistry.electrochem import FARADAY_SI, ButlerVolmerElectrode
from dgeneric.chemistry.logmean import log_mean
from dgeneric.chemistry.thermodynamics import MixtureThermo
from dgeneric.core.operators import (
    ChannelSumOnsager,
    OnsagerChannel,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GenericSystem, PortGenericSystem
from dgeneric.dec.complex import Form, StaggeredDECComplex
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree = Any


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


def _edge_endpoints(dec: StaggeredDECComplex, field: Array, axis: int) -> tuple[Array, Array]:
    """Return left/right 0-cell endpoint values along ``axis`` for every 1-cell edge."""
    if dec.bc == "periodic":
        return field, jnp.roll(field, -1, axis=axis)
    if dec.bc == "reflective":
        sl_l = [slice(None)] * field.ndim
        sl_r = [slice(None)] * field.ndim
        sl_l[axis] = slice(None, -1)
        sl_r[axis] = slice(1, None)
        return field[tuple(sl_l)], field[tuple(sl_r)]
    pad_w = [(0, 0)] * field.ndim
    pad_w[axis] = (1, 1)
    padded = jnp.pad(field, pad_w, mode="edge")
    sl_l = [slice(None)] * field.ndim
    sl_r = [slice(None)] * field.ndim
    sl_l[axis] = slice(None, -1)
    sl_r[axis] = slice(1, None)
    return padded[tuple(sl_l)], padded[tuple(sl_r)]


# ======================================================================
# Separable Exact Spectral DEC Poisson Solver (1D and 2D)
# ======================================================================


def _build_1d_hodge_eig(
    n: int,
    h: float,
    bc: str,
) -> tuple[Array, Array, Array]:
    """Build exact eigendecomposition ``W^{1/2} A W^{-1/2} = Q diag(lam) Q^T`` for 1D DEC Hodge 0-Laplacian."""
    dec1 = StaggeredDECComplex((n,), (h,), bc=bc)  # type: ignore[arg-type]
    w_np = np.asarray(cast(Array, dec1.volume_weights(0)), dtype=np.float64)
    sqrt_w = np.sqrt(w_np)
    inv_sqrt_w = 1.0 / sqrt_w

    # Materialize tiny 1D (n, n) operator once at init time (n <= grid axis length)
    eye = jnp.eye(n, dtype=jnp.float64)
    cols = [np.asarray(dec1.hodge_laplacian(0, eye[i]), dtype=np.float64) for i in range(n)]
    a_mat = np.stack(cols, axis=1)
    sym_mat = (sqrt_w[:, None] * a_mat) * inv_sqrt_w[None, :]
    sym_mat = 0.5 * (sym_mat + sym_mat.T)
    eigs, q_mat = np.linalg.eigh(sym_mat)
    eigs = np.maximum(eigs, 0.0)
    return as_f64(eigs), as_f64(q_mat), as_f64(sqrt_w)


class _SeparableDECPoissonSolver(eqx.Module):
    """Exact matrix-free separable spectral solver for ``eps * d0_adj(d0(phi)) = rho_eff`` in 1D/2D."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    permittivity: Array
    eigs: tuple[Array, ...]
    q_mats: tuple[Array, ...]
    sqrt_ws: tuple[Array, ...]
    inv_eig_grid: Array

    def __init__(self, dec: StaggeredDECComplex, permittivity: Array) -> None:
        if dec.ndim not in (1, 2):
            raise ValueError(f"PNPElectrolyteCell supports 1D or 2D complexes, got ndim={dec.ndim}.")
        eigs_list: list[Array] = []
        q_list: list[Array] = []
        sw_list: list[Array] = []
        for a in range(dec.ndim):
            ev, qm, sw = _build_1d_hodge_eig(dec.shape[a], dec.spacing[a], dec.bc)
            eigs_list.append(ev)
            q_list.append(qm)
            sw_list.append(sw)

        if dec.ndim == 1:
            lam_grid = permittivity * eigs_list[0]
        else:
            lam_grid = permittivity * (eigs_list[0][:, None] + eigs_list[1][None, :])

        tol = 1e-12 * jnp.maximum(jnp.max(lam_grid), 1.0)
        nonzero = lam_grid > tol
        safe_lam = jnp.where(nonzero, lam_grid, 1.0)
        inv_eig = jnp.where(nonzero, 1.0 / safe_lam, 0.0)

        self.dec = dec
        self.permittivity = permittivity
        self.eigs = tuple(eigs_list)
        self.q_mats = tuple(q_list)
        self.sqrt_ws = tuple(sw_list)
        self.inv_eig_grid = inv_eig

    def solve(self, rho_eff: Array) -> Array:
        """Solve ``eps * d0_adj(d0(phi)) = rho_eff`` (with mean-zero gauge if singular)."""
        if self.dec.ndim == 1:
            sw0 = self.sqrt_ws[0]
            q0 = self.q_mats[0]
            b_tilde = sw0 * rho_eff
            b_hat = q0.T @ b_tilde
            phi_hat = self.inv_eig_grid * b_hat
            phi_tilde = q0 @ phi_hat
            return phi_tilde / sw0

        sw0, sw1 = self.sqrt_ws
        q0, q1 = self.q_mats
        b_tilde = (sw0[:, None] * rho_eff) * sw1[None, :]
        b_hat = q0.T @ b_tilde @ q1
        phi_hat = self.inv_eig_grid * b_hat
        phi_tilde = q0 @ phi_hat @ q1.T
        return (phi_tilde / sw0[:, None]) / sw1[None, :]

    def gauss_residual(self, phi: Array, rho_eff: Array) -> Array:
        """Compute discrete Gauss's Law residual ``eps * d0_adj(d0(phi)) - rho_eff``."""
        return self.permittivity * cast(Array, self.dec.hodge_laplacian(0, phi)) - rho_eff


# ======================================================================
# Potentials, Channels, and Port Operators for PNP + Butler-Volmer Cell
# ======================================================================


def _effective_charge_density(
    dec: StaggeredDECComplex,
    c: Array,
    valences: Array,
    faraday: float,
    rho_bg: Array,
    q_left: Array | None,
    q_right: Array | None,
) -> Array:
    """Compute volumetric charge density ``rho_e(c) + q_surf / W_boundary`` on 0-cells."""
    rho_e = faraday * jnp.einsum("...k,k->...", c, valences) + rho_bg
    if q_left is None and q_right is None:
        return rho_e
    w0 = cast(Array, dec.volume_weights(0))
    if dec.ndim == 1:
        if q_left is not None:
            rho_e = rho_e.at[0].add(q_left / w0[0])
        if q_right is not None:
            rho_e = rho_e.at[-1].add(q_right / w0[-1])
        return rho_e
    # 2D: distribute electrode plate charge uniformly by boundary volume along y
    if q_left is not None:
        vol_l = jnp.sum(w0[0, :])
        rho_e = rho_e.at[0, :].add(q_left / vol_l)
    if q_right is not None:
        vol_r = jnp.sum(w0[-1, :])
        rho_e = rho_e.at[-1, :].add(q_right / vol_r)
    return rho_e


def _boundary_avg(dec: StaggeredDECComplex, field: Array, side: str) -> Array:
    """Volume-weighted average of a 0-cell scalar on the left (``x=0``) or right (``x=-1``) electrode."""
    if dec.ndim == 1:
        return field[0] if side == "left" else field[-1]
    w0 = cast(Array, dec.volume_weights(0))
    if side == "left":
        wb = w0[0, :]
        return jnp.sum(wb * field[0, :]) / jnp.sum(wb)
    wb = w0[-1, :]
    return jnp.sum(wb * field[-1, :]) / jnp.sum(wb)


class _PNPEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    poisson_solver: _SeparableDECPoissonSolver
    valences: Array
    faraday: float = eqx.field(static=True)
    rho_bg: Array
    has_electrodes: bool = eqx.field(static=True)
    c_dl_left: Array
    c_dl_right: Array
    v_offset_left: Array
    v_offset_right: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        c: Array = tree["c"]
        u: Array = tree["u"]
        w0 = cast(Array, self.dec.volume_weights(0))

        q_l = tree["q_left"] if self.has_electrodes else None
        q_r = tree["q_right"] if self.has_electrodes else None
        rho_eff = _effective_charge_density(
            self.dec, c, self.valences, self.faraday, self.rho_bg, q_l, q_r
        )
        phi = self.poisson_solver.solve(rho_eff)

        e_th = jnp.sum(w0 * u)
        e_elec = 0.5 * jnp.sum(w0 * rho_eff * phi)
        if not self.has_electrodes:
            return e_th + e_elec

        assert q_l is not None and q_r is not None
        ql = cast(Array, q_l)
        qr = cast(Array, q_r)
        e_dl = (
            0.5 * (ql * ql) / self.c_dl_left
            - self.v_offset_left * ql
            + 0.5 * (qr * qr) / self.c_dl_right
            - self.v_offset_right * qr
        )
        return e_th + e_elec + e_dl


class _PNPEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    thermo: MixtureThermo

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        s_density = self.thermo.entropy(tree["c"], tree["u"])
        return jnp.sum(w0 * s_density)


class _PNPChargeCasimirFn(eqx.Module):
    """Exact global electroneutrality / total charge conservation Casimir."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    valences: Array
    faraday: float = eqx.field(static=True)
    has_electrodes: bool = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        w0 = cast(Array, self.dec.volume_weights(0))
        q_ions = jnp.sum(w0 * self.faraday * jnp.einsum("...k,k->...", tree["c"], self.valences))
        if self.has_electrodes:
            return q_ions + cast(Array, tree["q_left"]) + cast(Array, tree["q_right"])
        return q_ions


class _NernstPlanckChannel(OnsagerChannel):
    """Matrix-free multicomponent Nernst-Planck ion transport + Joule heating channel.

    Enforces ``C_NP(z; g_E) g_E == 0`` identically (even for discrete gradients ``bar_g_E``),
    conserves every ion species globally, preserves exact electroneutrality, and couples
    electromigration power directly into internal thermal energy ``u`` (exact Joule heating).
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    thermo: MixtureThermo
    diffusivities: Array  # (K,)
    has_electrodes: bool = eqx.field(static=True)
    edge_sizes: tuple[int, ...] = eqx.field(static=True)
    n_species: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _resolve_ge_ratio(
        self, z: Array, params: PyTree, grad_e: Array | None
    ) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        # Ratio ge_c / ge_u = F * z_k * phi (exact for continuous and discrete gradients!)
        return cast(Array, ge_tree["c"]) / cast(Array, ge_tree["u"])[..., None]

    def _pack_sp_edges(self, per_sp: list[tuple[Array, ...]]) -> Array:
        parts: list[Array] = []
        for sp_edges in per_sp:
            for e in sp_edges:
                parts.append(jnp.ravel(e))
        return jnp.concatenate(parts, axis=0)

    def _unpack_sp_edges(self, q: Array) -> list[tuple[Array, ...]]:
        out: list[tuple[Array, ...]] = []
        offset = 0
        for _ in range(self.n_species):
            sp_parts: list[Array] = []
            for a, sz in enumerate(self.edge_sizes):
                sp_parts.append(q[offset : offset + sz].reshape(self.dec._axis_shape((a,))))
                offset += sz
            out.append(tuple(sp_parts))
        return out

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        phi_eff = self._resolve_ge_ratio(z, params, grad_e)  # (*shape, K)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        vc = v_tree["c"]
        vu = v_tree["u"]
        pot = (vc - phi_eff * vu[..., None]) / w0[..., None]

        per_sp = [
            _as_form1_tuple(self.dec.grad(pot[..., k]), self.dec.ndim)
            for k in range(self.n_species)
        ]
        return self._pack_sp_edges(per_sp)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        phi_eff = self._resolve_ge_ratio(z, params, grad_e)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        r_sp = self._unpack_sp_edges(q)

        out_c_list: list[Array] = []
        out_u = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        for k in range(self.n_species):
            scaled = _pack_form1(
                tuple(r / w for r, w in zip(r_sp[k], w1, strict=True)),
                self.dec.ndim,
            )
            div_r = self.dec.div_dual(scaled)
            out_c_list.append(-div_r)
            out_u = out_u + phi_eff[..., k] * div_r

        out_c = jnp.stack(out_c_list, axis=-1)
        out_tree: dict[str, Any] = {"c": out_c, "u": out_u}
        if self.has_electrodes:
            out_tree["q_left"] = jnp.asarray(0.0, dtype=jnp.float64)
            out_tree["q_right"] = jnp.asarray(0.0, dtype=jnp.float64)
        return self.space.flatten(out_tree)

    def _mobilities(self, z: Array) -> list[tuple[Array, ...]]:
        c_grid: Array = self.space.unflatten(z)["c"]
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        mobs: list[tuple[Array, ...]] = []
        for k in range(self.n_species):
            ck = c_grid[..., k]
            sp_mobs: list[Array] = []
            for a in range(self.dec.ndim):
                cl, cr = _edge_endpoints(self.dec, ck, a)
                c_lm = log_mean(cl, cr)
                sp_mobs.append(w1[a] * (self.diffusivities[k] / self.thermo.R) * c_lm)
            mobs.append(tuple(sp_mobs))
        return mobs

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        mobs = self._mobilities(z)
        q_sp = self._unpack_sp_edges(q)
        out = [
            tuple(m * q_e for m, q_e in zip(m_sp, q_s, strict=True))
            for m_sp, q_s in zip(mobs, q_sp, strict=True)
        ]
        return self._pack_sp_edges(out)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        total = self.n_species * sum(self.edge_sizes)
        if self.noise_dim == 0:
            return jnp.zeros((total,), dtype=jnp.float64)
        mobs = self._mobilities(z)
        dw_sp = self._unpack_sp_edges(dw_alpha)
        out = [
            tuple(jnp.sqrt(jnp.maximum(m, 0.0)) * d_e for m, d_e in zip(m_sp, d_s, strict=True))
            for m_sp, d_s in zip(mobs, dw_sp, strict=True)
        ]
        return self._pack_sp_edges(out)


class _PNPHeatChannel(OnsagerChannel):
    """Matrix-free Fourier heat conduction channel for ``PNPElectrolyteCell``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    thermo: MixtureThermo
    kappa_th: Array
    has_electrodes: bool = eqx.field(static=True)
    edge_sizes: tuple[int, ...] = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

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
        self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        ge_u_hat = self._ge_u_hat(z, params, grad_e)
        w0 = cast(Array, self.dec.volume_weights(0))
        vu_hat = self.space.unflatten(v)["u"] / w0
        return self._pack_edges(_as_form1_tuple(self.dec.grad(vu_hat / ge_u_hat), self.dec.ndim))

    def apply_c_adj(
        self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        ge_u_hat = self._ge_u_hat(z, params, grad_e)
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        r_edges = self._unpack_edges(q)
        scaled = _pack_form1(
            tuple(r / w for r, w in zip(r_edges, w1, strict=True)),
            self.dec.ndim,
        )
        out_u = -self.dec.div_dual(scaled) / ge_u_hat
        out_tree: dict[str, Any] = {
            "c": jnp.zeros((*self.dec.shape, self.thermo.n_species), dtype=jnp.float64),
            "u": out_u,
        }
        if self.has_electrodes:
            out_tree["q_left"] = jnp.asarray(0.0, dtype=jnp.float64)
            out_tree["q_right"] = jnp.asarray(0.0, dtype=jnp.float64)
        return self.space.flatten(out_tree)

    def _mobilities(self, z: Array) -> tuple[Array, ...]:
        tree = self.space.unflatten(z)
        T_grid = self.thermo.temperature(tree["c"], tree["u"])
        w1 = _as_form1_tuple(self.dec.volume_weights(1), self.dec.ndim)
        mobs: list[Array] = []
        for a in range(self.dec.ndim):
            tl, tr = _edge_endpoints(self.dec, T_grid, a)
            mobs.append(w1[a] * self.kappa_th * tl * tr)
        return tuple(mobs)

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        mobs = self._mobilities(z)
        q_e = self._unpack_edges(q)
        return self._pack_edges(tuple(m * qe for m, qe in zip(mobs, q_e, strict=True)))

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((sum(self.edge_sizes),), dtype=jnp.float64)
        mobs = self._mobilities(z)
        dw_e = self._unpack_edges(dw_alpha)
        return self._pack_edges(
            tuple(jnp.sqrt(jnp.maximum(m, 0.0)) * d for m, d in zip(mobs, dw_e, strict=True))
        )


class _ButlerVolmerBoundaryChannel(OnsagerChannel):
    """Exact nonlinear Butler-Volmer electrode interface channel via log-mean Onsager conductance.

    Couples the Stern double-layer plate charge ``q_side`` to the adjacent electrolyte boundary
    cell(s) ``(c_b, u_b)`` with exact direction ``w_BV`` satisfying ``g_E^T w_BV == 0``
    identically (for both continuous and discrete gradients) and exact nonlinear Faradaic
    current ``I_BV = I_0 (exp(alpha xi) - exp(-(1-alpha) xi)) == Lambda(I^+, I^-) * xi``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    electrode: ButlerVolmerElectrode
    valences: Array
    c_dl: Array
    side: str = eqx.field(static=True)  # "left" or "right"
    noise_dim: int = eqx.field(static=True)

    def _direction_vector(self, z: Array, params: PyTree, grad_e: Array | None) -> Array:
        """Build sparse direction vector ``w_BV`` satisfying ``g_E^T w_BV == 0`` identically."""
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))

        n_f = self.electrode.n_electrons * self.electrode.faraday
        # Net ionic charge entering electrolyte per Faradaic unit of I_BV:
        # dc_tot = -stoich / n_f => dQ_ions = -F * (valences . stoich) / n_f = charge_ratio
        charge_ratio = -(self.electrode.faraday * jnp.dot(self.valences, self.electrode.stoich)) / n_f

        out_c = jnp.zeros((*self.dec.shape, self.electrode.thermo.n_species), dtype=jnp.float64)
        out_u = jnp.zeros(self.dec.shape, dtype=jnp.float64)

        if self.dec.ndim == 1:
            b_idx = 0 if self.side == "left" else -1
            vol_b = w0[b_idx]
            dc_b = -self.electrode.stoich / (n_f * vol_b)
            dq_side = -charge_ratio
            # Enforce exact g_E^T w_BV == 0 by choosing du_b from exact energy gradient components!
            ge_q = ge_tree["q_left"] if self.side == "left" else ge_tree["q_right"]
            ge_c_b = ge_tree["c"][b_idx]
            ge_u_b = ge_tree["u"][b_idx]
            du_b = -(jnp.dot(ge_c_b, dc_b) + ge_q * dq_side) / ge_u_b
            out_c = out_c.at[b_idx].set(dc_b)
            out_u = out_u.at[b_idx].set(du_b)
        else:
            b_idx = 0 if self.side == "left" else -1
            wb = w0[b_idx, :]
            vol_b = jnp.sum(wb)
            # Uniform volumetric concentration rate along boundary face
            dc_b = -self.electrode.stoich / (n_f * vol_b)
            dq_side = -charge_ratio
            ge_q = ge_tree["q_left"] if self.side == "left" else ge_tree["q_right"]
            ge_c_face = ge_tree["c"][b_idx, :, :]  # (Ny, K)
            ge_u_face = ge_tree["u"][b_idx, :]  # (Ny,)
            # Choose uniform du_b on face so sum_y ge_u_face * du_b + sum_y ge_c_face.dc_b + ge_q*dq == 0
            c_contrib = jnp.sum(jnp.einsum("yk,k->y", ge_c_face, dc_b))
            du_b = -(c_contrib + ge_q * dq_side) / jnp.sum(ge_u_face)
            out_c = out_c.at[b_idx, :, :].set(dc_b[None, :])
            out_u = out_u.at[b_idx, :].set(du_b)

        q_l = dq_side if self.side == "left" else jnp.asarray(0.0, dtype=jnp.float64)
        q_r = dq_side if self.side == "right" else jnp.asarray(0.0, dtype=jnp.float64)
        return self.space.flatten({"c": out_c, "u": out_u, "q_left": q_l, "q_right": q_r})

    def _conductance(self, z: Array) -> Array:
        """Exact nonlinear Butler-Volmer Onsager conductance ``gamma_BV = (n_e F / R) * Lambda(I^+, I^-)``."""
        tree = self.space.unflatten(z)
        q_side = tree["q_left"] if self.side == "left" else tree["q_right"]
        if self.dec.ndim == 1:
            b_idx = 0 if self.side == "left" else -1
            c_b = tree["c"][b_idx]
            u_b = tree["u"][b_idx]
            T_b = self.electrode.thermo.temperature(c_b, u_b)
        else:
            b_idx = 0 if self.side == "left" else -1
            w0 = cast(Array, self.dec.volume_weights(0))
            wb = w0[b_idx, :]
            vol_b = jnp.sum(wb)
            c_b = jnp.einsum("y,yk->k", wb, tree["c"][b_idx, :, :]) / vol_b
            u_b = jnp.sum(wb * tree["u"][b_idx, :]) / vol_b
            T_b = self.electrode.thermo.temperature(c_b, u_b)

        # Stern layer potential drop V_stern = q_side / C_dl
        v_stern = q_side / self.c_dl
        xi = self.electrode.dimensionless_affinity(c_b, T_b, v_stern)
        i0 = self.electrode.exchange_current(c_b, T_b)
        alpha = self.electrode.alpha
        i_plus = i0 * jnp.exp(alpha * xi)
        i_minus = i0 * jnp.exp(-(1.0 - alpha) * xi)
        n_f = self.electrode.n_electrons * self.electrode.faraday
        return (n_f / self.electrode.thermo.R) * log_mean(i_plus, i_minus)

    def apply_c(
        self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        w_bv = self._direction_vector(z, params, grad_e)
        return jnp.asarray([jnp.dot(w_bv, v)], dtype=jnp.float64)

    def apply_c_adj(
        self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        w_bv = self._direction_vector(z, params, grad_e)
        return q[0] * w_bv

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        del params
        return self._conductance(z) * q

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        del params
        if self.noise_dim == 0:
            return jnp.zeros((1,), dtype=jnp.float64)
        return jnp.sqrt(jnp.maximum(self._conductance(z), 0.0)) * dw_alpha


def _extract_pnp_controls(u_ext: PyTree) -> tuple[Array, Array]:
    """Return ``(I_ext, Q_ext)`` from scalar or dict port input."""
    if isinstance(u_ext, dict):
        assert_float64(u_ext, name="u_ext")
        i_ext = as_f64(u_ext.get("I_ext", 0.0))
        q_ext = as_f64(u_ext.get("Q_ext", 0.0))
        return i_ext, q_ext
    assert_float64(u_ext, name="u_ext")
    return as_f64(u_ext), jnp.asarray(0.0, dtype=jnp.float64)


class _PNPPortOperatorFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    n_species: int = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        _grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        del z
        i_ext, q_ext = _extract_pnp_controls(u_ext)
        w0 = cast(Array, self.dec.volume_weights(0))
        out_c = jnp.zeros((*self.dec.shape, self.n_species), dtype=jnp.float64)
        out_u = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        # Distribute external heat flux uniformly across the left electrode face
        if self.dec.ndim == 1:
            out_u = out_u.at[0].set(q_ext / w0[0])
        else:
            vol_l = jnp.sum(w0[0, :])
            out_u = out_u.at[0, :].set(q_ext / vol_l)
        return self.space.flatten(
            {"c": out_c, "u": out_u, "q_left": i_ext, "q_right": -i_ext}
        )


class _PNPPortPowerFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    poisson_solver: _SeparableDECPoissonSolver
    valences: Array
    faraday: float = eqx.field(static=True)
    rho_bg: Array
    c_dl_left: Array
    c_dl_right: Array
    v_offset_left: Array
    v_offset_right: Array

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        i_ext, q_ext = _extract_pnp_controls(u_ext)
        tree = self.space.unflatten(z)
        q_l: Array = tree["q_left"]
        q_r: Array = tree["q_right"]
        rho_eff = _effective_charge_density(
            self.dec, tree["c"], self.valences, self.faraday, self.rho_bg, q_l, q_r
        )
        phi = self.poisson_solver.solve(rho_eff)
        v_left = _boundary_avg(self.dec, phi, "left") + q_l / self.c_dl_left - self.v_offset_left
        v_right = _boundary_avg(self.dec, phi, "right") + q_r / self.c_dl_right - self.v_offset_right
        return (v_left - v_right) * i_ext + q_ext


class _PNPPortEntropyFluxFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    thermo: MixtureThermo

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        _, q_ext = _extract_pnp_controls(u_ext)
        tree = self.space.unflatten(z)
        T_grid = self.thermo.temperature(tree["c"], tree["u"])
        if self.dec.ndim == 1:
            return q_ext / T_grid[0]
        w0 = cast(Array, self.dec.volume_weights(0))
        wb = w0[0, :]
        vol_l = jnp.sum(wb)
        return q_ext * jnp.sum(wb / T_grid[0, :]) / vol_l


class PNPElectrolyteCell(eqx.Module):
    """1D/2D Poisson-Nernst-Planck electrolyte coupled to ``ButlerVolmerElectrode`` ports."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    thermo: MixtureThermo
    valences: Array
    diffusivities: Array
    permittivity: Array
    kappa_th: Array
    faraday: float = eqx.field(static=True)
    rho_bg: Array
    left_electrode: ButlerVolmerElectrode | None
    right_electrode: ButlerVolmerElectrode | None
    c_dl_left: Array
    c_dl_right: Array
    poisson_solver: _SeparableDECPoissonSolver

    def __init__(
        self,
        dec: StaggeredDECComplex,
        thermo: MixtureThermo,
        valences: ArrayLike,
        diffusivities: ArrayLike,
        *,
        permittivity: float = 1.0,
        kappa_th: float = 0.05,
        faraday: float = FARADAY_SI,
        rho_bg: ArrayLike | None = None,
        left_electrode: ButlerVolmerElectrode | None = None,
        right_electrode: ButlerVolmerElectrode | None = None,
        c_dl_left: float = 1.0,
        c_dl_right: float = 1.0,
    ) -> None:
        enable_float64()
        if dec.ndim not in (1, 2):
            raise ValueError(f"PNPElectrolyteCell supports 1D or 2D, got ndim={dec.ndim}.")
        if dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                f"PNPElectrolyteCell requires bc in ('periodic', 'reflective'); got {dec.bc!r}."
            )
        if (left_electrode is None) != (right_electrode is None):
            raise ValueError(
                "Provide either both left_electrode and right_electrode (full cell) or neither (bulk PNP)."
            )

        k = thermo.n_species
        z_arr = as_f64(assert_float64(valences, name="valences"))
        d_arr = as_f64(assert_float64(diffusivities, name="diffusivities"))
        if z_arr.shape != (k,):
            raise ValueError(f"valences must have shape ({k},), got {z_arr.shape}.")
        if d_arr.ndim == 0:
            d_arr = jnp.full((k,), d_arr, dtype=jnp.float64)
        if d_arr.shape != (k,):
            raise ValueError(f"diffusivities must have shape ({k},), got {d_arr.shape}.")

        if not bool(np.all(np.isfinite(np.asarray(z_arr)))):
            raise ValueError("valences must be finite.")
        d_np = np.asarray(d_arr)
        if not bool(np.all(np.isfinite(d_np))) or bool(np.any(d_np < 0.0)):
            raise ValueError("diffusivities must be finite and non-negative.")

        eps_arr = as_f64(_validate_positive(permittivity, "permittivity"))
        f_val = _validate_positive(faraday, "faraday")
        if rho_bg is None:
            bg_arr = jnp.zeros(dec.shape, dtype=jnp.float64)
        else:
            bg_arr = as_f64(assert_float64(rho_bg, name="rho_bg"))
            if bg_arr.shape != dec.shape:
                raise ValueError(f"rho_bg must have shape {dec.shape}, got {bg_arr.shape}.")

        if left_electrode is not None:
            assert right_electrode is not None
            if left_electrode.thermo.n_species != k or right_electrode.thermo.n_species != k:
                raise ValueError("Electrode thermo species count must match electrolyte thermo.")
            if (
                abs(left_electrode.faraday - f_val) > 1e-12 * max(f_val, 1.0)
                or abs(right_electrode.faraday - f_val) > 1e-12 * max(f_val, 1.0)
            ):
                raise ValueError("Electrode faraday constant must match PNPElectrolyteCell faraday.")
            for side_name, elec in (
                ("left_electrode", left_electrode),
                ("right_electrode", right_electrode),
            ):
                z_dot_nu = float(jnp.dot(z_arr, elec.stoich))
                n_e = float(elec.n_electrons)
                if abs(z_dot_nu + n_e) > 1e-12 * max(abs(n_e), 1.0):
                    raise ValueError(
                        f"{side_name} violates Faradaic charge balance: expected "
                        f"sum(valences * stoich) == -n_electrons ({-n_e:g}), got {z_dot_nu:g}."
                    )

        self.dec = dec
        self.thermo = thermo
        self.valences = z_arr
        self.diffusivities = d_arr
        self.permittivity = eps_arr
        self.kappa_th = as_f64(_validate_nonneg(kappa_th, "kappa_th"))
        self.faraday = f_val
        self.rho_bg = bg_arr
        self.left_electrode = left_electrode
        self.right_electrode = right_electrode
        self.c_dl_left = as_f64(_validate_positive(c_dl_left, "c_dl_left"))
        self.c_dl_right = as_f64(_validate_positive(c_dl_right, "c_dl_right"))
        self.poisson_solver = _SeparableDECPoissonSolver(dec=dec, permittivity=eps_arr)

    @property
    def has_electrodes(self) -> bool:
        return self.left_electrode is not None

    def state_space(self) -> StateSpace:
        example: dict[str, Any] = {
            "c": jnp.ones((*self.dec.shape, self.thermo.n_species), dtype=jnp.float64),
            "u": jnp.zeros(self.dec.shape, dtype=jnp.float64),
        }
        if self.has_electrodes:
            example["q_left"] = jnp.asarray(0.0, dtype=jnp.float64)
            example["q_right"] = jnp.asarray(0.0, dtype=jnp.float64)
        return StateSpace.from_pytree(example, positive_paths=("c",))

    def initial_state(
        self,
        concentrations: ArrayLike,
        temperature: ArrayLike,
        *,
        q_left: float = 0.0,
        q_right: float = 0.0,
    ) -> Array:
        """Pack initial ``(concentrations, temperature[, q_left, q_right])`` into flat state ``z``."""
        c_arr = as_f64(assert_float64(concentrations, name="concentrations"))
        t_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(c_arr, "concentrations")
        _check_positive_concrete(t_arr, "temperature")
        u_arr = self.thermo.internal_energy(c_arr, t_arr)
        tree: dict[str, Any] = {"c": c_arr, "u": u_arr}
        if self.has_electrodes:
            tree["q_left"] = as_f64(q_left)
            tree["q_right"] = as_f64(q_right)
        return self.state_space().flatten(tree)

    def electric_potential(self, z: Array) -> Array:
        """Solve discrete Poisson equation for electrostatic potential ``phi(z)`` on 0-cells."""
        tree = self.state_space().unflatten(z)
        q_l = tree["q_left"] if self.has_electrodes else None
        q_r = tree["q_right"] if self.has_electrodes else None
        rho_eff = _effective_charge_density(
            self.dec, tree["c"], self.valences, self.faraday, self.rho_bg, q_l, q_r
        )
        return self.poisson_solver.solve(rho_eff)

    def gauss_law_residual(self, z: Array) -> Array:
        """Evaluate discrete Gauss's Law residual ``eps * d0_adj(d0(phi)) - rho_eff`` on 0-cells."""
        tree = self.state_space().unflatten(z)
        q_l = tree["q_left"] if self.has_electrodes else None
        q_r = tree["q_right"] if self.has_electrodes else None
        rho_eff = _effective_charge_density(
            self.dec, tree["c"], self.valences, self.faraday, self.rho_bg, q_l, q_r
        )
        phi = self.poisson_solver.solve(rho_eff)
        return self.poisson_solver.gauss_residual(phi, rho_eff)

    def cell_voltage(self, z: Array) -> Array:
        """Evaluate terminal cell voltage ``V_cell = V_left - V_right`` (requires electrodes)."""
        if not self.has_electrodes:
            raise ValueError("cell_voltage requires left_electrode and right_electrode.")
        assert self.left_electrode is not None and self.right_electrode is not None
        tree = self.state_space().unflatten(z)
        phi = self.electric_potential(z)
        q_l = cast(Array, tree["q_left"])
        q_r = cast(Array, tree["q_right"])
        v_l = (
            _boundary_avg(self.dec, phi, "left")
            + q_l / self.c_dl_left
            - self.left_electrode.v_offset
        )
        v_r = (
            _boundary_avg(self.dec, phi, "right")
            + q_r / self.c_dl_right
            - self.right_electrode.v_offset
        )
        return v_l - v_r

    def compile_port_system(
        self,
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> PortGenericSystem:
        """Compile to a certified ``PortGenericSystem`` with exact Gauss's Law & BV ports."""
        space = self.state_space()
        v_off_l = self.left_electrode.v_offset if self.left_electrode is not None else as_f64(0.0)
        v_off_r = self.right_electrode.v_offset if self.right_electrode is not None else as_f64(0.0)

        casimirs = (
            (
                _PNPChargeCasimirFn(
                    dec=self.dec,
                    space=space,
                    valences=self.valences,
                    faraday=self.faraday,
                    has_electrodes=self.has_electrodes,
                ),
            )
            if include_casimirs and self.dec.bc in ("periodic", "reflective")
            else ()
        )
        potentials = ThermodynamicPotentials(
            energy_fn=_PNPEnergyFn(
                dec=self.dec,
                space=space,
                poisson_solver=self.poisson_solver,
                valences=self.valences,
                faraday=self.faraday,
                rho_bg=self.rho_bg,
                has_electrodes=self.has_electrodes,
                c_dl_left=self.c_dl_left,
                c_dl_right=self.c_dl_right,
                v_offset_left=v_off_l,
                v_offset_right=v_off_r,
            ),
            entropy_fn=_PNPEntropyFn(dec=self.dec, space=space, thermo=self.thermo),
            casimir_fns=casimirs,
        )

        edge_sizes = tuple(math.prod(self.dec._axis_shape((a,))) for a in range(self.dec.ndim))
        total_edges = sum(edge_sizes)
        channels: list[OnsagerChannel] = [
            _NernstPlanckChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                thermo=self.thermo,
                diffusivities=self.diffusivities,
                has_electrodes=self.has_electrodes,
                edge_sizes=edge_sizes,
                n_species=self.thermo.n_species,
                noise_dim=(self.thermo.n_species * total_edges) if stochastic else 0,
            ),
            _PNPHeatChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                thermo=self.thermo,
                kappa_th=self.kappa_th,
                has_electrodes=self.has_electrodes,
                edge_sizes=edge_sizes,
                noise_dim=total_edges if stochastic else 0,
            ),
        ]

        if self.has_electrodes:
            assert self.left_electrode is not None and self.right_electrode is not None
            channels.append(
                _ButlerVolmerBoundaryChannel(
                    dec=self.dec,
                    space=space,
                    potentials=potentials,
                    electrode=self.left_electrode,
                    valences=self.valences,
                    c_dl=self.c_dl_left,
                    side="left",
                    noise_dim=1 if stochastic else 0,
                )
            )
            channels.append(
                _ButlerVolmerBoundaryChannel(
                    dec=self.dec,
                    space=space,
                    potentials=potentials,
                    electrode=self.right_electrode,
                    valences=self.valences,
                    c_dl=self.c_dl_right,
                    side="right",
                    noise_dim=1 if stochastic else 0,
                )
            )

        base = GenericSystem(
            potentials=potentials,
            poisson=ZeroPoissonOperator(),
            onsager=ChannelSumOnsager(channels=tuple(channels)),
            state_space=space,
        )

        if not self.has_electrodes:
            return PortGenericSystem(base=base)

        return PortGenericSystem(
            base=base,
            port_operator_fn=_PNPPortOperatorFn(
                dec=self.dec, space=space, n_species=self.thermo.n_species
            ),
            port_power_fn=_PNPPortPowerFn(
                dec=self.dec,
                space=space,
                poisson_solver=self.poisson_solver,
                valences=self.valences,
                faraday=self.faraday,
                rho_bg=self.rho_bg,
                c_dl_left=self.c_dl_left,
                c_dl_right=self.c_dl_right,
                v_offset_left=v_off_l,
                v_offset_right=v_off_r,
            ),
            port_entropy_flux_fn=_PNPPortEntropyFluxFn(
                dec=self.dec, space=space, thermo=self.thermo
            ),
        )


__all__ = ["PNPElectrolyteCell"]
