"""Thermodynamically and geometrically certified 2D Resistive MHD on StaggeredDECComplex.

Implements ``ResistiveMHD2D`` as a closed ``GenericSystem`` on a 2D
``StaggeredDECComplex`` (``"periodic"`` or ``"reflective"``) storing magnetic fluxes
``b_flux = star_1(H_1 B)`` on 1-cells so that:
- Exact Faraday induction (both ideal motional ``-u x B`` and resistive ``eta J_z``)
  updates ``b_flux`` strictly through the topological dual curl ``-d1^T(E_z)``,
  guaranteeing exact topological divergence preservation ``d0^T(db_flux/dt) == 0``
  (``||div_h B||_inf < 1e-15``) identically for every deterministic and stochastic step.
- Exact skew-adjoint Lorentz force ``J x B`` exchanges magnetic and kinetic energy
  conservatively, combined with the skew-symmetric compressible Euler bracket.
- Matrix-free Ohmic resistivity channel converts magnetic energy into thermal entropy
  (``ds/dt += eta J_z^2 / T >= 0``), paired with viscous stress and Fourier heat
  conduction channels, all satisfying ``C_a g_E == 0`` and exact ``noise_mv``
  (``B B^T == M``).
"""

from __future__ import annotations

import math
from typing import Any, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.core.operators import ChannelSumOnsager, OnsagerChannel
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GenericSystem
from dgeneric.dec.complex import StaggeredDECComplex, SymmetricTensor
from dgeneric.dec.fluids import _euler_mm_bracket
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


def _validate_finite(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"'{name}' must be finite, got {val!r}.")
    return float(val)


def _check_positive_concrete(arr: Array, name: str) -> None:
    if isinstance(arr, jax.core.Tracer):
        return
    arr_np = np.asarray(arr, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"'{name}' must be finite and strictly positive.")


def _d0_T_2d(dec: StaggeredDECComplex, u: tuple[Array, Array]) -> Array:
    """Exact topological Euclidean transpose of 2D ``d0`` (pure rolls/slices, zero metric rounding)."""
    return dec._diff_T(u[0], 0) + dec._diff_T(u[1], 1)


def _d1_T_2d(dec: StaggeredDECComplex, f: Array) -> tuple[Array, Array]:
    """Exact topological Euclidean transpose of 2D ``d1`` so ``d0_T(d1_T(f)) == 0`` bit-exact."""
    return (-dec._diff_T(f, 1), dec._diff_T(f, 0))


def _interp_0_to_2(dec: StaggeredDECComplex, phi: Array) -> Array:
    """Interpolate 2D 0-cell scalar to 2-cell centers."""
    return dec._interp_fwd(dec._interp_fwd(phi, 0), 1)


def _interp_2_to_0(dec: StaggeredDECComplex, c: Array) -> Array:
    """Exact volume-weighted adjoint of ``_interp_0_to_2`` (2-cell -> 0-cell)."""
    return dec._interp_bwd(dec._interp_bwd(c, 1), 0)


def _edge_geom_prod_2d(dec: StaggeredDECComplex, field: Array, axis: int) -> Array:
    if dec.bc == "periodic":
        return field * jnp.roll(field, -1, axis=axis)
    if axis == 0:
        return field[:-1, :] * field[1:, :]
    return field[:, :-1] * field[:, 1:]


# ======================================================================
# Potentials & Casimir
# ======================================================================


class _MHDEnergyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    gamma: Array
    cv: Array
    mu0: Array
    rho_ref: Array
    T_ref: Array
    s_ref: Array

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        tree = self.space.unflatten(z)
        rho: Array = tree["rho"]
        mx, my = cast(tuple[Array, Array], tree["m"])
        bx, by = cast(tuple[Array, Array], tree["b_flux"])
        s: Array = tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))

        temp = self.T_ref * jnp.power(rho / self.rho_ref, self.gamma - 1.0) * jnp.exp(
            (s / rho - self.s_ref) / self.cv
        )
        e_int = jnp.sum(w0 * rho * self.cv * temp)

        rfx, rfy = cast(tuple[Array, Array], self.dec.interp_0_to_1(rho))
        e_kin = 0.5 * (jnp.sum(w1x * mx * mx / rfx) + jnp.sum(w1y * my * my / rfy))

        hx, hy = cast(tuple[Array, Array], self.dec.star1_inv((bx, by)))
        e_mag = (0.5 / self.mu0) * (jnp.sum(bx * hx) + jnp.sum(by * hy))
        return e_int + e_kin + e_mag


class _MHDEntropyFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.space.unflatten(z)["s"])


class _MHDMassCasimirFn(eqx.Module):
    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        w0 = cast(Array, self.dec.volume_weights(0))
        return jnp.sum(w0 * self.space.unflatten(z)["rho"])


# ======================================================================
# Reversible Ideal MHD Poisson Bracket (Euler + Faraday + Lorentz)
# ======================================================================


class _IdealMHDPoisson(eqx.Module):
    """Matrix-free 2D compressible ideal MHD Quasi-Poisson operator.

    Satisfies ``L^T = -L``, ``L nabla S == 0``, ``L nabla M_tot == 0``, and exact
    topological divergence preservation ``d0^T(db_flux/dt) == 0`` via ``-d1^T(E_z)``.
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
        mx, my = cast(tuple[Array, Array], z_tree["m"])
        b_flux = cast(tuple[Array, Array], z_tree["b_flux"])
        s: Array = z_tree["s"]

        w0 = cast(Array, self.dec.volume_weights(0))
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        w2 = cast(Array, self.dec.volume_weights(2))

        v_rho_hat = v_tree["rho"] / w0
        vmx, vmy = cast(tuple[Array, Array], v_tree["m"])
        vm_hat = (vmx / w1x, vmy / w1y)
        vb = cast(tuple[Array, Array], v_tree["b_flux"])
        v_s_hat = v_tree["s"] / w0

        # 1. Compressible Euler blocks (rho <-> m, s <-> m, m <-> m)
        rfx, rfy = cast(tuple[Array, Array], self.dec.interp_0_to_1(rho))
        sfx, sfy = cast(tuple[Array, Array], self.dec.interp_0_to_1(s))

        drho = -self.dec.div_dual((rfx * vm_hat[0], rfy * vm_hat[1]))
        ds = -self.dec.div_dual((sfx * vm_hat[0], sfy * vm_hat[1]))
        gr_x, gr_y = cast(tuple[Array, Array], self.dec.grad(v_rho_hat))
        gs_x, gs_y = cast(tuple[Array, Array], self.dec.grad(v_s_hat))

        mm_comps = _euler_mm_bracket(self.dec, (mx, my), vm_hat)

        # 2. Ideal MHD induction & exact skew-adjoint Lorentz force (m <-> b_flux)
        b_pt = cast(tuple[Array, Array], self.dec.to_pointwise(1, self.dec.star1_inv(b_flux)))
        bx_2, by_2 = cast(tuple[Array, Array], self.dec.interp_face_to_cell(b_pt))
        vx_2, vy_2 = cast(tuple[Array, Array], self.dec.interp_face_to_cell(vm_hat))

        # Motional electric field E_z = -(v_hat x B)_z = B_x v_y - B_y v_x on 2-cells
        ez_mot = bx_2 * vy_2 - by_2 * vx_2
        db_flux = _d1_T_2d(self.dec, -ez_mot)

        # Exact negative skew-adjoint Lorentz force J x B = (-J_z B_y, +J_z B_x)
        jz = cast(Array, self.dec.d1(vb)) / w2
        lor_x, _ = cast(tuple[Array, Array], self.dec.interp_cell_to_face(jz * by_2))
        _, lor_y = cast(tuple[Array, Array], self.dec.interp_cell_to_face(jz * bx_2))

        dm = (
            -rfx * gr_x - sfx * gs_x + mm_comps[0] - lor_x,
            -rfy * gr_y - sfy * gs_y + mm_comps[1] + lor_y,
        )
        return self.space.flatten({"rho": drho, "m": dm, "b_flux": db_flux, "s": ds})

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
        return assert_float64(0.5 * (mat - mat.T), name="mhd_poisson_dense")


# ======================================================================
# Matrix-Free Dissipative Channels (Ohmic, Viscous, Fourier Heat)
# ======================================================================


class _MHDOhmicChannel(OnsagerChannel):
    """Matrix-free Ohmic resistivity + Joule heating channel preserving ``d0^T b_flux == 0``.

    Applies ``C_ohm v = d1(v_b) - d1(g_{E, b}) * interp_0_to_2(v_s_hat) / interp_0_to_2(T_hat)``,
    guaranteeing ``C_ohm g_E == 0`` identically and ``db_flux/dt = d1^T(r)`` so
    ``d0^T(db_flux/dt) == 0`` for both deterministic drift and stochastic ``noise_mv``.
    """

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    eta: Array
    cell_shape: tuple[int, int] = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _resolve_ge(
        self, z: Array, params: PyTree, grad_e: Array | None
    ) -> tuple[Array, Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        d1_geb = cast(Array, self.dec.d1(cast(tuple[Array, Array], ge_tree["b_flux"])))
        T_hat = ge_tree["s"] / w0
        return d1_geb, T_hat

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
        d1_geb, T_hat = self._resolve_ge(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        d1_vb = cast(Array, self.dec.d1(cast(tuple[Array, Array], v_tree["b_flux"])))
        vs_2 = _interp_0_to_2(self.dec, v_tree["s"] / w0)
        t_2 = _interp_0_to_2(self.dec, T_hat)
        return jnp.ravel(d1_vb - d1_geb * (vs_2 / t_2))

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        d1_geb, T_hat = self._resolve_ge(z, params, grad_e)
        w2 = cast(Array, self.dec.volume_weights(2))
        r = q.reshape(self.cell_shape)

        out_b = _d1_T_2d(self.dec, r)
        t_2 = _interp_0_to_2(self.dec, T_hat)
        out_s = -_interp_2_to_0(self.dec, (d1_geb / t_2) * (r / w2))

        zeros0 = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        zeros1 = (
            jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
            jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
        )
        return self.space.flatten({"rho": zeros0, "m": zeros1, "b_flux": out_b, "s": out_s})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        T_2 = _interp_0_to_2(self.dec, self._state_T(z, params))
        star2 = cast(Array, self.dec.star_weights(2))
        r = q.reshape(self.cell_shape)
        return jnp.ravel(self.eta * star2 * T_2 * r)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((math.prod(self.cell_shape),), dtype=jnp.float64)
        T_2 = _interp_0_to_2(self.dec, self._state_T(z, params))
        star2 = cast(Array, self.dec.star_weights(2))
        dw = dw_alpha.reshape(self.cell_shape)
        return jnp.ravel(jnp.sqrt(jnp.maximum(self.eta * star2 * T_2, 0.0)) * dw)


class _MHDViscousChannel(OnsagerChannel):
    """Matrix-free 2D viscous stress + viscous heating channel for ``ResistiveMHD2D``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    mu: Array
    zeta: Array
    diag_size: int = eqx.field(static=True)
    off_size: int = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _resolve_u_and_T(
        self, z: Array, params: PyTree, grad_e: Array | None
    ) -> tuple[tuple[Array, Array], Array]:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        ge_tree = self.space.unflatten(ge)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        gmx, gmy = cast(tuple[Array, Array], ge_tree["m"])
        return (gmx / w1x, gmy / w1y), ge_tree["s"] / w0

    def _state_T(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _unpack_q(self, q: Array) -> tuple[tuple[Array, Array], Array]:
        n0 = math.prod(self.dec.shape)
        return (
            q[:n0].reshape(self.dec.shape),
            q[n0 : 2 * n0].reshape(self.dec.shape),
        ), q[2 * n0 :].reshape(self.dec._axis_shape((0, 1)))

    def apply_c(
        self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        v_tree = self.space.unflatten(v)
        w0 = cast(Array, self.dec.volume_weights(0))
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        vmx, vmy = cast(tuple[Array, Array], v_tree["m"])
        vm_hat = (vmx / w1x, vmy / w1y)
        vs_hat = v_tree["s"] / w0

        d_vm = self.dec.strain_rate(vm_hat)
        d_u = self.dec.strain_rate(u_hat)
        r0 = vs_hat / T_hat
        q0 = d_vm.diag[0] - d_u.diag[0] * r0
        q1 = d_vm.diag[1] - d_u.diag[1] * r0
        r2 = _interp_0_to_2(self.dec, vs_hat) / _interp_0_to_2(self.dec, T_hat)
        q_off = d_vm.off_diag[0] - d_u.off_diag[0] * r2
        return jnp.concatenate([jnp.ravel(q0), jnp.ravel(q1), jnp.ravel(q_off)], axis=0)

    def apply_c_adj(
        self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        u_hat, T_hat = self._resolve_u_and_T(z, params, grad_e)
        d_u = self.dec.strain_rate(u_hat)
        (r0, r1), r_off = self._unpack_q(q)
        w0 = cast(Array, self.dec.volume_weights(0))
        w2 = cast(Array, self.dec.volume_weights(2))

        tau_tilde = SymmetricTensor(diag=(r0 / w0, r1 / w0), off_diag=(r_off / (2.0 * w2),), ndim=2)
        div_t = cast(tuple[Array, Array], self.dec.div_stress(tau_tilde))
        out_m = (-div_t[0], -div_t[1])

        t_2 = _interp_0_to_2(self.dec, T_hat)
        out_s = -(d_u.diag[0] * r0 + d_u.diag[1] * r1) / (w0 * T_hat) - _interp_2_to_0(
            self.dec, (d_u.off_diag[0] / t_2) * (r_off / w2)
        )
        zeros0 = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        zeros_b = (
            jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
            jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
        )
        return self.space.flatten({"rho": zeros0, "m": out_m, "b_flux": zeros_b, "s": out_s})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        w2 = cast(Array, self.dec.volume_weights(2))
        t_2 = _interp_0_to_2(self.dec, T_st)
        (q0, q1), q_off = self._unpack_q(q)
        tr = q0 + q1
        iso = self.zeta - (2.0 / 3.0) * self.mu
        wt0 = w0 * T_st
        g0 = wt0 * (2.0 * self.mu * q0 + iso * tr)
        g1 = wt0 * (2.0 * self.mu * q1 + iso * tr)
        g_off = 4.0 * self.mu * w2 * t_2 * q_off
        return jnp.concatenate([jnp.ravel(g0), jnp.ravel(g1), jnp.ravel(g_off)], axis=0)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((self.diag_size + self.off_size,), dtype=jnp.float64)
        T_st = self._state_T(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        w2 = cast(Array, self.dec.volume_weights(2))
        t_2 = _interp_0_to_2(self.dec, T_st)
        (d0, d1), d_off = self._unpack_q(dw_alpha)
        s_dev = jnp.sqrt(jnp.maximum(2.0 * self.mu, 0.0))
        s_iso = jnp.sqrt(jnp.maximum((2.0 / 3.0) * self.mu + 2.0 * self.zeta, 0.0))
        mean_d = 0.5 * (d0 + d1)
        swt0 = jnp.sqrt(jnp.maximum(w0 * T_st, 0.0))
        g0 = swt0 * (s_dev * (d0 - mean_d) + s_iso * mean_d)
        g1 = swt0 * (s_dev * (d1 - mean_d) + s_iso * mean_d)
        g_off = jnp.sqrt(jnp.maximum(4.0 * self.mu * w2 * t_2, 0.0)) * d_off
        return jnp.concatenate([jnp.ravel(g0), jnp.ravel(g1), jnp.ravel(g_off)], axis=0)


class _MHDHeatChannel(OnsagerChannel):
    """Matrix-free 2D Fourier heat conduction channel for ``ResistiveMHD2D``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    space: StateSpace
    potentials: ThermodynamicPotentials
    kappa: Array
    edge_sizes: tuple[int, int] = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _resolve_T(self, z: Array, params: PyTree, grad_e: Array | None) -> Array:
        ge = self.potentials.grad_energy(z, params) if grad_e is None else grad_e
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def _state_T(self, z: Array, params: PyTree) -> Array:
        ge = self.potentials.grad_energy(z, params)
        w0 = cast(Array, self.dec.volume_weights(0))
        return cast(Array, self.space.unflatten(ge)["s"]) / w0

    def apply_c(
        self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        T_hat = self._resolve_T(z, params, grad_e)
        w0 = cast(Array, self.dec.volume_weights(0))
        vs_hat = self.space.unflatten(v)["s"] / w0
        gx, gy = cast(tuple[Array, Array], self.dec.grad(vs_hat / T_hat))
        return jnp.concatenate([jnp.ravel(gx), jnp.ravel(gy)], axis=0)

    def apply_c_adj(
        self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
    ) -> Array:
        T_hat = self._resolve_T(z, params, grad_e)
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        sx, _ = self.edge_sizes
        rx = q[:sx].reshape(self.dec._axis_shape((0,)))
        ry = q[sx:].reshape(self.dec._axis_shape((1,)))
        out_s = -self.dec.div_dual((rx / w1x, ry / w1y)) / T_hat
        zeros0 = jnp.zeros(self.dec.shape, dtype=jnp.float64)
        zeros1 = (
            jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
            jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
        )
        return self.space.flatten({"rho": zeros0, "m": zeros1, "b_flux": zeros1, "s": out_s})

    def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
        T_st = self._state_T(z, params)
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        sx, _ = self.edge_sizes
        qx = q[:sx].reshape(self.dec._axis_shape((0,)))
        qy = q[sx:].reshape(self.dec._axis_shape((1,)))
        gx = w1x * self.kappa * _edge_geom_prod_2d(self.dec, T_st, 0) * qx
        gy = w1y * self.kappa * _edge_geom_prod_2d(self.dec, T_st, 1) * qy
        return jnp.concatenate([jnp.ravel(gx), jnp.ravel(gy)], axis=0)

    def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
        if self.noise_dim == 0:
            return jnp.zeros((sum(self.edge_sizes),), dtype=jnp.float64)
        T_st = self._state_T(z, params)
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))
        sx, _ = self.edge_sizes
        dx = dw_alpha[:sx].reshape(self.dec._axis_shape((0,)))
        dy = dw_alpha[sx:].reshape(self.dec._axis_shape((1,)))
        gx = jnp.sqrt(jnp.maximum(w1x * self.kappa * _edge_geom_prod_2d(self.dec, T_st, 0), 0.0)) * dx
        gy = jnp.sqrt(jnp.maximum(w1y * self.kappa * _edge_geom_prod_2d(self.dec, T_st, 1), 0.0)) * dy
        return jnp.concatenate([jnp.ravel(gx), jnp.ravel(gy)], axis=0)


# ======================================================================
# Public Builder: ResistiveMHD2D
# ======================================================================


class ResistiveMHD2D(eqx.Module):
    """2D compressible resistive MHD builder on ``StaggeredDECComplex``."""

    dec: StaggeredDECComplex = eqx.field(static=True)
    gamma: Array
    cv: Array
    mu0: Array
    eta: Array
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
        mu0: float = 1.0,
        eta: float = 0.05,
        mu: float = 0.02,
        zeta: float = 0.0,
        kappa: float = 0.01,
        rho_ref: float = 1.0,
        T_ref: float = 1.0,
        s_ref: float = 0.0,
    ) -> None:
        enable_float64()
        if dec.ndim != 2 or dec.bc not in ("periodic", "reflective"):
            raise ValueError(
                "ResistiveMHD2D requires a 2D complex with bc in ('periodic', 'reflective'); "
                f"got ndim={dec.ndim}, bc={dec.bc!r}."
            )
        g_val = _validate_positive(gamma, "gamma")
        if g_val <= 1.0:
            raise ValueError(f"Adiabatic index gamma must be > 1.0, got {g_val}.")
        self.dec = dec
        self.gamma = as_f64(g_val)
        self.cv = as_f64(_validate_positive(cv, "cv"))
        self.mu0 = as_f64(_validate_positive(mu0, "mu0"))
        self.eta = as_f64(_validate_nonneg(eta, "eta"))
        self.mu = as_f64(_validate_nonneg(mu, "mu"))
        self.zeta = as_f64(_validate_nonneg(zeta, "zeta"))
        self.kappa = as_f64(_validate_nonneg(kappa, "kappa"))
        self.rho_ref = as_f64(_validate_positive(rho_ref, "rho_ref"))
        self.T_ref = as_f64(_validate_positive(T_ref, "T_ref"))
        self.s_ref = as_f64(_validate_finite(s_ref, "s_ref"))

    @property
    def R_specific(self) -> Array:
        return (self.gamma - 1.0) * self.cv

    def state_space(self) -> StateSpace:
        e1 = (
            jnp.zeros(self.dec._axis_shape((0,)), dtype=jnp.float64),
            jnp.zeros(self.dec._axis_shape((1,)), dtype=jnp.float64),
        )
        return StateSpace.from_pytree(
            {
                "rho": jnp.ones(self.dec.shape, dtype=jnp.float64),
                "m": e1,
                "b_flux": e1,
                "s": jnp.zeros(self.dec.shape, dtype=jnp.float64),
            },
            positive_paths=("rho",),
        )

    def magnetic_flux_from_potential(self, a_z: ArrayLike) -> tuple[Array, Array]:
        """Construct strictly divergence-free magnetic flux ``b_flux = d1^T(A_z)`` from 2-cell ``A_z``."""
        az_arr = as_f64(assert_float64(a_z, name="a_z"))
        expected = self.dec._axis_shape((0, 1))
        if az_arr.shape != expected:
            raise ValueError(f"a_z must have shape {expected}, got {az_arr.shape}.")
        return _d1_T_2d(self.dec, az_arr)

    def magnetic_field(self, z: Array) -> tuple[Array, Array]:
        """Return pointwise staggered magnetic field ``(B_x, B_y)`` on 1-cells."""
        b_flux = cast(tuple[Array, Array], self.state_space().unflatten(z)["b_flux"])
        return cast(tuple[Array, Array], self.dec.to_pointwise(1, self.dec.star1_inv(b_flux)))

    def div_b(self, z: Array) -> Array:
        """Compute exact discrete magnetic divergence ``nabla_h . B = -(d0^T b_flux) / W_0``."""
        b_flux = cast(tuple[Array, Array], self.state_space().unflatten(z)["b_flux"])
        w0 = cast(Array, self.dec.volume_weights(0))
        return -_d0_T_2d(self.dec, b_flux) / w0

    def current_density(self, z: Array) -> Array:
        """Compute exact discrete out-of-plane current ``J_z = (1/mu0) * d1(star1_inv(b_flux)) / W_2``."""
        b_flux = cast(tuple[Array, Array], self.state_space().unflatten(z)["b_flux"])
        w2 = cast(Array, self.dec.volume_weights(2))
        return cast(Array, self.dec.d1(self.dec.star1_inv(b_flux))) / (self.mu0 * w2)

    def initial_state(
        self,
        rho: ArrayLike,
        velocity: tuple[Array, Array],
        temperature: ArrayLike,
        *,
        vector_potential: ArrayLike | None = None,
        b_flux: tuple[Array, Array] | None = None,
    ) -> Array:
        """Pack primitive fields and divergence-free magnetic field into flat state ``z``."""
        if (vector_potential is None) == (b_flux is None):
            raise ValueError("Provide exactly one of 'vector_potential' (A_z) or 'b_flux'.")
        rho_arr = as_f64(assert_float64(rho, name="rho"))
        t_arr = as_f64(assert_float64(temperature, name="temperature"))
        _check_positive_concrete(rho_arr, "rho")
        _check_positive_concrete(t_arr, "temperature")
        assert_float64(velocity, name="velocity")
        rfx, rfy = cast(tuple[Array, Array], self.dec.interp_0_to_1(rho_arr))
        m = (rfx * velocity[0], rfy * velocity[1])
        s_spec = self.s_ref + self.cv * jnp.log(t_arr / self.T_ref) - self.R_specific * jnp.log(
            rho_arr / self.rho_ref
        )
        s_arr = rho_arr * s_spec

        if vector_potential is not None:
            bf = self.magnetic_flux_from_potential(vector_potential)
        else:
            assert b_flux is not None
            assert_float64(b_flux, name="b_flux")
            bf = (as_f64(b_flux[0]), as_f64(b_flux[1]))

        return self.state_space().flatten({"rho": rho_arr, "m": m, "b_flux": bf, "s": s_arr})

    def energy_components(self, z: Array) -> dict[str, Array]:
        """Decompose total energy into internal, kinetic, and magnetic components."""
        tree = self.space_unflatten(z)
        rho: Array = tree["rho"]
        mx, my = cast(tuple[Array, Array], tree["m"])
        bx, by = cast(tuple[Array, Array], tree["b_flux"])
        s: Array = tree["s"]
        w0 = cast(Array, self.dec.volume_weights(0))
        w1x, w1y = cast(tuple[Array, Array], self.dec.volume_weights(1))

        temp = self.T_ref * jnp.power(rho / self.rho_ref, self.gamma - 1.0) * jnp.exp(
            (s / rho - self.s_ref) / self.cv
        )
        e_int = jnp.sum(w0 * rho * self.cv * temp)
        rfx, rfy = cast(tuple[Array, Array], self.dec.interp_0_to_1(rho))
        e_kin = 0.5 * (jnp.sum(w1x * mx * mx / rfx) + jnp.sum(w1y * my * my / rfy))
        hx, hy = cast(tuple[Array, Array], self.dec.star1_inv((bx, by)))
        e_mag = (0.5 / self.mu0) * (jnp.sum(bx * hx) + jnp.sum(by * hy))
        return {
            "internal": e_int,
            "kinetic": e_kin,
            "magnetic": e_mag,
            "total": e_int + e_kin + e_mag,
        }

    def space_unflatten(self, z: Array) -> dict[str, Any]:
        return cast(dict[str, Any], self.state_space().unflatten(z))

    def compile_generic(
        self,
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> GenericSystem:
        """Compile to a certified closed ``GenericSystem`` with exact ``div_h B == 0``."""
        space = self.state_space()
        casimirs = (_MHDMassCasimirFn(dec=self.dec, space=space),) if include_casimirs else ()
        potentials = ThermodynamicPotentials(
            energy_fn=_MHDEnergyFn(
                dec=self.dec,
                space=space,
                gamma=self.gamma,
                cv=self.cv,
                mu0=self.mu0,
                rho_ref=self.rho_ref,
                T_ref=self.T_ref,
                s_ref=self.s_ref,
            ),
            entropy_fn=_MHDEntropyFn(dec=self.dec, space=space),
            casimir_fns=casimirs,
        )
        poisson = _IdealMHDPoisson(dec=self.dec, space=space)

        cell_shape = cast(tuple[int, int], self.dec._axis_shape((0, 1)))
        n0 = math.prod(self.dec.shape)
        n_cells = math.prod(cell_shape)
        edge_sizes = (
            math.prod(self.dec._axis_shape((0,))),
            math.prod(self.dec._axis_shape((1,))),
        )

        channels: tuple[OnsagerChannel, ...] = (
            _MHDOhmicChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                eta=self.eta,
                cell_shape=cell_shape,
                noise_dim=n_cells if stochastic else 0,
            ),
            _MHDViscousChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                mu=self.mu,
                zeta=self.zeta,
                diag_size=2 * n0,
                off_size=n_cells,
                noise_dim=(2 * n0 + n_cells) if stochastic else 0,
            ),
            _MHDHeatChannel(
                dec=self.dec,
                space=space,
                potentials=potentials,
                kappa=self.kappa,
                edge_sizes=edge_sizes,
                noise_dim=sum(edge_sizes) if stochastic else 0,
            ),
        )
        return GenericSystem(
            potentials=potentials,
            poisson=poisson,
            onsager=ChannelSumOnsager(channels=channels),
            state_space=space,
        )


__all__ = ["ResistiveMHD2D"]
