"""Thermodynamically consistent Butler-Volmer electrode kinetics and ports."""

from __future__ import annotations

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.chemistry.thermodynamics import MixtureThermo
from dgeneric.core.operators import ZeroPoissonOperator
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GeneralizedGenericSystem, PortGenericSystem
from dgeneric.precision import as_f64, assert_float64

FARADAY_SI: float = 96485.33212331002

PyTree = Any


def _is_traced(x: object) -> bool:
    return isinstance(x, jax.core.Tracer)


def _validate_positive_concrete(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"'{name}' must be finite and strictly positive.")


def _validate_nonneg_concrete(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np < 0.0)):
        raise ValueError(f"'{name}' must be finite and non-negative.")


def _validate_finite_concrete(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))):
        raise ValueError(f"'{name}' must contain only finite values.")


# ---------------------------------------------------------------------------
# PyTree-transparent Equinox callables for PortGenericSystem & Double-Layer
# ---------------------------------------------------------------------------


class _ElectrodeEnergyFn(eqx.Module):
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        return z[self.u_slice][0]


class _ElectrodeEntropyFn(eqx.Module):
    thermo: MixtureThermo
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        return self.thermo.entropy(z[self.c_slice], z[self.u_slice][0])


class _DoubleLayerEnergyFn(eqx.Module):
    capacitance: Array
    v_offset: Array
    u_slice: slice = eqx.field(static=True)
    q_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        u = z[self.u_slice][0]
        q = z[self.q_slice][0]
        return u + 0.5 * (q * q) / self.capacitance - self.v_offset * q


class _DoubleLayerEntropyFn(eqx.Module):
    thermo: MixtureThermo
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        return self.thermo.entropy(z[self.c_slice], z[self.u_slice][0])


def _extract_electrode_port_controls(u_ext: PyTree) -> tuple[Array, Array]:
    """Return (applied_voltage V, optional external heat flux Q_ext)."""
    if isinstance(u_ext, dict):
        assert_float64(u_ext, name="u_ext")
        if "V" not in u_ext:
            raise KeyError("Electrode port u_ext dict must contain key 'V'.")
        v_app = as_f64(u_ext["V"])
        q_ext = as_f64(u_ext.get("Q_ext", 0.0))
        return v_app, q_ext
    assert_float64(u_ext, name="u_ext")
    return as_f64(u_ext), jnp.asarray(0.0, dtype=jnp.float64)


def _extract_dl_port_controls(u_ext: PyTree) -> tuple[Array, Array]:
    """Return (external circuit current I_ext, external heat flux Q_ext)."""
    if isinstance(u_ext, dict):
        assert_float64(u_ext, name="u_ext")
        i_ext = as_f64(u_ext.get("I_ext", 0.0))
        q_ext = as_f64(u_ext.get("Q_ext", 0.0))
        return i_ext, q_ext
    assert_float64(u_ext, name="u_ext")
    return as_f64(u_ext), jnp.asarray(0.0, dtype=jnp.float64)


class _VoltagePortOperatorFn(eqx.Module):
    electrode: ButlerVolmerElectrode
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        _grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        v_app, q_ext = _extract_electrode_port_controls(u_ext)
        c, u = z[self.c_slice], z[self.u_slice][0]
        T = self.electrode.thermo.temperature(c, u)
        current = self.electrode.current(c, T, v_app)
        dc = -self.electrode.stoich * (
            current / (self.electrode.n_electrons * self.electrode.faraday)
        )
        v_eff = v_app - self.electrode.v_offset
        du = v_eff * current + q_ext
        out = jnp.zeros_like(z)
        out = out.at[self.c_slice].set(dc)
        return out.at[self.u_slice].set(jnp.asarray([du], dtype=jnp.float64))


class _VoltagePortPowerFn(eqx.Module):
    electrode: ButlerVolmerElectrode
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        v_app, q_ext = _extract_electrode_port_controls(u_ext)
        c, u = z[self.c_slice], z[self.u_slice][0]
        T = self.electrode.thermo.temperature(c, u)
        v_eff = v_app - self.electrode.v_offset
        return v_eff * self.electrode.current(c, T, v_app) + q_ext


class _VoltagePortEntropyFluxFn(eqx.Module):
    electrode: ButlerVolmerElectrode
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        v_app, q_ext = _extract_electrode_port_controls(u_ext)
        c, u = z[self.c_slice], z[self.u_slice][0]
        T = self.electrode.thermo.temperature(c, u)
        mu = self.electrode.thermo.chemical_potential(c, T)
        current = self.electrode.current(c, T, v_app)
        dc = -self.electrode.stoich * (
            current / (self.electrode.n_electrons * self.electrode.faraday)
        )
        v_eff = v_app - self.electrode.v_offset
        du = v_eff * current + q_ext
        return (du - jnp.dot(mu, dc)) / T


class _DoubleLayerDissipationFn(eqx.Module):
    """Mielke cosh dissipation potential for double-layer Butler-Volmer transfer.

    State z contains (c, u, q) at slices (c_slice, u_slice, q_slice) where
    E(z) = u + q^2 / (2 C_dl) and V = q / C_dl.
    Direction w_BV satisfies grad_E^T w_BV == 0 identically.
    """

    electrode: ButlerVolmerElectrode
    capacitance: Array
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)
    q_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, xi: Array, _params: PyTree = None) -> Array:
        c = z[self.c_slice]
        u = z[self.u_slice][0]
        q = z[self.q_slice][0]
        T = self.electrode.thermo.temperature(c, u)
        v_eff = q / self.capacitance - self.electrode.v_offset
        n_f = self.electrode.n_electrons * self.electrode.faraday
        w_bv = jnp.zeros_like(z)
        w_bv = w_bv.at[self.c_slice].set(-self.electrode.stoich / n_f)
        w_bv = w_bv.at[self.u_slice].set(jnp.asarray([v_eff], dtype=jnp.float64))
        w_bv = w_bv.at[self.q_slice].set(jnp.asarray([-1.0], dtype=jnp.float64))

        i0 = self.electrode.exchange_current(c, T)
        R = self.electrode.thermo.R
        xi_bv = (n_f / R) * jnp.dot(w_bv, xi)
        if self.electrode.alpha == 0.5:
            return (4.0 * R * i0 / n_f) * (jnp.cosh(0.5 * xi_bv) - 1.0)
        alpha = self.electrode.alpha
        one_m_a = 1.0 - alpha
        term_a = (jnp.exp(alpha * xi_bv) - 1.0) / alpha
        term_c = (jnp.exp(-one_m_a * xi_bv) - 1.0) / one_m_a
        return (R * i0 / n_f) * (term_a + term_c)


class _DoubleLayerPortOperatorFn(eqx.Module):
    u_slice: slice = eqx.field(static=True)
    q_slice: slice = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        _grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        i_ext, q_ext = _extract_dl_port_controls(u_ext)
        out = jnp.zeros_like(z)
        out = out.at[self.u_slice].set(jnp.asarray([q_ext], dtype=jnp.float64))
        return out.at[self.q_slice].set(jnp.asarray([i_ext], dtype=jnp.float64))


class _DoubleLayerPortPowerFn(eqx.Module):
    capacitance: Array
    v_offset: Array
    q_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        i_ext, q_ext = _extract_dl_port_controls(u_ext)
        v_eff = z[self.q_slice][0] / self.capacitance - self.v_offset
        return v_eff * i_ext + q_ext


class _DoubleLayerPortEntropyFluxFn(eqx.Module):
    thermo: MixtureThermo
    c_slice: slice = eqx.field(static=True)
    u_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        _, q_ext = _extract_dl_port_controls(u_ext)
        T = self.thermo.temperature(z[self.c_slice], z[self.u_slice][0])
        return q_ext / T


class ButlerVolmerElectrode(eqx.Module):
    """Thermodynamically consistent Butler-Volmer electrochemical interface.

    Models the half-cell reaction:
        sum_i reactant_stoich_i X_i + n_e e^- <-> sum_i product_stoich_i X_i
    with net species stoichiometry ``stoich = product_stoich - reactant_stoich``,
    Nernst equilibrium potential:
        V_eq(c, T) = -stoich^T mu(c, T) / (n_e F) + V_offset,
    overpotential eta = V - V_eq, dimensionless affinity xi = n_e F eta / (R T),
    symmetric sinh(xi/2) (or asymmetric alpha in (0, 1)) Faradaic current:
        I = 2 I_0(c, T) sinh(xi / 2)   (alpha = 0.5),
    and exact non-negative overpotential entropy production:
        Sigma = I * eta / T >= 0.
    """

    thermo: MixtureThermo
    stoich: Array
    reactant_orders: Array
    product_orders: Array
    i0_ref: Array
    n_electrons: float = eqx.field(static=True)
    alpha: float = eqx.field(static=True)
    faraday: float = eqx.field(static=True)
    activation_energy: Array
    area: Array
    v_offset: Array

    def __init__(
        self,
        thermo: MixtureThermo,
        stoich: ArrayLike,
        *,
        exchange_current_density: ArrayLike = 1.0,
        area: ArrayLike = 1.0,
        n_electrons: float = 1.0,
        alpha: float = 0.5,
        faraday: float = FARADAY_SI,
        activation_energy: ArrayLike = 0.0,
        v_offset: ArrayLike = 0.0,
        reactant_orders: ArrayLike | None = None,
        product_orders: ArrayLike | None = None,
    ) -> None:
        assert_float64(
            (
                stoich,
                exchange_current_density,
                area,
                activation_energy,
                v_offset,
                reactant_orders,
                product_orders,
            ),
            name="butler_volmer_inputs",
        )
        n_e = float(n_electrons)
        alpha_f = float(alpha)
        faraday_f = float(faraday)
        if n_e <= 0.0 or not math.isfinite(n_e):
            raise ValueError(f"n_electrons must be finite and positive; got {n_e}.")
        if not (0.0 < alpha_f < 1.0) or not math.isfinite(alpha_f):
            raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha_f}.")
        if faraday_f <= 0.0 or not math.isfinite(faraday_f):
            raise ValueError(f"faraday must be finite and positive; got {faraday_f}.")

        nu = as_f64(stoich)
        if nu.shape != (thermo.n_species,):
            raise ValueError(f"stoich must have shape ({thermo.n_species},); got {nu.shape}.")
        _validate_finite_concrete(nu, "stoich")

        if reactant_orders is None:
            r_ord = jnp.maximum(-nu, 0.0)
        else:
            r_ord = as_f64(reactant_orders)
            if r_ord.shape != (thermo.n_species,):
                raise ValueError(f"reactant_orders shape {r_ord.shape} != ({thermo.n_species},).")
            _validate_nonneg_concrete(r_ord, "reactant_orders")

        if product_orders is None:
            p_ord = jnp.maximum(nu, 0.0)
        else:
            p_ord = as_f64(product_orders)
            if p_ord.shape != (thermo.n_species,):
                raise ValueError(f"product_orders shape {p_ord.shape} != ({thermo.n_species},).")
            _validate_nonneg_concrete(p_ord, "product_orders")

        j0 = as_f64(exchange_current_density)
        area_arr = as_f64(area)
        ea_arr = as_f64(activation_energy)
        v_off = as_f64(v_offset)
        for nm, sc in (
            ("exchange_current_density", j0),
            ("area", area_arr),
            ("activation_energy", ea_arr),
            ("v_offset", v_off),
        ):
            if sc.shape != ():
                raise ValueError(f"'{nm}' must be a scalar float64 value; got shape {sc.shape}.")
        _validate_positive_concrete(j0, "exchange_current_density")
        _validate_positive_concrete(area_arr, "area")
        _validate_finite_concrete(ea_arr, "activation_energy")
        _validate_finite_concrete(v_off, "v_offset")

        self.thermo = thermo
        self.stoich = nu
        self.reactant_orders = r_ord
        self.product_orders = p_ord
        self.i0_ref = j0
        self.area = area_arr
        self.n_electrons = n_e
        self.alpha = alpha_f
        self.faraday = faraday_f
        self.activation_energy = ea_arr
        self.v_offset = v_off

    def equilibrium_potential(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Compute exact Nernst equilibrium potential V_eq(c, T)."""
        assert_float64((c, T), name="nernst_inputs")
        c_arr = as_f64(c)
        T_arr = as_f64(T)
        mu = self.thermo.chemical_potential(c_arr, T_arr)
        return -jnp.einsum("i,...i->...", self.stoich, mu) / (
            self.n_electrons * self.faraday
        ) + self.v_offset

    def overpotential(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Compute electrode overpotential eta = V - V_eq(c, T)."""
        assert_float64(V, name="V")
        return as_f64(V) - self.equilibrium_potential(c, T)

    def exchange_current(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Compute concentration- and temperature-dependent exchange current I_0(c, T) > 0."""
        assert_float64((c, T), name="exchange_current_inputs")
        c_arr = as_f64(c)
        T_arr = as_f64(T)
        act = self.thermo.activity_coefficients(c_arr, T_arr) * (c_arr / self.thermo.c_ref)
        a_ox = jnp.prod(
            jnp.where(self.reactant_orders == 0.0, 1.0, jnp.power(act, self.reactant_orders)),
            axis=-1,
        )
        a_red = jnp.prod(
            jnp.where(self.product_orders == 0.0, 1.0, jnp.power(act, self.product_orders)),
            axis=-1,
        )
        conc_factor = jnp.power(a_ox, self.alpha) * jnp.power(a_red, 1.0 - self.alpha)
        arrh = jnp.exp(
            -(self.activation_energy / self.thermo.R) * (1.0 / T_arr - 1.0 / self.thermo.T_ref)
        )
        return self.area * self.i0_ref * conc_factor * arrh

    def dimensionless_affinity(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Compute dimensionless electrochemical affinity xi = n_e F eta / (R T)."""
        T_arr = as_f64(T)
        eta = self.overpotential(c, T_arr, V)
        return (self.n_electrons * self.faraday * eta) / (self.thermo.R * T_arr)

    def current(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Evaluate Butler-Volmer Faradaic current I(c, T, V).

        For alpha = 0.5: I = 2 I_0(c, T) sinh(xi / 2).
        For general alpha in (0, 1): I = I_0 (exp(alpha xi) - exp(-(1 - alpha) xi)).
        """
        xi = self.dimensionless_affinity(c, T, V)
        i0 = self.exchange_current(c, T)
        if self.alpha == 0.5:
            return 2.0 * i0 * jnp.sinh(0.5 * xi)
        return i0 * (jnp.exp(self.alpha * xi) - jnp.exp(-(1.0 - self.alpha) * xi))

    def molar_reaction_rate(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Faradaic oxidation molar rate I / (n_e F) so dc/dt = -stoich * rate."""
        return self.current(c, T, V) / (self.n_electrons * self.faraday)

    def electrical_power(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Electrical power P_elec = V * I supplied to the electrode interface."""
        assert_float64(V, name="V")
        v_arr = as_f64(V)
        return v_arr * self.current(c, T, v_arr)

    def entropy_production(self, c: ArrayLike, T: ArrayLike, V: ArrayLike) -> Array:
        """Exact non-negative overpotential entropy production Sigma = I * eta / T >= 0."""
        T_arr = as_f64(T)
        eta = self.overpotential(c, T_arr, V)
        i_val = self.current(c, T_arr, V)
        return (i_val * eta) / T_arr

    def dissipation_potential(self, c: ArrayLike, T: ArrayLike, xi_bv: ArrayLike) -> Array:
        """Scalar Mielke dual dissipation potential Psi*(c, T, xi_bv) in Butler-Volmer affinity."""
        assert_float64((c, T, xi_bv), name="bv_dissipation_inputs")
        xi = as_f64(xi_bv)
        i0 = self.exchange_current(c, T)
        n_f = self.n_electrons * self.faraday
        R = self.thermo.R
        if self.alpha == 0.5:
            return (4.0 * R * i0 / n_f) * (jnp.cosh(0.5 * xi) - 1.0)
        one_m_a = 1.0 - self.alpha
        return (R * i0 / n_f) * (
            (jnp.exp(self.alpha * xi) - 1.0) / self.alpha
            + (jnp.exp(-one_m_a * xi) - 1.0) / one_m_a
        )

    def to_port_system(self) -> PortGenericSystem:
        """Compile to a voltage-controlled PortGenericSystem over state z = (c, u).

        External input u_ext is applied terminal potential V (scalar float64) or
        ``{"V": V, "Q_ext": Q_ext}``.
        """
        n_sp = self.thermo.n_species
        space = StateSpace.from_pytree(
            {"c": jnp.ones((n_sp,), dtype=jnp.float64), "u": jnp.asarray(0.0, dtype=jnp.float64)},
            positive_paths=("c",),
        )
        c_slice = space.slices["c"]
        u_slice = space.slices["u"]
        potentials = ThermodynamicPotentials(
            energy_fn=_ElectrodeEnergyFn(u_slice=u_slice),
            entropy_fn=_ElectrodeEntropyFn(thermo=self.thermo, c_slice=c_slice, u_slice=u_slice),
        )
        base = GeneralizedGenericSystem(
            potentials=potentials,
            poisson=ZeroPoissonOperator(),
            dissipation_potential_fn=_ZeroDissipationFn(),
            state_space=space,
        )
        return PortGenericSystem(
            base=base,
            port_operator_fn=_VoltagePortOperatorFn(
                electrode=self, c_slice=c_slice, u_slice=u_slice
            ),
            port_power_fn=_VoltagePortPowerFn(
                electrode=self, c_slice=c_slice, u_slice=u_slice
            ),
            port_entropy_flux_fn=_VoltagePortEntropyFluxFn(
                electrode=self, c_slice=c_slice, u_slice=u_slice
            ),
        )

    def to_double_layer_system(self, capacitance: ArrayLike = 1.0) -> PortGenericSystem:
        """Compile to a double-layer PortGenericSystem over state (c, u, q).

        Internal Butler-Volmer charge transfer is modeled as a closed GeneralizedGenericSystem
        conserving total energy E = u + q^2 / (2 C_dl) identically (dE_int == 0) with internal
        entropy production Sigma = I * eta / T >= 0, while u_ext supplies external circuit
        current I_ext and thermal flux Q_ext (P_ext = V_dl * I_ext + Q_ext).
        """
        assert_float64(capacitance, name="capacitance")
        c_dl = as_f64(capacitance)
        if c_dl.shape != ():
            raise ValueError(f"capacitance must be scalar; got shape {c_dl.shape}.")
        _validate_positive_concrete(c_dl, "capacitance")

        n_sp = self.thermo.n_species
        space = StateSpace.from_pytree(
            {
                "c": jnp.ones((n_sp,), dtype=jnp.float64),
                "u": jnp.asarray(0.0, dtype=jnp.float64),
                "q": jnp.asarray(0.0, dtype=jnp.float64),
            },
            positive_paths=("c",),
        )
        c_slice = space.slices["c"]
        u_slice = space.slices["u"]
        q_slice = space.slices["q"]
        potentials = ThermodynamicPotentials(
            energy_fn=_DoubleLayerEnergyFn(
                capacitance=c_dl, v_offset=self.v_offset, u_slice=u_slice, q_slice=q_slice
            ),
            entropy_fn=_DoubleLayerEntropyFn(
                thermo=self.thermo, c_slice=c_slice, u_slice=u_slice
            ),
        )
        base = GeneralizedGenericSystem(
            potentials=potentials,
            poisson=ZeroPoissonOperator(),
            dissipation_potential_fn=_DoubleLayerDissipationFn(
                electrode=self,
                capacitance=c_dl,
                c_slice=c_slice,
                u_slice=u_slice,
                q_slice=q_slice,
            ),
            state_space=space,
        )
        return PortGenericSystem(
            base=base,
            port_operator_fn=_DoubleLayerPortOperatorFn(u_slice=u_slice, q_slice=q_slice),
            port_power_fn=_DoubleLayerPortPowerFn(
                capacitance=c_dl, v_offset=self.v_offset, q_slice=q_slice
            ),
            port_entropy_flux_fn=_DoubleLayerPortEntropyFluxFn(
                thermo=self.thermo, c_slice=c_slice, u_slice=u_slice
            ),
        )


class _ZeroDissipationFn(eqx.Module):
    def __call__(self, z: Array, _xi: Array, _params: PyTree = None) -> Array:
        del z
        return jnp.asarray(0.0, dtype=jnp.float64)
