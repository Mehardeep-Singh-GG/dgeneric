"""Thermodynamically certified chemical kinetics for GENERIC & Generalized GENERIC.

Compiles reversible mass-action reaction networks into:
- Closed ``GenericSystem`` using log-mean ``ChannelSumOnsager`` ($M_{\\text{chem}}$)
  with exact adiabatic energy conservation ($\\nabla E \\cdot w_r \\equiv 0$).
- Closed ``GeneralizedGenericSystem`` using Mielke's convex $\\cosh$ dual
  dissipation potential $\\Psi^*(z, \\xi)$.
- Open ``PortGenericSystem`` for non-isothermal CSTRs and driven chemostat
  networks (ADR-004).

Enforces strict Wegscheider-Lewis cycle detailed-balance verification unless
``allow_open_chemostat=True``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike
from scipy.optimize import linprog

from dgeneric.chemistry.logmean import log_mean
from dgeneric.chemistry.thermodynamics import (
    GAS_CONSTANT_SI,
    STANDARD_TEMP_SI,
    IdealMixtureThermo,
    MixtureThermo,
)
from dgeneric.core.operators import (
    ChannelSumOnsager,
    OnsagerChannel,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.precision import as_f64, assert_float64

PyTree = Any

_ARROWS = ("<->", "<=>", "⇌", "=", "->")
_COEFF_PATTERN = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*(?:\*\s*)?([A-Za-z_][A-Za-z0-9_+\-^()]*)\s*$"
)


def _is_traced(x: object) -> bool:
    return isinstance(x, jax.core.Tracer)


def _validate_positive_array(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(f"'{name}' must be finite and strictly positive.")


def _validate_nonneg_array(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np < 0.0)):
        raise ValueError(f"'{name}' must be finite and non-negative.")


def _validate_finite_array(arr: Array, name: str) -> None:
    if _is_traced(arr):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))):
        raise ValueError(f"'{name}' must contain only finite values.")


def _parse_side_terms(side_str: str) -> dict[str, float]:
    s = side_str.strip()
    if not s or s in ("0", "emptyset", "∅"):
        return {}
    raw_terms = [
        tok.strip()
        for tok in re.split(r"\s+\+\s+|(?<=[A-Za-z0-9_)])\+(?=[A-Za-z0-9_(])", s)
        if tok.strip()
    ]
    counts: dict[str, float] = {}
    for term in raw_terms:
        if term in ("0", "emptyset", "∅"):
            continue
        match = _COEFF_PATTERN.match(term)
        if match:
            coeff = float(match.group(1))
            sp = match.group(2).strip()
        else:
            coeff = 1.0
            sp = term
        if not sp or not re.match(r"^[A-Za-z_][A-Za-z0-9_+\-^()]*$", sp):
            raise ValueError(f"Invalid species token {term!r} in reaction side {side_str!r}.")
        if coeff < 0.0 or not math.isfinite(coeff):
            raise ValueError(f"Invalid stoichiometric coefficient {coeff} in {term!r}.")
        counts[sp] = counts.get(sp, 0.0) + coeff
    return counts


def _parse_equation(eq: str) -> tuple[dict[str, float], dict[str, float], bool]:
    """Parse one chemical equation string -> (reactants, products, is_explicit_reversible)."""
    found_arrow: str | None = None
    for arrow in _ARROWS:
        if arrow in eq:
            parts = eq.split(arrow)
            if len(parts) != 2:
                raise ValueError(f"Reaction equation must contain a single arrow: {eq!r}.")
            found_arrow = arrow
            lhs, rhs = parts[0], parts[1]
            break
    if found_arrow is None:
        raise ValueError(f"Reaction equation {eq!r} must contain one of {_ARROWS}.")
    reactants = _parse_side_terms(lhs)
    products = _parse_side_terms(rhs)
    if not reactants and not products:
        raise ValueError(f"Reaction equation {eq!r} has empty reactants and products.")
    is_reversible = found_arrow != "->"
    return reactants, products, is_reversible


def _cycle_basis_and_moieties(net_stoich_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute orthonormal bases for ker(N^T) (cycles) and ker(N) (conserved moieties)."""
    n_rxn, n_sp = net_stoich_np.shape
    u_l, s_l, _ = np.linalg.svd(net_stoich_np, full_matrices=True)
    tol_l = 1e-12 * max(1.0, float(s_l[0]) if s_l.size > 0 else 1.0) * max(n_rxn, n_sp)
    rank_l = int(np.sum(s_l > tol_l))
    cycles = u_l[:, rank_l:].T

    _, s_r, vt_r = np.linalg.svd(net_stoich_np, full_matrices=True)
    tol_r = 1e-12 * max(1.0, float(s_r[0]) if s_r.size > 0 else 1.0) * max(n_rxn, n_sp)
    rank_r = int(np.sum(s_r > tol_r))
    moieties = vt_r[rank_r:, :]
    return np.asarray(cycles, dtype=np.float64), np.asarray(moieties, dtype=np.float64)


def _solve_positive_cv(
    net_np: np.ndarray,
    target_cv: np.ndarray,
    R_val: float,
    tol: float,
) -> np.ndarray | None:
    """Find strictly positive species heat capacities cv > 0 solving N cv = target_cv."""
    _, n_sp = net_np.shape
    scale = max(1.0, float(np.max(np.abs(target_cv))) if target_cv.size > 0 else 1.0)
    uniform = np.full((n_sp,), 1.5 * R_val, dtype=np.float64)
    if float(np.max(np.abs(net_np @ uniform - target_cv))) <= tol * scale:
        return uniform

    cv_part, _, _, _ = np.linalg.lstsq(net_np, target_cv, rcond=None)
    if float(np.max(np.abs(net_np @ cv_part - target_cv))) > tol * scale:
        return None

    _, moieties = _cycle_basis_and_moieties(net_np)
    k_mat = moieties.T  # (n_sp, n_null)
    if k_mat.shape[1] == 0:
        if bool(np.all(cv_part > 1e-12 * R_val)):
            return np.asarray(cv_part, dtype=np.float64)
        return None

    n_null = k_mat.shape[1]
    c_sum = k_mat.T @ np.ones((n_sp,), dtype=np.float64)
    res1 = linprog(
        c_sum,
        A_ub=-k_mat,
        b_ub=cv_part - 1.5 * R_val,
        bounds=[(None, None)] * n_null,
        method="highs",
    )
    if res1.success and res1.x is not None:
        cv_sol = np.asarray(cv_part + k_mat @ res1.x, dtype=np.float64)
        if (
            bool(np.all(cv_sol > 1e-12 * R_val))
            and float(np.max(np.abs(net_np @ cv_sol - target_cv))) <= tol * scale
        ):
            return cv_sol

    c_obj = np.concatenate([1e-6 * c_sum, np.array([-1.0], dtype=np.float64)])
    a_ub = np.hstack([-k_mat, np.ones((n_sp, 1), dtype=np.float64)])
    bounds = [(None, None)] * n_null + [(0.0, 1.5 * R_val)]
    res2 = linprog(c_obj, A_ub=a_ub, b_ub=cv_part, bounds=bounds, method="highs")
    if not res2.success or res2.x is None or float(res2.x[-1]) <= 1e-12 * R_val:
        return None
    cv_sol2 = np.asarray(cv_part + k_mat @ res2.x[:n_null], dtype=np.float64)
    if float(np.max(np.abs(net_np @ cv_sol2 - target_cv))) > tol * scale:
        return None
    return cv_sol2


def _broadcast_rxn_vec(arr: Array, n_rxn: int, name: str) -> Array:
    if arr.ndim == 0:
        return jnp.full((n_rxn,), arr, dtype=jnp.float64)
    if arr.shape != (n_rxn,):
        raise ValueError(f"'{name}' must have shape ({n_rxn},) or scalar; got {arr.shape}.")
    return arr


def _unpack_arrhenius(
    spec: tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike],
    n_rxn: int,
    name: str,
) -> tuple[Array, Array, Array]:
    assert_float64(spec, name=name)
    if len(spec) == 2:
        a_raw, ea_raw = spec
        b_arr = jnp.zeros((n_rxn,), dtype=jnp.float64)
    elif len(spec) == 3:
        a_raw, b_raw, ea_raw = spec
        b_arr = _broadcast_rxn_vec(as_f64(b_raw), n_rxn, f"{name}.beta")
    else:
        raise ValueError(f"{name} must be (A, Ea) or (A, beta, Ea); got length {len(spec)}.")
    a_arr = _broadcast_rxn_vec(as_f64(a_raw), n_rxn, f"{name}.A")
    ea_arr = _broadcast_rxn_vec(as_f64(ea_raw), n_rxn, f"{name}.Ea")
    _validate_positive_array(a_arr, f"{name}.A")
    _validate_finite_array(b_arr, f"{name}.beta")
    _validate_finite_array(ea_arr, f"{name}.Ea")
    return a_arr, b_arr, ea_arr


def _eval_arrhenius(
    A: Array,
    beta: Array,
    Ea: Array,
    T: Array,
    R: float,
) -> Array:
    T_f = as_f64(T)
    return A * (T_f**beta) * jnp.exp(-Ea / (R * T_f))


def _species_activities(thermo: MixtureThermo, c: Array, T: Array) -> Array:
    gamma = thermo.activity_coefficients(c, T)
    return gamma * (c / thermo.c_ref)


def _mass_action_monomials(activities: Array, stoich_mat: Array) -> Array:
    safe_pow = jnp.where(stoich_mat == 0.0, 1.0, jnp.power(activities[None, :], stoich_mat))
    return jnp.prod(safe_pow, axis=-1)


def _pack_chem_vec(
    c_vec: Array,
    theta_scalar: Array,
    c_slice: slice,
    theta_slice: slice,
    dim: int,
) -> Array:
    out = jnp.zeros((dim,), dtype=jnp.float64)
    out = out.at[c_slice].set(c_vec)
    return out.at[theta_slice].set(jnp.asarray([theta_scalar], dtype=jnp.float64))


# ---------------------------------------------------------------------------
# PyTree-transparent Equinox callables for GenericSystem / GeneralizedGenericSystem
# ---------------------------------------------------------------------------


class _ChemicalEnergyFn(eqx.Module):
    """Total internal energy E(z) for (c, u) or (c, T) chemical state spaces."""

    thermo: MixtureThermo
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        theta = z[self.theta_slice][0]
        if self.state_var == "u":
            return theta
        return self.thermo.internal_energy(z[self.c_slice], theta)


class _ChemicalEntropyFn(eqx.Module):
    """Total thermodynamic entropy S(z) for (c, u) or (c, T) chemical state spaces."""

    thermo: MixtureThermo
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        if self.state_var == "u":
            return self.thermo.entropy(c, theta)
        return self.thermo.entropy_from_T(c, theta)


class _LinearCasimirFn(eqx.Module):
    """Linear stoichiometric conservation invariant C(z) = w^T c."""

    weights: Array
    c_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, _params: PyTree = None) -> Array:
        return jnp.dot(self.weights, z[self.c_slice])


def _reaction_direction_vector(
    nu_r: Array,
    z: Array,
    thermo: MixtureThermo,
    state_var: Literal["u", "T"],
    c_slice: slice,
    theta_slice: slice,
    grad_e: Array | None,
) -> Array:
    """Construct w_r orthogonal to grad_e so w_r^T grad_e == 0 identically."""
    dim = z.shape[0]
    if state_var == "u" and grad_e is None:
        return _pack_chem_vec(
            nu_r, jnp.asarray(0.0, dtype=jnp.float64), c_slice, theta_slice, dim
        )
    if grad_e is None:
        ge = jax.grad(
            lambda zz: thermo.internal_energy(zz[c_slice], zz[theta_slice][0])
        )(z)
    else:
        ge = grad_e
    ge_c = ge[c_slice]
    ge_theta = ge[theta_slice][0]
    theta_coupling = -jnp.dot(nu_r, ge_c) / ge_theta
    return _pack_chem_vec(nu_r, theta_coupling, c_slice, theta_slice, dim)


class ReactionOnsagerChannel(OnsagerChannel):
    """Single-reaction log-mean Onsager channel w_r (Lambda(R^+, R^-) / R) w_r^T."""

    thermo: MixtureThermo
    reactant_stoich_r: Array
    product_stoich_r: Array
    net_stoich_r: Array
    a_f: Array
    beta_f: Array
    ea_f: Array
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)
    noise_dim: int = eqx.field(static=True)

    def _rates_r(self, z: Array) -> tuple[Array, Array]:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        T = self.thermo.temperature(c, theta) if self.state_var == "u" else theta
        kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T, self.thermo.R)
        keq = self.thermo.equilibrium_constant(self.net_stoich_r, T)
        kr = kf / keq
        act = _species_activities(self.thermo, c, T)
        rp = kf * jnp.prod(
            jnp.where(self.reactant_stoich_r == 0.0, 1.0, jnp.power(act, self.reactant_stoich_r))
        )
        rm = kr * jnp.prod(
            jnp.where(self.product_stoich_r == 0.0, 1.0, jnp.power(act, self.product_stoich_r))
        )
        return rp, rm

    def apply_c(
        self,
        z: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        del params
        w_r = _reaction_direction_vector(
            self.net_stoich_r,
            z,
            self.thermo,
            self.state_var,
            self.c_slice,
            self.theta_slice,
            grad_e,
        )
        return jnp.asarray([jnp.dot(w_r, v)], dtype=jnp.float64)

    def apply_c_adj(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        del params
        w_r = _reaction_direction_vector(
            self.net_stoich_r,
            z,
            self.thermo,
            self.state_var,
            self.c_slice,
            self.theta_slice,
            grad_e,
        )
        return as_f64(q)[0] * w_r

    def apply_gamma(
        self,
        z: Array,
        q: Array,
        params: PyTree = None,
    ) -> Array:
        del params
        rp, rm = self._rates_r(z)
        gamma_r = log_mean(rp, rm) / self.thermo.R
        return gamma_r * as_f64(q)

    def apply_gamma_sqrt(
        self,
        z: Array,
        dw_alpha: Array,
        params: PyTree = None,
    ) -> Array:
        del params
        if self.noise_dim == 0 and dw_alpha.shape == (0,):
            return jnp.zeros((0,), dtype=jnp.float64)
        rp, rm = self._rates_r(z)
        gamma_r = log_mean(rp, rm) / self.thermo.R
        return jnp.sqrt(gamma_r) * as_f64(dw_alpha)


class _MielkeCoshDissipationFn(eqx.Module):
    """Convex dual dissipation potential Psi*(z, xi) = sum_r 4 R sqrt(R+ R-) (cosh(w_r^T xi / 2R) - 1)."""

    thermo: MixtureThermo
    reactant_stoich: Array
    product_stoich: Array
    net_stoich: Array
    a_f: Array
    beta_f: Array
    ea_f: Array
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, xi: Array, _params: PyTree = None) -> Array:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        T = self.thermo.temperature(c, theta) if self.state_var == "u" else theta
        kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T, self.thermo.R)
        keq = self.thermo.equilibrium_constant(self.net_stoich, T)
        kr = kf / keq
        act = _species_activities(self.thermo, c, T)
        rp = kf * _mass_action_monomials(act, self.reactant_stoich)
        rm = kr * _mass_action_monomials(act, self.product_stoich)

        xi_c = xi[self.c_slice]
        xi_theta = xi[self.theta_slice][0]
        if self.state_var == "u":
            xi_r = jnp.einsum("ri,i->r", self.net_stoich, xi_c)
        else:
            ge = jax.grad(
                lambda zz: self.thermo.internal_energy(zz[self.c_slice], zz[self.theta_slice][0])
            )(z)
            ge_c = ge[self.c_slice]
            ge_T = ge[self.theta_slice][0]
            d_u_r = jnp.einsum("ri,i->r", self.net_stoich, ge_c)
            xi_r = jnp.einsum("ri,i->r", self.net_stoich, xi_c) - (d_u_r / ge_T) * xi_theta

        R = self.thermo.R
        prefactor = 4.0 * R * jnp.sqrt(rp) * jnp.sqrt(rm)
        return jnp.sum(prefactor * (jnp.cosh(xi_r / (2.0 * R)) - 1.0))


# ---------------------------------------------------------------------------
# Non-isothermal CSTR & Open Chemostat Port Modules
# ---------------------------------------------------------------------------


def _parse_cstr_input(
    u_ext: PyTree, n_species: int
) -> tuple[Array, Array, Array, Array, Array]:
    """Extract float64 (c_in, T_in, dilution_rate, heat_coeff, T_jacket) from u_ext dict."""
    if not isinstance(u_ext, dict):
        raise TypeError(
            "CSTR port expects u_ext to be a dict with keys "
            "'c_in', 'T_in', 'dilution_rate', and optional 'heat_coeff'/'T_jacket'."
        )
    assert_float64(u_ext, name="u_ext")
    c_in = as_f64(u_ext["c_in"])
    if c_in.shape != (n_species,):
        raise ValueError(f"u_ext['c_in'] must have shape ({n_species},), got {c_in.shape}.")
    T_in = as_f64(u_ext["T_in"])
    dilution = as_f64(u_ext.get("dilution_rate", 0.0))
    heat_coeff = as_f64(u_ext.get("heat_coeff", 0.0))
    T_jacket = as_f64(u_ext.get("T_jacket", T_in))
    return c_in, T_in, dilution, heat_coeff, T_jacket


class _CSTRPortOperatorFn(eqx.Module):
    """Non-isothermal CSTR inlet/outlet + jacket heat exchange port operator."""

    thermo: MixtureThermo
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        c_in, T_in, dilution, heat_coeff, T_jacket = _parse_cstr_input(
            u_ext, self.thermo.n_species
        )
        if self.state_var == "u":
            u_curr = theta
            T_curr = self.thermo.temperature(c, u_curr)
        else:
            T_curr = theta
            u_curr = self.thermo.internal_energy(c, T_curr)

        u_in = self.thermo.internal_energy(c_in, T_in)
        dc_port = dilution * (c_in - c)
        du_port = dilution * (u_in - u_curr) + heat_coeff * (T_jacket - T_curr)
        if self.state_var == "u":
            return _pack_chem_vec(dc_port, du_port, self.c_slice, self.theta_slice, z.shape[0])
        dtheta_port = (du_port - jnp.dot(grad_e[self.c_slice], dc_port)) / grad_e[self.theta_slice][0]
        return _pack_chem_vec(dc_port, dtheta_port, self.c_slice, self.theta_slice, z.shape[0])


class _CSTRPortPowerFn(eqx.Module):
    """Exact external power P_ext = grad_E^T G_port = du_port for the CSTR port."""

    thermo: MixtureThermo
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        c_in, T_in, dilution, heat_coeff, T_jacket = _parse_cstr_input(
            u_ext, self.thermo.n_species
        )
        if self.state_var == "u":
            u_curr = theta
            T_curr = self.thermo.temperature(c, u_curr)
        else:
            T_curr = theta
            u_curr = self.thermo.internal_energy(c, T_curr)
        u_in = self.thermo.internal_energy(c_in, T_in)
        return dilution * (u_in - u_curr) + heat_coeff * (T_jacket - T_curr)


class _CSTRPortEntropyFluxFn(eqx.Module):
    """Exact external entropy flux Phi_{S,ext} = grad_S^T G_port for the CSTR port."""

    thermo: MixtureThermo
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        c_in, T_in, dilution, heat_coeff, T_jacket = _parse_cstr_input(
            u_ext, self.thermo.n_species
        )
        if self.state_var == "u":
            u_curr = theta
            T_curr = self.thermo.temperature(c, u_curr)
        else:
            T_curr = theta
            u_curr = self.thermo.internal_energy(c, T_curr)
        u_in = self.thermo.internal_energy(c_in, T_in)
        mu_curr = self.thermo.chemical_potential(c, T_curr)
        dc_port = dilution * (c_in - c)
        du_port = dilution * (u_in - u_curr) + heat_coeff * (T_jacket - T_curr)
        return (du_port - jnp.dot(mu_curr, dc_port)) / T_curr


def _extract_drive(u_ext: PyTree) -> Array:
    if isinstance(u_ext, dict):
        return as_f64(u_ext.get("drive", 1.0))
    return as_f64(u_ext)


class _ChemostatPortOperatorFn(eqx.Module):
    """External chemostat reaction driving port supplying non-equilibrium residual R_open - R_eq."""

    thermo: MixtureThermo
    reactant_stoich: Array
    product_stoich: Array
    net_stoich: Array
    a_f: Array
    beta_f: Array
    ea_f: Array
    a_r_open: Array
    beta_r_open: Array
    ea_r_open: Array
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(
        self,
        z: Array,
        u_ext: PyTree,
        _params: PyTree,
        grad_e: Array,
        _grad_s: Array,
    ) -> Array:
        drive = _extract_drive(u_ext)
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        T = self.thermo.temperature(c, theta) if self.state_var == "u" else theta
        kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T, self.thermo.R)
        kr_eq = kf / self.thermo.equilibrium_constant(self.net_stoich, T)
        kr_open = _eval_arrhenius(
            self.a_r_open, self.beta_r_open, self.ea_r_open, T, self.thermo.R
        )
        act = _species_activities(self.thermo, c, T)
        mon_prod = _mass_action_monomials(act, self.product_stoich)
        delta_r = drive * (kr_eq - kr_open) * mon_prod
        dc_port = jnp.einsum("ri,r->i", self.net_stoich, delta_r)
        if self.state_var == "u":
            return _pack_chem_vec(
                dc_port, jnp.asarray(0.0, dtype=jnp.float64), self.c_slice, self.theta_slice, z.shape[0]
            )
        dT_port = -jnp.dot(grad_e[self.c_slice], dc_port) / grad_e[self.theta_slice][0]
        return _pack_chem_vec(dc_port, dT_port, self.c_slice, self.theta_slice, z.shape[0])


class _ChemostatPortPowerFn(eqx.Module):
    """Exact external power of chemostat port (0.0 for adiabatic chemostat port)."""

    def __call__(self, _z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        _ = _extract_drive(u_ext)
        return jnp.asarray(0.0, dtype=jnp.float64)


class _ChemostatPortEntropyFluxFn(eqx.Module):
    """Exact external entropy flux grad_S^T G_port for the chemostat driving port."""

    thermo: MixtureThermo
    product_stoich: Array
    net_stoich: Array
    a_f: Array
    beta_f: Array
    ea_f: Array
    a_r_open: Array
    beta_r_open: Array
    ea_r_open: Array
    state_var: Literal["u", "T"] = eqx.field(static=True)
    c_slice: slice = eqx.field(static=True)
    theta_slice: slice = eqx.field(static=True)

    def __call__(self, z: Array, u_ext: PyTree, _params: PyTree) -> Array:
        drive = _extract_drive(u_ext)
        c = z[self.c_slice]
        theta = z[self.theta_slice][0]
        T = self.thermo.temperature(c, theta) if self.state_var == "u" else theta
        kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T, self.thermo.R)
        kr_eq = kf / self.thermo.equilibrium_constant(self.net_stoich, T)
        kr_open = _eval_arrhenius(
            self.a_r_open, self.beta_r_open, self.ea_r_open, T, self.thermo.R
        )
        act = _species_activities(self.thermo, c, T)
        mon_prod = _mass_action_monomials(act, self.product_stoich)
        delta_r = drive * (kr_eq - kr_open) * mon_prod
        dc_port = jnp.einsum("ri,r->i", self.net_stoich, delta_r)
        mu_curr = self.thermo.chemical_potential(c, T)
        return -jnp.dot(mu_curr, dc_port) / T


# ---------------------------------------------------------------------------
# ReactionNetwork
# ---------------------------------------------------------------------------


class ReactionNetwork(eqx.Module):
    """Reversible chemical reaction network with Wegscheider-Lewis certification."""

    species: tuple[str, ...] = eqx.field(static=True)
    equations: tuple[str, ...] = eqx.field(static=True)
    thermo: MixtureThermo
    reactant_stoich: Array
    product_stoich: Array
    net_stoich: Array
    a_f: Array
    beta_f: Array
    ea_f: Array
    a_r: Array
    beta_r: Array
    ea_r: Array
    use_thermo_reverse: bool = eqx.field(static=True)
    allow_open_chemostat: bool = eqx.field(static=True)
    detailed_balanced: bool = eqx.field(static=True)
    wegscheider_residual: float = eqx.field(static=True)

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def n_reactions(self) -> int:
        return int(self.net_stoich.shape[0])

    @classmethod
    def from_equations(
        cls,
        equations: Sequence[str],
        *,
        species: Sequence[str] | None = None,
        thermo: MixtureThermo | None = None,
        k_forward: ArrayLike | None = None,
        k_reverse: ArrayLike | None = None,
        arrhenius_forward: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ) = None,
        arrhenius_reverse: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ) = None,
        allow_open_chemostat: bool = False,
        T_check: float | None = None,
        tol: float = 1e-11,
    ) -> ReactionNetwork:
        """Build and certify a ReactionNetwork from human-readable chemical equations.

        Example equations: ``["2 A + B <-> C", "C <-> D"]``.
        Raises ``ValueError`` if any stoichiometric cycle violates Wegscheider-Lewis
        detailed balance (unless ``allow_open_chemostat=True``).
        """
        eq_tuple = tuple(eq.strip() for eq in equations)
        if not eq_tuple:
            raise ValueError("equations must be a non-empty sequence.")

        parsed = [_parse_equation(eq) for eq in eq_tuple]
        if species is None:
            ordered_species: list[str] = []
            seen: set[str] = set()
            for reactants, products, _ in parsed:
                for name in (*reactants.keys(), *products.keys()):
                    if name not in seen:
                        seen.add(name)
                        ordered_species.append(name)
            species_tuple = tuple(ordered_species)
        else:
            species_tuple = tuple(species)
            if len(set(species_tuple)) != len(species_tuple):
                raise ValueError(f"Duplicate entries in species={species_tuple!r}.")

        sp_idx = {name: idx for idx, name in enumerate(species_tuple)}
        n_rxn = len(parsed)
        n_sp = len(species_tuple)
        alpha = np.zeros((n_rxn, n_sp), dtype=np.float64)
        beta = np.zeros((n_rxn, n_sp), dtype=np.float64)

        has_oneway = False
        for r_idx, (reactants, products, is_rev) in enumerate(parsed):
            if not is_rev:
                has_oneway = True
            for name, coeff in reactants.items():
                if name not in sp_idx:
                    raise ValueError(
                        f"Species {name!r} in {eq_tuple[r_idx]!r} not in species={species_tuple!r}."
                    )
                alpha[r_idx, sp_idx[name]] += coeff
            for name, coeff in products.items():
                if name not in sp_idx:
                    raise ValueError(
                        f"Species {name!r} in {eq_tuple[r_idx]!r} not in species={species_tuple!r}."
                    )
                beta[r_idx, sp_idx[name]] += coeff

        if (
            has_oneway
            and k_reverse is None
            and arrhenius_reverse is None
            and not allow_open_chemostat
        ):
            raise ValueError(
                "One-way arrow '->' violates microscopic reversibility unless explicit "
                "reverse rates are given or allow_open_chemostat=True."
            )

        return cls._build_verified(
            species=species_tuple,
            equations=eq_tuple,
            reactant_stoich=alpha,
            product_stoich=beta,
            thermo=thermo,
            k_forward=k_forward,
            k_reverse=k_reverse,
            arrhenius_forward=arrhenius_forward,
            arrhenius_reverse=arrhenius_reverse,
            allow_open_chemostat=allow_open_chemostat,
            T_check=T_check,
            tol=tol,
        )

    @classmethod
    def from_mass_action_rates(
        cls,
        reactant_stoich: ArrayLike,
        product_stoich: ArrayLike,
        k_forward: ArrayLike | None = None,
        k_reverse: ArrayLike | None = None,
        *,
        species: Sequence[str] | None = None,
        thermo: MixtureThermo | None = None,
        arrhenius_forward: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ) = None,
        arrhenius_reverse: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ) = None,
        allow_open_chemostat: bool = False,
        T_check: float | None = None,
        tol: float = 1e-11,
    ) -> ReactionNetwork:
        """Build a ReactionNetwork directly from stoichiometric matrices and rate laws."""
        assert_float64((reactant_stoich, product_stoich), name="stoichiometry")
        alpha = as_f64(reactant_stoich)
        beta = as_f64(product_stoich)
        if alpha.ndim != 2 or beta.shape != alpha.shape:
            raise ValueError(
                f"reactant_stoich and product_stoich must be matching 2D arrays; "
                f"got {alpha.shape} and {beta.shape}."
            )
        _validate_nonneg_array(alpha, "reactant_stoich")
        _validate_nonneg_array(beta, "product_stoich")
        n_rxn, n_sp = alpha.shape
        if n_rxn < 1 or n_sp < 1:
            raise ValueError("Stoichiometry matrices must be non-empty.")

        if species is None:
            species_tuple = tuple(f"X{i}" for i in range(n_sp))
        else:
            species_tuple = tuple(species)
            if len(species_tuple) != n_sp:
                raise ValueError(f"Expected {n_sp} species names, got {len(species_tuple)}.")

        eq_list: list[str] = []
        alpha_np = np.asarray(alpha)
        beta_np = np.asarray(beta)
        for r_idx in range(n_rxn):
            lhs = " + ".join(
                f"{alpha_np[r_idx, i]:g} {species_tuple[i]}"
                for i in range(n_sp)
                if alpha_np[r_idx, i] > 0.0
            ) or "0"
            rhs = " + ".join(
                f"{beta_np[r_idx, i]:g} {species_tuple[i]}"
                for i in range(n_sp)
                if beta_np[r_idx, i] > 0.0
            ) or "0"
            eq_list.append(f"{lhs} <-> {rhs}")

        return cls._build_verified(
            species=species_tuple,
            equations=tuple(eq_list),
            reactant_stoich=alpha,
            product_stoich=beta,
            thermo=thermo,
            k_forward=k_forward,
            k_reverse=k_reverse,
            arrhenius_forward=arrhenius_forward,
            arrhenius_reverse=arrhenius_reverse,
            allow_open_chemostat=allow_open_chemostat,
            T_check=T_check,
            tol=tol,
        )

    @classmethod
    def _build_verified(
        cls,
        *,
        species: tuple[str, ...],
        equations: tuple[str, ...],
        reactant_stoich: ArrayLike,
        product_stoich: ArrayLike,
        thermo: MixtureThermo | None,
        k_forward: ArrayLike | None,
        k_reverse: ArrayLike | None,
        arrhenius_forward: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ),
        arrhenius_reverse: (
            tuple[ArrayLike, ArrayLike] | tuple[ArrayLike, ArrayLike, ArrayLike] | None
        ),
        allow_open_chemostat: bool,
        T_check: float | None,
        tol: float,
    ) -> ReactionNetwork:
        alpha = as_f64(reactant_stoich)
        beta = as_f64(product_stoich)
        net = beta - alpha
        n_rxn, n_sp = net.shape

        if k_forward is not None and arrhenius_forward is not None:
            raise ValueError("Specify at most one of k_forward and arrhenius_forward.")
        if k_reverse is not None and arrhenius_reverse is not None:
            raise ValueError("Specify at most one of k_reverse and arrhenius_reverse.")

        R_val = GAS_CONSTANT_SI if thermo is None else thermo.R
        T_ref_val = STANDARD_TEMP_SI if thermo is None else thermo.T_ref
        T_eval = T_ref_val if T_check is None else float(T_check)
        if T_eval <= 0.0 or not math.isfinite(T_eval):
            raise ValueError(f"T_check must be finite and positive; got {T_eval}.")

        if k_forward is None and arrhenius_forward is None:
            raise ValueError("Must provide k_forward or arrhenius_forward.")
        if k_forward is not None:
            assert_float64(k_forward, name="k_forward")
            kf_arr = _broadcast_rxn_vec(as_f64(k_forward), n_rxn, "k_forward")
            _validate_positive_array(kf_arr, "k_forward")
            a_f = kf_arr
            beta_f = jnp.zeros((n_rxn,), dtype=jnp.float64)
            ea_f = jnp.zeros((n_rxn,), dtype=jnp.float64)
        else:
            assert arrhenius_forward is not None
            a_f, beta_f, ea_f = _unpack_arrhenius(arrhenius_forward, n_rxn, "arrhenius_forward")

        has_explicit_reverse = (k_reverse is not None) or (arrhenius_reverse is not None)
        if not has_explicit_reverse and thermo is None:
            raise ValueError(
                "Must supply either 'thermo' (to derive reverse rates from detailed balance) "
                "or explicit 'k_reverse'/'arrhenius_reverse'."
            )

        net_np = np.asarray(net, dtype=np.float64)
        cycles, _ = _cycle_basis_and_moieties(net_np)

        if not has_explicit_reverse:
            assert thermo is not None
            a_r = jnp.ones((n_rxn,), dtype=jnp.float64)
            beta_r = jnp.zeros((n_rxn,), dtype=jnp.float64)
            ea_r = jnp.zeros((n_rxn,), dtype=jnp.float64)
            return cls(
                species=species,
                equations=equations,
                thermo=thermo,
                reactant_stoich=alpha,
                product_stoich=beta,
                net_stoich=net,
                a_f=a_f,
                beta_f=beta_f,
                ea_f=ea_f,
                a_r=a_r,
                beta_r=beta_r,
                ea_r=ea_r,
                use_thermo_reverse=True,
                allow_open_chemostat=allow_open_chemostat,
                detailed_balanced=True,
                wegscheider_residual=0.0,
            )

        if k_reverse is not None:
            assert_float64(k_reverse, name="k_reverse")
            kr_arr = _broadcast_rxn_vec(as_f64(k_reverse), n_rxn, "k_reverse")
            if allow_open_chemostat:
                _validate_nonneg_array(kr_arr, "k_reverse")
            else:
                _validate_positive_array(kr_arr, "k_reverse")
            a_r = kr_arr
            beta_r = jnp.zeros((n_rxn,), dtype=jnp.float64)
            ea_r = jnp.zeros((n_rxn,), dtype=jnp.float64)
        else:
            assert arrhenius_reverse is not None
            a_r, beta_r, ea_r = _unpack_arrhenius(arrhenius_reverse, n_rxn, "arrhenius_reverse")

        is_arrhenius_rev = (arrhenius_forward is not None) or (arrhenius_reverse is not None)
        check_temps = [T_eval, 0.5 * T_eval, 2.0 * T_eval] if is_arrhenius_rev else [T_eval]

        has_zero_rev = bool(np.any(np.asarray(a_r) <= 0.0))
        wl_residual = 0.0
        thermo_mismatch = 0.0

        if has_zero_rev:
            wl_residual = float("inf")
        else:
            for T_c in check_temps:
                T_j = jnp.asarray(T_c, dtype=jnp.float64)
                kf_c = np.asarray(_eval_arrhenius(a_f, beta_f, ea_f, T_j, R_val))
                kr_c = np.asarray(_eval_arrhenius(a_r, beta_r, ea_r, T_j, R_val))
                log_k_eq = np.log(kf_c) - np.log(kr_c)
                if cycles.shape[0] > 0:
                    cycle_err = float(np.max(np.abs(cycles @ log_k_eq)))
                    wl_residual = max(wl_residual, cycle_err)
                if thermo is not None:
                    keq_th = np.asarray(thermo.equilibrium_constant(net, T_j))
                    th_err = float(np.max(np.abs(log_k_eq - np.log(keq_th))))
                    thermo_mismatch = max(thermo_mismatch, th_err)

        cycles_ok = wl_residual <= tol
        consistent_with_thermo = (thermo is None) or (thermo_mismatch <= tol)
        detailed_balanced = cycles_ok and consistent_with_thermo and (not has_zero_rev)

        if not detailed_balanced and not allow_open_chemostat:
            if has_zero_rev:
                raise ValueError(
                    "Zero reverse rate constant violates detailed balance; "
                    "pass allow_open_chemostat=True for open driven networks."
                )
            if not cycles_ok:
                raise ValueError(
                    f"Wegscheider-Lewis cycle detailed-balance condition violated: "
                    f"max cycle residual ||C ln(k+/k-)||_inf = {wl_residual:.3e} > tol={tol:.1e}. "
                    "Pass allow_open_chemostat=True to model as an open chemostat PortGenericSystem."
                )
            raise ValueError(
                f"Supplied k_forward / k_reverse disagrees with thermo.equilibrium_constant(T) "
                f"(max |ln(k+/k-) - ln K_eq| = {thermo_mismatch:.3e} > tol={tol:.1e})."
            )

        resolved_thermo: MixtureThermo
        use_thermo_rev = detailed_balanced
        if thermo is not None:
            resolved_thermo = thermo
        else:
            delta_beta = np.asarray(beta_f - beta_r, dtype=np.float64)
            target_cv = R_val * delta_beta
            cv_sol = _solve_positive_cv(net_np, target_cv, R_val, tol=max(tol, 1e-11))
            if cv_sol is None:
                if not allow_open_chemostat:
                    raise ValueError(
                        "No strictly positive constant-cv IdealMixtureThermo realization "
                        "matches N @ cv == R * (beta_f - beta_r); supply an explicit 'thermo' "
                        "or pass allow_open_chemostat=True."
                    )
                cv_sol = np.full((n_sp,), 1.5 * R_val, dtype=np.float64)
                use_thermo_rev = False
                detailed_balanced = False
                u0_vec = np.zeros((n_sp,), dtype=np.float64)
                T_j0 = jnp.asarray(T_eval, dtype=jnp.float64)
                kf_0 = np.asarray(_eval_arrhenius(a_f, beta_f, ea_f, T_j0, R_val))
                kr_safe = np.maximum(
                    np.asarray(_eval_arrhenius(a_r, beta_r, ea_r, T_j0, R_val)), 1e-300
                )
                tilde_mu, _, _, _ = np.linalg.lstsq(net_np, np.log(kf_0) - np.log(kr_safe), rcond=None)
                s0_vec = R_val * tilde_mu
            else:
                u0_target = np.asarray(ea_f - ea_r, dtype=np.float64) + T_eval * target_cv
                u0_vec, _, _, _ = np.linalg.lstsq(net_np, u0_target, rcond=None)
                log_a_ratio = np.log(np.asarray(a_f)) - np.log(
                    np.maximum(np.asarray(a_r), 1e-300)
                )
                s0_target = R_val * log_a_ratio + target_cv * (1.0 + math.log(T_eval))
                s0_vec, _, _, _ = np.linalg.lstsq(net_np, s0_target, rcond=None)

            resolved_thermo = IdealMixtureThermo(
                u0=u0_vec,
                s0=s0_vec,
                cv=cv_sol,
                R=R_val,
                T_ref=T_eval,
            )

        return cls(
            species=species,
            equations=equations,
            thermo=resolved_thermo,
            reactant_stoich=alpha,
            product_stoich=beta,
            net_stoich=net,
            a_f=a_f,
            beta_f=beta_f,
            ea_f=ea_f,
            a_r=a_r,
            beta_r=beta_r,
            ea_r=ea_r,
            use_thermo_reverse=use_thermo_rev,
            allow_open_chemostat=allow_open_chemostat,
            detailed_balanced=detailed_balanced,
            wegscheider_residual=wl_residual,
        )

    def cycle_nullspace(self) -> Array:
        """Return orthonormal basis matrix C of shape (n_cycles, n_reactions) for ker(N^T)."""
        cycles, _ = _cycle_basis_and_moieties(np.asarray(self.net_stoich, dtype=np.float64))
        return as_f64(cycles)

    def conservation_laws(self) -> Array:
        """Return orthonormal basis matrix M of shape (n_moieties, n_species) for ker(N)."""
        _, moieties = _cycle_basis_and_moieties(np.asarray(self.net_stoich, dtype=np.float64))
        return as_f64(moieties)

    def forward_rates(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Evaluate forward mass-action reaction rates R^+(c, T) of shape (n_reactions,)."""
        assert_float64((c, T), name="forward_rates_inputs")
        c_arr = as_f64(c)
        T_arr = as_f64(T)
        kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T_arr, self.thermo.R)
        act = _species_activities(self.thermo, c_arr, T_arr)
        return kf * _mass_action_monomials(act, self.reactant_stoich)

    def reverse_rates(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Evaluate reverse mass-action reaction rates R^-(c, T) of shape (n_reactions,)."""
        assert_float64((c, T), name="reverse_rates_inputs")
        c_arr = as_f64(c)
        T_arr = as_f64(T)
        if self.use_thermo_reverse:
            kf = _eval_arrhenius(self.a_f, self.beta_f, self.ea_f, T_arr, self.thermo.R)
            kr = kf / self.thermo.equilibrium_constant(self.net_stoich, T_arr)
        else:
            kr = _eval_arrhenius(self.a_r, self.beta_r, self.ea_r, T_arr, self.thermo.R)
        act = _species_activities(self.thermo, c_arr, T_arr)
        return kr * _mass_action_monomials(act, self.product_stoich)

    def net_rates(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Evaluate net reaction rates R^+(c, T) - R^-(c, T) of shape (n_reactions,)."""
        return self.forward_rates(c, T) - self.reverse_rates(c, T)

    def mass_action_rhs(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Evaluate species rate of change dc/dt = N^T (R^+ - R^-) of shape (n_species,)."""
        rates = self.net_rates(c, T)
        return jnp.einsum("ri,r->i", self.net_stoich, rates)

    def state_space(self, state_var: Literal["u", "T"] = "u") -> StateSpace:
        """Build the StateSpace mapping ``{"c": c, state_var: scalar}`` with positivity mask."""
        if state_var == "u":
            example = {
                "c": jnp.ones((self.n_species,), dtype=jnp.float64),
                "u": jnp.asarray(0.0, dtype=jnp.float64),
            }
            return StateSpace.from_pytree(example, positive_paths=("c",))
        if state_var == "T":
            example = {
                "c": jnp.ones((self.n_species,), dtype=jnp.float64),
                "T": jnp.asarray(self.thermo.T_ref, dtype=jnp.float64),
            }
            return StateSpace.from_pytree(example, positive_paths=("c", "T"))
        raise ValueError(f"state_var must be 'u' or 'T'; got {state_var!r}.")

    def potentials(
        self,
        state_var: Literal["u", "T"] = "u",
        *,
        include_casimirs: bool = True,
    ) -> ThermodynamicPotentials:
        """Build ThermodynamicPotentials (E, S, and stoichiometric Casimirs)."""
        space = self.state_space(state_var)
        c_slice = space.slices["c"]
        theta_slice = space.slices[state_var]
        casimir_fns: tuple[_LinearCasimirFn, ...] = ()
        if include_casimirs:
            moieties = self.conservation_laws()
            casimir_fns = tuple(
                _LinearCasimirFn(weights=moieties[k], c_slice=c_slice)
                for k in range(moieties.shape[0])
            )
        return ThermodynamicPotentials(
            energy_fn=_ChemicalEnergyFn(
                thermo=self.thermo, state_var=state_var, c_slice=c_slice, theta_slice=theta_slice
            ),
            entropy_fn=_ChemicalEntropyFn(
                thermo=self.thermo, state_var=state_var, c_slice=c_slice, theta_slice=theta_slice
            ),
            casimir_fns=casimir_fns,
        )

    def _ensure_closed(self) -> None:
        if not self.detailed_balanced:
            raise ValueError(
                "Open chemostat / detailed-balance-violating network cannot compile to a closed "
                "GenericSystem or GeneralizedGenericSystem (ADR-004). Use compile_chemostat_port()."
            )

    def compile_generic(
        self,
        state_var: Literal["u", "T"] = "u",
        *,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> GenericSystem:
        """Compile closed detailed-balanced network to GenericSystem with log-mean M_chem."""
        self._ensure_closed()
        space = self.state_space(state_var)
        c_slice = space.slices["c"]
        theta_slice = space.slices[state_var]
        channels = tuple(
            ReactionOnsagerChannel(
                thermo=self.thermo,
                reactant_stoich_r=self.reactant_stoich[r],
                product_stoich_r=self.product_stoich[r],
                net_stoich_r=self.net_stoich[r],
                a_f=self.a_f[r],
                beta_f=self.beta_f[r],
                ea_f=self.ea_f[r],
                state_var=state_var,
                c_slice=c_slice,
                theta_slice=theta_slice,
                noise_dim=1 if stochastic else 0,
            )
            for r in range(self.n_reactions)
        )
        return GenericSystem(
            potentials=self.potentials(state_var=state_var, include_casimirs=include_casimirs),
            poisson=ZeroPoissonOperator(),
            onsager=ChannelSumOnsager(channels=channels),
            state_space=space,
        )

    def compile_generalized(
        self,
        state_var: Literal["u", "T"] = "u",
        *,
        include_casimirs: bool = True,
    ) -> GeneralizedGenericSystem:
        """Compile closed detailed-balanced network to GeneralizedGenericSystem with Mielke cosh Psi*."""
        self._ensure_closed()
        space = self.state_space(state_var)
        c_slice = space.slices["c"]
        theta_slice = space.slices[state_var]
        psi_fn = _MielkeCoshDissipationFn(
            thermo=self.thermo,
            reactant_stoich=self.reactant_stoich,
            product_stoich=self.product_stoich,
            net_stoich=self.net_stoich,
            a_f=self.a_f,
            beta_f=self.beta_f,
            ea_f=self.ea_f,
            state_var=state_var,
            c_slice=c_slice,
            theta_slice=theta_slice,
        )
        return GeneralizedGenericSystem(
            potentials=self.potentials(state_var=state_var, include_casimirs=include_casimirs),
            poisson=ZeroPoissonOperator(),
            dissipation_potential_fn=psi_fn,
            state_space=space,
        )

    def compile_cstr_port(
        self,
        state_var: Literal["u", "T"] = "u",
        *,
        use_mielke: bool = False,
        stochastic: bool = True,
        include_casimirs: bool = False,
    ) -> PortGenericSystem:
        """Wrap the closed reacting mixture in an open non-isothermal CSTR PortGenericSystem."""
        space = self.state_space(state_var)
        c_slice = space.slices["c"]
        theta_slice = space.slices[state_var]
        base: GenericSystem | GeneralizedGenericSystem = (
            self.compile_generalized(state_var=state_var, include_casimirs=include_casimirs)
            if use_mielke
            else self.compile_generic(
                state_var=state_var, stochastic=stochastic, include_casimirs=include_casimirs
            )
        )
        return PortGenericSystem(
            base=base,
            port_operator_fn=_CSTRPortOperatorFn(
                thermo=self.thermo, state_var=state_var, c_slice=c_slice, theta_slice=theta_slice
            ),
            port_power_fn=_CSTRPortPowerFn(
                thermo=self.thermo, state_var=state_var, c_slice=c_slice, theta_slice=theta_slice
            ),
            port_entropy_flux_fn=_CSTRPortEntropyFluxFn(
                thermo=self.thermo, state_var=state_var, c_slice=c_slice, theta_slice=theta_slice
            ),
        )

    def compile_chemostat_port(
        self,
        state_var: Literal["u", "T"] = "u",
        *,
        use_mielke: bool = False,
        stochastic: bool = True,
        include_casimirs: bool = True,
    ) -> PortGenericSystem:
        """Compile an open or cycle-violating network into a PortGenericSystem.

        Decomposes non-equilibrium kinetics into a detailed-balanced internal core
        plus an explicit external chemostat driving port (ADR-004).
        """
        space = self.state_space(state_var)
        c_slice = space.slices["c"]
        theta_slice = space.slices[state_var]
        base: GenericSystem | GeneralizedGenericSystem
        if use_mielke:
            base = GeneralizedGenericSystem(
                potentials=self.potentials(state_var=state_var, include_casimirs=include_casimirs),
                poisson=ZeroPoissonOperator(),
                dissipation_potential_fn=_MielkeCoshDissipationFn(
                    thermo=self.thermo,
                    reactant_stoich=self.reactant_stoich,
                    product_stoich=self.product_stoich,
                    net_stoich=self.net_stoich,
                    a_f=self.a_f,
                    beta_f=self.beta_f,
                    ea_f=self.ea_f,
                    state_var=state_var,
                    c_slice=c_slice,
                    theta_slice=theta_slice,
                ),
                state_space=space,
            )
        else:
            channels = tuple(
                ReactionOnsagerChannel(
                    thermo=self.thermo,
                    reactant_stoich_r=self.reactant_stoich[r],
                    product_stoich_r=self.product_stoich[r],
                    net_stoich_r=self.net_stoich[r],
                    a_f=self.a_f[r],
                    beta_f=self.beta_f[r],
                    ea_f=self.ea_f[r],
                    state_var=state_var,
                    c_slice=c_slice,
                    theta_slice=theta_slice,
                    noise_dim=1 if stochastic else 0,
                )
                for r in range(self.n_reactions)
            )
            base = GenericSystem(
                potentials=self.potentials(state_var=state_var, include_casimirs=include_casimirs),
                poisson=ZeroPoissonOperator(),
                onsager=ChannelSumOnsager(channels=channels),
                state_space=space,
            )

        return PortGenericSystem(
            base=base,
            port_operator_fn=_ChemostatPortOperatorFn(
                thermo=self.thermo,
                reactant_stoich=self.reactant_stoich,
                product_stoich=self.product_stoich,
                net_stoich=self.net_stoich,
                a_f=self.a_f,
                beta_f=self.beta_f,
                ea_f=self.ea_f,
                a_r_open=self.a_r,
                beta_r_open=self.beta_r,
                ea_r_open=self.ea_r,
                state_var=state_var,
                c_slice=c_slice,
                theta_slice=theta_slice,
            ),
            port_power_fn=_ChemostatPortPowerFn(),
            port_entropy_flux_fn=_ChemostatPortEntropyFluxFn(
                thermo=self.thermo,
                product_stoich=self.product_stoich,
                net_stoich=self.net_stoich,
                a_f=self.a_f,
                beta_f=self.beta_f,
                ea_f=self.ea_f,
                a_r_open=self.a_r,
                beta_r_open=self.beta_r,
                ea_r_open=self.ea_r,
                state_var=state_var,
                c_slice=c_slice,
                theta_slice=theta_slice,
            ),
        )
