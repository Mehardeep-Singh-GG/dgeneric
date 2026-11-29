"""Exact thermodynamically consistent mixture models in float64.

Implements IdealMixtureThermo (including exact Sackur-Tetrode monatomic gas
construction) and RegularSolutionThermo with exact Helmholtz-derived internal
energy u(c, T), temperature inversion T(c, u), chemical potentials mu_i(c, T),
and entropy S(c, u) satisfying:
    dS/du|_c == 1 / T(c, u)
    dS/dc_i|_u == -mu_i(c, T(c, u)) / T(c, u)
identically to IEEE-754 float64 machine precision.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.precision import as_f64, assert_float64

GAS_CONSTANT_SI: float = 8.31446261815324
STANDARD_TEMP_SI: float = 298.15
BOLTZMANN_SI: float = 1.380649e-23
PLANCK_SI: float = 6.62607015e-34
AVOGADRO_SI: float = 6.02214076e23


def _validate_positive_concrete(arr: Array, name: str, *, allow_traced: bool = True) -> None:
    if allow_traced and isinstance(arr, jax.core.Tracer):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))) or bool(np.any(arr_np <= 0.0)):
        raise ValueError(
            f"'{name}' must be finite and strictly positive; got min={float(np.min(arr_np))}."
        )


def _validate_finite_concrete(arr: Array, name: str, *, allow_traced: bool = True) -> None:
    if allow_traced and isinstance(arr, jax.core.Tracer):
        return
    arr_np = np.asarray(arr)
    if not bool(np.all(np.isfinite(arr_np))):
        raise ValueError(f"'{name}' must contain only finite values.")


def _resolve_species_vectors(
    u0: ArrayLike | None,
    s0: ArrayLike | None,
    cv: ArrayLike | None,
    c_ref: ArrayLike | None,
    R: float,
) -> tuple[Array, Array, Array, Array]:
    provided = [arr for arr in (u0, s0, cv, c_ref) if arr is not None]
    if not provided:
        raise ValueError("At least one of u0, s0, or cv must be provided.")

    assert_float64((u0, s0, cv, c_ref), name="thermo_species_params")
    first = as_f64(provided[0])
    if first.ndim != 1 or first.shape[0] < 1:
        raise ValueError(f"Species parameter vectors must be non-empty 1D arrays; got {first.shape}.")
    n_species = first.shape[0]

    u0_arr = jnp.zeros((n_species,), dtype=jnp.float64) if u0 is None else as_f64(u0)
    s0_arr = jnp.zeros((n_species,), dtype=jnp.float64) if s0 is None else as_f64(s0)
    cv_arr = (
        jnp.full((n_species,), 1.5 * R, dtype=jnp.float64) if cv is None else as_f64(cv)
    )
    if c_ref is None:
        c_ref_arr = jnp.ones((n_species,), dtype=jnp.float64)
    else:
        c_ref_raw = as_f64(c_ref)
        c_ref_arr = (
            jnp.full((n_species,), c_ref_raw, dtype=jnp.float64)
            if c_ref_raw.ndim == 0
            else c_ref_raw
        )

    for vec_name, vec in (
        ("u0", u0_arr),
        ("s0", s0_arr),
        ("cv", cv_arr),
        ("c_ref", c_ref_arr),
    ):
        if vec.shape != (n_species,):
            raise ValueError(f"'{vec_name}' must have shape ({n_species},); got {vec.shape}.")

    _validate_finite_concrete(u0_arr, "u0")
    _validate_finite_concrete(s0_arr, "s0")
    _validate_positive_concrete(cv_arr, "cv")
    _validate_positive_concrete(c_ref_arr, "c_ref")
    return u0_arr, s0_arr, cv_arr, c_ref_arr


class MixtureThermo(eqx.Module):
    """Abstract base class for thermodynamically consistent mixture equations of state."""

    u0: Array
    s0: Array
    cv: Array
    c_ref: Array
    R: float
    T_ref: float
    cv_background: float

    @property
    def n_species(self) -> int:
        """Number of chemical species in the mixture."""
        return int(self.cv.shape[0])

    def _prepare_c(self, c: ArrayLike) -> Array:
        assert_float64(c, name="concentrations")
        c_arr = as_f64(c)
        if c_arr.ndim < 1 or c_arr.shape[-1] != self.n_species:
            raise ValueError(
                f"Expected concentrations with last axis {self.n_species}; got shape {c_arr.shape}."
            )
        return c_arr

    def _prepare_scalar_field(self, val: ArrayLike, c_arr: Array, name: str) -> Array:
        assert_float64(val, name=name)
        v_arr = as_f64(val)
        batch_shape = c_arr.shape[:-1]
        if v_arr.ndim == 0:
            return v_arr
        if v_arr.shape != batch_shape:
            raise ValueError(
                f"'{name}' shape {v_arr.shape} is incompatible with concentration batch shape {batch_shape}."
            )
        return v_arr

    @abstractmethod
    def excess_helmholtz_energy(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Excess Helmholtz free energy f_ex(c, T)."""

    @abstractmethod
    def excess_internal_energy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        """Excess internal energy u_ex(c, T)."""

    @abstractmethod
    def excess_entropy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        """Excess entropy s_ex(c, T) = -df_ex/dT|_c."""

    @abstractmethod
    def excess_chemical_potential(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Excess chemical potential mu_ex_i(c, T) = df_ex/dc_i|_T."""

    def heat_capacity(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        """Total constant-volume heat capacity C_v(c, T) = C_v0 + sum_i c_i c_{v,i}."""
        c_arr = self._prepare_c(c)
        if T is not None:
            _ = self._prepare_scalar_field(T, c_arr, "T")
        return jnp.asarray(self.cv_background, dtype=jnp.float64) + jnp.sum(
            c_arr * self.cv, axis=-1
        )

    def standard_chemical_potential(self, T: ArrayLike) -> Array:
        """Standard-state chemical potential mu^0_i(T) at c = c_ref, shape (..., n_species)."""
        assert_float64(T, name="T")
        T_arr = as_f64(T)
        dT = T_arr - self.T_ref
        log_Tr = jnp.log1p(dT / self.T_ref)
        T_exp = T_arr[..., None]
        dT_exp = dT[..., None]
        log_Tr_exp = log_Tr[..., None]
        return self.u0 + self.cv * dT_exp - T_exp * (self.s0 + self.cv * log_Tr_exp)

    def chemical_potential(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Chemical potential mu_i(c, T) = mu^0_i(T) + R T ln(c_i / c_ref_i) + mu_ex_i(c, T)."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        mu_std = self.standard_chemical_potential(T_arr)
        mu_ideal = mu_std + self.R * T_arr[..., None] * jnp.log(c_arr / self.c_ref)
        return mu_ideal + self.excess_chemical_potential(c_arr, T_arr)

    def chemical_potential_from_u(self, c: ArrayLike, u: ArrayLike) -> Array:
        """Chemical potential mu_i(c, T(c, u)) evaluated from internal energy u."""
        c_arr = self._prepare_c(c)
        T_arr = self.temperature(c_arr, u)
        return self.chemical_potential(c_arr, T_arr)

    def activity_coefficients(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Activity coefficients gamma_i(c, T) = exp(mu_ex_i(c, T) / (R T))."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        mu_ex = self.excess_chemical_potential(c_arr, T_arr)
        return jnp.exp(mu_ex / (self.R * T_arr[..., None]))

    def internal_energy(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Internal energy density u(c, T)."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        dT = T_arr - self.T_ref
        u_id = self.cv_background * dT + jnp.sum(
            c_arr * (self.u0 + self.cv * dT[..., None]), axis=-1
        )
        return u_id + self.excess_internal_energy(c_arr, T_arr)

    def temperature(self, c: ArrayLike, u: ArrayLike) -> Array:
        """Exact temperature solver T(c, u) inverting u(c, T) = u."""
        c_arr = self._prepare_c(c)
        u_arr = self._prepare_scalar_field(u, c_arr, "u")
        u_ref = jnp.sum(c_arr * self.u0, axis=-1) + self.excess_internal_energy(c_arr)
        cv_tot = self.heat_capacity(c_arr)
        return self.T_ref + (u_arr - u_ref) / cv_tot

    def entropy_from_T(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Entropy density S_T(c, T) as a function of (c, T)."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        log_Tr = jnp.log1p((T_arr - self.T_ref) / self.T_ref)
        species_s = (
            self.s0
            + self.cv * log_Tr[..., None]
            - self.R * jnp.log(c_arr / self.c_ref)
            + self.R
        )
        s_id = self.cv_background * log_Tr + jnp.sum(c_arr * species_s, axis=-1)
        return s_id + self.excess_entropy(c_arr, T_arr)

    def entropy(self, c: ArrayLike, u: ArrayLike) -> Array:
        """Thermodynamic entropy S(c, u) satisfying dS/du = 1/T and dS/dc = -mu/T."""
        c_arr = self._prepare_c(c)
        u_arr = self._prepare_scalar_field(u, c_arr, "u")
        u_ref = jnp.sum(c_arr * self.u0, axis=-1) + self.excess_internal_energy(c_arr)
        cv_tot = self.heat_capacity(c_arr)
        dT = (u_arr - u_ref) / cv_tot
        log_Tr = jnp.log1p(dT / self.T_ref)
        species_s = (
            self.s0
            + self.cv * log_Tr[..., None]
            - self.R * jnp.log(c_arr / self.c_ref)
            + self.R
        )
        s_id = self.cv_background * log_Tr + jnp.sum(c_arr * species_s, axis=-1)
        T_arr = self.T_ref + dT
        return s_id + self.excess_entropy(c_arr, T_arr)

    def helmholtz_energy(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Helmholtz free energy density f(c, T) = u(c, T) - T * S_T(c, T)."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        return self.internal_energy(c_arr, T_arr) - T_arr * self.entropy_from_T(c_arr, T_arr)

    def pressure(self, c: ArrayLike, T: ArrayLike) -> Array:
        """Thermodynamic mixture pressure p(c, T) = R T sum_i c_i + (sum_i c_i mu_ex_i - f_ex)."""
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        p_id = self.R * T_arr * jnp.sum(c_arr, axis=-1)
        mu_ex = self.excess_chemical_potential(c_arr, T_arr)
        f_ex = self.excess_helmholtz_energy(c_arr, T_arr)
        return p_id + jnp.sum(c_arr * mu_ex, axis=-1) - f_ex

    def equilibrium_constant(self, stoich: ArrayLike, T: ArrayLike) -> Array:
        """Standard equilibrium constant K_eq(T) = exp(-stoich @ mu^0(T) / (R T)).

        Supports stoich of shape (n_species,) or (n_reactions, n_species).
        """
        assert_float64((stoich, T), name="equilibrium_constant_inputs")
        nu = as_f64(stoich)
        T_arr = as_f64(T)
        if nu.ndim not in (1, 2) or nu.shape[-1] != self.n_species:
            raise ValueError(
                f"Stoichiometry must have shape ({self.n_species},) or (R, {self.n_species}); got {nu.shape}."
            )
        mu0 = self.standard_chemical_potential(T_arr)
        delta_g0 = jnp.einsum("...i,...i->...", nu, mu0) if nu.ndim == 1 else jnp.einsum("ri,...i->...r", nu, mu0)
        denom = self.R * (T_arr if nu.ndim == 1 else T_arr[..., None])
        return jnp.exp(-delta_g0 / denom)

    def validate(self) -> None:
        """Run concrete physical-domain checks on model parameters."""
        if self.R <= 0.0 or not math.isfinite(self.R):
            raise ValueError(f"R must be finite and positive; got {self.R}.")
        if self.T_ref <= 0.0 or not math.isfinite(self.T_ref):
            raise ValueError(f"T_ref must be finite and positive; got {self.T_ref}.")
        if self.cv_background < 0.0 or not math.isfinite(self.cv_background):
            raise ValueError(f"cv_background must be finite and >= 0; got {self.cv_background}.")
        _validate_finite_concrete(self.u0, "u0", allow_traced=False)
        _validate_finite_concrete(self.s0, "s0", allow_traced=False)
        _validate_positive_concrete(self.cv, "cv", allow_traced=False)
        _validate_positive_concrete(self.c_ref, "c_ref", allow_traced=False)


class IdealMixtureThermo(MixtureThermo):
    """Ideal gas or dilute ideal mixture thermodynamics with exact Sackur-Tetrode specialization."""

    def __init__(
        self,
        u0: ArrayLike | None = None,
        s0: ArrayLike | None = None,
        cv: ArrayLike | None = None,
        c_ref: ArrayLike | None = None,
        R: float = GAS_CONSTANT_SI,
        T_ref: float = STANDARD_TEMP_SI,
        cv_background: float = 0.0,
    ) -> None:
        R_f = float(R)
        T_ref_f = float(T_ref)
        cv_bg_f = float(cv_background)
        if R_f <= 0.0 or not math.isfinite(R_f):
            raise ValueError(f"R must be finite and positive; got {R_f}.")
        if T_ref_f <= 0.0 or not math.isfinite(T_ref_f):
            raise ValueError(f"T_ref must be finite and positive; got {T_ref_f}.")
        if cv_bg_f < 0.0 or not math.isfinite(cv_bg_f):
            raise ValueError(f"cv_background must be finite and >= 0; got {cv_bg_f}.")

        u0_arr, s0_arr, cv_arr, c_ref_arr = _resolve_species_vectors(
            u0=u0, s0=s0, cv=cv, c_ref=c_ref, R=R_f
        )
        self.u0 = u0_arr
        self.s0 = s0_arr
        self.cv = cv_arr
        self.c_ref = c_ref_arr
        self.R = R_f
        self.T_ref = T_ref_f
        self.cv_background = cv_bg_f

    @classmethod
    def sackur_tetrode(
        cls,
        molar_masses: ArrayLike,
        *,
        u0_offset: ArrayLike | None = None,
        c_ref: ArrayLike | None = None,
        R: float = GAS_CONSTANT_SI,
        T_ref: float = STANDARD_TEMP_SI,
        k_B: float = BOLTZMANN_SI,
        h: float = PLANCK_SI,
        N_A: float = AVOGADRO_SI,
    ) -> IdealMixtureThermo:
        """Construct exact monatomic ideal-gas mixture from Sackur-Tetrode statistics.

        Args:
            molar_masses: Species molar masses M_i in kg/mol, shape (n_species,).
            u0_offset: Optional zero-point / chemical formation energy offsets in J/mol.
            c_ref: Reference concentrations in mol/m^3 (defaults to 1.0 mol/m^3).
            R: Gas constant in J/(mol K).
            T_ref: Reference temperature in K.
            k_B: Boltzmann constant in J/K.
            h: Planck constant in J s.
            N_A: Avogadro constant in 1/mol.
        """
        assert_float64((molar_masses, u0_offset, c_ref), name="sackur_tetrode_inputs")
        M = as_f64(molar_masses)
        if M.ndim != 1 or M.shape[0] < 1:
            raise ValueError(f"molar_masses must be a non-empty 1D array; got shape {M.shape}.")
        _validate_positive_concrete(M, "molar_masses")

        R_f = float(R)
        T_ref_f = float(T_ref)
        k_B_f = float(k_B)
        h_f = float(h)
        N_A_f = float(N_A)
        if R_f <= 0.0 or not math.isfinite(R_f):
            raise ValueError(f"R must be finite and positive; got {R_f}.")
        if T_ref_f <= 0.0 or not math.isfinite(T_ref_f):
            raise ValueError(f"T_ref must be finite and positive; got {T_ref_f}.")
        if (
            k_B_f <= 0.0
            or not math.isfinite(k_B_f)
            or h_f <= 0.0
            or not math.isfinite(h_f)
            or N_A_f <= 0.0
            or not math.isfinite(N_A_f)
        ):
            raise ValueError("Physical constants k_B, h, N_A must be finite and strictly positive.")

        if c_ref is None:
            c_ref_arr = jnp.ones_like(M, dtype=jnp.float64)
        else:
            c_ref_raw = as_f64(c_ref)
            c_ref_arr = (
                jnp.full_like(M, c_ref_raw, dtype=jnp.float64)
                if c_ref_raw.ndim == 0
                else c_ref_raw
            )
            if c_ref_arr.shape != M.shape:
                raise ValueError(f"c_ref shape {c_ref_arr.shape} != molar_masses shape {M.shape}.")
            _validate_positive_concrete(c_ref_arr, "c_ref")

        particle_masses = M / N_A_f
        quantum_conc = ((2.0 * math.pi * particle_masses * k_B_f * T_ref_f) / (h_f * h_f)) ** 1.5
        s0_arr = R_f * (1.5 + jnp.log(quantum_conc / (c_ref_arr * N_A_f)))
        cv_arr = jnp.full_like(M, 1.5 * R_f, dtype=jnp.float64)
        u0_base = jnp.full_like(M, 1.5 * R_f * T_ref_f, dtype=jnp.float64)
        if u0_offset is not None:
            offset_arr = as_f64(u0_offset)
            if offset_arr.shape != M.shape:
                raise ValueError(
                    f"u0_offset shape {offset_arr.shape} != molar_masses shape {M.shape}."
                )
            _validate_finite_concrete(offset_arr, "u0_offset")
            u0_base = u0_base + offset_arr

        return cls(
            u0=u0_base,
            s0=s0_arr,
            cv=cv_arr,
            c_ref=c_ref_arr,
            R=R_f,
            T_ref=T_ref_f,
            cv_background=0.0,
        )

    def excess_helmholtz_energy(self, c: ArrayLike, T: ArrayLike) -> Array:
        c_arr = self._prepare_c(c)
        _ = self._prepare_scalar_field(T, c_arr, "T")
        return jnp.zeros(c_arr.shape[:-1], dtype=jnp.float64)

    def excess_internal_energy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        c_arr = self._prepare_c(c)
        if T is not None:
            _ = self._prepare_scalar_field(T, c_arr, "T")
        return jnp.zeros(c_arr.shape[:-1], dtype=jnp.float64)

    def excess_entropy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        c_arr = self._prepare_c(c)
        if T is not None:
            _ = self._prepare_scalar_field(T, c_arr, "T")
        return jnp.zeros(c_arr.shape[:-1], dtype=jnp.float64)

    def excess_chemical_potential(self, c: ArrayLike, T: ArrayLike) -> Array:
        c_arr = self._prepare_c(c)
        _ = self._prepare_scalar_field(T, c_arr, "T")
        return jnp.zeros_like(c_arr, dtype=jnp.float64)


class RegularSolutionThermo(MixtureThermo):
    """Non-ideal regular solution thermodynamics with symmetric pair interactions.

    Supports two interaction models:
        - ``"mole_fraction"`` (Hildebrand regular solution, default):
              f_ex(c, T) = (1 / (2 c_tot)) * c^T (Omega - T Omega_S) c
          For binary omega = [[0, w], [w, 0]] and omega_s = 0:
              mu_ex_1 = w x_2^2,  mu_ex_2 = w x_1^2,  s_ex = 0.
        - ``"quadratic"`` (quadratic concentration virial):
              f_ex(c, T) = (1 / 2) * c^T (Omega - T Omega_S) c.
    """

    omega: Array
    omega_s: Array
    interaction_type: Literal["mole_fraction", "quadratic"] = eqx.field(static=True)

    def __init__(
        self,
        u0: ArrayLike | None = None,
        s0: ArrayLike | None = None,
        cv: ArrayLike | None = None,
        omega: ArrayLike | None = None,
        c_ref: ArrayLike | None = None,
        R: float = GAS_CONSTANT_SI,
        T_ref: float = STANDARD_TEMP_SI,
        cv_background: float = 0.0,
        omega_s: ArrayLike | None = None,
        interaction_type: Literal["mole_fraction", "quadratic"] = "mole_fraction",
    ) -> None:
        if interaction_type not in ("mole_fraction", "quadratic"):
            raise ValueError(
                f"interaction_type must be 'mole_fraction' or 'quadratic'; got {interaction_type!r}."
            )
        R_f = float(R)
        T_ref_f = float(T_ref)
        cv_bg_f = float(cv_background)
        if R_f <= 0.0 or not math.isfinite(R_f):
            raise ValueError(f"R must be finite and positive; got {R_f}.")
        if T_ref_f <= 0.0 or not math.isfinite(T_ref_f):
            raise ValueError(f"T_ref must be finite and positive; got {T_ref_f}.")
        if cv_bg_f < 0.0 or not math.isfinite(cv_bg_f):
            raise ValueError(f"cv_background must be finite and >= 0; got {cv_bg_f}.")

        if u0 is None and s0 is None and cv is None and omega is not None:
            assert_float64(omega, name="omega")
            omega_probe = as_f64(omega)
            if omega_probe.ndim != 2 or omega_probe.shape[0] != omega_probe.shape[1]:
                raise ValueError(f"omega must be square 2D matrix; got {omega_probe.shape}.")
            u0 = jnp.zeros((omega_probe.shape[0],), dtype=jnp.float64)

        u0_arr, s0_arr, cv_arr, c_ref_arr = _resolve_species_vectors(
            u0=u0, s0=s0, cv=cv, c_ref=c_ref, R=R_f
        )
        n_species = cv_arr.shape[0]

        assert_float64((omega, omega_s), name="regular_solution_interaction")
        if omega is None:
            omega_arr = jnp.zeros((n_species, n_species), dtype=jnp.float64)
        else:
            omega_raw = as_f64(omega)
            if omega_raw.shape != (n_species, n_species):
                raise ValueError(
                    f"omega must have shape ({n_species}, {n_species}); got {omega_raw.shape}."
                )
            _validate_finite_concrete(omega_raw, "omega")
            omega_arr = 0.5 * (omega_raw + omega_raw.T)

        if omega_s is None:
            omega_s_arr = jnp.zeros((n_species, n_species), dtype=jnp.float64)
        else:
            omega_s_raw = as_f64(omega_s)
            if omega_s_raw.shape != (n_species, n_species):
                raise ValueError(
                    f"omega_s must have shape ({n_species}, {n_species}); got {omega_s_raw.shape}."
                )
            _validate_finite_concrete(omega_s_raw, "omega_s")
            omega_s_arr = 0.5 * (omega_s_raw + omega_s_raw.T)

        self.u0 = u0_arr
        self.s0 = s0_arr
        self.cv = cv_arr
        self.c_ref = c_ref_arr
        self.R = R_f
        self.T_ref = T_ref_f
        self.cv_background = cv_bg_f
        self.omega = omega_arr
        self.omega_s = omega_s_arr
        self.interaction_type = interaction_type

    @classmethod
    def from_ideal(
        cls,
        ideal: IdealMixtureThermo,
        omega: ArrayLike,
        *,
        omega_s: ArrayLike | None = None,
        interaction_type: Literal["mole_fraction", "quadratic"] = "mole_fraction",
    ) -> RegularSolutionThermo:
        """Promote an IdealMixtureThermo to a RegularSolutionThermo with interaction matrix omega."""
        return cls(
            u0=ideal.u0,
            s0=ideal.s0,
            cv=ideal.cv,
            omega=omega,
            c_ref=ideal.c_ref,
            R=ideal.R,
            T_ref=ideal.T_ref,
            cv_background=ideal.cv_background,
            omega_s=omega_s,
            interaction_type=interaction_type,
        )

    def _quadratic_energy_form(self, c_arr: Array, mat: Array) -> Array:
        if self.interaction_type == "mole_fraction":
            ctot = jnp.sum(c_arr, axis=-1)
            x = c_arr / ctot[..., None]
            return 0.5 * ctot * jnp.einsum("...i,ij,...j->...", x, mat, x)
        return 0.5 * jnp.einsum("...i,ij,...j->...", c_arr, mat, c_arr)

    def _quadratic_grad_form(self, c_arr: Array, mat: Array) -> Array:
        if self.interaction_type == "mole_fraction":
            ctot = jnp.sum(c_arr, axis=-1, keepdims=True)
            x = c_arr / ctot
            mx = jnp.einsum("ij,...j->...i", mat, x)
            quad = jnp.einsum("...i,...i->...", x, mx)[..., None]
            return mx - 0.5 * quad
        return jnp.einsum("ij,...j->...i", mat, c_arr)

    def excess_helmholtz_energy(self, c: ArrayLike, T: ArrayLike) -> Array:
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        return self._quadratic_energy_form(c_arr, self.omega) - T_arr * self._quadratic_energy_form(
            c_arr, self.omega_s
        )

    def excess_internal_energy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        c_arr = self._prepare_c(c)
        if T is not None:
            _ = self._prepare_scalar_field(T, c_arr, "T")
        return self._quadratic_energy_form(c_arr, self.omega)

    def excess_entropy(self, c: ArrayLike, T: ArrayLike | None = None) -> Array:
        c_arr = self._prepare_c(c)
        if T is not None:
            _ = self._prepare_scalar_field(T, c_arr, "T")
        return self._quadratic_energy_form(c_arr, self.omega_s)

    def excess_chemical_potential(self, c: ArrayLike, T: ArrayLike) -> Array:
        c_arr = self._prepare_c(c)
        T_arr = self._prepare_scalar_field(T, c_arr, "T")
        return self._quadratic_grad_form(c_arr, self.omega) - T_arr[
            ..., None
        ] * self._quadratic_grad_form(c_arr, self.omega_s)

    def validate(self) -> None:
        super().validate()
        _validate_finite_concrete(self.omega, "omega", allow_traced=False)
        _validate_finite_concrete(self.omega_s, "omega_s", allow_traced=False)
