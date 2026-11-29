"""Shared trajectory containers, thermodynamic ledgers, and integrator protocols."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol, TypeAlias, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree: TypeAlias = Any
AnySystem: TypeAlias = GenericSystem | GeneralizedGenericSystem | PortGenericSystem
PortInputFn: TypeAlias = Callable[[Array], PyTree]


class StepDiagnostics(eqx.Module):
    """Per-step scalar float64 thermodynamic and solver diagnostics."""

    energy: Array
    entropy: Array
    delta_e: Array
    delta_s: Array
    sigma_int: Array
    port_power: Array
    port_entropy_flux: Array
    casimir_drift: Array
    newton_iters: Array
    newton_residual: Array
    substeps: Array

    def __check_init__(self) -> None:
        enable_float64()
        for name in (
            "energy",
            "entropy",
            "delta_e",
            "delta_s",
            "sigma_int",
            "port_power",
            "port_entropy_flux",
            "casimir_drift",
            "newton_iters",
            "newton_residual",
            "substeps",
        ):
            val = getattr(self, name)
            assert_float64(val, name=f"StepDiagnostics.{name}")
            if not isinstance(val, jax.Array) or val.shape != ():
                raise ValueError(
                    f"StepDiagnostics.{name} must be a scalar () float64 JAX Array, "
                    f"got {type(val)!r} with shape {getattr(val, 'shape', None)!r}."
                )


class EnergyEntropyLedger(eqx.Module):
    """Certified step-by-step thermodynamic and numerical solver ledger.

    Every attribute is a 1D ``float64`` JAX array of shape ``(n_steps,)`` corresponding
    to transitions $t_n \\to t_{n+1}$ for $n = 0, \\dots, n_{\\text{steps}} - 1$.
    """

    energy: Array
    entropy: Array
    delta_e: Array
    delta_s: Array
    sigma_int: Array
    port_power: Array
    port_entropy_flux: Array
    casimir_drift: Array
    newton_iters: Array
    newton_residual: Array
    substeps: Array

    def __check_init__(self) -> None:
        enable_float64()
        expected_shape: tuple[int, ...] | None = None
        for name in (
            "energy",
            "entropy",
            "delta_e",
            "delta_s",
            "sigma_int",
            "port_power",
            "port_entropy_flux",
            "casimir_drift",
            "newton_iters",
            "newton_residual",
            "substeps",
        ):
            val = getattr(self, name)
            assert_float64(val, name=f"EnergyEntropyLedger.{name}")
            if not isinstance(val, jax.Array) or val.ndim != 1:
                raise ValueError(
                    f"EnergyEntropyLedger.{name} must be a 1D float64 JAX Array, "
                    f"got {type(val)!r} with shape {getattr(val, 'shape', None)!r}."
                )
            if expected_shape is None:
                expected_shape = val.shape
            elif val.shape != expected_shape:
                raise ValueError(
                    f"EnergyEntropyLedger.{name} shape {val.shape} != expected {expected_shape}."
                )


class TrajectoryResult(eqx.Module):
    """Certified rollout trajectory with timestamps, flat states, ledger, and final PyTree."""

    ts: Array
    zs: Array
    ledger: EnergyEntropyLedger
    final_state_tree: PyTree = None

    def __check_init__(self) -> None:
        enable_float64()
        assert_float64(self.ts, name="TrajectoryResult.ts")
        assert_float64(self.zs, name="TrajectoryResult.zs")
        assert_float64(self.ledger, name="TrajectoryResult.ledger")
        if self.final_state_tree is not None:
            assert_float64(self.final_state_tree, name="TrajectoryResult.final_state_tree")

        if not isinstance(self.ts, jax.Array) or self.ts.ndim != 1:
            raise ValueError(
                f"TrajectoryResult.ts must be a 1D float64 JAX Array, got shape "
                f"{getattr(self.ts, 'shape', None)!r}."
            )
        if not isinstance(self.zs, jax.Array) or self.zs.ndim != 2:
            raise ValueError(
                f"TrajectoryResult.zs must be a 2D float64 JAX Array of shape (T, N), got shape "
                f"{getattr(self.zs, 'shape', None)!r}."
            )
        if self.zs.shape[0] != self.ts.shape[0]:
            raise ValueError(
                f"TrajectoryResult length mismatch: ts has {self.ts.shape[0]} points, "
                f"zs has {self.zs.shape[0]} rows."
            )
        n_steps = self.ts.shape[0] - 1
        if self.ledger.energy.shape != (n_steps,):
            raise ValueError(
                f"Ledger length {self.ledger.energy.shape[0]} != expected n_steps={n_steps}."
            )


@runtime_checkable
class Integrator(Protocol):
    """Protocol for deterministic structure-preserving GENERIC time integrators."""

    def step(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
        *,
        t: ArrayLike = 0.0,
        u_ext: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> Array:
        """Advance flat state ``z`` by one macro-step ``dt``."""
        ...

    def integrate(
        self,
        system: AnySystem,
        z0: PyTree,
        ts: ArrayLike,
        params: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> TrajectoryResult:
        """Integrate ``system`` from ``z0`` across strictly increasing timestamps ``ts``."""
        ...


def unpack_system(
    system: AnySystem,
) -> tuple[GenericSystem | GeneralizedGenericSystem, PortGenericSystem | None]:
    """Extract underlying closed/generalized base system and optional port wrapper."""
    if isinstance(system, PortGenericSystem):
        return system.base, system
    if isinstance(system, (GenericSystem, GeneralizedGenericSystem)):
        return system, None
    raise TypeError(
        "Expected GenericSystem, GeneralizedGenericSystem, or PortGenericSystem, "
        f"got {type(system)!r}."
    )


def get_state_space(system: AnySystem) -> StateSpace:
    """Return the StateSpace of any supported GENERIC system."""
    base_sys, _ = unpack_system(system)
    return base_sys.state_space


def get_potentials(system: AnySystem) -> ThermodynamicPotentials:
    """Return the ThermodynamicPotentials of any supported GENERIC system."""
    base_sys, _ = unpack_system(system)
    return base_sys.potentials


def coerce_flat_state(system: AnySystem, z0: PyTree) -> Array:
    """Convert either a flat 1D float64 vector or structured PyTree into a flat 1D state."""
    enable_float64()
    assert_float64(z0, name="z0")
    space = get_state_space(system)
    if isinstance(z0, jax.Array) and z0.ndim == 1 and z0.shape == (space.dim,):
        return as_f64(z0)
    return space.flatten(z0)


def _concrete_f64_or_none(arr: Array) -> np.ndarray[Any, np.dtype[np.float64]] | None:
    """Return a concrete float64 NumPy array when ``arr`` is not a JAX tracer."""
    if isinstance(arr, jax.core.Tracer):
        return None
    try:
        return np.asarray(arr, dtype=np.float64)
    except Exception:
        return None


def validate_time_grid(ts: ArrayLike) -> Array:
    """Validate and convert time grid ``ts`` strictly to 1D float64 with ``len(ts) >= 2``."""
    enable_float64()
    if isinstance(ts, jax.Array) or hasattr(ts, "dtype"):
        assert_float64(ts, name="ts")
    ts_arr = as_f64(ts)
    if ts_arr.ndim != 1:
        raise ValueError(f"Expected 1D time array ts, got shape {ts_arr.shape}.")
    if ts_arr.shape[0] < 2:
        raise ValueError(
            f"Time grid ts must contain at least 2 timestamps (1 step), got {ts_arr.shape[0]}."
        )
    ts_np = _concrete_f64_or_none(ts_arr)
    if ts_np is not None:
        if not bool(np.all(np.isfinite(ts_np))):
            raise ValueError("Time grid ts contains NaN or Inf.")
        if not bool(np.all(np.diff(ts_np) > 0.0)):
            raise ValueError("Time grid ts must be strictly increasing (all dt > 0).")
    return ts_arr


def validate_dt(dt: ArrayLike) -> Array:
    """Validate scalar positive step size ``dt`` in float64."""
    enable_float64()
    if isinstance(dt, jax.Array) or hasattr(dt, "dtype"):
        assert_float64(dt, name="dt")
    dt_arr = as_f64(dt)
    if dt_arr.shape != ():
        raise ValueError(f"dt must be a scalar float64 value, got shape {dt_arr.shape}.")
    dt_np = _concrete_f64_or_none(dt_arr)
    if dt_np is not None:
        val = float(dt_np)
        if not bool(np.isfinite(val)) or val <= 0.0:
            raise ValueError(f"dt must be finite and strictly positive, got {val!r}.")
    return dt_arr


def max_casimir_drift(
    potentials: ThermodynamicPotentials,
    z: Array,
    casimirs_ref: tuple[Array, ...],
    params: PyTree = None,
) -> Array:
    """Evaluate $\\max_k |C_k(z, \\theta) - C_k(z_0, \\theta)|$ in float64 (0.0 if none)."""
    if not potentials.casimir_fns:
        return jnp.asarray(0.0, dtype=jnp.float64)
    curr = potentials.casimirs(z, params)
    diffs = jnp.stack([jnp.abs(c - c0) for c, c0 in zip(curr, casimirs_ref, strict=True)])
    return assert_float64(jnp.max(diffs), name="casimir_drift")


def stack_step_diagnostics(steps: StepDiagnostics) -> EnergyEntropyLedger:
    """Convert stacked scan StepDiagnostics arrays into an EnergyEntropyLedger."""
    return EnergyEntropyLedger(
        energy=steps.energy,
        entropy=steps.entropy,
        delta_e=steps.delta_e,
        delta_s=steps.delta_s,
        sigma_int=steps.sigma_int,
        port_power=steps.port_power,
        port_entropy_flux=steps.port_entropy_flux,
        casimir_drift=steps.casimir_drift,
        newton_iters=steps.newton_iters,
        newton_residual=steps.newton_residual,
        substeps=steps.substeps,
    )
