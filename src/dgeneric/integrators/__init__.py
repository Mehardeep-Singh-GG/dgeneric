"""Structure-preserving deterministic and stochastic GENERIC integrators."""

from __future__ import annotations

from dgeneric.integrators.base import (
    AnySystem,
    EnergyEntropyLedger,
    Integrator,
    PortInputFn,
    StepDiagnostics,
    TrajectoryResult,
)
from dgeneric.integrators.discrete_gradient import DiscreteGradientIntegrator
from dgeneric.integrators.positivity import (
    LogPullbackOnsagerOperator,
    LogPullbackPoissonOperator,
    PositivityLogIntegrator,
    log_coords_to_z,
    pullback_system_to_log_coords,
    z_to_log_coords,
)
from dgeneric.integrators.splitting import ReversibleIrreversibleSplitting

__all__ = [
    "AnySystem",
    "DiscreteGradientIntegrator",
    "EnergyEntropyLedger",
    "Integrator",
    "LogPullbackOnsagerOperator",
    "LogPullbackPoissonOperator",
    "PortInputFn",
    "PositivityLogIntegrator",
    "ReversibleIrreversibleSplitting",
    "StepDiagnostics",
    "TrajectoryResult",
    "log_coords_to_z",
    "pullback_system_to_log_coords",
    "z_to_log_coords",
]
