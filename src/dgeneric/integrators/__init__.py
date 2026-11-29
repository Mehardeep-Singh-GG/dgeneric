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
from dgeneric.integrators.stochastic import (
    DelongDonevExplicitMidpoint,
    DelongDonevImplicitMidpoint,
    DriftMode,
    IrreversibleStochasticMethod,
    RFDDistribution,
    StochasticEnsembleResult,
    StochasticGENERICIntegrator,
    StochasticMethod,
    StochasticReversibleMode,
    StochasticRIS,
    StochasticStepDiagnostics,
    StochasticTrajectoryResult,
    apply_channel_noise,
    compute_ito_drift,
    compute_onsager_divergence_exact,
    compute_onsager_divergence_rfd,
    compute_poisson_divergence_exact,
    compute_poisson_divergence_rfd,
)

__all__ = [
    "AnySystem",
    "DelongDonevExplicitMidpoint",
    "DelongDonevImplicitMidpoint",
    "DiscreteGradientIntegrator",
    "DriftMode",
    "EnergyEntropyLedger",
    "Integrator",
    "IrreversibleStochasticMethod",
    "LogPullbackOnsagerOperator",
    "LogPullbackPoissonOperator",
    "PortInputFn",
    "PositivityLogIntegrator",
    "RFDDistribution",
    "ReversibleIrreversibleSplitting",
    "StepDiagnostics",
    "StochasticEnsembleResult",
    "StochasticGENERICIntegrator",
    "StochasticMethod",
    "StochasticRIS",
    "StochasticReversibleMode",
    "StochasticStepDiagnostics",
    "StochasticTrajectoryResult",
    "TrajectoryResult",
    "apply_channel_noise",
    "compute_ito_drift",
    "compute_onsager_divergence_exact",
    "compute_onsager_divergence_rfd",
    "compute_poisson_divergence_exact",
    "compute_poisson_divergence_rfd",
    "log_coords_to_z",
    "pullback_system_to_log_coords",
    "z_to_log_coords",
]
