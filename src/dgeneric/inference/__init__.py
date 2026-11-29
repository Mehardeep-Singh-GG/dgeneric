"""Adjoints, Mori--Zwanzig parameter inference, and Fisher identifiability diagnostics."""

from __future__ import annotations

from dgeneric.inference.adjoint import (
    LinearSolverMode,
    checkpointed_scan,
    damped_newton_solve,
    solve_adaptive_macro_step_ift,
    solve_implicit_step_ift,
    solve_linear_operator,
    trajectory_value_and_grad,
    use_dense_solver,
    validate_solver_settings,
)
from dgeneric.inference.identifiability import (
    FisherIdentifiabilityResult,
    JacMode,
    fisher_information_svd,
    trajectory_fisher_information_svd,
)
from dgeneric.inference.mori_zwanzig import (
    FitResult,
    LearnableEnergy,
    LearnableMetricFactor,
    LearnableOnsagerChannel,
    LearnableSkewMatrix,
    OnsagerMode,
    PoissonMode,
    StrictlyConcaveEntropy,
    StructuredGenericModel,
    TrajectoryObservation,
    fit_generic_model,
)

__all__ = [
    "FisherIdentifiabilityResult",
    "FitResult",
    "JacMode",
    "LearnableEnergy",
    "LearnableMetricFactor",
    "LearnableOnsagerChannel",
    "LearnableSkewMatrix",
    "LinearSolverMode",
    "OnsagerMode",
    "PoissonMode",
    "StrictlyConcaveEntropy",
    "StructuredGenericModel",
    "TrajectoryObservation",
    "checkpointed_scan",
    "damped_newton_solve",
    "fisher_information_svd",
    "fit_generic_model",
    "solve_adaptive_macro_step_ift",
    "solve_implicit_step_ift",
    "solve_linear_operator",
    "trajectory_fisher_information_svd",
    "trajectory_value_and_grad",
    "use_dense_solver",
    "validate_solver_settings",
]
