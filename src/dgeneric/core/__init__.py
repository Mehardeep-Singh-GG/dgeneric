"""Core algebraic GENERIC, discrete gradient, and port-composition IR."""

from __future__ import annotations

from dgeneric.core.compose import (
    CompositeOnsagerOperator,
    CompositePoissonOperator,
    PortCoupling,
    compose_systems,
)
from dgeneric.core.discrete_grad import (
    AVFDiscreteGradient,
    DiscreteGradient,
    GonzalezDiscreteGradient,
    ItohAbeDiscreteGradient,
)
from dgeneric.core.operators import (
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    FunctionalOnsagerChannel,
    LiePoissonOperator,
    OnsagerChannel,
    OnsagerOperator,
    PoissonOperator,
    SkewProjectionPoissonOperator,
    ZeroOnsagerOperator,
    ZeroPoissonOperator,
    orthonormalize_columns,
    project_orthogonal,
)
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)

__all__ = [
    "AVFDiscreteGradient",
    "ChannelSumOnsager",
    "CompositeOnsagerOperator",
    "CompositePoissonOperator",
    "DiscreteGradient",
    "ExplicitOnsagerOperator",
    "ExplicitPoissonOperator",
    "FourBracketOnsager",
    "FunctionalOnsagerChannel",
    "GeneralizedGenericSystem",
    "GenericSystem",
    "GonzalezDiscreteGradient",
    "ItohAbeDiscreteGradient",
    "LiePoissonOperator",
    "OnsagerChannel",
    "OnsagerOperator",
    "PoissonOperator",
    "PortCoupling",
    "PortGenericSystem",
    "PotentialFn",
    "SkewProjectionPoissonOperator",
    "StateSpace",
    "ThermodynamicPotentials",
    "ZeroOnsagerOperator",
    "ZeroPoissonOperator",
    "compose_systems",
    "orthonormalize_columns",
    "project_orthogonal",
]
