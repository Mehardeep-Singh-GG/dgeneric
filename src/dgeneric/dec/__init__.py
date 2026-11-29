"""Matrix-free staggered Discrete Exterior Calculus and continuum multiphysics."""

from __future__ import annotations

from dgeneric.dec.complex import (
    AdvectionMode,
    BoundaryCondition,
    Form,
    StaggeredDECComplex,
    SymmetricTensor,
)
from dgeneric.dec.electrolyte import PNPElectrolyteCell
from dgeneric.dec.fluids import (
    CompressibleNavierStokes,
    PoiseuilleChannelFlow,
    ViscoelasticFluid,
    ViscoelasticModel,
    log_cholesky_to_spd,
    spd_to_log_cholesky,
)
from dgeneric.dec.mhd import ResistiveMHD2D
from dgeneric.dec.reactive_transport import (
    CahnHilliardCook,
    DiffusionMode,
    ReactiveTransport,
)

__all__ = [
    "AdvectionMode",
    "BoundaryCondition",
    "CahnHilliardCook",
    "CompressibleNavierStokes",
    "DiffusionMode",
    "Form",
    "PNPElectrolyteCell",
    "PoiseuilleChannelFlow",
    "ReactiveTransport",
    "ResistiveMHD2D",
    "StaggeredDECComplex",
    "SymmetricTensor",
    "ViscoelasticFluid",
    "ViscoelasticModel",
    "log_cholesky_to_spd",
    "spd_to_log_cholesky",
]
