"""dGENERIC: Differentiable, thermodynamically and geometrically certified multiphysics."""

from __future__ import annotations

from dgeneric.precision import (
    PrecisionError,
    as_f64,
    assert_float64,
    enable_float64,
    verify_x64_active,
)

enable_float64()

__version__ = "0.1.0"

__all__ = [
    "PrecisionError",
    "__version__",
    "as_f64",
    "assert_float64",
    "enable_float64",
    "verify_x64_active",
]
