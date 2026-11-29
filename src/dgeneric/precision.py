"""Strict IEEE-754 float64 precision guards for certified numerical execution."""

from __future__ import annotations

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

T = TypeVar("T")


class PrecisionError(RuntimeError):
    """Raised when JAX x64 precision is disabled or an array uses lower precision."""


def enable_float64() -> None:
    """Enable JAX float64 mode and verify the active backend supports float64."""
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    probe = jnp.asarray(1.0, dtype=jnp.float64)
    if probe.dtype != jnp.float64:
        raise PrecisionError(
            f"Active JAX backend downgraded float64 probe to {probe.dtype}. "
            "Certified dGENERIC execution requires IEEE-754 float64."
        )


def verify_x64_active() -> bool:
    """Return True if JAX x64 mode is active and produces float64 default floats."""
    enabled = bool(jax.config.jax_enable_x64)
    probe = jnp.asarray(1.0)
    return enabled and probe.dtype == jnp.float64


def as_f64(x: ArrayLike) -> Array:
    """Convert an array-like input strictly to a JAX float64 array."""
    enable_float64()
    arr = jnp.asarray(x)
    if jnp.issubdtype(arr.dtype, jnp.complexfloating):
        raise PrecisionError(f"Expected real float64-compatible input, got complex dtype {arr.dtype}.")
    out = jnp.asarray(arr, dtype=jnp.float64)
    if out.dtype != jnp.float64:
        raise PrecisionError(f"Backend returned {out.dtype} instead of float64.")
    return out


def assert_float64(tree: T, name: str = "state") -> T:
    """Verify every floating-point leaf in a PyTree has dtype float64."""
    leaves: list[Any] = jax.tree_util.tree_leaves(tree)
    for idx, leaf in enumerate(leaves):
        if isinstance(leaf, (jax.Array, jnp.ndarray)) or hasattr(leaf, "dtype"):
            dtype = jnp.dtype(leaf.dtype)
            if jnp.issubdtype(dtype, jnp.floating) and dtype != jnp.float64:
                raise PrecisionError(
                    f"PyTree '{name}' leaf[{idx}] has dtype {dtype}; strict float64 is required."
                )
    return tree
