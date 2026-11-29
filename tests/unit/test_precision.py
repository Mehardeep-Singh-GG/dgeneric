"""Unit tests for strict float64 enforcement on import and PyTree validation."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

import dgeneric
from dgeneric.precision import PrecisionError, as_f64, assert_float64, verify_x64_active


def test_import_enables_float64() -> None:
    assert verify_x64_active() is True
    arr = jnp.array([1.0, 2.0])
    assert arr.dtype == jnp.float64
    assert dgeneric.__version__ == "0.1.0"


def test_as_f64_and_assert_float64_pass() -> None:
    tree = {"z": as_f64([1, 2, 3]), "T": as_f64(300.0), "meta": 42}
    checked = assert_float64(tree, name="thermo_state")
    assert checked["z"].dtype == jnp.float64
    assert checked["T"].dtype == jnp.float64


def test_assert_float64_rejects_float32() -> None:
    bad_tree = {"z": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    with pytest.raises(PrecisionError, match="float32"):
        assert_float64(bad_tree, name="bad_state")


def test_as_f64_rejects_complex() -> None:
    with pytest.raises(PrecisionError, match="complex"):
        as_f64(jnp.array([1.0 + 2.0j]))
