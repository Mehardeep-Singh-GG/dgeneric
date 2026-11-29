"""Independent adversarial breaker tests for dgeneric.chemistry leaves."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import mpmath as mp
import pytest

from dgeneric.precision import PrecisionError

logmean_mod = pytest.importorskip("dgeneric.chemistry.logmean")
thermo_mod = pytest.importorskip("dgeneric.chemistry.thermodynamics")

log_mean = logmean_mod.log_mean
IdealMixtureThermo = thermo_mod.IdealMixtureThermo
RegularSolutionThermo = thermo_mod.RegularSolutionThermo


def test_log_mean_grad_symmetry_and_no_nan_when_ratio_overflows_but_derivative_is_finite() -> None:
    """Adversarial breaker: at (a, b) = (1e-170, 1e140), b/a = 1e310 overflows float64,
    yet BOTH Lambda(a, b) and dLambda/da (~1.96e304) are strictly finite in float64.
    Incomplete double-where on safe_b/safe_a causes VJP 0.0 * inf = NaN!
    """
    a = jnp.float64(1e-170)
    b = jnp.float64(1e140)

    ga_ab, gb_ab = jax.grad(log_mean, argnums=(0, 1))(a, b)
    ga_ba, gb_ba = jax.grad(log_mean, argnums=(0, 1))(b, a)

    with mp.workdps(100):
        ma, mb = mp.mpf(1e-170), mp.mpf(1e140)
        d = mp.log(mb) - mp.log(ma)
        true_da = float(((mb - ma) / ma - d) / (d * d))
        true_db = float((d - (mb - ma) / mb) / (d * d))

    assert math.isfinite(float(ga_ab)), f"dLambda/da(1e-170, 1e140) was {ga_ab} (expected {true_da:.6e})"
    assert math.isfinite(float(gb_ab))
    assert abs(float(ga_ab) - true_da) / true_da < 1e-13
    assert abs(float(gb_ab) - true_db) / true_db < 1e-13
    # Exact symmetry under argument swap
    assert abs(float(ga_ab) - float(gb_ba)) / true_da < 1e-14
    assert abs(float(gb_ab) - float(ga_ba)) / true_db < 1e-14


def test_log_mean_rejects_float32_and_handles_boundary_and_negative_inputs() -> None:
    with pytest.raises(PrecisionError, match="float32"):
        log_mean(jnp.float32(1.0), jnp.float32(2.0))

    assert float(log_mean(jnp.float64(0.0), jnp.float64(0.0))) == 0.0
    assert float(log_mean(jnp.float64(0.0), jnp.float64(5.0))) == 0.0
    assert float(log_mean(jnp.float64(5.0), jnp.float64(0.0))) == 0.0
    assert math.isnan(float(log_mean(jnp.float64(-1.0), jnp.float64(2.0))))
    assert math.isnan(float(log_mean(jnp.float64(2.0), jnp.float64(-1.0))))


def test_log_mean_continuity_across_taylor_switch_boundary() -> None:
    """Ensure C^2 smoothness across |x| = 1e-3 with zero jump in value, 1st, or 2nd derivative."""
    x_minus = 1e-3 - 1e-11
    x_plus = 1e-3 + 1e-11
    b_minus = jnp.float64(math.exp(2.0 * x_minus))
    b_plus = jnp.float64(math.exp(2.0 * x_plus))
    a = jnp.float64(1.0)

    v_m = float(log_mean(a, b_minus))
    v_p = float(log_mean(a, b_plus))
    g1_m = float(jax.grad(lambda x: log_mean(x, b_minus))(a))
    g1_p = float(jax.grad(lambda x: log_mean(x, b_plus))(a))
    g2_m = float(jax.grad(jax.grad(lambda x: log_mean(x, b_minus)))(a))
    g2_p = float(jax.grad(jax.grad(lambda x: log_mean(x, b_plus)))(a))

    assert abs(v_p - v_m) < 1e-9
    assert abs(g1_p - g1_m) < 1e-9
    assert abs(g2_p - g2_m) < 1e-9


def test_thermo_rejects_float32_and_nonfinite_physical_parameters() -> None:
    with pytest.raises(PrecisionError, match="float32"):
        IdealMixtureThermo(cv=jnp.array([20.0, 25.0], dtype=jnp.float32))

    th = IdealMixtureThermo(cv=[20.0, 25.0])
    with pytest.raises(PrecisionError, match="float32"):
        th.entropy(jnp.array([1.0, 2.0], dtype=jnp.float32), jnp.float64(100.0))

    with pytest.raises(ValueError):
        IdealMixtureThermo(cv=[float("nan"), 20.0])

    with pytest.raises(ValueError):
        IdealMixtureThermo(cv=[20.0, 20.0], c_ref=[float("inf"), 1.0])

    with pytest.raises(ValueError):
        IdealMixtureThermo.sackur_tetrode([0.04], k_B=float("nan"))

    with pytest.raises(ValueError):
        RegularSolutionThermo(cv=[20.0, 20.0], omega=[[0.0, float("nan")], [float("nan"), 0.0]])
