"""Adversarial & edge-case tests for Phase 6 Mori-Zwanzig inference and FIM identifiability."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jaxtyping import Array

from dgeneric.core import (
    ExplicitOnsagerOperator,
    GenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.precision import PrecisionError, as_f64, enable_float64

mz = pytest.importorskip("dgeneric.inference.mori_zwanzig")
ident = pytest.importorskip("dgeneric.inference.identifiability")

StrictlyConcaveEntropy = mz.StrictlyConcaveEntropy
TrajectoryObservation = mz.TrajectoryObservation
fit_generic_model = mz.fit_generic_model
fisher_information_svd = ident.fisher_information_svd


def test_fit_generic_model_best_target_equals_reported_final_loss() -> None:
    """fit_generic_model must return the parameters that actually produced final_loss, not an unevaluated post-step iterate."""
    enable_float64()
    sys = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda _z, _p: as_f64(0.0),
            entropy_fn=lambda z, _p: -0.5 * z[0] ** 2,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda _z, p: jnp.asarray([[p[0] ** 2]], dtype=jnp.float64),
            noise_dim=0,
        ),
        state_space=StateSpace.vector(1),
    )
    integ = DiscreteGradientIntegrator(max_substeps=1)
    ts = as_f64([0.0, 0.5, 1.0])
    z0 = as_f64([1.0])
    tr_true = integ.integrate(sys, z0, ts, params=as_f64([1.0]))
    obs = TrajectoryObservation(ts=ts, zs_obs=tr_true.zs, z0=z0)

    # Deliberately start near the optimum with an overshooting step size
    init_p = as_f64([1.001])
    init_loss = float(jnp.mean((integ.integrate(sys, z0, ts, params=init_p).zs - obs.zs_obs) ** 2))
    res = fit_generic_model(
        sys,
        obs,
        integrator=integ,
        params=init_p,
        num_steps=1,
        grad_clip_norm=None,
        optimizer=optax.sgd(50.0),
    )
    actual_loss = float(jnp.mean((integ.integrate(sys, z0, ts, params=res.params).zs - obs.zs_obs) ** 2))
    assert math.isfinite(actual_loss)
    assert abs(actual_loss - res.final_loss) <= 1e-12 * max(1.0, res.final_loss)
    assert actual_loss <= init_loss + 1e-15


def test_fisher_information_svd_rejects_nan_and_inf_params_or_predictions() -> None:
    """NaN/Inf in params or predict_fn(params) must be rejected even when AD Jacobian is finite."""
    enable_float64()
    # Constant NaN prediction yields finite zero Jacobian in JAX AD
    with pytest.raises(ValueError, match=r"(?i)nan|inf|finite"):
        fisher_information_svd(lambda p: jnp.full_like(p, jnp.nan), as_f64([1.0, 2.0]), sigma=0.1)

    with pytest.raises(ValueError, match=r"(?i)nan|inf|finite"):
        fisher_information_svd(lambda p: jnp.full_like(p, jnp.inf), as_f64([1.0, 2.0]), sigma=0.1)

    # Identity map with NaN parameter yields finite identity Jacobian in JAX AD
    with pytest.raises(ValueError, match=r"(?i)nan|inf|finite"):
        fisher_information_svd(lambda p: p, as_f64([jnp.nan, 2.0]), sigma=0.1)

    with pytest.raises(ValueError, match=r"(?i)nan|inf|finite"):
        fisher_information_svd(lambda p: as_f64([1.0, 2.0]), as_f64([jnp.inf, 2.0]), sigma=0.1)


def test_fisher_information_svd_detects_collinear_isothermal_underdetermined_zero_and_sloppy() -> None:
    """Adversarial identifiability cases: isothermal Arrhenius, underdetermined M<P, J==0, sloppy."""
    enable_float64()

    # 1. Isothermal Arrhenius collinearity: k(T0) = exp(log_A - Ea / (R*T0))
    t0_val = 300.0
    r_gas = 8.314
    ts = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)

    def _isothermal_decay(th: dict[str, Array]) -> Array:
        k_rate = jnp.exp(th["log_A"] - th["Ea"] / (r_gas * t0_val))
        return jnp.exp(-k_rate * ts)

    res_iso = fisher_information_svd(
        _isothermal_decay,
        {"log_A": as_f64(2.0), "Ea": as_f64(5000.0)},
        sigma=0.01,
    )
    assert res_iso.effective_rank == 1
    assert res_iso.flagged_unidentifiable
    crb_iso = res_iso.cramer_rao_dict()
    assert math.isinf(crb_iso["log_A"])
    assert math.isinf(crb_iso["Ea"])

    # Verify the nullspace direction is parallel to (1, R*T0)
    idx_a = res_iso.param_names.index("log_A")
    idx_e = res_iso.param_names.index("Ea")
    null_vec = res_iso.unidentifiable_directions[0]
    ratio = null_vec[idx_e] / null_vec[idx_a]
    assert abs(ratio - r_gas * t0_val) / (r_gas * t0_val) < 1e-10

    # 2. Underdetermined M=2 < P=4
    a_rect = as_f64([[1.0, 0.5, -0.3, 0.2], [0.0, 1.0, 0.4, -0.7]])
    res_under = fisher_information_svd(lambda p: a_rect @ p, as_f64([1.0, 2.0, 3.0, 4.0]), sigma=0.1)
    assert res_under.effective_rank == 2
    assert res_under.flagged_unidentifiable
    assert bool(np.all(np.isinf(res_under.cramer_rao_bounds)))

    # 3. Identically zero Jacobian J == 0
    res_zero = fisher_information_svd(lambda _p: as_f64([3.0, -1.0]), as_f64([1.0, 2.0]), sigma=0.1)
    assert res_zero.effective_rank == 0
    assert res_zero.flagged_unidentifiable
    assert math.isinf(res_zero.fim_condition_number)
    assert bool(np.all(np.isinf(res_zero.cramer_rao_bounds)))

    # 4. Sloppy (not structurally unidentifiable) direction: sigma_min / sigma_max = 1e-5
    res_sloppy = fisher_information_svd(
        lambda p: jnp.asarray([p[0], 1e-5 * p[1]], dtype=jnp.float64),
        as_f64([1.0, 1.0]),
        sigma=1.0,
        unidentifiable_rtol=1e-8,
        sloppy_rtol=1e-3,
    )
    assert res_sloppy.effective_rank == 2
    assert not res_sloppy.flagged_unidentifiable
    assert res_sloppy.flagged_sloppy
    assert not bool(res_sloppy.sloppy_params[0])
    assert bool(res_sloppy.sloppy_params[1])
    assert abs(res_sloppy.cramer_rao_bounds[1] - 1e5) / 1e5 < 1e-12


def test_fisher_information_svd_rejects_invalid_sigma_and_float32() -> None:
    """Reject non-SPD, asymmetric, non-positive, non-finite, wrong-shape, and float32 inputs."""
    enable_float64()
    p0 = as_f64([1.0, 2.0])

    with pytest.raises(ValueError, match=r"(?i)positive definite"):
        fisher_information_svd(lambda p: p, p0, sigma=as_f64([[1.0, 2.0], [2.0, 1.0]]))

    with pytest.raises(ValueError, match=r"(?i)symmetric"):
        fisher_information_svd(lambda p: p, p0, sigma=as_f64([[2.0, 1.0], [0.0, 2.0]]))

    with pytest.raises(ValueError):
        fisher_information_svd(lambda p: p, p0, sigma=-0.5)

    with pytest.raises(ValueError):
        fisher_information_svd(lambda p: p, p0, sigma=as_f64([0.2, 0.0]))

    with pytest.raises(ValueError):
        fisher_information_svd(lambda p: p, p0, sigma=float("nan"))

    with pytest.raises(ValueError):
        fisher_information_svd(lambda p: p, p0, sigma=as_f64([0.1, 0.2, 0.3]))

    with pytest.raises(PrecisionError):
        fisher_information_svd(lambda p: p, jnp.asarray([1.0, 2.0], dtype=jnp.float32), sigma=0.1)

    with pytest.raises(PrecisionError):
        fisher_information_svd(lambda p: p, p0, sigma=jnp.asarray([0.1, 0.1], dtype=jnp.float32))

    with pytest.raises(ValueError):
        fisher_information_svd(lambda _p: as_f64([1.0]), {}, sigma=0.1)


def test_trajectory_observation_rejects_corrupt_inputs() -> None:
    """TrajectoryObservation must reject NaN/Inf, non-monotonic ts, negative weights, and float32."""
    enable_float64()

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, 1.0]), zs_obs=as_f64([[1.0], [jnp.nan]]))

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, jnp.inf]), zs_obs=as_f64([[1.0], [2.0]]))

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, 1.0, 0.5]), zs_obs=as_f64([[1.0], [2.0], [3.0]]))

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, 0.5, 0.5]), zs_obs=as_f64([[1.0], [2.0], [3.0]]))

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, 1.0]), zs_obs=as_f64([[1.0], [2.0]]), weights=as_f64([-1.0]))

    with pytest.raises(ValueError):
        TrajectoryObservation(ts=as_f64([0.0, 1.0]), zs_obs=as_f64([[1.0], [2.0]]), z0=as_f64([jnp.nan]))

    with pytest.raises(PrecisionError):
        TrajectoryObservation(ts=as_f64([0.0, 1.0]), zs_obs=jnp.asarray([[1.0], [2.0]], dtype=jnp.float32))

    with pytest.raises(ValueError):
        StrictlyConcaveEntropy.create(2, key=as_f64([0, 0]).astype(jnp.uint32), strict_concavity=-1e-3)
