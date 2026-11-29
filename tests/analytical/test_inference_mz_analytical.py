"""Independent analytical verification tests for Phase 6 Mori-Zwanzig & FIM identifiability."""

from __future__ import annotations

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array

from dgeneric.core import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    GenericSystem,
    LiePoissonOperator,
    OnsagerChannel,
    StateSpace,
    ThermodynamicPotentials,
)
from dgeneric.integrators import DiscreteGradientIntegrator, PositivityLogIntegrator
from dgeneric.precision import as_f64, enable_float64
from dgeneric.verify.auditor import audit_system, audit_trajectory

mz = pytest.importorskip("dgeneric.inference.mori_zwanzig")
ident = pytest.importorskip("dgeneric.inference.identifiability")

LearnableEnergy = mz.LearnableEnergy
LearnableMetricFactor = mz.LearnableMetricFactor
LearnableSkewMatrix = mz.LearnableSkewMatrix
StrictlyConcaveEntropy = mz.StrictlyConcaveEntropy
StructuredGenericModel = mz.StructuredGenericModel
TrajectoryObservation = mz.TrajectoryObservation
fisher_information_svd = ident.fisher_information_svd
trajectory_fisher_information_svd = ident.trajectory_fisher_information_svd


def _fourth_order_fd_jacobian(fn: Any, theta: np.ndarray[Any, np.dtype[np.float64]], eps: float = 1e-4) -> np.ndarray[Any, np.dtype[np.float64]]:
    y0 = np.asarray(fn(as_f64(theta)), dtype=np.float64).ravel()
    m_dim = y0.size
    p_dim = theta.size
    jac = np.empty((m_dim, p_dim), dtype=np.float64)
    for j in range(p_dim):
        ej = np.zeros(p_dim, dtype=np.float64)
        ej[j] = 1.0
        fp2 = np.asarray(fn(as_f64(theta + 2.0 * eps * ej)), dtype=np.float64).ravel()
        fp1 = np.asarray(fn(as_f64(theta + eps * ej)), dtype=np.float64).ravel()
        fm1 = np.asarray(fn(as_f64(theta - eps * ej)), dtype=np.float64).ravel()
        fm2 = np.asarray(fn(as_f64(theta - 2.0 * eps * ej)), dtype=np.float64).ravel()
        jac[:, j] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps)
    return jac


def test_strictly_concave_entropy_adversarial_weights_and_closed_form_hessian() -> None:
    """Verify Hessian <= -strict_concavity * I under adversarial weights & exact closed-form Hessian."""
    enable_float64()
    eps_conc = 1.5e-2
    key = jax.random.PRNGKey(101)

    # 1. Exact closed-form Hessian when use_icnn=False (quadratic + log barrier)
    pos_mask = jnp.asarray([True, True, False, False])
    z_ref = as_f64([0.8, 1.2, -0.3, 0.4])
    s_no_icnn = StrictlyConcaveEntropy.create(
        4,
        key=key,
        z_ref=z_ref,
        positive_mask=pos_mask,
        strict_concavity=eps_conc,
        use_icnn=False,
        use_log_entropy=True,
    )
    q_mat = as_f64([[1.2, -0.3, 0.5, 0.1], [0.0, 0.8, -0.4, 0.2], [0.3, 0.1, 1.1, -0.6], [-0.2, 0.4, 0.0, 0.9]])
    raw_alpha = as_f64([0.7, -0.4, 1.3, 0.2])
    s_no_icnn = eqx.tree_at(lambda m: (m.quad_factor, m.raw_log_weights), s_no_icnn, (q_mat, raw_alpha))

    z_probe = as_f64([0.45, 2.1, -0.7, 1.3])
    hess_ad = np.asarray(jax.hessian(lambda z: s_no_icnn(z))(z_probe), dtype=np.float64)
    alpha = np.log1p(np.exp(np.asarray(raw_alpha, dtype=np.float64)))
    q_np = np.asarray(q_mat, dtype=np.float64)
    z_np = np.asarray(z_probe, dtype=np.float64)
    hess_exact = -(q_np.T @ q_np) - eps_conc * np.eye(4) - np.diag([alpha[0] / z_np[0], alpha[1] / z_np[1], 0.0, 0.0])
    assert np.max(np.abs(hess_ad - hess_exact)) < 1e-13

    # 2. Deep ICNN with adversarial huge positive & negative weights must remain strictly concave everywhere
    s_deep = StrictlyConcaveEntropy.create(
        4,
        key=key,
        z_ref=z_ref,
        positive_mask=pos_mask,
        hidden_width=12,
        hidden_depth=3,
        strict_concavity=eps_conc,
        use_icnn=True,
        use_log_entropy=True,
    )
    rng = np.random.default_rng(77)

    def _adversarial_leaf(leaf: Any) -> Any:
        if eqx.is_inexact_array(leaf):
            return as_f64(rng.normal(0.0, 8.0, size=leaf.shape))
        return leaf

    # Keep z_ref fixed while mutating all trainable weights/biases adversarially
    dyn, stat = eqx.partition(s_deep, eqx.is_inexact_array)
    dyn_adv = jax.tree_util.tree_map(_adversarial_leaf, dyn)
    s_adv = eqx.combine(dyn_adv, stat)
    s_adv = eqx.tree_at(lambda m: m.z_ref, s_adv, z_ref)

    probes = as_f64(
        [
            [0.2, 0.3, -2.5, 3.1],
            [3.5, 0.05, 4.0, -3.5],
            [0.8, 1.2, -0.3, 0.4],
            [1.7, 2.9, 0.1, -0.9],
        ]
    )
    for z in probes:
        h = np.asarray(jax.hessian(lambda zz: s_adv(zz))(z), dtype=np.float64)
        assert np.all(np.isfinite(h))
        assert np.max(np.abs(h - h.T)) < 1e-12 * max(1.0, float(np.max(np.abs(h))))
        eigs = np.linalg.eigvalsh(0.5 * (h + h.T))
        assert float(np.max(eigs)) <= -eps_conc + 1e-11


@pytest.mark.parametrize("onsager_mode", ["channel_sum", "four_bracket"])
@pytest.mark.parametrize("poisson_mode", ["skew_projection", "zero", "fixed"])
def test_structured_generic_model_all_modes_audit_and_rollout(
    onsager_mode: str,
    poisson_mode: str,
) -> None:
    """Every StructuredGenericModel configuration must pass independent auditor & DG rollout."""
    enable_float64()
    casimir_fn = lambda z, _p: jnp.sum(z)  # noqa: E731
    fixed_poisson = None
    if poisson_mode == "fixed":
        # SO(3) preserves Casimir C(z) = 0.5 * ||z||^2; use radial Casimir so L grad C == 0
        casimir_fn = lambda z, _p: 0.5 * jnp.dot(z, z)  # noqa: E731
        fixed_poisson = LiePoissonOperator.so3()

    model = StructuredGenericModel.create(
        3,
        key=jax.random.PRNGKey(19),
        rank=2,
        hidden_width=8,
        hidden_depth=2,
        onsager_mode=onsager_mode,
        poisson_mode=poisson_mode,
        fixed_poisson=fixed_poisson,
        casimir_fns=(casimir_fn,),
        entropy_prior_fn=(lambda z, _p: -0.5 * jnp.dot(z, z)) if poisson_mode == "fixed" else None,
        use_icnn=(poisson_mode != "fixed"),
        init_entropy_quad_scale=0.0 if poisson_mode == "fixed" else 1.0,
        strict_concavity=0.0 if poisson_mode == "fixed" else 1e-3,
        stochastic=True,
    )
    sys = model.to_generic_system()
    z_probes = as_f64([[1.1, -0.6, 0.8], [-0.4, 1.3, -0.5]])
    rep_sys = audit_system(
        sys,
        z_probes,
        require_jacobi=(poisson_mode != "skew_projection"),
    )
    assert rep_sys.passed, f"System audit failed ({onsager_mode}, {poisson_mode}): {rep_sys.summary()}"

    ts = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64)
    traj = DiscreteGradientIntegrator(max_substeps=4).integrate(sys, z_probes[0], ts)
    rep_traj = audit_trajectory(sys, traj)
    assert rep_traj.passed, f"Trajectory audit failed ({onsager_mode}, {poisson_mode}): {rep_traj.summary()}"
    assert rep_traj.metrics["energy_drift_max_rel"] < 1e-13
    assert rep_traj.metrics["delta_s_min"] >= -1e-15


def test_structured_generic_model_log_entropy_with_positivity_integrator() -> None:
    """Positive-orthant log-entropy StructuredGenericModel with PositivityLogIntegrator."""
    enable_float64()
    space = StateSpace.vector(3, positive_mask=[True, True, False])
    model = StructuredGenericModel.create(
        space,
        key=jax.random.PRNGKey(23),
        rank=2,
        onsager_mode="channel_sum",
        poisson_mode="skew_projection",
        casimir_fns=(lambda z, _p: z[0] + z[1],),
        use_log_entropy=True,
        z_ref=as_f64([1.0, 1.0, 0.0]),
        strict_concavity=1e-3,
    )
    sys = model.to_generic_system()
    z0 = as_f64([0.35, 1.15, -0.4])
    assert audit_system(sys, z0[None, :], require_jacobi=False).passed

    ts = jnp.linspace(0.0, 0.8, 9, dtype=jnp.float64)
    traj = PositivityLogIntegrator(max_substeps=4).integrate(sys, z0, ts)
    rep = audit_trajectory(sys, traj)
    assert rep.passed, rep.summary()
    assert rep.metrics["energy_drift_max_rel"] < 1e-13
    assert float(jnp.min(traj.zs[:, :2])) > 0.0


def test_learnable_mlp_modules_vanish_at_z_ref_with_nonzero_biases_depth2() -> None:
    """For hidden_depth >= 2 and nonzero biases, residual MLP offset must vanish exactly at z == z_ref."""
    enable_float64()
    key = jax.random.PRNGKey(31)
    z_ref = as_f64([0.4, -0.7, 1.1])

    e_mod = LearnableEnergy.create(3, key=key, z_ref=z_ref, hidden_width=8, hidden_depth=2)
    e_mod = eqx.tree_at(lambda m: m.mlp_b, e_mod, tuple(jnp.full_like(b, 0.75) for b in e_mod.mlp_b))
    assert abs(float(e_mod._mlp_val(jnp.zeros((3,), dtype=jnp.float64)))) < 1e-14
    assert abs(float(e_mod(z_ref))) < 1e-14

    sk_mod = LearnableSkewMatrix.create(3, key=key, z_ref=z_ref, hidden_width=8, hidden_depth=2)
    sk_mod = eqx.tree_at(lambda m: m.mlp_b, sk_mod, tuple(jnp.full_like(b, -0.6) for b in sk_mod.mlp_b))
    expected_skew = 0.5 * (sk_mod.base_raw - sk_mod.base_raw.T)
    assert float(jnp.max(jnp.abs(sk_mod(z_ref) - expected_skew))) < 1e-14

    mf_mod = LearnableMetricFactor.create(3, 2, key=key, z_ref=z_ref, hidden_width=8, hidden_depth=2)
    mf_mod = eqx.tree_at(lambda m: m.mlp_b, mf_mod, tuple(jnp.full_like(b, 0.5) for b in mf_mod.mlp_b))
    assert float(jnp.max(jnp.abs(mf_mod(z_ref) - mf_mod.base_b))) < 1e-14


def test_fisher_information_svd_matches_exact_analytical_fim_all_sigma_modes() -> None:
    """Compare fisher_information_svd against exact analytical J, F = J^T Sigma^-1 J, and CRB."""
    enable_float64()
    theta0 = np.array([1.2, -0.4, 0.75], dtype=np.float64)

    def predict_fn(th: Array) -> Array:
        t0, t1, t2 = th[0], th[1], th[2]
        return jnp.asarray(
            [
                (t0**2) * jnp.exp(t1),
                jnp.sin(t0 * t2),
                t1 + 2.0 * (t2**2),
                jnp.cos(t0 - t1),
                t0 * t1 * t2,
            ],
            dtype=jnp.float64,
        )

    # Independent hand-derived analytical Jacobian
    t0, t1, t2 = theta0
    j_exact = np.array(
        [
            [2.0 * t0 * math.exp(t1), (t0**2) * math.exp(t1), 0.0],
            [t2 * math.cos(t0 * t2), 0.0, t0 * math.cos(t0 * t2)],
            [0.0, 1.0, 4.0 * t2],
            [-math.sin(t0 - t1), math.sin(t0 - t1), 0.0],
            [t1 * t2, t0 * t2, t0 * t1],
        ],
        dtype=np.float64,
    )

    # 1. Scalar std sigma
    sig_scalar = 0.25
    res_sc = fisher_information_svd(predict_fn, as_f64(theta0), sigma=sig_scalar)
    f_sc_exact = (j_exact.T @ j_exact) / (sig_scalar**2)
    crb_sc_exact = np.sqrt(np.diag(np.linalg.inv(f_sc_exact)))
    assert np.max(np.abs(res_sc.jacobian - j_exact)) < 1e-14
    assert np.max(np.abs(res_sc.fisher_matrix - f_sc_exact)) / np.max(np.abs(f_sc_exact)) < 1e-13
    assert np.max(np.abs(res_sc.cramer_rao_bounds - crb_sc_exact)) / np.max(crb_sc_exact) < 1e-13
    assert res_sc.effective_rank == 3
    assert not res_sc.flagged_unidentifiable

    # 2. Per-observation diagonal std vector
    sig_vec = np.array([0.1, 0.3, 0.2, 0.5, 0.15], dtype=np.float64)
    res_vec = fisher_information_svd(predict_fn, as_f64(theta0), sigma=as_f64(sig_vec))
    f_vec_exact = j_exact.T @ np.diag(1.0 / (sig_vec**2)) @ j_exact
    crb_vec_exact = np.sqrt(np.diag(np.linalg.inv(f_vec_exact)))
    assert np.max(np.abs(res_vec.fisher_matrix - f_vec_exact)) / np.max(np.abs(f_vec_exact)) < 1e-13
    assert np.max(np.abs(res_vec.cramer_rao_bounds - crb_vec_exact)) / np.max(crb_vec_exact) < 1e-13

    # 3. Full non-diagonal correlated SPD covariance matrix
    rng = np.random.default_rng(12)
    a_mat = rng.normal(0.0, 0.4, size=(5, 5))
    sigma_cov = a_mat @ a_mat.T + 0.3 * np.eye(5)
    res_cov = fisher_information_svd(predict_fn, as_f64(theta0), sigma=as_f64(sigma_cov))
    f_cov_exact = j_exact.T @ np.linalg.solve(sigma_cov, j_exact)
    crb_cov_exact = np.sqrt(np.diag(np.linalg.inv(f_cov_exact)))
    sv_exact = np.linalg.svd(np.linalg.solve(np.linalg.cholesky(sigma_cov), j_exact), compute_uv=False)
    assert np.max(np.abs(res_cov.fisher_matrix - f_cov_exact)) / np.max(np.abs(f_cov_exact)) < 1e-13
    assert np.max(np.abs(res_cov.cramer_rao_bounds - crb_cov_exact)) / np.max(crb_cov_exact) < 1e-13
    assert np.max(np.abs(res_cov.jacobian_singular_values - sv_exact)) / np.max(sv_exact) < 1e-13


def test_trajectory_fisher_information_svd_matches_independent_fd_through_ift() -> None:
    """Verify trajectory_fisher_information_svd through IFT matches 4th-order FD Jacobian."""
    enable_float64()
    space = StateSpace.vector(3)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, p: 0.5 * p["k"] * (z[0] ** 2) + 0.5 * (z[1] ** 2) + jnp.exp(z[2]),
        entropy_fn=lambda z, _p: z[2],
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda _z, v, _p, ge: jnp.asarray([v[1] - (ge[1] / ge[2]) * v[2]], dtype=jnp.float64),
                    apply_c_adj_fn=lambda _z, q, _p, ge: jnp.asarray([0.0, q[0], -(ge[1] / ge[2]) * q[0]], dtype=jnp.float64),
                    apply_gamma_fn=lambda _z, q, p: p["gamma"] * q,
                ),
            )
        ),
        state_space=space,
    )
    integ = DiscreteGradientIntegrator(max_substeps=1)
    ts = jnp.linspace(0.0, 1.2, 7, dtype=jnp.float64)
    z0 = as_f64([0.9, -0.5, 0.3])
    params = {"k": as_f64(1.7), "gamma": as_f64(0.42)}
    obs_fn = lambda z: jnp.asarray([z[0], z[2]], dtype=jnp.float64)  # noqa: E731

    tr_ref = integ.integrate(sys, z0, ts, params=params)
    obs = TrajectoryObservation(ts=ts, zs_obs=jax.vmap(obs_fn)(tr_ref.zs), z0=z0)
    sigma = 0.02

    fim_res = trajectory_fisher_information_svd(
        sys,
        obs,
        params=params,
        integrator=integ,
        obs_fn=obs_fn,
        sigma=sigma,
    )

    # Independent 4th-order FD reference respecting ravel_pytree alphabetical dict key order (gamma, k)
    key_order = list(fim_res.param_names)
    assert set(key_order) == {"k", "gamma"}

    def _predict_vec(vec: Array) -> Array:
        p_dict = {name: vec[i] for i, name in enumerate(key_order)}
        tr = integ.integrate(sys, z0, ts, params=p_dict)
        return jnp.ravel(jax.vmap(obs_fn)(tr.zs))

    theta_vec = np.array([float(params[name]) for name in key_order], dtype=np.float64)
    j_fd = _fourth_order_fd_jacobian(_predict_vec, theta_vec, eps=5e-4)
    f_fd = (j_fd.T @ j_fd) / (sigma**2)
    crb_fd = np.sqrt(np.diag(np.linalg.inv(f_fd)))

    assert np.linalg.norm(fim_res.jacobian - j_fd) / np.linalg.norm(j_fd) < 1e-9
    assert np.linalg.norm(fim_res.fisher_matrix - f_fd) / np.linalg.norm(f_fd) < 1e-9
    assert np.linalg.norm(fim_res.cramer_rao_bounds - crb_fd) / np.linalg.norm(crb_fd) < 1e-9
    assert fim_res.effective_rank == 2
    assert not fim_res.flagged_unidentifiable
