"""Independent analytical ground-truth tests for Phase 5 Stochastic GENERIC & FDT.

Verifies without reusing any solver formulas:
- Exact column divergence div_col(L) and canonical Fokker-Planck stationarity on a 3D
  non-divergence-free skew operator L(z) + multiplicative M(z) (both div_l=True pass & False fail)
- Exact O(eps^2) centered RFD bias on cubic M(z) = 1 + z^3, N=140 > 128 fori_loop exact div,
  and N=280 > 256 DEC ChannelSumOnsager matrix-free GMRES rollout with pathwise conservation
- Bimodal double-well S(x) = -x^4/4 + x^2/2 with trigonometric multiplicative mobility
  M(x) = 1 + 0.8 sin^2(x) (N_ens=10,000) vs adaptive-quadrature exact Gibbs-Boltzmann CDF
  for ImplicitMidpoint(exact), ExplicitMidpoint(exact), ExplicitMidpoint(rfd), and no-divM ablation
- Deterministic k_B=0.0 DG limit and stochastic k_B>0 FourBracketOnsager SO(3) rigid body
- Exact pathwise reparameterization jax.grad vs central finite differences
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array
from scipy import integrate as sp_int  # type: ignore[import-untyped]

stoch_mod = pytest.importorskip("dgeneric.integrators.stochastic")
stoch_audit_mod = pytest.importorskip("dgeneric.verify.stochastic_audit")

from dgeneric.core import (  # noqa: E402
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    GenericSystem,
    LiePoissonOperator,
    OnsagerChannel,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.dec import StaggeredDECComplex  # noqa: E402
from dgeneric.verify.auditor import audit_trajectory  # noqa: E402

StochasticGENERICIntegrator = stoch_mod.StochasticGENERICIntegrator
DelongDonevImplicitMidpoint = stoch_mod.DelongDonevImplicitMidpoint
DelongDonevExplicitMidpoint = stoch_mod.DelongDonevExplicitMidpoint
StochasticRIS = stoch_mod.StochasticRIS
compute_onsager_divergence_exact = stoch_mod.compute_onsager_divergence_exact
compute_poisson_divergence_exact = stoch_mod.compute_poisson_divergence_exact
compute_onsager_divergence_rfd = stoch_mod.compute_onsager_divergence_rfd

audit_fokker_planck_residual = stoch_audit_mod.audit_fokker_planck_residual
audit_ks_equilibrium = stoch_audit_mod.audit_ks_equilibrium


def test_non_divergence_free_poisson_and_multiplicative_onsager_fokker_planck() -> None:
    """Independently derived 3D system with non-constant skew L(x, y) having non-zero
    column divergence div_col(L) = [-0.2, 0.6 x, 0] and multiplicative M(z):
    stationary Fokker-Planck residual vanishes to <1e-14 iff include_div_l=True and
    include_div_m=True for canonical rho_eq propto exp((S - E) / k_B).
    """

    def e_3d(z: Array, _p: Any) -> Array:
        return 0.5 * z[0] ** 2 + 0.5 * z[1] ** 2 + 0.2 * z[0] ** 4 + z[2]

    def s_3d(z: Array, _p: Any) -> Array:
        return z[2]

    def l_3d(z: Array, _p: Any) -> Array:
        g = 1.0 + 0.3 * z[0] ** 2 + 0.2 * z[1]
        return jnp.array([[0.0, g, 0.0], [-g, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)

    def m_3d(z: Array, _p: Any) -> Array:
        ge = jax.grad(lambda zz: e_3d(zz, None))(z)
        a = 1.0 + 0.4 * z[0] ** 2
        c1 = jnp.array([1.0, 0.0, -ge[0]], dtype=jnp.float64)
        c2 = jnp.array([0.0, 1.0, -ge[1]], dtype=jnp.float64)
        return a * jnp.outer(c1, c1) + 0.5 * jnp.outer(c2, c2)

    def b_3d(z: Array, _p: Any) -> Array:
        ge = jax.grad(lambda zz: e_3d(zz, None))(z)
        a = 1.0 + 0.4 * z[0] ** 2
        c1 = jnp.array([1.0, 0.0, -ge[0]], dtype=jnp.float64)
        c2 = jnp.array([0.0, 1.0, -ge[1]], dtype=jnp.float64)
        return jnp.stack([jnp.sqrt(a) * c1, jnp.sqrt(0.5) * c2], axis=1)

    sys_3d = GenericSystem(
        potentials=ThermodynamicPotentials(e_3d, s_3d),
        poisson=ExplicitPoissonOperator(l_3d, is_canonical_jacobi=False),
        onsager=ExplicitOnsagerOperator(m_3d, noise_factor_fn=b_3d, noise_dim=2),
        state_space=StateSpace.vector(3),
    )

    probes = jnp.array([[0.7, -0.4, 2.0], [-0.5, 0.9, 1.5]], dtype=jnp.float64)

    # Analytical column contraction: (div_col L)_j = sum_i d_i L_{ij} = [-dg/dy, +dg/dx, 0]
    div_l = compute_poisson_divergence_exact(sys_3d, probes[0])
    div_l_exact = jnp.array([-0.2, 0.6 * 0.7, 0.0], dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(div_l - div_l_exact))) < 1e-14

    log_rho = lambda z, _p: s_3d(z, None) - e_3d(z, None)  # noqa: E731
    fp_ok = audit_fokker_planck_residual(sys_3d, probes, log_rho_eq_fn=log_rho, k_B=1.0)
    assert fp_ok.passed
    assert fp_ok.max_abs_residual < 1e-14

    fp_no_l = audit_fokker_planck_residual(
        sys_3d, probes, log_rho_eq_fn=log_rho, k_B=1.0, include_div_l=False
    )
    assert not fp_no_l.passed
    assert fp_no_l.max_abs_residual > 1e-1

    fp_no_m = audit_fokker_planck_residual(
        sys_3d, probes, log_rho_eq_fn=log_rho, k_B=1.0, include_div_m=False
    )
    assert not fp_no_m.passed
    assert fp_no_m.max_abs_residual > 1e-1


def test_rfd_second_order_bias_and_large_n_fori_loop_and_dec_gmres() -> None:
    """Verify exact O(eps^2) centered RFD bias on M(z) = 1 + z^3, O(N) fori_loop exact
    divergence above N=128 (N=140), and matrix-free GMRES stochastic DEC rollout above
    dense_cutoff=256 (N=280) with machine-precision pathwise conservation.
    """
    # 1. Exact O(eps^2) bias on cubic M(z) = 1 + z^3: centered RFD bias == eps^2 exactly
    sys_cub = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0), lambda z, _p: -0.5 * z[0] ** 2
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda z, _p: jnp.array([[1.0 + z[0] ** 3]], dtype=jnp.float64),
            noise_factor_fn=lambda z, _p: jnp.array(
                [[jnp.sqrt(1.0 + z[0] ** 3)]], dtype=jnp.float64
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    z_c = jnp.array([1.2], dtype=jnp.float64)
    div_exact = float(compute_onsager_divergence_exact(sys_cub, z_c)[0])
    assert abs(div_exact - 3.0 * 1.2**2) < 1e-14

    errs = []
    for eps in (1e-2, 1e-3, 1e-4):
        est = float(
            compute_onsager_divergence_rfd(
                sys_cub, z_c, jax.random.PRNGKey(0), rfd_eps=eps, distribution="rademacher"
            )[0]
        )
        errs.append(abs(est - div_exact))
    assert abs(errs[0] / errs[1] - 100.0) < 0.5
    assert abs(errs[1] / errs[2] - 100.0) < 0.5

    # 2. N=140 > 128 exercises fori_loop O(N) exact divergence path
    ch_140 = OnsagerChannel.from_functions(
        noise_dim=140,
        apply_c_fn=lambda _z, v, _p, _ge: v,
        apply_c_adj_fn=lambda _z, q, _p, _ge: q,
        apply_gamma_fn=lambda z, q, _p: (1.0 + 0.5 * z * z) * q,
        apply_gamma_sqrt_fn=lambda z, w, _p: jnp.sqrt(1.0 + 0.5 * z * z) * w,
    )
    sys_140 = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0), lambda z, _p: -0.5 * jnp.sum(z * z)
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_140,)),
        state_space=StateSpace.vector(140),
    )
    z140 = jnp.linspace(-1.0, 1.0, 140, dtype=jnp.float64)
    div140 = compute_onsager_divergence_exact(sys_140, z140)
    assert float(jnp.max(jnp.abs(div140 - z140))) < 1e-14

    # 3. N=280 > 256 exercises matrix-free GMRES Newton on 1D periodic DEC diffusion
    dec_big = StaggeredDECComplex(shape=(280,), spacing=(0.1,), bc="periodic")
    dx = float(dec_big.spacing[0])
    ch_dec = OnsagerChannel.from_functions(
        noise_dim=280,
        apply_c_fn=lambda _z, v, _p, _ge: dec_big.d0(v) / jnp.sqrt(dx),
        apply_gamma_fn=lambda _z, q, _p: q,
        apply_gamma_sqrt_fn=lambda _z, w, _p: w,
    )
    sys_big = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: jnp.sum(z) * dx,
            entropy_fn=lambda z, _p: -0.5 * jnp.sum(z * z) * dx,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_dec,)),
        state_space=StateSpace.vector(280),
    )
    z0_big = jnp.zeros((280,), dtype=jnp.float64)
    tr_big = DelongDonevImplicitMidpoint(
        k_B=0.1, drift_mode="rfd", linear_solver="auto", dense_cutoff=256
    ).integrate(sys_big, z0_big, jnp.linspace(0.0, 0.5, 6, dtype=jnp.float64), seed=99)
    assert float(tr_big.max_energy_drift) < 1e-14
    assert float(tr_big.max_noise_energy_leak) < 1e-14
    assert float(jnp.max(tr_big.newton_residual)) < 1e-13


def test_bimodal_double_well_multiplicative_noise_ks_exact_rfd_and_ablation() -> None:
    """Independent bimodal double-well S(x) = -x^4/4 + x^2/2 with trigonometric
    multiplicative mobility M(x) = 1 + 0.8 sin^2(x), k_B = 0.5, N_ens = 10,000:
    ImplicitMidpoint(exact), ExplicitMidpoint(exact), and ExplicitMidpoint(rfd) all pass
    KS test (p > 0.05) against exact adaptive-quadrature Gibbs-Boltzmann CDF, whereas
    dropping k_B div(M) is decisively rejected (p < 1e-10).
    """
    k_b = 0.5
    sys_dw = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0),
            lambda z, _p: -0.25 * z[0] ** 4 + 0.5 * z[0] ** 2,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda z, _p: jnp.array([[1.0 + 0.8 * jnp.sin(z[0]) ** 2]], dtype=jnp.float64),
            noise_factor_fn=lambda z, _p: jnp.array(
                [[jnp.sqrt(1.0 + 0.8 * jnp.sin(z[0]) ** 2)]], dtype=jnp.float64
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )

    z_norm, _ = sp_int.quad(
        lambda x: float(np.exp((-0.25 * x**4 + 0.5 * x**2) / k_b)),
        -10.0,
        10.0,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    x_grid = np.linspace(-5.0, 5.0, 20001, dtype=np.float64)
    pdf_grid = np.exp((-0.25 * x_grid**4 + 0.5 * x_grid**2) / k_b) / z_norm
    cdf_grid = np.concatenate(
        [[0.0], np.cumsum(0.5 * (pdf_grid[:-1] + pdf_grid[1:]) * np.diff(x_grid))]
    )
    cdf_grid = np.clip(cdf_grid / cdf_grid[-1], 0.0, 1.0)
    cdf_fn = lambda xs: np.interp(xs, x_grid, cdf_grid, left=0.0, right=1.0)  # noqa: E731

    ts_dw = jnp.linspace(0.0, 4.0, 401, dtype=jnp.float64)
    for itg in (
        DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact"),
        DelongDonevExplicitMidpoint(k_B=k_b, drift_mode="exact"),
        DelongDonevExplicitMidpoint(k_B=k_b, drift_mode="rfd", rfd_eps=1e-5),
    ):
        ens = itg.integrate_ensemble(
            sys_dw, jnp.array([0.0], dtype=jnp.float64), ts_dw, n_ens=10000, seed=12345
        )
        ks = audit_ks_equilibrium(ens.z_final[:, 0], cdf_fn)
        assert ks.p_value > 0.05, f"{type(itg).__name__}({itg.drift_mode}) KS failed: {ks}"

    ens_bad = DelongDonevImplicitMidpoint(
        k_B=k_b, drift_mode="exact", include_div_m=False
    ).integrate_ensemble(
        sys_dw, jnp.array([0.0], dtype=jnp.float64), ts_dw, n_ens=10000, seed=12345
    )
    ks_bad = audit_ks_equilibrium(ens_bad.z_final[:, 0], cdf_fn)
    assert ks_bad.p_value < 1e-10


def test_deterministic_dg_limit_and_stochastic_four_bracket_so3_rigid_body() -> None:
    """At k_B=0.0 with use_discrete_gradient=True, DelongDonevImplicitMidpoint reproduces
    exact energy-conserving entropy-producing dynamics passing audit_trajectory; at k_B>0,
    FourBracketOnsager channel-factored noise has zero pathwise energy-gradient leak.
    """
    sys_rb = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda z, _p: 0.5 * jnp.sum(jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64) * z * z),
            lambda z, _p: 0.5 * jnp.dot(z, z),
        ),
        poisson=LiePoissonOperator.so3(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: jnp.array(
                [[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]], dtype=jnp.float64
            ),
            noise_dim=2,
        ),
        state_space=StateSpace.vector(3),
    )
    z0 = jnp.array([1.2, -0.7, 0.9], dtype=jnp.float64)
    tr_det = DelongDonevImplicitMidpoint(k_B=0.0, use_discrete_gradient=True).integrate(
        sys_rb, z0, jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64), seed=0
    )
    rep_det = audit_trajectory(sys_rb, tr_det)
    rep_det.raise_if_failed()
    assert float(rep_det.metrics["energy_drift_max_rel"]) < 1e-14

    for mode in ("exact", "rfd"):
        tr_st = DelongDonevImplicitMidpoint(k_B=0.05, drift_mode=mode).integrate(
            sys_rb, z0, jnp.linspace(0.0, 0.2, 21, dtype=jnp.float64), seed=7
        )
        assert float(tr_st.max_noise_energy_leak) < 1e-14


def test_pathwise_reparameterization_jax_grad_matches_finite_differences() -> None:
    """Explicit stochastic integrators (ExplicitMidpoint, EulerMaruyama, SRIS explicit)
    produce exact pathwise reparameterization gradients via jax.grad matching central FD.
    """
    sys_par = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0),
            lambda z, p: -0.5 * p["a"] * z[0] ** 2,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda z, p: jnp.array(
                [[p["m"] * (1.0 + 0.2 * z[0] ** 2)]], dtype=jnp.float64
            ),
            noise_factor_fn=lambda z, p: jnp.array(
                [[jnp.sqrt(p["m"] * (1.0 + 0.2 * z[0] ** 2))]], dtype=jnp.float64
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    p0 = {"a": jnp.float64(1.5), "m": jnp.float64(0.8)}
    z0 = jnp.array([0.4], dtype=jnp.float64)
    ts = jnp.linspace(0.0, 0.2, 5, dtype=jnp.float64)
    eps = 1e-6

    for itg in (
        DelongDonevExplicitMidpoint(k_B=0.5),
        StochasticGENERICIntegrator(method="euler_maruyama", k_B=0.5),
        StochasticRIS(k_B=0.5, irreversible_method="explicit_midpoint"),
    ):
        loss_fn = lambda pp, _i=itg: jnp.sum(_i.integrate(sys_par, z0, ts, params=pp, seed=11).zs[-1] ** 2)  # noqa: E731
        g_ad = jax.grad(loss_fn)(p0)
        for key_name in ("a", "m"):
            p_plus = dict(p0)
            p_minus = dict(p0)
            p_plus[key_name] = p0[key_name] + eps
            p_minus[key_name] = p0[key_name] - eps
            g_fd = (float(loss_fn(p_plus)) - float(loss_fn(p_minus))) / (2.0 * eps)
            rel_err = abs(float(g_ad[key_name]) - g_fd) / max(1.0, abs(g_fd))
            assert rel_err < 1e-9, f"{itg.method} grad[{key_name}] rel_err={rel_err:.3e}"
