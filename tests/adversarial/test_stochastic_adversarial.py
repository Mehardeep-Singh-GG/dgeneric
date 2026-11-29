"""Independent adversarial breaker tests for Phase 5 Stochastic GENERIC & FDT audits.

Intentionally injects FDT violations, unphysical structure factors, invalid batched states,
wrong-temperature Crooks work distributions, and invalid types/dtypes to ensure neither the
integrators nor the statistical auditors can ever silently false-pass broken physics.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

stoch_mod = pytest.importorskip("dgeneric.integrators.stochastic")
stoch_audit_mod = pytest.importorskip("dgeneric.verify.stochastic_audit")

from dgeneric.core import (  # noqa: E402
    ExplicitOnsagerOperator,
    GeneralizedGenericSystem,
    GenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.precision import PrecisionError  # noqa: E402

DelongDonevImplicitMidpoint = stoch_mod.DelongDonevImplicitMidpoint
StochasticGENERICIntegrator = stoch_mod.StochasticGENERICIntegrator
audit_fokker_planck_residual = stoch_audit_mod.audit_fokker_planck_residual
audit_jarzynski_crooks = stoch_audit_mod.audit_jarzynski_crooks
static_structure_factor = stoch_audit_mod.static_structure_factor


def test_fokker_planck_audit_rejects_broken_fdt_noise_factor() -> None:
    """Adversarial breaker: when B(z) = 2 B_true(z) so B B^T = 4 M != M, the actual
    stochastic GENERIC SDE simulates a 4x hotter bath and violates Fokker-Planck
    stationarity; audit_fokker_planck_residual MUST catch and reject this FDT violation!
    """
    pots = ThermodynamicPotentials(
        energy_fn=lambda _z, _p: jnp.float64(0.0),
        entropy_fn=lambda z, _p: -0.5 * z[0] ** 2 - 0.25 * z[0] ** 4,
    )
    sys_bad_fdt = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda z, _p: jnp.array([[1.0 + 0.5 * z[0] ** 2]], dtype=jnp.float64),
            noise_factor_fn=lambda z, _p: jnp.array(
                [[2.0 * jnp.sqrt(1.0 + 0.5 * z[0] ** 2)]], dtype=jnp.float64
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    probes = jnp.array([[0.3], [-0.7]], dtype=jnp.float64)
    fp = audit_fokker_planck_residual(sys_bad_fdt, probes, k_B=1.0)
    assert not fp.passed, (
        f"audit_fokker_planck_residual falsely passed broken FDT (B B^T = 4 M): "
        f"max_abs={fp.max_abs_residual:.3e}"
    )
    assert fp.max_abs_residual > 1e-1


def test_static_structure_factor_rejects_negative_or_violated_zero_exact_modes() -> None:
    """Adversarial breaker: static_structure_factor must reject negative s_exact values
    and must NEVER silently map s_exact=0.0 vs s_mean=200.0 to z=0.0, passed=True.
    """
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=5.0, scale=1.0, size=(200, 8)).astype(np.float64)

    # 1. Negative s_exact is unphysical and must raise ValueError
    with pytest.raises(ValueError):
        static_structure_factor(samples, s_exact=-np.ones((8,), dtype=np.float64))

    # 2. Exact zero mode with large empirical power (~200) must fail (z = inf, passed = False)
    s_ex = np.ones((8,), dtype=np.float64)
    s_ex[0] = 0.0
    sf = static_structure_factor(samples, s_exact=s_ex, exclude_zero_mode=False)
    assert not sf.passed, (
        f"static_structure_factor falsely passed s_exact[0]=0.0 vs s_mean[0]={sf.s_mean[0]:.2f} "
        f"with z[0]={sf.z_scores[0] if sf.z_scores is not None else None}"
    )


def test_integrate_ensemble_accepts_2d_numpy_and_rejects_negative_batched_z0() -> None:
    """Adversarial breaker: integrate_ensemble must accept a valid 2D float64 NumPy
    batch z0 and must validate positive_mask on batched z0 (never silently propagate
    negative concentrations!).
    """
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: z[0] + z[1],
        entropy_fn=lambda z, _p: -z[0] * (jnp.log(z[0]) - 1.0) - z[1] * (jnp.log(z[1]) - 1.0),
    )
    sys_pos = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda _z, _p: 0.1 * jnp.array([[1.0, -1.0], [-1.0, 1.0]], dtype=jnp.float64),
            noise_factor_fn=lambda _z, _p: jnp.sqrt(0.1)
            * jnp.array([[1.0], [-1.0]], dtype=jnp.float64),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(2, positive_mask=[True, True]),
    )
    integ = DelongDonevImplicitMidpoint(k_B=1e-4)
    ts = jnp.linspace(0.0, 0.1, 3, dtype=jnp.float64)

    # 1. Valid 2D float64 NumPy array batch must work seamlessly
    z0_np_batch = np.tile(np.array([1.0, 1.0], dtype=np.float64), (4, 1))
    res = integ.integrate_ensemble(sys_pos, z0_np_batch, ts, seed=1)
    assert res.z_final.shape == (4, 2)
    assert float(jnp.min(res.z_final)) > 0.0

    # 2. Negative entry in batched z0 on positive_mask system must be rejected immediately
    z0_neg_batch = jnp.array([[-1.0, 2.0], [1.0, 1.0]], dtype=jnp.float64)
    with pytest.raises(ValueError):
        integ.integrate_ensemble(sys_pos, z0_neg_batch, ts, seed=1)


def test_stochastic_validation_guards_and_crooks_wrong_temperature_rejection() -> None:
    """Verify strict float64 enforcement, invalid system/parameter rejection, and
    wrong-temperature / zero-overlap rejection in audit_jarzynski_crooks.
    """
    # 1. Negative k_B rejected
    with pytest.raises(ValueError):
        DelongDonevImplicitMidpoint(k_B=-0.1)

    # 2. GeneralizedGenericSystem rejected cleanly with TypeError
    gen_sys = GeneralizedGenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0), lambda z, _p: -0.5 * z[0] ** 2
        ),
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda _z, xi, _p: 0.5 * jnp.dot(xi, xi),
        state_space=StateSpace.vector(1),
    )
    with pytest.raises(TypeError):
        DelongDonevImplicitMidpoint(k_B=1.0).step(
            gen_sys, jnp.array([0.5], dtype=jnp.float64), 0.01, seed=0
        )

    # 3. float32 state rejected with PrecisionError
    sys_ok = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: jnp.float64(0.0), lambda z, _p: -0.5 * z[0] ** 2
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda _z, _p: jnp.array([[1.0]], dtype=jnp.float64),
            noise_factor_fn=lambda _z, _p: jnp.array([[1.0]], dtype=jnp.float64),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    with pytest.raises(PrecisionError):
        DelongDonevImplicitMidpoint(k_B=1.0).step(
            sys_ok, jnp.array([0.5], dtype=jnp.float32), 0.01, seed=0
        )

    # 4. Crooks data generated at beta_true=2.0 audited at wrong beta=1.0 must fail
    rng = np.random.default_rng(42)
    df_true = 0.5
    mu_diss = 0.4
    sigma = float(np.sqrt(2.0 * mu_diss / 2.0))
    wf = rng.normal(df_true + mu_diss, sigma, size=8000).astype(np.float64)
    wr = rng.normal(-df_true + mu_diss, sigma, size=8000).astype(np.float64)
    jc_wrong = audit_jarzynski_crooks(
        wf, beta=1.0, work_reverse=wr, delta_f_exact=df_true, n_bootstrap=200, seed=0
    )
    assert not jc_wrong.passed

    # 5. Zero-overlap work distributions with delta_f_exact=None must fail consistency
    wf_no = rng.normal(10.0, 0.1, size=500).astype(np.float64)
    wr_no = rng.normal(10.0, 0.1, size=500).astype(np.float64)
    jc_no = audit_jarzynski_crooks(
        wf_no, beta=1.0, work_reverse=wr_no, delta_f_exact=None, n_bootstrap=200, seed=0
    )
    assert not jc_no.passed
    assert jc_no.n_overlap_bins == 0
