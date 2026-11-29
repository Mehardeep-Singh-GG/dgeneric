"""Baseline comparisons for Phase 5 Stochastic GENERIC & Discrete-FDT integrators.

Contrasts Delong-Donev discrete-FDT integrators directly against standard Euler-Maruyama:
- Large-dt Ornstein-Uhlenbeck (dt = 0.5, N_ens = 20,000): DelongDonevImplicitMidpoint
  achieves exact discrete FDT variance (1.000), DelongDonevExplicitMidpoint matches exact
  O(dt^3) theory (+2.56%), whereas Euler-Maruyama suffers a massive +33.3% FDT violation
- Stiff 1D periodic DEC fluctuating diffusion at diffusive CFL = 4.0:
  DelongDonevImplicitMidpoint preserves discrete S(k) within 3-sigma and pathwise mass
  <1e-14, whereas explicit Euler-Maruyama explodes immediately.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

stoch_mod = pytest.importorskip("dgeneric.integrators.stochastic")
stoch_audit_mod = pytest.importorskip("dgeneric.verify.stochastic_audit")

from dgeneric.core import (  # noqa: E402
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    GenericSystem,
    OnsagerChannel,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.dec import StaggeredDECComplex  # noqa: E402

StochasticGENERICIntegrator = stoch_mod.StochasticGENERICIntegrator
DelongDonevImplicitMidpoint = stoch_mod.DelongDonevImplicitMidpoint
DelongDonevExplicitMidpoint = stoch_mod.DelongDonevExplicitMidpoint
static_structure_factor = stoch_audit_mod.static_structure_factor


def test_ou_large_dt_fdt_variance_implicit_midpoint_vs_explicit_midpoint_vs_euler_maruyama() -> (
    None
):
    """At dt=0.5 (alpha = lambda * dt = 0.5, N_ens = 20,000):
    - DelongDonevImplicitMidpoint: exact equilibrium variance C_eq = 1.0000 (|z| < 3)
    - DelongDonevExplicitMidpoint: exact O(dt^3) analytical variance 1.25 / (1.25 - 0.5^3/4)
    - Euler-Maruyama: exact O(dt) FDT violation 1 / (1 - 0.5/2) = 1.3333 (>20 sigma bias!).
    """
    sys_ou = GenericSystem(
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
    dt = 0.5
    ts = jnp.arange(0, 61, dtype=jnp.float64) * dt
    z0 = jnp.array([0.0], dtype=jnp.float64)
    n_ens = 20000

    # 1. Implicit midpoint: exact discrete FDT
    ens_imp = DelongDonevImplicitMidpoint(k_B=1.0).integrate_ensemble(
        sys_ou, z0, ts, n_ens=n_ens, seed=77
    )
    var_imp = float(np.var(np.asarray(ens_imp.z_final[:, 0]), ddof=1))
    se_eq = float(np.sqrt(2.0 / n_ens))
    assert abs(var_imp - 1.0) / se_eq < 3.0

    # 2. Delong-Donev two-noise explicit midpoint: matches exact O(dt^3) analytical factor
    ens_exp = DelongDonevExplicitMidpoint(k_B=1.0).integrate_ensemble(
        sys_ou, z0, ts, n_ens=n_ens, seed=77
    )
    var_exp = float(np.var(np.asarray(ens_exp.z_final[:, 0]), ddof=1))
    theory_exp = (2.0 - 2.0 * dt + dt**2) / (2.0 - 2.0 * dt + dt**2 - 0.25 * dt**3)
    assert abs(var_exp - theory_exp) / (theory_exp * se_eq) < 3.0

    # 3. Naive Euler-Maruyama: severe O(dt) FDT violation (+33.3%)
    ens_em = StochasticGENERICIntegrator(method="euler_maruyama", k_B=1.0).integrate_ensemble(
        sys_ou, z0, ts, n_ens=n_ens, seed=77
    )
    var_em = float(np.var(np.asarray(ens_em.z_final[:, 0]), ddof=1))
    theory_em = 1.0 / (1.0 - 0.5 * dt)
    assert abs(var_em - theory_em) / (theory_em * se_eq) < 3.0
    assert abs(var_em - 1.0) / se_eq > 20.0


def test_stiff_cfl_fluctuating_dec_diffusion_implicit_midpoint_vs_euler_maruyama() -> None:
    """At diffusive CFL = D * dt / dx^2 = 4.0 on a 1D periodic DEC grid (Nx=16):
    DelongDonevImplicitMidpoint reproduces exact discrete S(k) = k_B across all wavevectors
    within 3-sigma MC bands with pathwise mass conservation < 1e-14, whereas Euler-Maruyama
    at the exact same CFL = 4.0 diverges catastrophically.
    """
    nx = 16
    dx = 0.25
    diff_d = 1.0
    dt = 0.25  # CFL = D * dt / dx^2 = 1.0 * 0.25 / 0.0625 = 4.0 > 0.5!
    k_b = 0.5

    dec = StaggeredDECComplex(shape=(nx,), spacing=(dx,), bc="periodic")
    ch = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.d0(v) / (dx**1.5),
        apply_gamma_fn=lambda _z, q, _p: diff_d * q,
        apply_gamma_sqrt_fn=lambda _z, w, _p: jnp.sqrt(diff_d) * w,
    )
    sys_diff = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: jnp.sum(z) * dx,
            entropy_fn=lambda z, _p: -0.5 * jnp.sum(z * z) * dx,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=StateSpace.vector(nx),
    )

    ts = jnp.arange(0, 61, dtype=jnp.float64) * dt
    z0 = jnp.zeros((nx,), dtype=jnp.float64)

    ens_imp = DelongDonevImplicitMidpoint(k_B=k_b).integrate_ensemble(
        sys_diff, z0, ts, n_ens=3000, seed=555
    )
    assert float(jnp.max(ens_imp.max_energy_drift)) < 1e-13
    assert float(jnp.max(ens_imp.max_noise_energy_leak)) < 1e-14
    sf = static_structure_factor(
        ens_imp.z_final,
        spacing=dx,
        s_exact=np.full((nx,), k_b, dtype=np.float64),
        exclude_zero_mode=True,
        z_threshold=3.0,
    )
    sf.raise_if_failed()
    assert sf.chi2_pvalue is not None and sf.chi2_pvalue > 0.01

    # Contrast with explicit Euler-Maruyama at identical CFL=4.0: explodes immediately
    tr_em = StochasticGENERICIntegrator(method="euler_maruyama", k_B=k_b).integrate(
        sys_diff, z0, ts, seed=555
    )
    em_exploded = bool(
        not bool(jnp.all(jnp.isfinite(tr_em.zs))) or float(jnp.max(jnp.abs(tr_em.zs))) > 1e6
    )
    assert em_exploded, "Expected Euler-Maruyama to explode at diffusive CFL=4.0"
