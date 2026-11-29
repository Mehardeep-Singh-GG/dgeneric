"""Baseline comparisons for Phase 4B DEC continuum multiphysics PDEs.

Contrasts structure-preserving dGENERIC DiscreteGradientIntegrator directly against
classical explicit RK4 on identical 1D Compressible Navier-Stokes and 2D Resistive MHD
discretizations at large time steps, confirming orders-of-magnitude tighter energy
conservation, exact entropy monotonicity, and exact topological ||div_h B||_inf < 1e-15.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

fluids_mod = pytest.importorskip("dgeneric.dec.fluids")
mhd_mod = pytest.importorskip("dgeneric.dec.mhd")

from dgeneric.dec import StaggeredDECComplex  # noqa: E402
from dgeneric.integrators import DiscreteGradientIntegrator  # noqa: E402
from dgeneric.verify.auditor import audit_trajectory  # noqa: E402

CompressibleNavierStokes = fluids_mod.CompressibleNavierStokes
ResistiveMHD2D = mhd_mod.ResistiveMHD2D


def test_compressible_ns_large_dt_dg_vs_explicit_rk4_baseline() -> None:
    """On 1D periodic CompressibleNavierStokes at large dt=0.25:
    DiscreteGradientIntegrator preserves total energy to <1e-13, mass Casimir <1e-13,
    and dS >= 0 (passing audit_trajectory), while classical RK4 accumulates >1e-6 energy drift.
    """
    dec = StaggeredDECComplex((12,), (2.0 * np.pi / 12.0,), bc="periodic")
    ns = CompressibleNavierStokes(dec, gamma=1.4, cv=2.5, mu=0.05, zeta=0.01, kappa=0.04)
    sys_ns = ns.compile_generic(stochastic=False)
    (x,) = dec.coords0()
    z0 = ns.initial_state(1.0 + 0.2 * jnp.sin(x), 0.3 * jnp.cos(x), 1.0 + 0.15 * jnp.cos(x))
    dt = 0.25
    ts = jnp.arange(0, 11, dtype=jnp.float64) * dt

    traj_dg = DiscreteGradientIntegrator().integrate(sys_ns, z0, ts)
    rep_dg = audit_trajectory(sys_ns, traj_dg)
    rep_dg.raise_if_failed()
    dg_e_rel = float(rep_dg.metrics["energy_drift_max_rel"])
    assert dg_e_rel < 1e-13
    assert float(rep_dg.metrics["casimir_drift_max_rel"]) < 1e-13
    assert float(rep_dg.metrics["delta_s_min_rel"]) >= -1e-14

    rhs_jit = jax.jit(lambda z: sys_ns.rhs(z, None))
    e_jit = jax.jit(lambda z: sys_ns.potentials.energy(z, None))
    z_rk = np.asarray(z0, dtype=np.float64)
    e0 = float(e_jit(z0))
    rk4_e_rel = 0.0
    for _ in range(10):
        k1 = np.asarray(rhs_jit(jnp.asarray(z_rk)), dtype=np.float64)
        k2 = np.asarray(rhs_jit(jnp.asarray(z_rk + 0.5 * dt * k1)), dtype=np.float64)
        k3 = np.asarray(rhs_jit(jnp.asarray(z_rk + 0.5 * dt * k2)), dtype=np.float64)
        k4 = np.asarray(rhs_jit(jnp.asarray(z_rk + dt * k3)), dtype=np.float64)
        z_rk = z_rk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        rk4_e_rel = max(rk4_e_rel, abs(float(e_jit(jnp.asarray(z_rk))) - e0) / abs(e0))

    assert rk4_e_rel > 1e-6
    assert dg_e_rel < 1e-8 * rk4_e_rel


def test_resistive_mhd2d_dg_vs_explicit_rk4_energy_and_div_b_baseline() -> None:
    """On 2D periodic ResistiveMHD2D at large dt=0.2:
    DiscreteGradientIntegrator preserves total energy to <1e-13, exact topological
    ||div_h B||_inf < 1e-15, and Ohmic heating (E_mag down, E_int & S up), while explicit
    RK4 at the same dt accumulates orders-of-magnitude larger energy drift.
    """
    dec = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    mhd = ResistiveMHD2D(dec, gamma=5.0 / 3.0, cv=1.5, mu0=1.0, eta=0.15, mu=0.05, kappa=0.02)
    sys_mhd = mhd.compile_generic(stochastic=False)
    x, y = dec.coords0()
    X, Y = jnp.meshgrid(x, y, indexing="ij")
    az0 = 0.25 * jnp.sin(np.pi * X) * jnp.cos(np.pi * Y)
    z0 = mhd.initial_state(
        1.0 + 0.1 * jnp.cos(np.pi * X),
        (0.2 * jnp.sin(np.pi * Y), -0.15 * jnp.cos(np.pi * X)),
        jnp.ones((4, 4)),
        vector_potential=az0,
    )
    dt = 0.2
    ts = jnp.arange(0, 9, dtype=jnp.float64) * dt

    traj_dg = DiscreteGradientIntegrator().integrate(sys_mhd, z0, ts)
    rep_dg = audit_trajectory(sys_mhd, traj_dg)
    rep_dg.raise_if_failed()
    dg_e_rel = float(rep_dg.metrics["energy_drift_max_rel"])
    assert dg_e_rel < 1e-13
    assert float(jnp.max(jnp.abs(jax.vmap(mhd.div_b)(traj_dg.zs)))) < 1e-15

    # Verify Ohmic heating: magnetic energy decreases while internal energy increases
    ec0 = mhd.energy_components(traj_dg.zs[0])
    ec1 = mhd.energy_components(traj_dg.zs[-1])
    assert float(ec1["magnetic"]) < float(ec0["magnetic"])
    assert float(ec1["internal"]) > float(ec0["internal"])

    # Contrast with explicit RK4 at same dt=0.2
    rhs_jit = jax.jit(lambda z: sys_mhd.rhs(z, None))
    e_jit = jax.jit(lambda z: sys_mhd.potentials.energy(z, None))
    z_rk = np.asarray(z0, dtype=np.float64)
    e0 = float(e_jit(z0))
    rk4_e_rel = 0.0
    for _ in range(8):
        k1 = np.asarray(rhs_jit(jnp.asarray(z_rk)), dtype=np.float64)
        k2 = np.asarray(rhs_jit(jnp.asarray(z_rk + 0.5 * dt * k1)), dtype=np.float64)
        k3 = np.asarray(rhs_jit(jnp.asarray(z_rk + 0.5 * dt * k2)), dtype=np.float64)
        k4 = np.asarray(rhs_jit(jnp.asarray(z_rk + dt * k3)), dtype=np.float64)
        z_rk = z_rk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(z_rk)):
            rk4_e_rel = float("inf")
            break
        rk4_e_rel = max(rk4_e_rel, abs(float(e_jit(jnp.asarray(z_rk))) - e0) / abs(e0))

    assert rk4_e_rel > 1e-5
    assert dg_e_rel < 1e-7 * rk4_e_rel
