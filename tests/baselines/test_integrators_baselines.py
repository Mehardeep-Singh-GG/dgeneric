"""Baseline comparisons and cross-phase dynamic integration benchmarks for Phase 2.

Contrasts structure-preserving dGENERIC integrators directly against standard explicit
ODE solvers (classical RK4 and SciPy RK45) on identical systems and step sizes, and
runs end-to-end dynamic rollouts of Phase 3 chemistry & electrochemistry systems:
- Rigid body (SO(3) Lie-Poisson + FourBracketOnsager) at large dt: DG vs RK4 & SciPy RK45
- Gas-piston thermo-mechanical oscillator at large dt: DG vs RK4 & SciPy RK45
- Phase 3 adiabatic exothermic ReactionNetwork (generic & Mielke cosh generalized)
- Phase 3 stiff Robertson-type 3-species reversible network via PositivityLogIntegrator
  contrasted against explicit RK4 positivity/stability failure
- Phase 3 ButlerVolmerElectrode (double-layer capacitive + port faradaic rollout)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array
from scipy.integrate import solve_ivp  # type: ignore[import-untyped]

integ_mod = pytest.importorskip("dgeneric.integrators")
from dgeneric.chemistry import (  # noqa: E402
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.core import (  # noqa: E402
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    GenericSystem,
    GonzalezDiscreteGradient,
    LiePoissonOperator,
    StateSpace,
    ThermodynamicPotentials,
)
from dgeneric.verify.auditor import audit_trajectory  # noqa: E402

DiscreteGradientIntegrator = integ_mod.DiscreteGradientIntegrator
PositivityLogIntegrator = integ_mod.PositivityLogIntegrator


def _rk4_rollout(
    rhs_fn: Callable[
        [np.ndarray[Any, np.dtype[np.float64]]], np.ndarray[Any, np.dtype[np.float64]]
    ],
    z0: np.ndarray[Any, np.dtype[np.float64]],
    ts: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Independent classical 4th-order Runge-Kutta baseline in float64."""
    zs = np.empty((ts.shape[0], z0.shape[0]), dtype=np.float64)
    zs[0] = z0
    for i in range(ts.shape[0] - 1):
        dt = float(ts[i + 1] - ts[i])
        z = zs[i]
        k1 = rhs_fn(z)
        k2 = rhs_fn(z + 0.5 * dt * k1)
        k3 = rhs_fn(z + 0.5 * dt * k2)
        k4 = rhs_fn(z + dt * k3)
        zs[i + 1] = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return zs


def test_rigid_body_large_dt_dg_vs_rk4_and_scipy_rk45() -> None:
    """At large dt=0.5 on SO(3) rigid body with FourBracketOnsager dissipation,
    DiscreteGradientIntegrator preserves energy to <1e-13 and dS >= 0, while classical
    RK4 and SciPy RK45 exhibit large secular energy drift on the exact same system.
    """
    inv_i = jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * z * z),
        entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
    )
    sys_rb = GenericSystem(
        potentials=pots,
        poisson=LiePoissonOperator.so3(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: jnp.array(
                [[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]], dtype=jnp.float64
            ),
            noise_dim=2,
        ),
        state_space=StateSpace.vector(3),
    )

    z0 = jnp.array([1.6, -0.9, 1.1], dtype=jnp.float64)
    dt = 0.5
    ts = jnp.arange(0, 41, dtype=jnp.float64) * dt

    # 1. dGENERIC DiscreteGradientIntegrator
    dg = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient())
    traj_dg = dg.integrate(sys_rb, z0, ts)
    rep_dg = audit_trajectory(sys_rb, traj_dg)
    rep_dg.raise_if_failed()
    dg_e_rel = float(rep_dg.metrics["energy_drift_max_rel"])
    assert dg_e_rel < 1e-13
    assert float(rep_dg.metrics["delta_s_min"]) >= -1e-15

    # Continuous-time RHS shared identically with RK4 and SciPy RK45
    rhs_jit = jax.jit(lambda z: sys_rb.rhs(z, None))

    def rhs_np(
        z_arr: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.asarray(rhs_jit(jnp.asarray(z_arr, dtype=jnp.float64)), dtype=np.float64)

    e0 = float(pots.energy(z0, None))
    e_fn_np = lambda zs: 0.5 * np.sum(np.asarray(inv_i) * zs * zs, axis=-1)  # noqa: E731

    # 2. Fixed-step RK4 at the exact same dt=0.5
    ts_np = np.asarray(ts, dtype=np.float64)
    z0_np = np.asarray(z0, dtype=np.float64)
    zs_rk4 = _rk4_rollout(rhs_np, z0_np, ts_np)
    rk4_e_rel = float(np.max(np.abs(e_fn_np(zs_rk4) - e0)) / abs(e0))

    # 3. SciPy adaptive RK45 with coarse tolerance matching large-step rollout budget
    sol_rk45 = solve_ivp(
        lambda _t, y: rhs_np(y),
        (float(ts_np[0]), float(ts_np[-1])),
        z0_np,
        method="RK45",
        t_eval=ts_np,
        rtol=1e-2,
        atol=1e-4,
    )
    assert sol_rk45.success
    rk45_e_rel = float(np.max(np.abs(e_fn_np(sol_rk45.y.T) - e0)) / abs(e0))

    # DG improves energy conservation by > 9 orders of magnitude over both explicit baselines
    assert rk4_e_rel > 1e-3, f"Expected large RK4 energy drift at dt=0.5, got {rk4_e_rel}"
    assert rk45_e_rel > 1e-4, f"Expected measurable RK45 energy drift, got {rk45_e_rel}"
    assert dg_e_rel < 1e-9 * min(rk4_e_rel, rk45_e_rel)


def test_piston_thermo_mechanical_large_dt_dg_vs_rk4_and_scipy_rk45() -> None:
    """Closed adiabatic gas-piston system z = (V, p, S) with ideal monatomic gas energy
    E = p^2/(2m) + c_v * (V / V0)^(-2/3) * exp((S - S0)/c_v) + 0.5*k*(V - 1.5)^2,
    reversible PV work, and viscous piston damping: Gonzalez DG conserves exact non-polynomial
    total energy to <1e-13 at large dt=0.45 while RK4 & SciPy RK45 accumulate large drift.
    """
    m_piston = 1.0
    cv = 1.5
    v0 = 1.0
    s0 = 1.0
    k_wall = 1.2
    gamma = 0.25

    def e_confined(z: Array, _p: Any) -> Array:
        vol, mom, ent = z[0], z[1], z[2]
        u_gas = cv * (vol / v0) ** (-2.0 / 3.0) * jnp.exp((ent - s0) / cv)
        return 0.5 * mom * mom / m_piston + u_gas + 0.5 * k_wall * (vol - 1.5) ** 2

    def s_fn(z: Array, _p: Any) -> Array:
        return z[2]

    # Canonical symplectic (V, p) pair: dV/dt = p/m, dp/dt = -dE/dV = P_gas - k*(V - 1.5)
    l_mat = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)

    def m_confined(z: Array, _p: Any) -> Array:
        ge = jax.grad(lambda zz: e_confined(zz, None))(z)
        # Rank-1 viscous friction: c = [0, T, -p/m] / T => c . g_E == 0
        c = jnp.array([0.0, ge[2], -ge[1]], dtype=jnp.float64) / ge[2]
        return gamma * jnp.outer(c, c)

    def b_confined(z: Array, _p: Any) -> Array:
        ge = jax.grad(lambda zz: e_confined(zz, None))(z)
        c = jnp.array([0.0, ge[2], -ge[1]], dtype=jnp.float64) / ge[2]
        return (jnp.sqrt(gamma) * c)[:, None]

    sys_piston = GenericSystem(
        potentials=ThermodynamicPotentials(e_confined, s_fn),
        poisson=ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
        onsager=ExplicitOnsagerOperator(m_confined, noise_factor_fn=b_confined, noise_dim=1),
        state_space=StateSpace.vector(3),
    )

    z0 = jnp.array([0.9, 1.4, 1.0], dtype=jnp.float64)
    dt = 0.45
    ts = jnp.arange(0, 31, dtype=jnp.float64) * dt

    # Gonzalez discrete gradient is exact for arbitrary non-polynomial E(V, p, S)
    dg = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient())
    traj_dg = dg.integrate(sys_piston, z0, ts)
    rep_dg = audit_trajectory(sys_piston, traj_dg)
    rep_dg.raise_if_failed()
    dg_e_rel = float(rep_dg.metrics["energy_drift_max_rel"])
    assert dg_e_rel < 1e-13
    assert float(rep_dg.metrics["delta_s_min"]) >= -1e-15
    assert float(jnp.min(traj_dg.zs[:, 0])) > 0.0

    rhs_jit = jax.jit(lambda z: sys_piston.rhs(z, None))
    e_jit = jax.jit(lambda z: e_confined(z, None))

    def rhs_np(
        z_arr: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.asarray(rhs_jit(jnp.asarray(z_arr, dtype=jnp.float64)), dtype=np.float64)

    e0 = float(e_jit(z0))
    ts_np = np.asarray(ts, dtype=np.float64)
    z0_np = np.asarray(z0, dtype=np.float64)

    zs_rk4 = _rk4_rollout(rhs_np, z0_np, ts_np)
    rk4_es = np.array([float(e_jit(jnp.asarray(z))) for z in zs_rk4], dtype=np.float64)
    rk4_e_rel = float(np.max(np.abs(rk4_es - e0)) / abs(e0))

    sol_rk45 = solve_ivp(
        lambda _t, y: rhs_np(y),
        (float(ts_np[0]), float(ts_np[-1])),
        z0_np,
        method="RK45",
        t_eval=ts_np,
        rtol=1e-2,
        atol=1e-4,
    )
    assert sol_rk45.success
    rk45_es = np.array([float(e_jit(jnp.asarray(z))) for z in sol_rk45.y.T], dtype=np.float64)
    rk45_e_rel = float(np.max(np.abs(rk45_es - e0)) / abs(e0))

    assert rk4_e_rel > 1e-3, f"Expected substantial RK4 energy drift, got {rk4_e_rel}"
    assert rk45_e_rel > 1e-4, f"Expected measurable RK45 energy drift, got {rk45_e_rel}"
    assert dg_e_rel < 1e-9 * min(rk4_e_rel, rk45_e_rel)


@pytest.mark.parametrize("formulation", ["generic", "generalized"])
def test_phase3_adiabatic_exothermic_reaction_network_dynamic_rollout(formulation: str) -> None:
    """End-to-end dynamic rollout of adiabatic exothermic A + B <-> C ReactionNetwork
    with RegularSolutionThermo: temperature increases strictly as exothermic product forms,
    total internal energy and element counts are conserved to machine precision, and entropy
    strictly increases.
    """
    # Strongly exothermic A + B -> C: u0_C - (u0_A + u0_B) = -28,000 J/mol
    thermo = RegularSolutionThermo(
        u0=[15000.0, 12000.0, -1000.0],
        s0=[120.0, 130.0, 210.0],
        cv=[28.0, 30.0, 48.0],
        omega=[
            [0.0, 800.0, 400.0],
            [800.0, 0.0, 600.0],
            [400.0, 600.0, 0.0],
        ],
        interaction_type="mole_fraction",
    )
    net = ReactionNetwork.from_equations(
        ["A + B <-> C"],
        species=["A", "B", "C"],
        thermo=thermo,
        arrhenius_forward=([50.0], [4500.0]),
    )
    sys_exo = (
        net.compile_generic(state_var="u")
        if formulation == "generic"
        else net.compile_generalized(state_var="u")
    )

    c0 = jnp.array([1.2, 0.9, 0.02], dtype=jnp.float64)
    t0 = jnp.float64(320.0)
    u0 = thermo.internal_energy(c0, t0)
    z0 = sys_exo.state_space.flatten({"c": c0, "u": u0})
    ts = jnp.linspace(0.0, 1.5, 31, dtype=jnp.float64)

    integ = PositivityLogIntegrator(dg=GonzalezDiscreteGradient(), max_substeps=16)
    traj = integ.integrate(sys_exo, z0, ts)
    rep = audit_trajectory(sys_exo, traj)
    rep.raise_if_failed()

    # Exothermic reaction converts A, B -> C and heats the adiabatic mixture substantially
    # Independent thermodynamic temperature T = (dS / du)^{-1}
    temps = jax.vmap(lambda z: 1.0 / sys_exo.potentials.grad_entropy(z, None)[3])(traj.zs)
    assert float(temps[-1]) > float(temps[0]) + 50.0
    assert float(traj.zs[-1, 2]) > float(traj.zs[0, 2]) + 0.15
    assert float(jnp.min(traj.zs[:, :3])) > 0.0
    assert float(rep.metrics["energy_drift_max_rel"]) < 1e-13
    assert float(rep.metrics["casimir_drift_max_rel"]) < 1e-13
    assert float(rep.metrics["delta_s_min_rel"]) >= -1e-14


def test_phase3_stiff_robertson_type_network_positivity_log_vs_explicit_rk4() -> None:
    """Stiff 3-species reversible Robertson-type network (rate ratios spanning 10^6,
    initial trace species 1e-7 mol) integrated dynamically with PositivityLogIntegrator
    stays strictly positive and passes audit_trajectory, whereas explicit RK4 at the same
    macro step size explodes / goes negative immediately.
    """
    thermo = IdealMixtureThermo(
        u0=[0.0, 0.0, 0.0],
        s0=[120.0, 120.0, 120.0],
        cv=[25.0, 25.0, 25.0],
    )
    # Reversible Robertson-inspired chain:
    # R1: A <-> B        (slow: k_f = 0.04)
    # R2: 2 B <-> B + C  (very fast autocatalytic sink: k_f = 3e4)
    # R3: B + C <-> A + C (fast catalyzed recycle: k_f = 1e3)
    net = ReactionNetwork.from_equations(
        ["A <-> B", "2 B <-> B + C", "B + C <-> A + C"],
        species=["A", "B", "C"],
        thermo=thermo,
        k_forward=[0.04, 3.0e4, 1.0e3],
    )
    sys_rob = net.compile_generic(state_var="u")

    c0 = jnp.array([1.0, 1.0e-7, 1.0e-7], dtype=jnp.float64)
    u0 = thermo.internal_energy(c0, jnp.float64(300.0))
    z0 = sys_rob.state_space.flatten({"c": c0, "u": u0})
    ts = jnp.linspace(0.0, 0.5, 21, dtype=jnp.float64)  # macro dt = 0.025 (stiff!)

    integ = PositivityLogIntegrator(
        dg=GonzalezDiscreteGradient(),
        max_substeps=64,
        newton_tol=1e-12,
    )
    traj = integ.integrate(sys_rob, z0, ts)
    rep = audit_trajectory(sys_rob, traj)
    rep.raise_if_failed()

    assert float(jnp.min(traj.zs[:, :3])) > 0.0
    assert float(rep.metrics["energy_drift_max_rel"]) < 1e-13
    assert float(rep.metrics["casimir_drift_max_rel"]) < 1e-13
    assert float(rep.metrics["delta_s_min_rel"]) >= -1e-14
    # Verify genuine chemical progress occurred (B and C grew orders of magnitude above 1e-7)
    assert float(traj.zs[-1, 2]) > 1.0e-3

    # Contrast with explicit RK4 on the exact same macro grid: goes negative or NaN
    rhs_jit = jax.jit(lambda z: sys_rob.rhs(z, None))

    def rhs_np(
        z_arr: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.asarray(rhs_jit(jnp.asarray(z_arr, dtype=jnp.float64)), dtype=np.float64)

    zs_rk4 = _rk4_rollout(
        rhs_np,
        np.asarray(z0, dtype=np.float64),
        np.asarray(ts, dtype=np.float64),
    )
    rk4_invalid = bool(np.any(~np.isfinite(zs_rk4[:, :3])) or np.min(zs_rk4[:, :3]) <= 0.0)
    assert rk4_invalid, "Expected explicit RK4 to lose positivity or blow up on stiff Robertson step"


def test_phase3_butler_volmer_electrode_dynamic_rollout() -> None:
    """End-to-end dynamic rollout of ButlerVolmerElectrode (double-layer capacitive
    PortGenericSystem with asymmetric alpha=0.35 and non-zero equilibrium offset v_offset=0.25)
    under time-varying applied external current: exact port energy balance, sigma_int >= 0,
    and strict Faraday stoichiometry linking redox concentrations.
    """
    th_bv = IdealMixtureThermo(u0=[2000.0, -4000.0], s0=[100.0, 125.0], cv=[25.0, 28.0])
    elec = ButlerVolmerElectrode(
        thermo=th_bv,
        stoich=[-1.0, 1.0],
        exchange_current_density=1.2,
        alpha=0.35,
        v_offset=0.25,
    )
    cap = 0.5
    sys_dl = elec.to_double_layer_system(capacitance=cap)

    cb = jnp.array([0.85, 1.15], dtype=jnp.float64)
    tb = jnp.float64(310.0)
    veq = float(elec.equilibrium_potential(cb, tb))
    z0 = sys_dl.state_space.flatten(
        {
            "c": cb,
            "u": th_bv.internal_energy(cb, tb),
            "q": jnp.float64(cap * (veq + 0.06)),
        }
    )
    ts = jnp.linspace(0.0, 0.5, 21, dtype=jnp.float64)
    u_fn = lambda t: {"I_ext": 0.12 * jnp.sin(1.7 * t) + 0.04, "Q_ext": jnp.float64(1.5)}  # noqa: E731

    integ = PositivityLogIntegrator(dg=GonzalezDiscreteGradient(), max_substeps=16)
    traj = integ.integrate(sys_dl, z0, ts, u_ext_fn=u_fn)
    rep = audit_trajectory(sys_dl, traj)
    rep.raise_if_failed()

    assert float(jnp.min(traj.zs[:, :2])) > 0.0
    assert float(rep.metrics["port_energy_balance_max_rel"]) < 1e-13
    assert float(rep.metrics["sigma_int_step_min"]) >= -1e-15
    # Verify total redox species c_O + c_R is exactly conserved (Casimir invariant)
    tot_redox = traj.zs[:, 0] + traj.zs[:, 1]
    redox_drift = float(jnp.max(np.abs(np.asarray(tot_redox - tot_redox[0]))))
    assert redox_drift < 1e-14
