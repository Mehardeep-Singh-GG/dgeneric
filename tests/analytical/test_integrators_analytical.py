"""Independent analytical ground-truth tests for Phase 2 integrators & IFT adjoints.

Verifies:
- Closed & open Port-GENERIC rollouts across dt in {1e-3, 1.0} audited by independent audit_trajectory
- Real Phase 3B RegularSolutionThermo ReactionNetwork (generic & Mielke cosh generalized) +
  ButlerVolmerElectrode double-layer rollouts under DiscreteGradientIntegrator & PositivityLogIntegrator
- Exact symplecticity det(DF_qp) == 1.0 and O(dt^4) vs O(dt^2) shadow Hamiltonian conservation
  for Shang-Ottinger Strang RIS with modified_energy_correction
- Exact Lotka-Volterra log-pullback canonical symplectic Jacobi preservation and unconditional positivity
- Exact IFT custom_vjp gradients (dense, adaptive substepping m > 1, matrix-free N=260 DEC GMRES,
  and Equinox eqx.filter_grad) against 4th-order Richardson / central finite differences (< 1e-10).
"""

from __future__ import annotations

import math
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

integ_mod = pytest.importorskip("dgeneric.integrators")
from dgeneric.chemistry import (  # noqa: E402
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.core import (  # noqa: E402
    AVFDiscreteGradient,
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    GenericSystem,
    GonzalezDiscreteGradient,
    LiePoissonOperator,
    OnsagerChannel,
    PortGenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroOnsagerOperator,
    ZeroPoissonOperator,
)
from dgeneric.dec import StaggeredDECComplex  # noqa: E402
from dgeneric.verify.auditor import audit_system, audit_trajectory  # noqa: E402

DiscreteGradientIntegrator = integ_mod.DiscreteGradientIntegrator
ReversibleIrreversibleSplitting = integ_mod.ReversibleIrreversibleSplitting
PositivityLogIntegrator = integ_mod.PositivityLogIntegrator
pullback_system_to_log_coords = integ_mod.pullback_system_to_log_coords


def _build_damped_anharmonic_oscillator(
    k_default: float = 1.5,
    gamma_default: float = 0.4,
    *,
    with_port: bool = False,
) -> Any:
    """3D anharmonic oscillator + thermal bath: E = 0.5 p^2 + 0.5 k q^2 + 0.25 q^4 + exp(s), S = s."""

    def e_fn(z: Array, p: Any) -> Array:
        k = k_default if p is None else p["k"]
        return 0.5 * z[1] ** 2 + 0.5 * k * z[0] ** 2 + 0.25 * z[0] ** 4 + jnp.exp(z[2])

    def s_fn(z: Array, _p: Any) -> Array:
        return z[2]

    l_mat = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)

    def m_mat(z: Array, p: Any) -> Array:
        gam = gamma_default if p is None else p["gamma"]
        ge = jax.grad(lambda zz: e_fn(zz, p))(z)
        c = jnp.array([0.0, ge[2], -ge[1]], dtype=jnp.float64) / ge[2]
        return gam * jnp.outer(c, c)

    def b_fac(z: Array, p: Any) -> Array:
        gam = gamma_default if p is None else p["gamma"]
        ge = jax.grad(lambda zz: e_fn(zz, p))(z)
        c = jnp.array([0.0, ge[2], -ge[1]], dtype=jnp.float64) / ge[2]
        return (jnp.sqrt(gam) * c)[:, None]

    base = GenericSystem(
        potentials=ThermodynamicPotentials(e_fn, s_fn),
        poisson=ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
        onsager=ExplicitOnsagerOperator(m_mat, noise_factor_fn=b_fac, noise_dim=1),
        state_space=StateSpace.vector(3),
    )
    if not with_port:
        return base

    return PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.array([0.0, u["F"], u["Q"]], dtype=jnp.float64),
        port_power_fn=lambda z, u, _p: z[1] * u["F"] + jnp.exp(z[2]) * u["Q"],
        port_entropy_flux_fn=lambda _z, u, _p: u["Q"],
    )


def _richardson_fd(fn: Any, x: float, h: float = 1e-4) -> float:
    """Independent 4th-order Richardson-extrapolated central difference (O(h^4) ~ 1e-15)."""
    d1 = (float(fn(x + h)) - float(fn(x - h))) / (2.0 * h)
    d2 = (float(fn(x + 0.5 * h)) - float(fn(x - 0.5 * h))) / h
    return (4.0 * d2 - d1) / 3.0


@pytest.mark.parametrize("dt", [1e-3, 1.0])
def test_closed_rigid_body_and_open_port_oscillator_pass_audit_trajectory(dt: float) -> None:
    """Benchmark #3 & #4 from MATH_SPEC.md: closed SO(3) rigid body and open Port-GENERIC
    oscillator across dt in {1e-3, 1.0} audited independently by audit_trajectory.
    """
    inv_i = jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64)
    pots_rb = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * z * z),
        entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
    )
    sys_rb = GenericSystem(
        potentials=pots_rb,
        poisson=LiePoissonOperator.so3(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: jnp.array(
                [[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]], dtype=jnp.float64
            ),
            noise_dim=2,
        ),
        state_space=StateSpace.vector(3),
    )
    dg = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient())
    ts = jnp.arange(0, 51, dtype=jnp.float64) * dt
    traj_rb = dg.integrate(sys_rb, jnp.array([1.2, -0.7, 0.9], dtype=jnp.float64), ts)
    rep_rb = audit_trajectory(sys_rb, traj_rb)
    rep_rb.raise_if_failed()
    assert rep_rb.metrics["energy_drift_max_rel"] < 1e-13
    assert rep_rb.metrics["delta_s_min"] >= -1e-15

    # Open Port-GENERIC oscillator with time-varying mechanical force + thermal flux
    sys_open = _build_damped_anharmonic_oscillator(with_port=True)
    u_fn = lambda t: {"F": 0.25 * jnp.sin(1.3 * t), "Q": 0.05 * jnp.cos(0.7 * t)}  # noqa: E731
    traj_open = dg.integrate(
        sys_open,
        jnp.array([0.8, -0.4, 0.2], dtype=jnp.float64),
        ts,
        u_ext_fn=u_fn,
    )
    rep_open = audit_trajectory(sys_open, traj_open)
    rep_open.raise_if_failed()
    assert rep_open.metrics["port_energy_balance_max_rel"] < 1e-13
    assert rep_open.metrics["sigma_int_step_min"] >= -1e-15


def test_real_phase3_regular_solution_chemistry_and_butler_volmer_rollouts() -> None:
    """Cross-phase integration check: RegularSolutionThermo ReactionNetwork (generic & Mielke cosh)
    and ButlerVolmerElectrode double-layer PortGenericSystem under DG and PositivityLogIntegrator.
    """
    th = RegularSolutionThermo(
        u0=[12000.0, -5000.0, 3000.0],
        s0=[110.0, 140.0, 125.0],
        cv=[22.0, 28.0, 31.0],
        omega=[[0.0, 1200.0, -500.0], [1200.0, 0.0, 700.0], [-500.0, 700.0, 0.0]],
        interaction_type="mole_fraction",
    )
    net = ReactionNetwork.from_equations(
        ["2 A <-> B", "B <-> C"], species=["A", "B", "C"], thermo=th, k_forward=[5.0, 2.0]
    )
    c0 = jnp.array([1.2, 0.05, 1e-6], dtype=jnp.float64)
    u0 = th.internal_energy(c0, jnp.float64(360.0))
    ts = jnp.linspace(0.0, 0.5, 11, dtype=jnp.float64)

    for kind in ("generic", "generalized"):
        sys = (
            net.compile_generic(state_var="u")
            if kind == "generic"
            else net.compile_generalized(state_var="u")
        )
        z0 = sys.state_space.flatten({"c": c0, "u": u0})
        for integ in (DiscreteGradientIntegrator(), PositivityLogIntegrator()):
            traj = integ.integrate(sys, z0, ts)
            rep = audit_trajectory(sys, traj)
            rep.raise_if_failed()
            assert rep.metrics["energy_drift_max_rel"] < 1e-13
            assert rep.metrics["casimir_drift_max_rel"] < 1e-13
            assert rep.metrics["min_positive_component"] > 0.0

    # Butler-Volmer asymmetric double-layer open PortGenericSystem
    th_bv = IdealMixtureThermo(u0=[2000.0, -4000.0], s0=[100.0, 125.0], cv=[25.0, 28.0])
    elec = ButlerVolmerElectrode(
        thermo=th_bv,
        stoich=[-1.0, 1.0],
        exchange_current_density=1.0,
        alpha=0.35,
        v_offset=0.2,
    )
    dl = elec.to_double_layer_system(capacitance=0.5)
    cb = jnp.array([0.8, 1.2], dtype=jnp.float64)
    Tb = jnp.float64(310.0)
    veq = float(elec.equilibrium_potential(cb, Tb))
    zb = dl.state_space.flatten(
        {"c": cb, "u": th_bv.internal_energy(cb, Tb), "q": jnp.float64(0.5 * (veq + 0.05))}
    )
    traj_dl = PositivityLogIntegrator().integrate(
        dl,
        zb,
        jnp.linspace(0.0, 0.2, 9, dtype=jnp.float64),
        u_ext_fn=lambda t: {"I_ext": 0.1 * jnp.sin(t), "Q_ext": jnp.float64(2.0)},
    )
    rep_dl = audit_trajectory(dl, traj_dl)
    rep_dl.raise_if_failed()
    assert rep_dl.metrics["port_energy_balance_max_rel"] < 1e-13


def test_strang_ris_symplecticity_modified_energy_fourth_order_and_dg_mode() -> None:
    """Verify exact symplecticity det(DF_qp) == 1.0, O(dt^4) shadow Hamiltonian conservation
    with modified_energy_correction=True vs O(dt^2) without, and exact conservation in DG mode.
    """
    sys_rev = _build_damped_anharmonic_oscillator(gamma_default=0.0)
    ris_symp = ReversibleIrreversibleSplitting(reversible_mode="symplectic_midpoint")
    j_qp = jax.jacrev(
        lambda qp: ris_symp.step(sys_rev, jnp.array([qp[0], qp[1], 0.3], dtype=jnp.float64), 0.4)[:2]
    )(jnp.array([1.2, -0.5], dtype=jnp.float64))
    assert abs(float(jnp.linalg.det(j_qp)) - 1.0) < 1e-14

    sys_osc = _build_damped_anharmonic_oscillator()
    z0 = jnp.array([1.2, -0.5, 0.3], dtype=jnp.float64)
    p0 = {"k": jnp.float64(1.5), "gamma": jnp.float64(0.4)}

    orders: dict[bool, float] = {}
    for mod_flag in (False, True):
        ris_m = ReversibleIrreversibleSplitting(
            reversible_mode="symplectic_midpoint", modified_energy_correction=mod_flag
        )
        drifts = []
        for dt_v in (0.2, 0.1):
            ts_m = jnp.linspace(0.0, 2.0, round(2.0 / dt_v) + 1, dtype=jnp.float64)
            tr = ris_m.integrate(sys_osc, z0, ts_m, params=p0)
            e_mod = jax.vmap(lambda zz, _r=ris_m, _d=dt_v: _r.modified_energy(sys_osc, zz, _d, params=p0))(tr.zs)
            drifts.append(float(jnp.max(jnp.abs(e_mod - e_mod[0]))))
        orders[mod_flag] = math.log2(drifts[0] / drifts[1])
    assert orders[False] > 1.8 and orders[False] < 2.3
    assert orders[True] > 3.7

    ris_dg = ReversibleIrreversibleSplitting(
        dg=AVFDiscreteGradient(num_quad=4), reversible_mode="discrete_gradient"
    )
    tr_dg = ris_dg.integrate(sys_osc, z0, jnp.linspace(0.0, 0.5, 6, dtype=jnp.float64), params=p0)
    rep_dg = audit_trajectory(sys_osc, tr_dg, params=p0)
    rep_dg.raise_if_failed()


def test_lotka_volterra_log_pullback_canonical_jacobi_and_positivity() -> None:
    """Lotka-Volterra L(z) = [[0, z0*z1], [-z0*z1, 0]] pulls back to canonical symplectic J in y = ln(z)."""
    lv_sys = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda z, _p: z[0] - jnp.log(z[0]) + z[1] - jnp.log(z[1]),
            lambda _z, _p: jnp.asarray(0.0, dtype=jnp.float64),
        ),
        poisson=ExplicitPoissonOperator(
            lambda z, _p: jnp.array([[0.0, z[0] * z[1]], [-z[0] * z[1], 0.0]], dtype=jnp.float64),
            is_canonical_jacobi=True,
        ),
        onsager=ZeroOnsagerOperator(),
        state_space=StateSpace.vector(2, positive_mask=[True, True]),
    )
    lv_log = pullback_system_to_log_coords(lv_sys)
    rep_sys = audit_system(lv_log, jnp.array([0.4, -0.7], dtype=jnp.float64))
    rep_sys.raise_if_failed()
    assert rep_sys.metrics["jacobi_max_abs"] < 1e-15

    tr_lv = PositivityLogIntegrator().integrate(
        lv_sys, jnp.array([0.05, 3.0], dtype=jnp.float64), jnp.linspace(0.0, 4.0, 21, dtype=jnp.float64)
    )
    rep_tr = audit_trajectory(lv_sys, tr_lv)
    rep_tr.raise_if_failed()
    assert rep_tr.metrics["energy_drift_max_rel"] < 1e-13
    assert rep_tr.metrics["min_positive_component"] > 0.0


def test_ift_adjoints_adaptive_substep_gmres_and_eqx_filter_grad_match_richardson_fd() -> None:
    """Benchmark #5 from MATH_SPEC.md: verify IFT custom_vjp gradients (< 1e-10 rel err) across:
    1) Adaptive substepping (m_fin >= 2) wrt z0, params, and dt,
    2) Matrix-free GMRES (N = 260 > 256) on 1D DEC heat conduction,
    3) Equinox eqx.filter_grad on trainable eqx.Module parameters across DG, PosLog, and RIS.
    """
    sys_osc = _build_damped_anharmonic_oscillator()
    z0 = jnp.array([1.2, -0.5, 0.3], dtype=jnp.float64)
    p0 = {"k": jnp.float64(1.5), "gamma": jnp.float64(0.4)}
    w_vec = jnp.array([0.7, -1.1, 0.4], dtype=jnp.float64)

    # 1. Converged adaptive substepping (m_fin >= 2)
    dg_sub = DiscreteGradientIntegrator(
        dg=AVFDiscreteGradient(num_quad=4), max_newton_iters=4, max_substeps=8
    )
    _, diag = dg_sub.step_with_diagnostics(sys_osc, z0, 1.5, params=p0)
    assert float(diag.substeps) >= 2.0
    assert float(diag.newton_residual) < 1e-13

    loss_step = lambda zz, pp, dt: jnp.dot(w_vec, dg_sub.step(sys_osc, zz, dt, params=pp))  # noqa: E731
    gz_ad, gp_ad, gdt_ad = jax.grad(loss_step, argnums=(0, 1, 2))(z0, p0, jnp.float64(1.5))

    fd_k = _richardson_fd(
        lambda kv: loss_step(z0, {"k": jnp.float64(kv), "gamma": p0["gamma"]}, jnp.float64(1.5)),
        1.5,
    )
    fd_dt = _richardson_fd(lambda dtv: loss_step(z0, p0, jnp.float64(dtv)), 1.5)
    fd_z0 = _richardson_fd(
        lambda x: loss_step(z0.at[0].set(jnp.float64(x)), p0, jnp.float64(1.5)), float(z0[0])
    )
    assert abs(float(gz_ad[0]) - fd_z0) / abs(fd_z0) < 1e-10
    assert abs(float(gp_ad["k"]) - fd_k) / abs(fd_k) < 1e-10
    assert abs(float(gdt_ad) - fd_dt) / abs(fd_dt) < 1e-10

    # 2. Matrix-free GMRES (N = 260 > 256) on 1D DEC heat conduction
    n_grid = 260
    dec = StaggeredDECComplex((n_grid,), (1.0 / n_grid,), bc="periodic")
    ch_heat = OnsagerChannel.from_functions(
        noise_dim=n_grid,
        apply_c_fn=lambda _z, v, _p, _ge: dec.d0(v),
        apply_c_adj_fn=lambda _z, q, _p, _ge: dec.star0(dec.d0_adj(q)),
        apply_gamma_fn=lambda _z, q, p: p["kappa"] * dec.star1(q),
        apply_gamma_sqrt_fn=lambda _z, dw, p: jnp.sqrt(p["kappa"] * dec.star_weights(1)) * dw,
    )
    sys_heat = GenericSystem(
        ThermodynamicPotentials(lambda z, _p: jnp.sum(z), lambda z, _p: jnp.sum(jnp.log(z))),
        ZeroPoissonOperator(),
        ChannelSumOnsager(channels=(ch_heat,)),
        StateSpace.vector(n_grid, positive_mask=[True] * n_grid),
    )
    z_h0 = 1.0 + 0.3 * jnp.sin(2.0 * jnp.pi * dec.coords0()[0])
    p_h = {"kappa": jnp.float64(0.02)}
    ts_h = jnp.linspace(0.0, 0.04, 4, dtype=jnp.float64)
    dg_gmres = DiscreteGradientIntegrator(
        dg=AVFDiscreteGradient(num_quad=4), linear_solver="auto", dense_cutoff=256
    )
    tr_h = dg_gmres.integrate(sys_heat, z_h0, ts_h, params=p_h)
    audit_trajectory(sys_heat, tr_h, params=p_h).raise_if_failed()

    g_kap = float(
        jax.grad(lambda pp: jnp.sum(dg_gmres.integrate(sys_heat, z_h0, ts_h, params=pp).zs[-1] ** 2))(
            p_h
        )["kappa"]
    )
    fd_kap = _richardson_fd(
        lambda kv: jnp.sum(
            dg_gmres.integrate(sys_heat, z_h0, ts_h, params={"kappa": jnp.float64(kv)}).zs[-1] ** 2
        ),
        0.02,
        h=1e-4,
    )
    assert abs(g_kap - fd_kap) / abs(fd_kap) < 1e-10

    # 3. Equinox eqx.filter_grad on trainable eqx.Module across DG, PosLog, and RIS
    class _TrainableK(eqx.Module):
        k: Array

        def __call__(self, z: Array, _p: Any) -> Array:
            return 0.5 * z[1] ** 2 + 0.5 * self.k * z[0] ** 2 + jnp.exp(z[2])

    l_mat = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)

    def build_tr(kv: Array) -> GenericSystem:
        return GenericSystem(
            ThermodynamicPotentials(_TrainableK(k=kv), lambda z, _p: z[2]),
            ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
            ZeroOnsagerOperator(),
            StateSpace.vector(3),
        )

    sys_tr = build_tr(jnp.float64(1.5))
    ts4 = jnp.linspace(0.0, 0.3, 4, dtype=jnp.float64)
    for integ in (
        DiscreteGradientIntegrator(dg=AVFDiscreteGradient(num_quad=4)),
        PositivityLogIntegrator(dg=AVFDiscreteGradient(num_quad=4)),
        ReversibleIrreversibleSplitting(
            dg=AVFDiscreteGradient(num_quad=4), reversible_mode="discrete_gradient"
        ),
    ):
        g_m = eqx.filter_grad(lambda m, _i=integ: jnp.dot(w_vec, _i.integrate(m, z0, ts4).zs[-1]))(
            sys_tr
        )
        gk = float(g_m.potentials.energy_fn.k)
        fd_gk = _richardson_fd(
            lambda kv, _i=integ: jnp.dot(w_vec, _i.integrate(build_tr(jnp.float64(kv)), z0, ts4).zs[-1]),
            1.5,
        )
        assert abs(gk - fd_gk) / abs(fd_gk) < 1e-10
