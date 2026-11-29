"""Comprehensive verification tests for Phase 4B DEC continuum multiphysics modules.

Covers:
1. Compressible non-isothermal Navier-Stokes (1D/2D, periodic/reflective, DG + RIS).
2. Poiseuille / Couette cross-channel shear flow with viscous heating & O(dy^2) convergence.
3. 2D Oldroyd-B and FENE-P viscoelastic fluids with strictly SPD log-Cholesky conformation.
4. Cahn-Hilliard-Cook phase separation and multicomponent Fickian / Stefan-Maxwell
   reactive transport coupled to ``ReactionNetwork`` via ``compose_systems``.
5. 1D/2D Poisson-Nernst-Planck electrolyte coupled to ``ButlerVolmerElectrode`` ports
   (discrete Gauss's Law < 1e-13 and exact Port-GENERIC balance < 1e-13).
6. 2D Resistive MHD with exact topological ``||div_h B||_inf < 1e-15`` and Ohmic heating
   converting magnetic energy into thermal entropy (``|dE|/|E0| < 1e-13``).
"""

from __future__ import annotations

import math
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from dgeneric.chemistry.electrochem import ButlerVolmerElectrode
from dgeneric.chemistry.kinetics import ReactionNetwork
from dgeneric.chemistry.thermodynamics import IdealMixtureThermo
from dgeneric.dec import (
    CahnHilliardCook,
    CompressibleNavierStokes,
    PNPElectrolyteCell,
    PoiseuilleChannelFlow,
    ReactiveTransport,
    ResistiveMHD2D,
    StaggeredDECComplex,
    ViscoelasticFluid,
    log_cholesky_to_spd,
    spd_to_log_cholesky,
)
from dgeneric.integrators import (
    DiscreteGradientIntegrator,
    ReversibleIrreversibleSplitting,
)
from dgeneric.verify.auditor import audit_system, audit_trajectory


def _convergence_rate(err_coarse: float, err_fine: float, ratio: float = 2.0) -> float:
    return math.log(err_coarse / err_fine) / math.log(ratio)


# ======================================================================
# 1. Compressible Non-Isothermal Navier-Stokes
# ======================================================================


@pytest.mark.parametrize("bc", ("periodic", "reflective"))
def test_compressible_ns_1d_audit_and_equilibration(bc: str) -> None:
    """1D compressible thermo-NS passes full audit_system, DG and RIS rollouts."""
    n = 12
    dx = (2.0 * math.pi / n) if bc == "periodic" else (2.0 * math.pi / (n - 1))
    dec = StaggeredDECComplex((n,), (dx,), bc=bc)  # type: ignore[arg-type]
    ns = CompressibleNavierStokes(dec, gamma=5.0 / 3.0, cv=1.5, mu=0.08, zeta=0.02, kappa=0.06)
    sys = ns.compile_generic(stochastic=True, include_casimirs=True)

    (x0,) = dec.coords0()
    (x1,) = cast(tuple[Array, ...], dec.coords1())
    rho0 = 1.0 + 0.15 * jnp.cos(x0)
    u0 = 0.25 * jnp.sin(x1)
    T0 = 1.0 + 0.12 * jnp.cos(x0)
    z0 = ns.initial_state(rho0, u0, T0)

    # Full algebraic, degeneracy, symmetry, PSD, Casimir, and FDT noise audit
    sys_report = audit_system(
        sys, z0, require_jacobi=False, check_noise_fdt=True, exact_max_dim=32, num_probes=8
    )
    sys_report.raise_if_failed()
    assert sys_report.checks["jacobi_label_honest"] is True
    assert sys_report.metrics["onsager_degeneracy_rel"] < 1e-14
    assert sys_report.metrics["noise_fdt_rel"] < 1e-14
    assert sys_report.metrics["noise_energy_orth_rel"] < 1e-14

    # Discrete-Gradient rollout (acoustic + viscous + thermal relaxation)
    dg = DiscreteGradientIntegrator(newton_tol=1e-13, max_newton_iters=25)
    ts = jnp.linspace(0.0, 0.5, 11, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    traj_report = audit_trajectory(sys, traj)
    traj_report.raise_if_failed()

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15
    assert float(traj.ledger.entropy[-1] - sys.potentials.entropy(z0)) > 1e-4
    assert float(jnp.max(traj.ledger.casimir_drift)) < 1e-13

    # Also verify Shang-Ottinger Reversible-Irreversible Splitting on periodic
    if bc == "periodic":
        ris = ReversibleIrreversibleSplitting(
            reversible_mode="discrete_gradient",
            newton_tol=1e-13,
        )
        traj_ris = ris.integrate(sys, z0, ts[:6])
        ris_report = audit_trajectory(sys, traj_ris)
        ris_report.raise_if_failed()
        assert float(jnp.max(jnp.abs(traj_ris.ledger.delta_e))) / abs(e0) < 1e-13
        assert float(jnp.min(traj_ris.ledger.delta_s)) >= -1e-15

    # Verify physical relaxation: temperature variance decreases
    prims_f = ns.unpack_primitives(traj.zs[-1])
    assert bool(jnp.all(prims_f["rho"] > 0.0))
    assert float(jnp.var(prims_f["temperature"])) < float(jnp.var(T0))


def test_compressible_ns_2d_shear_viscous_heating() -> None:
    """2D compressible periodic shear flow converts kinetic energy into thermal entropy."""
    nx, ny = 6, 6
    h = 2.0 * math.pi / nx
    dec = StaggeredDECComplex((nx, ny), (h, h), bc="periodic")
    ns = CompressibleNavierStokes(dec, gamma=1.4, cv=2.5, mu=0.1, zeta=0.02, kappa=0.05)
    sys = ns.compile_generic(stochastic=True)

    x0, y0 = dec.coords0()
    (x1x, y1x), (x1y, y1y) = cast(tuple[tuple[Array, ...], ...], dec.coords1())
    X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
    _, Y1x = jnp.meshgrid(x1x, y1x, indexing="ij")
    X1y, _ = jnp.meshgrid(x1y, y1y, indexing="ij")

    rho0 = 1.0 + 0.05 * jnp.cos(X0) * jnp.cos(Y0)
    ux0 = 0.4 * jnp.sin(Y1x)
    uy0 = 0.2 * jnp.sin(X1y)
    T0 = jnp.ones((nx, ny), dtype=jnp.float64)
    z0 = ns.initial_state(rho0, (ux0, uy0), T0)

    # Matrix-free probe audit (dim = 144 > 32)
    sys_report = audit_system(
        sys, z0, require_jacobi=False, check_noise_fdt=True, exact_max_dim=32, num_probes=8
    )
    sys_report.raise_if_failed()
    assert sys_report.checks["jacobi_label_honest"] is True

    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    audit_trajectory(sys, traj).raise_if_failed()

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15

    # Viscous heating raises mean temperature while shear velocity decays
    p0 = ns.unpack_primitives(z0)
    pf = ns.unpack_primitives(traj.zs[-1])
    assert float(jnp.mean(pf["temperature"])) > float(jnp.mean(p0["temperature"]))
    ke0 = float(jnp.sum(p0["velocity"][0] ** 2 + p0["velocity"][1] ** 2))
    kef = float(jnp.sum(pf["velocity"][0] ** 2 + pf["velocity"][1] ** 2))
    assert kef < ke0


# ======================================================================
# 2. Poiseuille / Couette Cross-Channel Viscous Heating & O(dy^2) Convergence
# ======================================================================


def test_poiseuille_channel_convergence_and_port_balance() -> None:
    """Verify exact parabolic Poiseuille profile, O(dy^2) shear convergence, and Port-GENERIC balance."""
    H = 1.0
    mu = 0.15
    rho = 1.0
    f_body = 0.6

    # 1. Exact analytical parabolic Poiseuille equilibrium + O(dy^2) heating & sinusoidal decay convergence
    errs_heat = []
    errs_sin_rhs = []
    for ny in (7, 15, 31):
        dy = H / (ny + 1)
        dec = StaggeredDECComplex((ny,), (dy,), bc="open")
        ch = PoiseuilleChannelFlow(dec, rho=rho, mu=mu, cv=2.0, kappa=0.05, e_ref=2.0)
        port_sys = ch.compile_port_system(stochastic=True)

        # Exact parabolic steady-state velocity satisfies RHS_u == 0 to machine precision
        u_parab = ch.analytical_velocity(f_body)
        z_ss = ch.initial_state(u_parab, jnp.ones((ny,), dtype=jnp.float64))
        rhs_ss = port_sys.rhs(z_ss, u_ext={"body_force": f_body})
        du_ss = port_sys.state_space.unflatten(rhs_ss)["u_x"]
        assert float(jnp.max(jnp.abs(du_ss))) < 1e-13

        # Integrated viscous heating power converges at O(dy^2) to f^2 H^3 / (12 mu)
        de_ss = port_sys.state_space.unflatten(rhs_ss)["e_th"]
        w0 = cast(Array, dec.volume_weights(0))
        p_visc_num = float(jnp.sum(w0 * de_ss))
        p_visc_ex = float(ch.analytical_viscous_heating_power(f_body))
        errs_heat.append(abs(p_visc_num - p_visc_ex))

        # Non-polynomial sinusoidal shear mode u(y) = sin(pi*y/H): exact du/dt = -(mu/rho)*(pi/H)^2 * u
        (y,) = dec.coords0()
        u_sin = jnp.sin(math.pi * y / H)
        z_sin = ch.initial_state(u_sin, jnp.ones((ny,), dtype=jnp.float64))
        du_sin = port_sys.state_space.unflatten(port_sys.rhs(z_sin))["u_x"]
        du_sin_ex = -(mu / rho) * ((math.pi / H) ** 2) * u_sin
        errs_sin_rhs.append(float(jnp.max(jnp.abs(du_sin - du_sin_ex))))

    assert _convergence_rate(errs_heat[0], errs_heat[1]) > 1.98
    assert _convergence_rate(errs_heat[1], errs_heat[2]) > 1.99
    assert _convergence_rate(errs_sin_rhs[0], errs_sin_rhs[1]) > 1.98
    assert _convergence_rate(errs_sin_rhs[1], errs_sin_rhs[2]) > 1.99

    # 2. Full Port-GENERIC audit and driven DG trajectory balance
    ny = 11
    dy = H / (ny + 1)
    dec = StaggeredDECComplex((ny,), (dy,), bc="open")
    ch = PoiseuilleChannelFlow(dec, rho=rho, mu=mu, cv=2.0, kappa=0.05, e_ref=2.0)
    port_sys = ch.compile_port_system(stochastic=True)

    u0 = 0.2 * ch.analytical_velocity(f_body)
    z0 = ch.initial_state(u0, jnp.ones((ny,), dtype=jnp.float64))
    audit_system(port_sys, z0, u_ext={"body_force": f_body}, check_noise_fdt=True).raise_if_failed()

    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.5, 11, dtype=jnp.float64)
    traj = dg.integrate(port_sys, z0, ts, u_ext_fn=lambda _t: {"body_force": f_body})
    audit_trajectory(port_sys, traj, is_open=True).raise_if_failed()

    # Exact discrete port power balance: |(E_{n+1} - E_n) - dt * P_ext| < 1e-13
    dt = float(ts[1] - ts[0])
    port_bal_err = float(jnp.max(jnp.abs(traj.ledger.delta_e - dt * traj.ledger.port_power)))
    assert port_bal_err < 1e-13
    assert float(jnp.min(traj.ledger.sigma_int)) >= -1e-15
    assert float(jnp.sum(traj.ledger.sigma_int)) > 1e-4

    # Driven velocity accelerates toward analytical Poiseuille profile while fluid heats up
    u_final = port_sys.state_space.unflatten(traj.zs[-1])["u_x"]
    e_final = port_sys.state_space.unflatten(traj.zs[-1])["e_th"]
    assert float(jnp.max(u_final)) > float(jnp.max(u0))
    assert float(jnp.mean(e_final)) > 2.0


# ======================================================================
# 3. Oldroyd-B & FENE-P Viscoelastic Fluid (Log-Cholesky SPD)
# ======================================================================


@pytest.mark.parametrize("model", ("oldroyd_b", "fene_p"))
def test_viscoelastic_fluid_log_cholesky_spd_and_audit(model: str) -> None:
    """Oldroyd-B and FENE-P preserve strictly SPD conformation, Delta E == 0, Delta S >= 0."""
    # Log-Cholesky SPD bijection & extreme unconstrained SPD guarantee
    extreme_ell = jnp.array([[-4.5, 3.2, 12.0], [0.0, 0.0, 0.0], [1.2, -2.0, -5.0]], dtype=jnp.float64)
    c_mats = log_cholesky_to_spd(extreme_ell)
    eigs = jnp.linalg.eigvalsh(c_mats)
    assert bool(jnp.all(eigs > 0.0))
    ell_rt = spd_to_log_cholesky(c_mats)
    assert float(jnp.max(jnp.abs(ell_rt - extreme_ell))) < 1e-12
    assert float(jnp.max(jnp.abs(ell_rt[:2] - extreme_ell[:2]))) < 1e-14

    # Build 2D viscoelastic system on 4x4 periodic grid (dim = 4*4*(2 + 3 + 1) = 96)
    nx, ny = 4, 4
    h = 2.0 * math.pi / nx
    dec = StaggeredDECComplex((nx, ny), (h, h), bc="periodic")
    vf = ViscoelasticFluid(
        dec,
        model=model,  # type: ignore[arg-type]
        rho0=1.0,
        mu_s=0.05,
        nk_b=0.6,
        relax_time=0.8,
        b_fene=15.0,
        cv=2.0,
        T_ref=1.0,
    )
    sys = vf.compile_generic(stochastic=True)

    # Smooth AD check right at isotropic equilibrium C = I (no eigh NaN!)
    eye_grid = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (nx, ny, 2, 2))
    z_eq = vf.initial_state(
        (jnp.zeros((nx, ny)), jnp.zeros((nx, ny))),
        eye_grid,
        jnp.ones((nx, ny)),
    )
    g_eq = jax.grad(lambda z: jnp.sum(sys.rhs(z) ** 2))(z_eq)
    assert bool(jnp.all(jnp.isfinite(g_eq)))

    # Non-equilibrium sheared & stretched initial state
    x0, y0 = dec.coords0()
    (x1x, y1x), (x1y, y1y) = cast(tuple[tuple[Array, ...], ...], dec.coords1())
    X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
    _, Y1x = jnp.meshgrid(x1x, y1x, indexing="ij")
    X1y, _ = jnp.meshgrid(x1y, y1y, indexing="ij")

    ux0 = 0.25 * jnp.sin(Y1x)
    uy0 = -0.15 * jnp.cos(X1y)
    c00 = 1.6 + 0.2 * jnp.cos(X0)
    c11 = 0.85 + 0.1 * jnp.sin(Y0)
    c01 = 0.35 * jnp.sin(X0 + Y0)
    c0 = jnp.stack([jnp.stack([c00, c01], axis=-1), jnp.stack([c01, c11], axis=-1)], axis=-2)
    z0 = vf.initial_state((ux0, uy0), c0, jnp.ones((nx, ny)))

    # Full system audit (including Cholesky Lyapunov noise_mv FDT!)
    sys_report = audit_system(
        sys, z0, require_jacobi=False, check_noise_fdt=True, exact_max_dim=32, num_probes=8
    )
    sys_report.raise_if_failed()
    assert sys_report.checks["jacobi_label_honest"] is True

    # DG rollout: exact energy conservation, monotone entropy growth, strictly SPD C(t)
    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    audit_trajectory(sys, traj).raise_if_failed()

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15
    assert float(traj.ledger.entropy[-1] - sys.potentials.entropy(z0)) > 1e-4

    # Verify conformation tensor stays strictly SPD at every time step and relaxes toward I
    for step_idx in range(traj.zs.shape[0]):
        prims = vf.unpack_primitives(traj.zs[step_idx])
        c_eigs = jnp.linalg.eigvalsh(prims["conformation"])
        assert float(jnp.min(c_eigs)) > 0.0

    c_final = vf.unpack_primitives(traj.zs[-1])["conformation"]
    dist0 = float(jnp.linalg.norm(c0 - eye_grid))
    distf = float(jnp.linalg.norm(c_final - eye_grid))
    assert distf < dist0


# ======================================================================
# 4. Cahn-Hilliard-Cook & Composed Multicomponent Reactive Transport
# ======================================================================


@pytest.mark.parametrize("bc", ("periodic", "reflective"))
def test_cahn_hilliard_cook_phase_separation(bc: str) -> None:
    """Cahn-Hilliard-Cook conserves order parameter & total energy with non-negative entropy."""
    n = 16
    dx = 0.5
    dec = StaggeredDECComplex((n,), (dx,), bc=bc)  # type: ignore[arg-type]
    chc = CahnHilliardCook(
        dec,
        mobility=0.5,
        double_well_a=1.0,
        kappa_grad=0.15,
        cv=10.0,
        u_ref=10.0,
        kappa_th=0.1,
    )
    sys = chc.compile_generic(stochastic=True, include_casimirs=True)

    (x0,) = dec.coords0()
    L = dec.domain_lengths[0]
    phi0 = 0.1 + 0.35 * jnp.cos(2.0 * math.pi * x0 / L)
    T0 = jnp.ones((n,), dtype=jnp.float64)
    z0 = chc.initial_state(phi0, T0)

    audit_system(sys, z0, check_noise_fdt=True, exact_max_dim=32, num_probes=8).raise_if_failed()

    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.8, 9, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    audit_trajectory(sys, traj).raise_if_failed()

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15
    assert float(jnp.max(traj.ledger.casimir_drift)) < 1e-13

    # Spinodal coarsening lowers interfacial/double-well free energy and releases latent heat
    phi_f = sys.state_space.unflatten(traj.zs[-1])["phi"]
    u_f = sys.state_space.unflatten(traj.zs[-1])["u"]
    assert float(chc.free_energy(phi_f)) < float(chc.free_energy(phi0))
    assert float(jnp.mean(u_f)) > 10.0


@pytest.mark.parametrize("diffusion_mode", ("fickian", "stefan_maxwell"))
def test_reactive_transport_composed_with_reaction_network(diffusion_mode: str) -> None:
    """Multicomponent diffusion coupled to ReactionNetwork via compose_systems."""
    thermo = IdealMixtureThermo(
        u0=jnp.array([0.0, 0.0, -4.0], dtype=jnp.float64),
        s0=jnp.array([2.0, 2.0, 3.0], dtype=jnp.float64),
        cv=jnp.array([2.5, 2.5, 4.0], dtype=jnp.float64),
        R=1.0,
        T_ref=1.0,
    )
    net = ReactionNetwork.from_equations(
        ["A + B <-> C"],
        thermo=thermo,
        k_forward=jnp.array([0.8], dtype=jnp.float64),
    )

    n = 4
    dec = StaggeredDECComplex((n,), (0.4,), bc="reflective")
    molar_masses = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
    rt = ReactiveTransport(
        dec,
        net,
        diffusivities=jnp.array([0.15, 0.1, 0.08], dtype=jnp.float64),
        diffusion_mode=diffusion_mode,  # type: ignore[arg-type]
        molar_masses=molar_masses,
        kappa_th=0.05,
    )
    sys = rt.compile_composed(stochastic=True, include_casimirs=True)

    (x0,) = dec.coords0()
    L = dec.domain_lengths[0]
    cA = 1.2 + 0.4 * jnp.cos(math.pi * x0 / L)
    cB = 1.0 - 0.3 * jnp.cos(math.pi * x0 / L)
    cC = 0.25 + 0.05 * jnp.sin(math.pi * x0 / L)
    c0 = jnp.stack([cA, cB, cC], axis=-1)
    T0 = 1.0 + 0.1 * jnp.cos(math.pi * x0 / L)
    z0 = rt.initial_state(c0, T0)

    # Full system audit (exact dense checks, dim = 24 <= 64!)
    audit_system(sys, z0, check_noise_fdt=True, exact_max_dim=32, num_probes=8).raise_if_failed()

    # For Stefan-Maxwell, verify zero net diffusive mass flux sum_k M_k dc_k/dt == 0 on every cell!
    if diffusion_mode == "stefan_maxwell":
        rhs_tot = sys.rhs(z0)
        # Reaction also conserves mass (M_A + M_B = 1 + 2 = 3 = M_C), so local mass density is strictly conserved!
        rhs_cells = rhs_tot.reshape((n, 4))[:, :3]
        local_mass_rate = jnp.einsum("nk,k->n", rhs_cells, molar_masses)
        assert float(jnp.max(jnp.abs(local_mass_rate))) < 1e-13

    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.6, 7, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    audit_trajectory(sys, traj).raise_if_failed()

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15
    assert float(jnp.max(traj.ledger.casimir_drift)) < 1e-13
    fields_f = rt.unpack_fields(traj.zs[-1])
    assert bool(jnp.all(fields_f["concentrations"] > 0.0))


# ======================================================================
# 5. 1D/2D Poisson-Nernst-Planck + Butler-Volmer Electrode Ports
# ======================================================================


@pytest.mark.parametrize("shape", ((10,), (5, 3)))
def test_pnp_electrolyte_gauss_law_and_butler_volmer_ports(shape: tuple[int, ...]) -> None:
    """1D/2D PNP + Butler-Volmer satisfies discrete Gauss's Law <1e-13 and Port-GENERIC balance <1e-13."""
    thermo = IdealMixtureThermo(
        u0=jnp.array([0.0, 0.0, 0.0], dtype=jnp.float64),
        s0=jnp.array([1.0, 1.0, 1.0], dtype=jnp.float64),
        cv=jnp.array([3.0, 3.0, 3.0], dtype=jnp.float64),
        R=1.0,
        T_ref=1.0,
        cv_background=5.0,
    )
    # Charge-balanced redox reaction: Ox^{2+} + e^- <-> Red^{+} with inert counter-anion A^{-}
    # net stoich = [-1, +1, 0], valences = [+2, +1, -1] => -sum(z * nu) = -(-2 + 1) = +1 = n_electrons!
    valences = jnp.array([2.0, 1.0, -1.0], dtype=jnp.float64)
    stoich = jnp.array([-1.0, 1.0, 0.0], dtype=jnp.float64)
    faraday = 2.0

    elec_l = ButlerVolmerElectrode(
        thermo,
        stoich,
        exchange_current_density=0.4,
        area=1.0,
        n_electrons=1.0,
        alpha=0.5,
        faraday=faraday,
    )
    elec_r = ButlerVolmerElectrode(
        thermo,
        stoich,
        exchange_current_density=0.4,
        area=1.0,
        n_electrons=1.0,
        alpha=0.5,
        faraday=faraday,
    )

    spacing = tuple(0.25 for _ in shape)
    dec = StaggeredDECComplex(shape, spacing, bc="reflective")
    cell = PNPElectrolyteCell(
        dec,
        thermo,
        valences=valences,
        diffusivities=jnp.array([0.2, 0.25, 0.18], dtype=jnp.float64),
        permittivity=0.5,
        kappa_th=0.05,
        faraday=faraday,
        left_electrode=elec_l,
        right_electrode=elec_r,
        c_dl_left=1.5,
        c_dl_right=1.5,
    )
    port_sys = cell.compile_port_system(stochastic=True, include_casimirs=True)

    # Construct globally electroneutral initial state with non-uniform space charge & charged double layers
    if len(shape) == 1:
        (x0,) = dec.coords0()
        L = dec.domain_lengths[0]
        pert = 0.08 * jnp.cos(math.pi * x0 / L)
        c_ox = 0.6 + pert
        c_red = 0.6 - pert
        c_an = 2.0 * c_ox + c_red  # locally neutral in bulk
    else:
        x0, y0 = dec.coords0()
        Lx, Ly = dec.domain_lengths
        X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
        pert = 0.06 * jnp.cos(math.pi * X0 / Lx) * jnp.cos(math.pi * Y0 / Ly)
        c_ox = 0.6 + pert
        c_red = 0.6 - pert
        c_an = 2.0 * c_ox + c_red

    c0 = jnp.stack([c_ox, c_red, c_an], axis=-1)
    T0 = jnp.ones(shape, dtype=jnp.float64)
    # Equal and opposite double-layer plate charges preserve exact global electroneutrality
    z0 = cell.initial_state(c0, T0, q_left=0.45, q_right=-0.45)

    # Verify exact nonlinear Butler-Volmer current at large overpotential (zero linearization error!)
    if len(shape) == 1:
        # Compare dq_left from internal BV channel against ButlerVolmerElectrode.current()
        rhs_oc = port_sys.rhs(z0)
        dq_l_sys = float(port_sys.state_space.unflatten(rhs_oc)["q_left"])
        v_stern_l = 0.45 / 1.5
        i_bv_exact = float(elec_l.current(c0[0], 1.0, v_stern_l))
        assert abs(dq_l_sys - (-i_bv_exact)) / max(abs(i_bv_exact), 1.0) < 1e-13

    # Full Port-GENERIC audit with external current & heat port
    u_drive = {"I_ext": 0.15, "Q_ext": 0.04}
    audit_system(
        port_sys,
        z0,
        u_ext=u_drive,
        check_noise_fdt=True,
        exact_max_dim=32,
        num_probes=8,
    ).raise_if_failed()

    # Driven galvanostatic rollout with DiscreteGradientIntegrator
    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.3, 7, dtype=jnp.float64)
    traj = dg.integrate(port_sys, z0, ts, u_ext_fn=lambda _t: u_drive)
    audit_trajectory(port_sys, traj, is_open=True).raise_if_failed()

    # Check discrete Gauss's Law < 1e-13 at EVERY trajectory state!
    max_gauss = max(
        float(jnp.max(jnp.abs(cell.gauss_law_residual(traj.zs[k]))))
        for k in range(traj.zs.shape[0])
    )
    assert max_gauss < 1e-13

    # Check exact Port-GENERIC energy balance < 1e-13 and non-negative internal entropy production
    dt = float(ts[1] - ts[0])
    port_bal_err = float(jnp.max(jnp.abs(traj.ledger.delta_e - dt * traj.ledger.port_power)))
    assert port_bal_err < 1e-13
    assert float(jnp.min(traj.ledger.sigma_int)) >= -1e-15
    assert float(jnp.sum(traj.ledger.sigma_int)) > 1e-5

    # Closed open-circuit check (I_ext = 0, Q_ext = 0): exact energy conservation < 1e-13
    if len(shape) == 1:
        traj_oc = dg.integrate(port_sys, z0, ts[:4])
        audit_trajectory(port_sys, traj_oc, is_open=False).raise_if_failed()
        e0 = float(port_sys.potentials.energy(z0))
        assert float(jnp.max(jnp.abs(traj_oc.ledger.delta_e))) / abs(e0) < 1e-13
        assert float(jnp.min(traj_oc.ledger.delta_s)) >= -1e-15


# ======================================================================
# 6. 2D Resistive MHD (||div_h B||_inf < 1e-15 + Ohmic Heating)
# ======================================================================


@pytest.mark.parametrize(
    ("bc", "spacing"),
    [
        ("periodic", (2.0 * math.pi / 6, 2.0 * math.pi / 6)),
        ("periodic", (2.0 * math.pi / 6, 2.0 * math.pi / 5)),
        ("reflective", (1.0, 1.2)),
    ],
)
def test_resistive_mhd_2d_div_b_exact_and_ohmic_heating(
    bc: str,
    spacing: tuple[float, float],
) -> None:
    """2D Resistive MHD preserves ||div_h B||_inf < 1e-15 and converts E_mag -> thermal entropy."""
    nx, ny = (6, 6) if bc == "periodic" else (5, 5)
    dec = StaggeredDECComplex((nx, ny), spacing, bc=bc)  # type: ignore[arg-type]
    mhd = ResistiveMHD2D(
        dec,
        gamma=5.0 / 3.0,
        cv=1.5,
        mu0=1.0,
        eta=0.12,
        mu=0.03,
        zeta=0.01,
        kappa=0.02,
    )
    sys = mhd.compile_generic(stochastic=True, include_casimirs=True)

    x0, y0 = dec.coords0()
    (x1x, y1x), (x1y, y1y) = cast(tuple[tuple[Array, ...], ...], dec.coords1())
    x2, y2 = cast(tuple[Array, ...], dec.coords2())
    Lx, Ly = dec.domain_lengths

    X0, _ = jnp.meshgrid(x0, y0, indexing="ij")
    _, Y1x = jnp.meshgrid(x1x, y1x, indexing="ij")
    X1y, _ = jnp.meshgrid(x1y, y1y, indexing="ij")
    X2, Y2 = jnp.meshgrid(x2, y2, indexing="ij")

    # Divergence-free initial magnetic field from vector potential A_z (Orszag-Tang-like)
    a_z = 0.5 * jnp.cos(2.0 * math.pi * X2 / Lx) + 0.35 * jnp.cos(2.0 * math.pi * Y2 / Ly)
    rho0 = 1.0 + 0.08 * jnp.cos(2.0 * math.pi * X0 / Lx)
    ux0 = -0.2 * jnp.sin(2.0 * math.pi * Y1x / Ly)
    uy0 = 0.2 * jnp.sin(2.0 * math.pi * X1y / Lx)
    T0 = jnp.ones((nx, ny), dtype=jnp.float64)
    z0 = mhd.initial_state(rho0, (ux0, uy0), T0, vector_potential=a_z)

    # Initial magnetic divergence is bit-exact / machine zero
    assert float(jnp.max(jnp.abs(mhd.div_b(z0)))) < 1e-15

    # Full system audit + pathwise stochastic div_b preservation
    sys_report = audit_system(
        sys, z0, require_jacobi=False, check_noise_fdt=True, exact_max_dim=32, num_probes=8
    )
    sys_report.raise_if_failed()
    assert sys_report.checks["jacobi_label_honest"] is True

    dw = jax.random.normal(jax.random.PRNGKey(999), (sys.onsager.noise_dim,), dtype=jnp.float64)
    noise_step = sys.onsager.noise_mv(z0, dw, grad_e=sys.potentials.grad_energy(z0))
    assert float(jnp.max(jnp.abs(mhd.div_b(z0 + 0.1 * noise_step)))) < 1e-15

    # Discrete-Gradient rollout
    dg = DiscreteGradientIntegrator(newton_tol=1e-13)
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    traj = dg.integrate(sys, z0, ts)
    audit_trajectory(sys, traj).raise_if_failed()

    # Hard quantitative Benchmark 10 gates: ||div_h B||_inf < 1e-15, |dE|/|E0| < 1e-13, dS >= -1e-15
    w0 = cast(Array, dec.volume_weights(0))
    max_div_b = max(float(jnp.max(jnp.abs(mhd.div_b(traj.zs[k])))) for k in range(traj.zs.shape[0]))
    max_div_flux = max(
        float(jnp.max(jnp.abs(mhd.div_b(traj.zs[k]) * w0))) for k in range(traj.zs.shape[0])
    )
    assert max_div_b < 1e-15, f"max ||div_h B||_inf = {max_div_b:.3e} >= 1e-15"
    assert max_div_flux < 1e-15, f"max ||d0^T b_flux||_inf = {max_div_flux:.3e} >= 1e-15"

    e0 = float(sys.potentials.energy(z0))
    assert float(jnp.max(jnp.abs(traj.ledger.delta_e))) / abs(e0) < 1e-13
    assert float(jnp.min(traj.ledger.delta_s)) >= -1e-15
    assert float(jnp.max(traj.ledger.casimir_drift)) < 1e-13

    # Ohmic heating converts magnetic energy into internal thermal energy & entropy
    ec0 = mhd.energy_components(z0)
    ecf = mhd.energy_components(traj.zs[-1])
    assert float(ecf["magnetic"]) < float(ec0["magnetic"])
    assert float(ecf["internal"]) > float(ec0["internal"])
    assert float(traj.ledger.entropy[-1] - sys.potentials.entropy(z0)) > 1e-4

    # Also verify ReversibleIrreversibleSplitting preserves ||div_h B||_inf < 1e-15
    if bc == "periodic" and spacing[0] == spacing[1]:
        ris = ReversibleIrreversibleSplitting(
            reversible_mode="discrete_gradient",
            newton_tol=1e-13,
        )
        traj_ris = ris.integrate(sys, z0, ts[:5])
        audit_trajectory(sys, traj_ris).raise_if_failed()
        max_div_ris = max(
            float(jnp.max(jnp.abs(mhd.div_b(traj_ris.zs[k]))))
            for k in range(traj_ris.zs.shape[0])
        )
        assert max_div_ris < 1e-15
        assert float(jnp.max(jnp.abs(traj_ris.ledger.delta_e))) / abs(e0) < 1e-13


def test_dec_physics_differentiability_and_validation() -> None:
    """Verify end-to-end jax.grad through DEC physics RHS & crisp constructor validation."""
    dec = StaggeredDECComplex((6,), (0.5,), bc="periodic")
    ns = CompressibleNavierStokes(dec, mu=0.05, kappa=0.05)
    sys = ns.compile_generic(stochastic=True)
    z0 = ns.initial_state(
        jnp.ones((6,), dtype=jnp.float64),
        0.1 * jnp.sin(dec.coords0()[0]),
        1.0 + 0.05 * jnp.cos(dec.coords0()[0]),
    )
    g_z = jax.grad(lambda z: 0.5 * jnp.sum(sys.rhs(z) ** 2))(z0)
    assert bool(jnp.all(jnp.isfinite(g_z)))

    # 3D CompressibleNavierStokes structural, Casimir, and FDT noise audit (periodic & reflective)
    for bc3 in ("periodic", "reflective"):
        dec3 = StaggeredDECComplex((3, 3, 3), (1.0, 1.1, 1.2), bc=bc3)  # type: ignore[arg-type]
        ns3 = CompressibleNavierStokes(dec3, mu=0.05, zeta=0.02, kappa=0.04)
        sys3 = ns3.compile_generic(stochastic=True, include_casimirs=True)
        x0, y0, z0c = dec3.coords0()
        X3, Y3, Z3 = jnp.meshgrid(x0, y0, z0c, indexing="ij")
        rho3 = 1.0 + 0.1 * jnp.cos(X3) * jnp.cos(Y3)
        T3 = 1.0 + 0.08 * jnp.sin(Z3)
        u3 = tuple(
            0.1 * jnp.ones(cast(tuple[tuple[int, ...], ...], dec3.form_shapes(1))[a], dtype=jnp.float64)
            for a in range(3)
        )
        z3 = ns3.initial_state(rho3, u3, T3)
        r3 = audit_system(
            sys3, z3, require_jacobi=False, check_noise_fdt=True, exact_max_dim=8, num_probes=6
        )
        r3.raise_if_failed()
        assert r3.checks["jacobi_label_honest"] is True

    # Validation guards
    with pytest.raises(ValueError, match="gamma"):
        CompressibleNavierStokes(dec, gamma=1.0)
    with pytest.raises(ValueError, match="bc='open'"):
        PoiseuilleChannelFlow(dec)
    with pytest.raises(ValueError, match="2D complex"):
        ViscoelasticFluid(dec)
    with pytest.raises(ValueError, match="2D complex"):
        ResistiveMHD2D(dec)
    with pytest.raises(ValueError, match="bc in"):
        CahnHilliardCook(StaggeredDECComplex((6,), (0.5,), bc="open"))
    with pytest.raises(ValueError, match="strictly positive"):
        ns.initial_state(
            -jnp.ones((6,), dtype=jnp.float64),
            jnp.zeros((6,), dtype=jnp.float64),
            jnp.ones((6,), dtype=jnp.float64),
        )
    with pytest.raises(ValueError, match="strictly symmetric positive definite"):
        spd_to_log_cholesky(jnp.array([[1.0, 2.0], [2.0, 1.0]], dtype=jnp.float64))
    with pytest.raises(ValueError, match="symmetric"):
        spd_to_log_cholesky(jnp.array([[2.0, 0.5], [0.1, 2.0]], dtype=jnp.float64))

    # PNPElectrolyteCell adversarial guards: open BC rejection & Faradaic charge-balance check
    th_p = IdealMixtureThermo(
        u0=jnp.zeros(2, dtype=jnp.float64),
        s0=jnp.ones(2, dtype=jnp.float64),
        cv=jnp.full(2, 3.0, dtype=jnp.float64),
        R=1.0,
        T_ref=1.0,
        cv_background=4.0,
    )
    with pytest.raises(ValueError, match="bc in"):
        PNPElectrolyteCell(
            StaggeredDECComplex((6,), (0.5,), bc="open"),
            th_p,
            valences=jnp.array([1.0, -1.0], dtype=jnp.float64),
            diffusivities=jnp.array([0.2, 0.2], dtype=jnp.float64),
            faraday=1.0,
        )
    dec_ref = StaggeredDECComplex((6,), (0.5,), bc="reflective")
    for bad_val, bad_st in (
        (jnp.array([1.0, -1.0], dtype=jnp.float64), jnp.array([1.0, -1.0], dtype=jnp.float64)),
        (jnp.array([2.0, -1.0], dtype=jnp.float64), jnp.array([-1.0, 1.0], dtype=jnp.float64)),
    ):
        bad_elec = ButlerVolmerElectrode(
            th_p, bad_st, exchange_current_density=0.2, area=1.0, n_electrons=1.0, faraday=1.0
        )
        with pytest.raises(ValueError, match="Faradaic charge balance"):
            PNPElectrolyteCell(
                dec_ref,
                th_p,
                valences=bad_val,
                diffusivities=jnp.array([0.2, 0.2], dtype=jnp.float64),
                faraday=1.0,
                left_electrode=bad_elec,
                right_electrode=bad_elec,
            )
