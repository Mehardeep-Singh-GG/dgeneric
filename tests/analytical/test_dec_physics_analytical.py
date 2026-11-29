"""Independent analytical ground-truth & cross-phase tests for Phase 4B DEC multiphysics.

Verifies without reusing any solver formulas:
- CompressibleNavierStokes: exact 1D acoustic dispersion omega^2 = c_s^2 * k_hat^2,
  exact 2D compressible Euler O(h^2) convergence to analytical -div(rho u x u) - grad(p),
  and 2D/3D anisotropic reflective audit_system (require_jacobi=False per ADR-003)
- PoiseuilleChannelFlow: non-unit density rho=2.5 exact parabolic steady-state & heating
- ViscoelasticFluid: exact Oldroyd-B relaxation dC/dt = -(T/tau)(C - I), FENE-P -> Oldroyd-B
  asymptotic limit, and 2D anisotropic reflective audit_system
- CahnHilliardCook: exact spinodal dispersion sigma(k) = M * k_hat^2 * (a - kappa_g * k_hat^2)
- ReactiveTransport: exact Fickian & binary Stefan-Maxwell diffusion decay rates D * k_hat^2,
  plus 2D anisotropic reflective 3-species unequal-molar-mass RegularSolutionThermo audit
- PNPElectrolyteCell: exact 1D Debye-Huckel screening decay rate D * (k_hat^2 + lambda_D^{-2})
  and 2D anisotropic reflective Gauss's Law + Butler-Volmer audit
- ResistiveMHD2D: exact 2D Alfven wave dispersion, exact Ohmic decay rate, and cross-phase
  Phase 4B + Phase 5 stochastic MHD rollout preserving ||div_h B||_inf < 1e-14
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

fluids_mod = pytest.importorskip("dgeneric.dec.fluids")
rt_mod = pytest.importorskip("dgeneric.dec.reactive_transport")
elec_mod = pytest.importorskip("dgeneric.dec.electrolyte")
mhd_mod = pytest.importorskip("dgeneric.dec.mhd")

from dgeneric.chemistry import (  # noqa: E402
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.dec import StaggeredDECComplex  # noqa: E402
from dgeneric.integrators import DelongDonevImplicitMidpoint  # noqa: E402
from dgeneric.verify.auditor import audit_system  # noqa: E402

CompressibleNavierStokes = fluids_mod.CompressibleNavierStokes
PoiseuilleChannelFlow = fluids_mod.PoiseuilleChannelFlow
ViscoelasticFluid = fluids_mod.ViscoelasticFluid
log_cholesky_to_spd = fluids_mod.log_cholesky_to_spd
CahnHilliardCook = rt_mod.CahnHilliardCook
ReactiveTransport = rt_mod.ReactiveTransport
PNPElectrolyteCell = elec_mod.PNPElectrolyteCell
ResistiveMHD2D = mhd_mod.ResistiveMHD2D


def test_compressible_ns_exact_acoustic_dispersion_2d_euler_h2_and_aniso_audit() -> None:
    """Verify exact 1D acoustic dispersion omega^2 = c_s^2 k_hat^2, 2D analytical Euler
    momentum flux divergence O(h^2) convergence, and 2D/3D anisotropic reflective audits.
    """
    nx = 32
    dx = 2.0 * np.pi / nx
    dec_1d = StaggeredDECComplex((nx,), (dx,), bc="periodic")
    ns_1d = CompressibleNavierStokes(
        dec_1d, gamma=1.4, cv=2.5, mu=0.0, zeta=0.0, kappa=0.0, rho_ref=1.0, T_ref=1.0
    )
    sys_1d = ns_1d.compile_generic(stochastic=False)
    (x,) = dec_1d.coords0()
    k_mode = 2.0
    eps = 1e-6
    cs_exact = np.sqrt(1.4 * 0.4 * 2.5 * 1.0)
    z_eq = ns_1d.initial_state(jnp.ones(nx), jnp.zeros(nx), jnp.ones(nx))
    rho_p = 1.0 + eps * jnp.cos(k_mode * x)
    dz = ns_1d.initial_state(rho_p, jnp.zeros(nx), rho_p**0.4) - z_eq

    rhs_fn = lambda zz: sys_1d.rhs(zz, None)  # noqa: E731
    _, j1 = jax.jvp(rhs_fn, (z_eq,), (dz,))
    _, j2 = jax.jvp(rhs_fn, (z_eq,), (j1,))
    drho_2 = ns_1d.state_space().unflatten(j2)["rho"]
    drho_0 = ns_1d.state_space().unflatten(dz)["rho"]
    omega2_num = -float(jnp.dot(drho_2, drho_0) / jnp.dot(drho_0, drho_0))
    k_hat = (2.0 / dx) * np.sin(0.5 * k_mode * dx)
    omega2_exact = (cs_exact * k_hat) ** 2
    assert abs(omega2_num - omega2_exact) / omega2_exact < 1e-9

    # 2D compressible Euler exact analytical dm_x/dt = -d_x(rho u_x^2 + p) - d_y(rho u_x u_y)
    errs = []
    for n in (8, 16, 32):
        h = 2.0 * np.pi / n
        d2 = StaggeredDECComplex((n, n), (h, h), bc="periodic")
        ns2 = CompressibleNavierStokes(d2, gamma=1.4, cv=2.5, mu=0.0, zeta=0.0, kappa=0.0)
        s2 = ns2.compile_generic(stochastic=False)
        x0, y0 = d2.coords0()
        X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
        Xfx, Yfx = jnp.meshgrid(x0 + 0.5 * h, y0, indexing="ij")
        Xfy, Yfy = jnp.meshgrid(x0, y0 + 0.5 * h, indexing="ij")
        rho = 1.0 + 0.15 * jnp.sin(X0) * jnp.cos(Y0)
        temp = 1.0 + 0.1 * jnp.cos(X0 + Y0)
        ux = 0.4 * jnp.sin(Xfx) * jnp.cos(Yfx) + 0.2 * jnp.cos(Yfx)
        uy = -0.3 * jnp.cos(Xfy) * jnp.sin(Yfy) + 0.15 * jnp.sin(Xfy)
        z2 = ns2.initial_state(rho, (ux, uy), temp)
        rhs2 = ns2.state_space().unflatten(s2.rhs(z2, None))

        def _flux(xx: jax.Array, yy: jax.Array) -> tuple[jax.Array, jax.Array]:
            r = 1.0 + 0.15 * jnp.sin(xx) * jnp.cos(yy)
            t = 1.0 + 0.1 * jnp.cos(xx + yy)
            u = 0.4 * jnp.sin(xx) * jnp.cos(yy) + 0.2 * jnp.cos(yy)
            v = -0.3 * jnp.cos(xx) * jnp.sin(yy) + 0.15 * jnp.sin(xx)
            return r * u * u + r * t, r * u * v

        dfx = jax.vmap(jax.vmap(lambda xx, yy: jax.grad(lambda a: _flux(a, yy)[0])(xx)))(Xfx, Yfx)
        dfy = jax.vmap(jax.vmap(lambda xx, yy: jax.grad(lambda b: _flux(xx, b)[1])(yy)))(Xfx, Yfx)
        errs.append(float(jnp.max(jnp.abs(rhs2["m"][0] + dfx + dfy))))
    assert np.log2(errs[1] / errs[2]) > 1.9

    # 3D anisotropic reflective audit (Quasi-Poisson is_canonical_jacobi=False per ADR-003)
    dec_3a = StaggeredDECComplex((3, 3, 3), (0.3, 0.5, 0.7), bc="reflective")
    ns3 = CompressibleNavierStokes(dec_3a, mu=0.05, zeta=0.02, kappa=0.03)
    s3 = ns3.compile_generic(stochastic=True)
    u3 = tuple(jnp.full(dec_3a._axis_shape((a,)), 0.1 * (a + 1)) for a in range(3))
    z3 = ns3.initial_state(
        jnp.linspace(0.9, 1.1, 27).reshape(3, 3, 3),
        u3,
        jnp.linspace(1.0, 1.2, 27).reshape(3, 3, 3),
    )
    rep3 = audit_system(s3, z3[None, :], require_jacobi=False)
    rep3.raise_if_failed()


def test_poiseuille_non_unit_density_exact_steady_state_and_viscous_heating() -> None:
    """Verify PoiseuilleChannelFlow at non-unit density rho=2.5, mu=0.3, f=1.7 has exact
    zero velocity residual and O(dy^2) viscous heating power matching f^2 H^3 / (12 mu).
    """
    errs = []
    for ny in (15, 31):
        dy = 1.0 / (ny + 1)
        dec = StaggeredDECComplex((ny,), (dy,), bc="open")
        pois = PoiseuilleChannelFlow(dec, rho=2.5, mu=0.3, cv=2.0, kappa=0.05)
        sys_p = pois.compile_port_system(stochastic=True)
        u_ex = pois.analytical_velocity(1.7)
        z_p = pois.initial_state(u_ex, jnp.full((ny,), 2.0))
        if ny == 15:
            audit_system(sys_p, z_p[None, :], u_ext={"body_force": 1.7}).raise_if_failed()
        rhs_p = pois.state_space().unflatten(sys_p.rhs(z_p, u_ext={"body_force": 1.7}))
        assert float(jnp.max(jnp.abs(rhs_p["u_x"]))) < 1e-13
        p_num = float(jnp.sum(dec.volume_weights(0) * rhs_p["e_th"]))
        p_ex = float(pois.analytical_viscous_heating_power(1.7))
        errs.append(abs(p_num - p_ex) / p_ex)
    assert np.log2(errs[0] / errs[1]) > 1.98


def test_viscoelastic_exact_oldroyd_b_relaxation_fene_p_limit_and_aniso_audit() -> None:
    """Verify exact Oldroyd-B relaxation dC/dt = -(T/tau)(C - I), FENE-P -> Oldroyd-B
    convergence as b_fene -> 1e8, and 2D anisotropic reflective audit_system.
    """
    dec = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    ve = ViscoelasticFluid(
        dec, model="oldroyd_b", rho0=1.0, mu_s=0.0, nk_b=0.5, relax_time=2.5, cv=1e6, T_ref=1.0
    )
    sys_ve = ve.compile_generic(stochastic=False)
    c0 = jnp.broadcast_to(jnp.array([[2.2, 0.6], [0.6, 1.5]], dtype=jnp.float64), (4, 4, 2, 2))
    z_ve = ve.initial_state((jnp.zeros((4, 4)), jnp.zeros((4, 4))), c0, jnp.ones((4, 4)))
    ell0 = ve.state_space().unflatten(z_ve)["ell"]
    dell = ve.state_space().unflatten(sys_ve.rhs(z_ve, None))["ell"]
    _, dc_num = jax.jvp(log_cholesky_to_spd, (ell0,), (dell,))
    dc_exact = -(1.0 / 2.5) * (c0 - jnp.eye(2, dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(dc_num - dc_exact))) < 1e-14

    # 2D anisotropic reflective audit + FENE-P -> Oldroyd-B limit
    dec_a = StaggeredDECComplex((4, 3), (0.3, 0.5), bc="reflective")
    ve_ob = ViscoelasticFluid(dec_a, model="oldroyd_b", rho0=1.3, mu_s=0.08, nk_b=0.6, relax_time=1.5)
    ve_fp = ViscoelasticFluid(
        dec_a, model="fene_p", rho0=1.3, mu_s=0.08, nk_b=0.6, relax_time=1.5, b_fene=1e8
    )
    s_ob = ve_ob.compile_generic(stochastic=True)
    s_fp = ve_fp.compile_generic(stochastic=True)
    c_t = jnp.broadcast_to(jnp.array([[1.4, 0.25], [0.25, 1.2]], dtype=jnp.float64), (4, 3, 2, 2))
    u_t = (jnp.full((3, 3), 0.2), jnp.full((4, 2), -0.15))
    z_ob = ve_ob.initial_state(u_t, c_t, jnp.full((4, 3), 1.1))
    z_fp = ve_fp.initial_state(u_t, c_t, jnp.full((4, 3), 1.1))
    audit_system(s_ob, z_ob[None, :], require_jacobi=False).raise_if_failed()
    audit_system(s_fp, z_fp[None, :], require_jacobi=False).raise_if_failed()
    assert float(jnp.max(jnp.abs(s_ob.rhs(z_ob) - s_fp.rhs(z_fp)))) < 1e-7


def test_cahn_hilliard_spinodal_dispersion_and_reactive_transport_eigenvalues() -> None:
    """Verify exact Cahn-Hilliard-Cook spinodal growth/decay rates, Fickian & Stefan-Maxwell
    exact diffusion eigenvalues, and 2D anisotropic reflective RegularSolutionThermo audit.
    """
    dec_ch = StaggeredDECComplex((32,), (0.25,), bc="periodic")
    chc = CahnHilliardCook(
        dec_ch, mobility=0.7, double_well_a=1.2, kappa_grad=0.15, cv=1e6, u_ref=1e6, kappa_th=0.0
    )
    sys_chc = chc.compile_generic(stochastic=False)
    (x_ch,) = dec_ch.coords0()
    l_ch = 32 * 0.25
    for mode_n in (1, 2, 5):
        kk = 2.0 * np.pi * mode_n / l_ch
        phi_p = 1e-6 * jnp.cos(kk * x_ch)
        z_ch = chc.initial_state(phi_p, jnp.ones(32))
        dphi = chc.state_space().unflatten(sys_chc.rhs(z_ch, None))["phi"]
        sig_num = float(jnp.dot(dphi, phi_p) / jnp.dot(phi_p, phi_p))
        kh = (2.0 / 0.25) * np.sin(0.5 * kk * 0.25)
        sig_ex = 0.7 * (kh**2) * (1.2 - 0.15 * (kh**2))
        assert abs(sig_num - sig_ex) / abs(sig_ex) < 1e-10

    # Fickian and binary Stefan-Maxwell exact diffusion eigenvalue D * k_hat^2
    dec_rt = StaggeredDECComplex((16,), (0.25,), bc="periodic")
    th_id = IdealMixtureThermo(u0=[0.0, 0.0], s0=[100.0, 100.0], cv=[25.0, 25.0])
    net_rt = ReactionNetwork.from_equations(
        ["A <-> B"], species=["A", "B"], thermo=th_id, k_forward=[1e-30]
    )
    (x_rt,) = dec_rt.coords0()
    kk_rt = 2.0 * np.pi / (16 * 0.25)
    kh_rt = (2.0 / 0.25) * np.sin(0.5 * kk_rt * 0.25)
    for mode in ("fickian", "stefan_maxwell"):
        rt = ReactiveTransport(
            dec_rt,
            net_rt,
            diffusivities=[0.4, 0.4] if mode == "fickian" else 0.4,
            diffusion_mode=mode,
            molar_masses=[1.0, 1.0],
            kappa_th=0.0,
        )
        sys_rt = rt.compile_composed(stochastic=False)
        dc = 1e-6 * jnp.cos(kk_rt * x_rt)
        z_rt = rt.initial_state(jnp.stack([1.0 + dc, 1.0 - dc], axis=-1), jnp.full((16,), 300.0))
        dc_dt = sys_rt.base.rhs(z_rt, None).reshape((16, 3))[:, 0]
        decay_num = -float(jnp.dot(dc_dt, dc) / jnp.dot(dc, dc))
        decay_ex = 0.4 * (kh_rt**2)
        assert abs(decay_num - decay_ex) / decay_ex < 1e-8

    # 2D anisotropic reflective RegularSolutionThermo 3-species unequal-molar-mass Stefan-Maxwell
    dec_rt2 = StaggeredDECComplex((3, 3), (0.3, 0.5), bc="reflective")
    th_reg = RegularSolutionThermo(
        u0=[10000.0, -4000.0, 2000.0],
        s0=[110.0, 130.0, 120.0],
        cv=[25.0, 28.0, 30.0],
        omega=[[0.0, 900.0, -300.0], [900.0, 0.0, 600.0], [-300.0, 600.0, 0.0]],
        interaction_type="mole_fraction",
    )
    net_3 = ReactionNetwork.from_equations(
        ["2 A <-> B", "B <-> C"], species=["A", "B", "C"], thermo=th_reg, k_forward=[2.0, 1.0]
    )
    rt_3 = ReactiveTransport(
        dec_rt2,
        net_3,
        diffusivities=[0.2, 0.3, 0.15],
        diffusion_mode="stefan_maxwell",
        molar_masses=[2.0, 18.0, 44.0],
        kappa_th=0.05,
    )
    sys_rt3 = rt_3.compile_composed(stochastic=True)
    c3 = jnp.stack(
        [
            jnp.linspace(0.5, 1.3, 9).reshape(3, 3),
            jnp.linspace(0.8, 0.3, 9).reshape(3, 3),
            jnp.linspace(0.2, 0.6, 9).reshape(3, 3),
        ],
        axis=-1,
    )
    z_rt3 = rt_3.initial_state(c3, jnp.linspace(300.0, 350.0, 9).reshape(3, 3))
    audit_system(sys_rt3.base, z_rt3[None, :]).raise_if_failed()


def test_pnp_exact_debye_huckel_screening_and_2d_aniso_reflective_audit() -> None:
    """Verify exact 1D Debye-Huckel linearized charge decay rate D*(k_hat^2 + lambda_D^{-2})
    and 2D anisotropic reflective PNP + Butler-Volmer cell Gauss's Law & Port-GENERIC audit.
    """
    th = IdealMixtureThermo(u0=[1000.0, -1000.0], s0=[100.0, 110.0], cv=[25.0, 25.0])
    dec_dh = StaggeredDECComplex((16,), (0.25,), bc="periodic")
    pnp_dh = PNPElectrolyteCell(
        dec_dh, th, valences=[1.0, -1.0], diffusivities=[0.3, 0.3], permittivity=2.0, kappa_th=0.0, faraday=5.0
    )
    sys_dh = pnp_dh.compile_port_system(stochastic=False)
    (x_dh,) = dec_dh.coords0()
    kk = 2.0 * np.pi / (16 * 0.25)
    kh = (2.0 / 0.25) * np.sin(0.5 * kk * 0.25)
    dc = 1e-6 * jnp.cos(kk * x_dh)
    z_dh = pnp_dh.initial_state(jnp.stack([1.0 + dc, 1.0 - dc], axis=-1), jnp.full((16,), 300.0))
    tr_dh = pnp_dh.state_space().unflatten(sys_dh.base.rhs(z_dh, None))
    drho_dt = tr_dh["c"][:, 0] - tr_dh["c"][:, 1]
    rho0 = 2.0 * dc
    rate_num = -float(jnp.dot(drho_dt, rho0) / jnp.dot(rho0, rho0))
    inv_ld2 = (2.0 * (5.0**2) * 1.0) / (2.0 * th.R * 300.0)
    rate_ex = 0.3 * (kh**2 + inv_ld2)
    assert abs(rate_num - rate_ex) / rate_ex < 1e-8

    # 2D anisotropic reflective with charge-balanced BV electrodes (valences=[+1, -1], stoich=[-1, +1], n_e=2)
    dec_2 = StaggeredDECComplex((5, 3), (0.2, 0.35), bc="reflective")
    el = ButlerVolmerElectrode(
        thermo=th, stoich=[-1.0, 1.0], exchange_current_density=0.5, alpha=0.4, n_electrons=2, faraday=10.0, v_offset=0.15
    )
    pnp2 = PNPElectrolyteCell(
        dec_2,
        th,
        valences=[1.0, -1.0],
        diffusivities=[0.2, 0.15],
        permittivity=1.2,
        kappa_th=0.1,
        faraday=10.0,
        left_electrode=el,
        right_electrode=el,
        c_dl_left=0.8,
        c_dl_right=1.1,
    )
    sys_p2 = pnp2.compile_port_system(stochastic=True)
    c_p2 = jnp.stack(
        [jnp.linspace(0.8, 1.2, 15).reshape(5, 3), jnp.linspace(1.2, 0.8, 15).reshape(5, 3)],
        axis=-1,
    )
    z_p2 = pnp2.initial_state(c_p2, jnp.linspace(295.0, 315.0, 15).reshape(5, 3), q_left=0.2, q_right=-0.2)
    audit_system(sys_p2, z_p2[None, :], u_ext={"I_ext": 0.05, "Q_ext": 0.1}).raise_if_failed()
    assert float(jnp.max(jnp.abs(pnp2.gauss_law_residual(z_p2)))) < 1e-13


def test_mhd2d_exact_alfven_dispersion_ohmic_decay_and_stochastic_div_b() -> None:
    """Verify exact 2D Alfven wave dispersion, exact Ohmic decay rate, and cross-phase
    stochastic 2D MHD integration preserving ||div_h B||_inf < 1e-14 at every step.
    """
    nx, ny = 16, 16
    h = 2.0 * np.pi / nx
    dec = StaggeredDECComplex((nx, ny), (h, h), bc="periodic")
    mhd_i = ResistiveMHD2D(dec, gamma=5.0 / 3.0, cv=1.5, mu0=2.0, eta=0.0, mu=0.0, zeta=0.0, kappa=0.0)
    sys_i = mhd_i.compile_generic(stochastic=False)
    b0 = 1.5
    va = b0 / np.sqrt(2.0 * 1.0)
    x1, y1 = dec.coords0()
    XX, YY = jnp.meshgrid(x1, y1, indexing="ij")
    z_eq = mhd_i.initial_state(
        jnp.ones((nx, ny)),
        (jnp.zeros((nx, ny)), jnp.zeros((nx, ny))),
        jnp.ones((nx, ny)),
        b_flux=(jnp.full((nx, ny), h * b0), jnp.zeros((nx, ny))),
    )
    dz = (
        mhd_i.initial_state(
            jnp.ones((nx, ny)),
            (jnp.zeros((nx, ny)), jnp.zeros((nx, ny))),
            jnp.ones((nx, ny)),
            b_flux=(jnp.full((nx, ny), h * b0), 1e-6 * h * jnp.cos(2.0 * XX)),
        )
        - z_eq
    )
    rhs_i = lambda zz: sys_i.rhs(zz, None)  # noqa: E731
    _, j1 = jax.jvp(rhs_i, (z_eq,), (dz,))
    _, j2 = jax.jvp(rhs_i, (z_eq,), (j1,))
    omega2_num = -float(jnp.dot(j2, dz) / jnp.dot(dz, dz))
    k_hat = (2.0 / h) * np.sin(0.5 * 2.0 * h)
    omega2_disc = (va * k_hat * np.cos(0.5 * 2.0 * h)) ** 2
    assert abs(omega2_num - omega2_disc) / omega2_disc < 1e-13

    # Exact Ohmic decay rate
    mhd_o = ResistiveMHD2D(dec, gamma=5.0 / 3.0, cv=1.5, mu0=2.0, eta=0.3, mu=0.0, zeta=0.0, kappa=0.0)
    sys_o = mhd_o.compile_generic(stochastic=False)
    z_o = mhd_o.initial_state(
        jnp.ones((nx, ny)),
        (jnp.zeros((nx, ny)), jnp.zeros((nx, ny))),
        jnp.ones((nx, ny)),
        vector_potential=1e-5 * jnp.cos(2.0 * XX) * jnp.cos(1.0 * YY),
    )
    tr_z = mhd_o.space_unflatten(z_o)
    tr_r = mhd_o.space_unflatten(sys_o.rhs(z_o, None))
    rate_num = -float(
        jnp.dot(tr_r["b_flux"][0].ravel(), tr_z["b_flux"][0].ravel())
        / jnp.dot(tr_z["b_flux"][0].ravel(), tr_z["b_flux"][0].ravel())
    )
    rate_ex = (0.3 / 2.0) * (
        ((2.0 / h) * np.sin(0.5 * 2.0 * h)) ** 2 + ((2.0 / h) * np.sin(0.5 * 1.0 * h)) ** 2
    )
    assert abs(rate_num - rate_ex) / rate_ex < 1e-13

    # Cross-phase Phase 4B + Phase 5: stochastic 2D MHD with DelongDonevImplicitMidpoint
    dec4 = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    mhd_st = ResistiveMHD2D(dec4, eta=0.05, mu=0.05, kappa=0.02)
    sys_st = mhd_st.compile_generic(stochastic=True)
    x4, y4 = dec4.coords0()
    X4, Y4 = jnp.meshgrid(x4, y4, indexing="ij")
    z0_4 = mhd_st.initial_state(
        jnp.ones((4, 4)),
        (jnp.zeros((4, 4)), jnp.zeros((4, 4))),
        jnp.ones((4, 4)),
        vector_potential=0.1 * jnp.sin(np.pi * X4) * jnp.cos(np.pi * Y4),
    )
    tr_st = DelongDonevImplicitMidpoint(k_B=1e-4, drift_mode="rfd").integrate(
        sys_st, z0_4, jnp.linspace(0.0, 0.05, 4, dtype=jnp.float64), seed=7
    )
    assert float(jnp.max(jnp.abs(jax.vmap(mhd_st.div_b)(tr_st.zs)))) < 1e-14
    assert float(tr_st.max_noise_energy_leak) < 1e-14
    assert float(tr_st.max_casimir_drift) < 1e-13
