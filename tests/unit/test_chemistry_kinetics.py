"""Comprehensive unit and Hypothesis tests for Wave 2 chemistry kinetics & electrochemistry."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import dgeneric  # noqa: F401
from dgeneric.chemistry import (
    FARADAY_SI,
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.core.discrete_grad import GonzalezDiscreteGradient
from dgeneric.precision import PrecisionError
from dgeneric.verify.auditor import audit_system

# ---------------------------------------------------------------------------
# Mass-action RHS equivalence across 10 decades & non-ideal RegularSolution
# ---------------------------------------------------------------------------


def test_mass_action_rhs_equivalence_across_ten_decades() -> None:
    thermo = IdealMixtureThermo(
        u0=[10000.0, -4500.0, -14000.0, 2000.0],
        s0=[140.0, 175.0, 265.0, 195.0],
        cv=[20.0, 25.0, 35.0, 28.0],
    )
    net = ReactionNetwork.from_equations(
        ["2 A + B <-> C", "C <-> A + D"],
        species=("A", "B", "C", "D"),
        thermo=thermo,
        k_forward=[1.8, 0.65],
    )
    gen_sys = net.compile_generic(state_var="u")
    mielke_sys = net.compile_generalized(state_var="u")
    space = gen_sys.state_space

    # 1st-order reversible reaction: BOTH GenericSystem and Mielke cosh < 1e-14 across 10 decades
    net1 = ReactionNetwork.from_equations(
        ["A + B <-> C"],
        species=("A", "B", "C"),
        thermo=IdealMixtureThermo(
            u0=[8000.0, -3000.0, -9000.0],
            s0=[130.0, 160.0, 240.0],
            cv=[20.0, 25.0, 35.0],
        ),
        k_forward=[1.5],
    )
    gen1 = net1.compile_generic("u")
    mielke1 = net1.compile_generalized("u")
    sp1 = gen1.state_space
    for exp in np.linspace(-10.0, 0.0, 11):
        c1 = jnp.array([10.0**exp, 0.4, 0.2], dtype=jnp.float64)
        T = 400.0
        z1 = sp1.flatten({"c": c1, "u": net1.thermo.internal_energy(c1, T)})
        r_dir = net1.mass_action_rhs(c1, T)
        s1 = max(1e-30, float(jnp.linalg.norm(r_dir)))
        assert float(jnp.linalg.norm(gen1.rhs(z1)[sp1.slices["c"]] - r_dir)) / s1 < 1e-14
        assert float(jnp.linalg.norm(mielke1.rhs(z1)[sp1.slices["c"]] - r_dir)) / s1 < 1e-14

    # 2nd-order multi-reaction network (2 A + B <-> C has R+/R- up to 10^24 at c_A = 1e-10)
    for exp in np.linspace(-10.0, 0.0, 11):
        c = jnp.array([10.0**exp, 0.35, 10.0 ** (0.5 * exp), 0.12], dtype=jnp.float64)
        T = 430.0
        u = thermo.internal_energy(c, T)
        z = space.flatten({"c": c, "u": u})

        rhs_direct = net.mass_action_rhs(c, T)
        rhs_gen = gen_sys.rhs(z)
        rhs_mielke = mielke_sys.rhs(z)

        scale = max(1e-30, float(jnp.linalg.norm(rhs_direct)))
        assert float(jnp.linalg.norm(rhs_gen[space.slices["c"]] - rhs_direct)) / scale < 1e-14
        assert float(jnp.linalg.norm(rhs_mielke[space.slices["c"]] - rhs_direct)) / scale < 5e-14
        assert float(rhs_gen[space.slices["u"]][0]) == 0.0
        assert float(rhs_mielke[space.slices["u"]][0]) == 0.0

        assert float(gen_sys.entropy_production_rate(z)) >= 0.0
        assert float(mielke_sys.entropy_production_rate(z)) >= 0.0


def test_regular_solution_nonideal_kinetics_and_equilibrium() -> None:
    R = 8.31446261815324
    thermo = RegularSolutionThermo(
        u0=[0.0, -3000.0, -8000.0],
        s0=[120.0, 140.0, 210.0],
        cv=[20.0, 25.0, 30.0],
        omega=[[0.0, -1500.0, 800.0], [-1500.0, 0.0, 1200.0], [800.0, 1200.0, 0.0]],
        R=R,
    )
    net = ReactionNetwork.from_equations(
        ["A + B <-> C"],
        species=("A", "B", "C"),
        thermo=thermo,
        arrhenius_forward=([1e3], [25000.0]),
    )
    gen_sys = net.compile_generic("u")
    mielke_sys = net.compile_generalized("u")

    c = jnp.array([0.8, 1.4, 0.5], dtype=jnp.float64)
    T = 480.0
    u = thermo.internal_energy(c, T)
    z = gen_sys.state_space.flatten({"c": c, "u": u})

    rhs_dir = net.mass_action_rhs(c, T)
    rhs_gen = gen_sys.rhs(z)[:-1]
    rhs_mielke = mielke_sys.rhs(z)[:-1]
    np.testing.assert_allclose(np.asarray(rhs_gen), np.asarray(rhs_dir), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(np.asarray(rhs_mielke), np.asarray(rhs_dir), rtol=1e-14, atol=1e-15)

    audit_system(gen_sys, [z]).raise_if_failed()
    audit_system(mielke_sys, [z]).raise_if_failed()

    # Exact zero entropy production at ideal equilibrium
    ideal = IdealMixtureThermo(u0=[0.0, -5000.0], s0=[100.0, 115.0], cv=[20.0, 20.0], R=R)
    net_id = ReactionNetwork.from_equations(["A <-> B"], thermo=ideal, k_forward=[2.0])
    keq = float(ideal.equilibrium_constant(jnp.array([-1.0, 1.0]), 350.0))
    c_eq = jnp.array([1.0, keq], dtype=jnp.float64)
    z_eq = net_id.state_space("u").flatten({"c": c_eq, "u": ideal.internal_energy(c_eq, 350.0)})
    sys_id = net_id.compile_generic("u")
    assert float(jnp.max(jnp.abs(sys_id.rhs(z_eq)))) < 1e-14
    assert abs(float(sys_id.entropy_production_rate(z_eq))) < 1e-15


# ---------------------------------------------------------------------------
# Wegscheider-Lewis cycle detailed-balance verification & ADR-004
# ---------------------------------------------------------------------------


def test_wegscheider_lewis_rejection_and_acceptance() -> None:
    # Broken cyclic triangle: (2/1) * (3/1.5) * (2/1) = 8 != 1
    with pytest.raises(ValueError, match="Wegscheider-Lewis"):
        ReactionNetwork.from_equations(
            ["A <-> B", "B <-> C", "C <-> A"],
            k_forward=[2.0, 3.0, 2.0],
            k_reverse=[1.0, 1.5, 1.0],
        )

    # Broken parallel pathway cycle: A + B <-> C and 2 A + 2 B <-> 2 C with inconsistent K_eq^2
    with pytest.raises(ValueError, match="Wegscheider-Lewis"):
        ReactionNetwork.from_equations(
            ["A + B <-> C", "2 A + 2 B <-> 2 C"],
            k_forward=[4.0, 4.0],
            k_reverse=[1.0, 1.0],  # K_2 should be 4^2 = 16, not 4
        )

    # Broken Arrhenius cycle: passes at T_ref=300, fails at T != 300 due to Ea mismatch
    with pytest.raises(ValueError, match="Wegscheider-Lewis"):
        ReactionNetwork.from_equations(
            ["A <-> B", "B <-> C", "C <-> A"],
            arrhenius_forward=([1.0, 1.0, 1.0], [10000.0, 10000.0, 25000.0]),
            arrhenius_reverse=([1.0, 1.0, 1.0], [10000.0, 10000.0, 10000.0]),
            T_check=300.0,
        )

    # One-way arrow without reverse rates rejected unless allow_open_chemostat=True
    with pytest.raises(ValueError, match="microscopic reversibility"):
        ReactionNetwork.from_equations(["A -> B"], k_forward=[1.0])

    # Explicit thermo inconsistent with k_forward / k_reverse rejected
    thermo = IdealMixtureThermo(u0=[0.0, 0.0], s0=[10.0, 10.0], cv=[20.0, 20.0])
    with pytest.raises(ValueError, match="disagrees with thermo"):
        ReactionNetwork.from_equations(
            ["A <-> B"], thermo=thermo, k_forward=[5.0], k_reverse=[1.0]
        )

    # Valid closed cycle: (2/1) * (3/1.5) * (1/4) = 1.0 exactly
    valid_net = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C", "C <-> A"],
        k_forward=[2.0, 3.0, 1.0],
        k_reverse=[1.0, 1.5, 4.0],
    )
    assert valid_net.detailed_balanced is True
    assert valid_net.wegscheider_residual < 1e-14
    assert valid_net.cycle_nullspace().shape == (1, 3)

    # Synthesized thermo reproduces k_forward / k_reverse exactly at T_ref and arbitrary T
    keq_syn = valid_net.thermo.equilibrium_constant(valid_net.net_stoich, valid_net.thermo.T_ref)
    np.testing.assert_allclose(np.asarray(keq_syn), np.array([2.0, 2.0, 0.25]), rtol=1e-14)
    c = jnp.array([0.9, 1.3, 0.4])
    u = valid_net.thermo.internal_energy(c, valid_net.thermo.T_ref)
    z = valid_net.state_space("u").flatten({"c": c, "u": u})
    audit_system(valid_net.compile_generic("u"), [z]).raise_if_failed()

    # Non-equimolar constant-rate network without explicit thermo must preserve K_eq at all T
    non_eq_net = ReactionNetwork.from_equations(
        ["2 A <-> B"], k_forward=[2.0], k_reverse=[1.0]
    )
    c_ne = jnp.array([1.5, 0.8], dtype=jnp.float64)
    for T_test in (250.0, 298.15, 450.0, 800.0):
        expected_rate = 2.0 * (1.5**2) - 1.0 * 0.8
        assert float(non_eq_net.net_rates(c_ne, T_test)[0]) == pytest.approx(
            expected_rate, rel=1e-14
        )
        z_ne = non_eq_net.state_space("u").flatten(
            {"c": c_ne, "u": non_eq_net.thermo.internal_energy(c_ne, T_test)}
        )
        assert float(non_eq_net.compile_generic("u").rhs(z_ne)[0]) == pytest.approx(
            -2.0 * expected_rate, rel=1e-14
        )

    # Modified Arrhenius (beta_f != beta_r) without explicit thermo must match van 't Hoff at all T
    mod_arrh = ReactionNetwork.from_equations(
        ["A <-> B"],
        arrhenius_forward=([10.0], [1.0], [5000.0]),
        arrhenius_reverse=([2.0], [0.0], [1000.0]),
    )
    R_si = mod_arrh.thermo.R
    for T_test in (250.0, 298.15, 450.0, 750.0):
        kf_exact = 10.0 * T_test * math.exp(-5000.0 / (R_si * T_test))
        kr_exact = 2.0 * math.exp(-1000.0 / (R_si * T_test))
        exact_rate = kf_exact * 1.5 - kr_exact * 0.8
        assert float(mod_arrh.net_rates(c_ne, T_test)[0]) == pytest.approx(exact_rate, rel=1e-13)
        z_ma = mod_arrh.state_space("u").flatten(
            {"c": c_ne, "u": mod_arrh.thermo.internal_energy(c_ne, T_test)}
        )
        assert float(mod_arrh.compile_generic("u").rhs(z_ma)[0]) == pytest.approx(
            -exact_rate, rel=1e-13
        )

    # Pure source-sink "0 <-> A" with constant rates has no positive cv -> rejected unless open
    with pytest.raises(ValueError, match="constant-cv"):
        ReactionNetwork.from_equations(["0 <-> A"], k_forward=[2.0], k_reverse=[1.0])
    open_src = ReactionNetwork.from_equations(
        ["0 <-> A"], k_forward=[2.0], k_reverse=[1.0], allow_open_chemostat=True
    )
    assert open_src.detailed_balanced is False
    assert float(open_src.net_rates(jnp.array([0.8]), 400.0)[0]) == pytest.approx(1.2, rel=1e-14)


def test_open_chemostat_adr004_port_decomposition() -> None:
    open_net = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C", "C <-> A"],
        k_forward=[2.0, 3.0, 2.0],
        k_reverse=[1.0, 1.5, 1.0],
        allow_open_chemostat=True,
    )
    assert open_net.detailed_balanced is False
    assert open_net.wegscheider_residual > 1.0

    # Must refuse closed compilation (ADR-004)
    with pytest.raises(ValueError, match="ADR-004"):
        open_net.compile_generic()
    with pytest.raises(ValueError, match="ADR-004"):
        open_net.compile_generalized()

    c = jnp.array([1.1, 0.6, 0.25])
    T = open_net.thermo.T_ref
    u = open_net.thermo.internal_energy(c, T)
    for use_mielke in (False, True):
        port_sys = open_net.compile_chemostat_port("u", use_mielke=use_mielke)
        z = port_sys.state_space.flatten({"c": c, "u": u})
        audit_system(port_sys, [z], u_ext=jnp.float64(1.0)).raise_if_failed()
        rhs_full = port_sys.rhs(z, u_ext=jnp.float64(1.0))
        np.testing.assert_allclose(
            np.asarray(rhs_full[port_sys.state_space.slices["c"]]),
            np.asarray(open_net.mass_action_rhs(c, T)),
            rtol=1e-14,
            atol=1e-15,
        )


# ---------------------------------------------------------------------------
# Adiabatic enthalpy conservation, Casimirs, CSTR port, & parser checks
# ---------------------------------------------------------------------------


def test_adiabatic_enthalpy_orthogonality_and_discrete_gradient_balance() -> None:
    # Dimensionless O(1) units so both (c, u) and (c, T) satisfy strict 1e-14 absolute audit gates
    thermo = IdealMixtureThermo(
        u0=[1.4, -0.5, -1.8],
        s0=[1.2, 1.6, 2.5],
        cv=[1.5, 2.0, 2.5],
        R=1.0,
        T_ref=1.0,
    )
    net = ReactionNetwork.from_equations(
        ["A + B <-> C", "2 C <-> 2 A + 2 B"],
        thermo=thermo,
        k_forward=[0.8, 0.3],
    )
    c = jnp.array([1.2, 0.9, 0.4])
    T = 1.35
    u = thermo.internal_energy(c, T)

    # Check (c, u) and (c, T) adiabatic enthalpy orthogonality grad_E^T w_r == 0
    for state_var, state_dict in (("u", {"c": c, "u": u}), ("T", {"c": c, "T": jnp.asarray(T)})):
        sys_g = net.compile_generic(state_var)
        sys_m = net.compile_generalized(state_var)
        z = sys_g.state_space.flatten(state_dict)
        audit_system(sys_g, [z]).raise_if_failed()
        audit_system(sys_m, [z]).raise_if_failed()

        grad_e = sys_g.potentials.grad_energy(z)
        for ch in sys_g.onsager.channels:
            w_r = ch.apply_c_adj(z, jnp.array([1.0]), grad_e=grad_e)
            assert abs(float(jnp.dot(grad_e, w_r))) < 1e-14

        # Stoichiometric Casimir annihilation
        for cg in sys_g.potentials.grad_casimirs(z):
            m_cg = sys_g.onsager.mv(z, cg, grad_e=grad_e)
            assert float(jnp.max(jnp.abs(m_cg))) < 1e-14

    # Check exact discrete-gradient energy conservation & entropy production on (c, u)
    sys_u = net.compile_generic("u")
    z0 = sys_u.state_space.flatten({"c": c, "u": u})
    z1 = z0 + 0.002 * sys_u.rhs(z0)
    assert bool(jnp.all(z1[sys_u.state_space.slices["c"]] > 0.0))
    dg = GonzalezDiscreteGradient()
    gb_e = dg(sys_u.potentials.energy_fn, z0, z1, None)
    gb_s = dg(sys_u.potentials.entropy_fn, z0, z1, None)
    z_mid = 0.5 * (z0 + z1)
    dz = sys_u.onsager.mv(z_mid, gb_s, grad_e=gb_e)
    assert abs(float(jnp.dot(gb_e, dz))) < 1e-15
    assert float(jnp.dot(gb_s, dz)) >= 0.0

    # Non-isothermal CSTR port checks in both (c, u) and (c, T)
    cstr_u = net.compile_cstr_port("u")
    cstr_T = net.compile_cstr_port("T")
    u_ext = {
        "c_in": jnp.array([2.0, 0.5, 0.1]),
        "T_in": jnp.float64(1.1),
        "dilution_rate": jnp.float64(0.25),
        "heat_coeff": jnp.float64(0.8),
        "T_jacket": jnp.float64(0.95),
    }
    audit_system(cstr_u, [z0], u_ext=u_ext).raise_if_failed()
    zT0 = cstr_T.state_space.flatten({"c": c, "T": jnp.asarray(T)})
    audit_system(cstr_T, [zT0], u_ext=u_ext).raise_if_failed()


def test_parser_ionic_and_from_mass_action_rates_and_filter_grad() -> None:
    thermo = IdealMixtureThermo(
        u0=[0.0, 0.0, 0.0, 0.0],
        s0=[10.0, 20.0, 30.0, 40.0],
        cv=[20.0, 20.0, 20.0, 20.0],
    )
    net_eq = ReactionNetwork.from_equations(
        ["2 Fe2+ + Sn4+ <-> 2 Fe3+ + Sn2+"],
        species=("Fe2+", "Sn4+", "Fe3+", "Sn2+"),
        thermo=thermo,
        k_forward=[2.5],
    )
    net_mat = ReactionNetwork.from_mass_action_rates(
        reactant_stoich=[[2.0, 1.0, 0.0, 0.0]],
        product_stoich=[[0.0, 0.0, 2.0, 1.0]],
        k_forward=[2.5],
        species=("Fe2+", "Sn4+", "Fe3+", "Sn2+"),
        thermo=thermo,
    )
    c = jnp.array([0.5, 0.4, 0.3, 0.2])
    np.testing.assert_allclose(
        np.asarray(net_eq.mass_action_rhs(c, 320.0)),
        np.asarray(net_mat.mass_action_rhs(c, 320.0)),
        rtol=1e-15,
    )
    # 3 conserved moieties: Fe balance, Sn balance, and charge balance (rank 1 in R^4)
    assert net_eq.conservation_laws().shape == (3, 4)

    # Differentiability via eqx.filter_grad through compiled GenericSystem
    sys_g = net_eq.compile_generic("u")
    z = sys_g.state_space.flatten({"c": c, "u": thermo.internal_energy(c, 320.0)})

    @eqx.filter_grad
    def loss_fn(s: object) -> jax.Array:
        return jnp.sum(s.rhs(z) ** 2)  # type: ignore[attr-defined]

    grads = loss_fn(sys_g)
    assert jnp.isfinite(grads.onsager.channels[0].a_f)
    assert float(grads.onsager.channels[0].a_f) != 0.0

    with pytest.raises(PrecisionError):
        ReactionNetwork.from_equations(
            ["A <-> B"], thermo=thermo, k_forward=jnp.array([1.0], dtype=jnp.float32)
        )


# ---------------------------------------------------------------------------
# ButlerVolmerElectrode tests
# ---------------------------------------------------------------------------


def test_butler_volmer_sinh_kinetics_ports_and_entropy_positivity() -> None:
    thermo = IdealMixtureThermo(
        u0=[5000.0, -15000.0],
        s0=[120.0, 150.0],
        cv=[20.0, 25.0],
    )
    bv = ButlerVolmerElectrode(
        thermo,
        stoich=[-1.0, 1.0],  # Ox + 2 e- <-> Red
        exchange_current_density=2.5,
        area=0.1,
        n_electrons=2.0,
        alpha=0.5,
        v_offset=0.25,
    )

    c = jnp.array([1.2, 0.6], dtype=jnp.float64)
    T = 340.0
    v_eq = float(bv.equilibrium_potential(c, T))
    expected_veq = -float(jnp.dot(jnp.array([-1.0, 1.0]), thermo.chemical_potential(c, T))) / (
        2.0 * FARADAY_SI
    ) + 0.25
    assert v_eq == pytest.approx(expected_veq, rel=1e-15)

    # Zero current & entropy production at equilibrium potential
    assert abs(float(bv.current(c, T, v_eq))) < 1e-15
    assert abs(float(bv.entropy_production(c, T, v_eq))) < 1e-15

    # Exact sinh(xi / 2) and Sigma = I * eta / T >= 0 across positive & negative overpotentials
    i0 = float(bv.exchange_current(c, T))
    for eta in [-0.4, -0.05, -1e-4, 1e-4, 0.05, 0.4]:
        V = v_eq + eta
        xi = (2.0 * FARADAY_SI * eta) / (thermo.R * T)
        i_val = float(bv.current(c, T, V))
        assert i_val == pytest.approx(2.0 * i0 * math.sinh(0.5 * xi), rel=1e-14)
        sigma = float(bv.entropy_production(c, T, V))
        assert sigma > 0.0
        assert sigma == pytest.approx(i_val * eta / T, rel=1e-14)

    # Check dPsi*/dxi_bv == (R / (n_e F)) * I
    for alpha in (0.3, 0.5, 0.75):
        bv_a = ButlerVolmerElectrode(
            thermo, stoich=[-1.0, 1.0], exchange_current_density=2.5, n_electrons=2.0, alpha=alpha
        )
        V = float(bv_a.equilibrium_potential(c, T)) + 0.08
        xi = bv_a.dimensionless_affinity(c, T, V)
        dpsi = float(jax.grad(lambda x, _bv=bv_a: _bv.dissipation_potential(c, T, x))(xi))
        expected = float(bv_a.current(c, T, V)) * thermo.R / (2.0 * FARADAY_SI)
        assert dpsi == pytest.approx(expected, rel=1e-14)

    # PortGenericSystem voltage-controlled port audit (both nonzero v_offset cathodic & zero v_offset)
    u = thermo.internal_energy(c, T)
    port_sys = bv.to_port_system()
    z_p = port_sys.state_space.flatten({"c": c, "u": u})
    audit_system(port_sys, [z_p], u_ext={"V": jnp.float64(v_eq + 0.1), "Q_ext": jnp.float64(-1.5)}).raise_if_failed()

    # Exact Second Law consistency with large v_offset=1.5 under cathodic overpotential eta=-0.05
    bv_off = ButlerVolmerElectrode(
        thermo,
        stoich=[-1.0, 1.0],
        exchange_current_density=2.5,
        area=0.1,
        n_electrons=2.0,
        v_offset=1.5,
    )
    v_eq_off = float(bv_off.equilibrium_potential(c, T))
    v_cath = v_eq_off - 0.05
    port_off = bv_off.to_port_system()
    audit_system(port_off, [z_p], u_ext=jnp.float64(v_cath)).raise_if_failed()
    sigma_off = float(bv_off.entropy_production(c, T, v_cath))
    assert sigma_off > 0.0
    assert float(port_off.port_entropy_flux(z_p, jnp.float64(v_cath))) == pytest.approx(
        sigma_off, rel=1e-14
    )

    bv_zero = ButlerVolmerElectrode(
        thermo, stoich=[-1.0, 1.0], exchange_current_density=2.5, area=0.1, n_electrons=2.0
    )
    v_eq0 = float(bv_zero.equilibrium_potential(c, T))
    port_zero = bv_zero.to_port_system()
    u_ext0 = {"V": jnp.float64(v_eq0 + 0.08), "Q_ext": jnp.float64(-1.5)}
    audit_system(port_zero, [z_p], u_ext=u_ext0).raise_if_failed()
    assert float(port_zero.port_entropy_flux(z_p, u_ext0)) == pytest.approx(
        float(bv_zero.entropy_production(c, T, v_eq0 + 0.08)) - 1.5 / T, rel=1e-14
    )

    # Double-layer PortGenericSystem audit (dimensionless O(1) units)
    thermo_d = IdealMixtureThermo(u0=[1.0, -1.0], s0=[1.2, 1.5], cv=[1.5, 2.0], R=1.0, T_ref=1.0)
    bv_d = ButlerVolmerElectrode(
        thermo_d, stoich=[-1.0, 1.0], exchange_current_density=1.0, n_electrons=1.0, faraday=1.0, v_offset=0.15
    )
    dl_sys = bv_d.to_double_layer_system(capacitance=0.8)
    z_dl = dl_sys.state_space.flatten(
        {"c": c, "u": thermo_d.internal_energy(c, 1.25), "q": jnp.asarray(0.45)}
    )
    audit_system(
        dl_sys, [z_dl], u_ext={"I_ext": jnp.float64(0.15), "Q_ext": jnp.float64(-0.3)}
    ).raise_if_failed()

    # Closed double-layer energy conservation check with no external input
    ge_dl = dl_sys.potentials.grad_energy(z_dl)
    rhs_closed = dl_sys.rhs(z_dl)
    assert abs(float(jnp.dot(ge_dl, rhs_closed))) < 1e-15
    assert float(dl_sys.entropy_production_rate(z_dl)) > 0.0


@given(
    c1=st.floats(1e-4, 20.0, allow_nan=False),
    c2=st.floats(1e-4, 20.0, allow_nan=False),
    T=st.floats(150.0, 1200.0, allow_nan=False),
    eta=st.floats(-0.3, 0.3, allow_nan=False),
    alpha=st.floats(0.1, 0.9, allow_nan=False),
)
@settings(deadline=None, max_examples=50)
def test_hypothesis_butler_volmer_entropy_positivity(
    c1: float, c2: float, T: float, eta: float, alpha: float
) -> None:
    thermo = IdealMixtureThermo(u0=[1000.0, -2000.0], s0=[100.0, 130.0], cv=[20.0, 25.0])
    bv = ButlerVolmerElectrode(
        thermo, stoich=[-1.0, 1.0], exchange_current_density=1.2, n_electrons=1.0, alpha=alpha
    )
    c = jnp.array([c1, c2], dtype=jnp.float64)
    v_eq = float(bv.equilibrium_potential(c, T))
    V = v_eq + eta
    sigma = float(bv.entropy_production(c, T, V))
    assert math.isfinite(sigma)
    assert sigma >= 0.0
    if abs(eta) > 1e-12:
        assert sigma > 0.0
