"""Independent analytical ground-truth tests for ReactionNetwork and ButlerVolmerElectrode.

Verifies exact mass-action equivalence across 10 concentration decades for BOTH
log-mean GenericSystem and Mielke cosh GeneralizedGenericSystem (ideal & non-ideal
RegularSolutionThermo, both (c, u) and (c, T) coordinates), exact adiabatic enthalpy
conservation, stoichiometric Casimirs, detailed-balance equilibrium, CSTR and open
chemostat port balances, Nernst potential, and Butler-Volmer overpotential entropy
production without copying solver internals.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

kinetics_mod = pytest.importorskip("dgeneric.chemistry.kinetics")
electro_mod = pytest.importorskip("dgeneric.chemistry.electrochem")
thermo_mod = pytest.importorskip("dgeneric.chemistry.thermodynamics")

from dgeneric.verify.auditor import audit_system  # noqa: E402

ReactionNetwork = kinetics_mod.ReactionNetwork
ButlerVolmerElectrode = electro_mod.ButlerVolmerElectrode
FARADAY_SI = electro_mod.FARADAY_SI
IdealMixtureThermo = thermo_mod.IdealMixtureThermo
RegularSolutionThermo = thermo_mod.RegularSolutionThermo


def test_mass_action_equivalence_across_10_decades_ideal_and_regular_solution() -> None:
    """Verify compiled GenericSystem (log-mean) AND GeneralizedGenericSystem (Mielke cosh)
    reproduce exact mass-action dc/dt to < 1e-14 across 10 decades [1e-10..1] in BOTH (c, u)
    and (c, T) coordinates, and pass every gate of audit_system!
    """
    th = RegularSolutionThermo(
        u0=[12000.0, -5000.0, 3000.0, -8000.0],
        s0=[110.0, 140.0, 125.0, 160.0],
        cv=[22.0, 28.0, 31.0, 26.0],
        omega=[
            [0.0, 1500.0, -600.0, 400.0],
            [1500.0, 0.0, 900.0, -300.0],
            [-600.0, 900.0, 0.0, 700.0],
            [400.0, -300.0, 700.0, 0.0],
        ],
        omega_s=[
            [0.0, 1.2, -0.4, 0.3],
            [1.2, 0.0, 0.5, -0.2],
            [-0.4, 0.5, 0.0, 0.4],
            [0.3, -0.2, 0.4, 0.0],
        ],
        c_ref=[1.0, 1.5, 0.8, 2.0],
        interaction_type="mole_fraction",
    )
    net = ReactionNetwork.from_equations(
        ["2 A <-> B", "B + C <-> D", "2 A + C <-> D"],
        species=["A", "B", "C", "D"],
        thermo=th,
        arrhenius_forward=([1e3, 5e2, 2e2], [0.5, -0.2, 0.0], [15000.0, 12000.0, 18000.0]),
    )
    assert net.detailed_balanced is True
    assert net.wegscheider_residual == 0.0

    # Independent stoichiometric moiety check: 2*c_B + c_A + 2*c_D and c_C + c_D are conserved!
    c_wide = jnp.array([1.0, 1e-10, 0.3, 1e-6], dtype=jnp.float64)
    T = jnp.float64(380.0)
    u = th.internal_energy(c_wide, T)

    # Independently derive mass-action rates from activities a_i = gamma_i * c_i / c_ref_i
    gamma = th.activity_coefficients(c_wide, T)
    act = gamma * (c_wide / th.c_ref)
    nu = jnp.array([[-2.0, 1.0, 0.0, 0.0], [0.0, -1.0, -1.0, 1.0], [-2.0, 0.0, -1.0, 1.0]])
    A_f = jnp.array([1e3, 5e2, 2e2])
    b_f = jnp.array([0.5, -0.2, 0.0])
    Ea_f = jnp.array([15000.0, 12000.0, 18000.0])
    kf = A_f * (T**b_f) * jnp.exp(-Ea_f / (th.R * T))
    keq = th.equilibrium_constant(nu, T)
    kr = kf / keq
    r_fwd = jnp.array([kf[0] * act[0] ** 2, kf[1] * act[1] * act[2], kf[2] * act[0] ** 2 * act[2]])
    r_rev = jnp.array([kr[0] * act[1], kr[1] * act[3], kr[2] * act[3]])
    dc_independent = nu.T @ (r_fwd - r_rev)

    # Exact adiabatic temperature change dT/dt = -(du/dc . dc/dt) / C_v
    du_dc = jax.grad(th.internal_energy, argnums=0)(c_wide, T)
    cv_tot = th.heat_capacity(c_wide, T)
    dT_independent = -jnp.dot(du_dc, dc_independent) / cv_tot

    for sv in ("u", "T"):
        for kind in ("generic", "generalized"):
            sys = (
                net.compile_generic(state_var=sv)
                if kind == "generic"
                else net.compile_generalized(state_var=sv)
            )
            z = sys.state_space.flatten({"c": c_wide, sv: u if sv == "u" else T})
            rhs = sys.rhs(z)
            rhs_c = rhs[sys.state_space.slices["c"]]
            rhs_theta = rhs[sys.state_space.slices[sv]][0]

            rel_c = float(jnp.max(jnp.abs(rhs_c - dc_independent)) / jnp.max(jnp.abs(dc_independent)))
            assert rel_c < 1e-14, f"{kind}({sv}) dc/dt rel_err={rel_c:.3e}"
            if sv == "u":
                assert abs(float(rhs_theta)) < 1e-15
            else:
                rel_T = abs(float(rhs_theta) - float(dT_independent)) / max(1.0, abs(float(dT_independent)))
                assert rel_T < 1e-14

            # Exact conservation of independent atom counts (1*A + 2*B + 2*D, 1*C + 1*D)
            assert abs(float(rhs_c[0] + 2.0 * rhs_c[1] + 2.0 * rhs_c[3])) / float(jnp.max(jnp.abs(rhs_c))) < 1e-14
            assert abs(float(rhs_c[2] + rhs_c[3])) / float(jnp.max(jnp.abs(rhs_c))) < 1e-14

            rep = audit_system(sys, z)
            rep.raise_if_failed()


def test_cstr_and_open_chemostat_ports_pass_independent_auditor() -> None:
    """Verify CSTR and open cycle-violating chemostat PortGenericSystems satisfy exact
    First-Law power, Second-Law entropy flux, and open mass-action RHS equivalence.
    """
    th = IdealMixtureThermo(u0=[5000.0, -3000.0, 1000.0], s0=[100.0, 130.0, 115.0], cv=[22.0, 26.0, 30.0])
    net_closed = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C"], species=["A", "B", "C"], thermo=th, k_forward=[2.0, 1.5]
    )
    u_cstr = {
        "c_in": jnp.array([1.2, 0.1, 0.3], dtype=jnp.float64),
        "T_in": jnp.float64(310.0),
        "dilution_rate": jnp.float64(0.5),
        "heat_coeff": jnp.float64(15.0),
        "T_jacket": jnp.float64(340.0),
    }
    c3 = jnp.array([0.7, 0.9, 0.4], dtype=jnp.float64)
    T3 = jnp.float64(355.0)
    u3 = th.internal_energy(c3, T3)
    for sv in ("u", "T"):
        cstr = net_closed.compile_cstr_port(state_var=sv)
        z = cstr.state_space.flatten({"c": c3, sv: u3 if sv == "u" else T3})
        rep = audit_system(cstr, z, u_ext=u_cstr)
        rep.raise_if_failed()

    # Open cycle-violating network (product of kf/kr = 30 != 1)
    open_net = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C", "C <-> A"],
        k_forward=[2.0, 3.0, 5.0],
        k_reverse=[1.0, 1.0, 1.0],
        allow_open_chemostat=True,
    )
    assert open_net.detailed_balanced is False
    assert abs(open_net.wegscheider_residual - math.log(30.0) / math.sqrt(3.0)) < 1e-12
    for sv in ("u", "T"):
        csys = open_net.compile_chemostat_port(state_var=sv)
        u_open = open_net.thermo.internal_energy(c3, jnp.float64(298.15))
        z_open = csys.state_space.flatten({"c": c3, sv: u_open if sv == "u" else jnp.float64(298.15)})
        rhs_c = csys.rhs(z_open, u_ext=jnp.float64(1.0))[csys.state_space.slices["c"]]
        # Exact independent open mass-action dc/dt for A<->B (2,1), B<->C (3,1), C<->A (5,1)
        r0 = 2.0 * c3[0] - 1.0 * c3[1]
        r1 = 3.0 * c3[1] - 1.0 * c3[2]
        r2 = 5.0 * c3[2] - 1.0 * c3[0]
        dc_true = jnp.array([-r0 + r2, r0 - r1, r1 - r2], dtype=jnp.float64)
        assert float(jnp.max(jnp.abs(rhs_c - dc_true)) / jnp.max(jnp.abs(dc_true))) < 1e-14
        rep_open = audit_system(csys, z_open, u_ext=jnp.float64(1.0))
        rep_open.raise_if_failed()


def test_butler_volmer_nernst_sinh_asymmetric_and_double_layer_audits() -> None:
    """Verify Nernst equilibrium potential, exact sinh(xi/2) & asymmetric alpha kinetics,
    exact overpotential entropy production Sigma = I*eta/T >= 0, and double-layer PortGenericSystem.
    """
    th = IdealMixtureThermo(u0=[2000.0, -4000.0], s0=[100.0, 125.0], cv=[25.0, 28.0])
    c = jnp.array([0.8, 1.6], dtype=jnp.float64)
    T = jnp.float64(310.0)
    u = th.internal_energy(c, T)

    for alpha in (0.5, 0.35):
        elec = ButlerVolmerElectrode(
            thermo=th,
            stoich=[-1.0, 1.0],
            exchange_current_density=2.0,
            area=1.5,
            n_electrons=2.0,
            alpha=alpha,
            activation_energy=8000.0,
            v_offset=0.4,
        )
        # Independent Nernst potential check: V_eq = (mu_Ox - mu_Red)/(n_e F) + v_offset
        mu = th.chemical_potential(c, T)
        veq_exact = float((mu[0] - mu[1]) / (2.0 * FARADAY_SI) + 0.4)
        assert abs(float(elec.equilibrium_potential(c, T)) - veq_exact) < 1e-15

        # Zero current and zero entropy production at equilibrium
        assert abs(float(elec.current(c, T, jnp.float64(veq_exact)))) < 1e-15
        assert abs(float(elec.entropy_production(c, T, jnp.float64(veq_exact)))) < 1e-15

        # Non-zero anodic and cathodic overpotentials
        for eta in (-0.08, 0.06):
            V = jnp.float64(veq_exact + eta)
            cur = float(elec.current(c, T, V))
            sig = float(elec.entropy_production(c, T, V))
            assert cur * eta > 0.0
            assert sig > 0.0
            assert abs(sig - cur * eta / float(T)) / sig < 1e-14

            # Double-layer closed GeneralizedGenericSystem + circuit/heat port
            dl = elec.to_double_layer_system(capacitance=0.5)
            q_val = jnp.float64(0.5 * float(V))
            z_dl = dl.state_space.flatten({"c": c, "u": u, "q": q_val})
            rep_dl = audit_system(
                dl, z_dl, u_ext={"I_ext": jnp.float64(0.3), "Q_ext": jnp.float64(4.0)}
            )
            rep_dl.raise_if_failed()
            assert abs(float(dl.entropy_production_rate(z_dl)) - sig) / sig < 1e-14

            # Verify Equinox PyTree differentiability through double-layer system
            g_dl = eqx.filter_grad(lambda m, z=z_dl: jnp.sum(m.rhs(z) ** 2))(dl)
            assert math.isfinite(float(g_dl.base.dissipation_potential_fn.electrode.i0_ref))
            assert float(g_dl.base.dissipation_potential_fn.electrode.i0_ref) != 0.0
