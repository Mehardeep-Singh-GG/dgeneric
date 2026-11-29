"""Independent adversarial breaker tests for ReactionNetwork and ButlerVolmerElectrode."""

from __future__ import annotations

import jax.numpy as jnp
import pytest

from dgeneric.precision import PrecisionError

kinetics_mod = pytest.importorskip("dgeneric.chemistry.kinetics")
electro_mod = pytest.importorskip("dgeneric.chemistry.electrochem")
thermo_mod = pytest.importorskip("dgeneric.chemistry.thermodynamics")

ReactionNetwork = kinetics_mod.ReactionNetwork
ButlerVolmerElectrode = electro_mod.ButlerVolmerElectrode
IdealMixtureThermo = thermo_mod.IdealMixtureThermo


def test_reaction_network_thermo_none_matches_supplied_rates_across_temperatures_and_beta() -> None:
    """Adversarial breaker: when thermo=None and explicit rates are supplied (non-equimolar
    2 A <-> B or modified Arrhenius beta_f != beta_r), synthesized thermo MUST match supplied
    mass-action rates at ALL temperatures (not diverge at T != T_ref or drop beta_f - beta_r)!
    """
    # Case 1: non-equimolar 2 A <-> B with constant k_f=2, k_r=1 across temperatures
    net_noneq = ReactionNetwork.from_equations(["2 A <-> B"], k_forward=[2.0], k_reverse=[1.0])
    c = jnp.array([1.5, 0.8], dtype=jnp.float64)
    true_rate = 2.0 * (1.5**2) - 1.0 * 0.8
    for T in (298.15, 450.0, 600.0):
        got = float(net_noneq.net_rates(c, jnp.float64(T))[0])
        assert abs(got - true_rate) / abs(true_rate) < 1e-13, (
            f"2 A <-> B (thermo=None) rate drift at T={T}: got={got}, expected={true_rate}"
        )

    # Case 2: modified Arrhenius with beta_f != beta_r (A <-> B)
    net_arrh = ReactionNetwork.from_equations(
        ["A <-> B"],
        arrhenius_forward=([10.0], [1.0], [5000.0]),
        arrhenius_reverse=([2.0], [0.0], [1000.0]),
    )
    c2 = jnp.array([1.5, 0.8], dtype=jnp.float64)
    R = net_arrh.thermo.R
    for T in (298.15, 450.0):
        kf = 10.0 * (T**1.0) * float(jnp.exp(-5000.0 / (R * T)))
        kr = 2.0 * float(jnp.exp(-1000.0 / (R * T)))
        true_r = kf * 1.5 - kr * 0.8
        got_r = float(net_arrh.net_rates(c2, jnp.float64(T))[0])
        assert abs(got_r - true_r) / abs(true_r) < 1e-13, (
            f"A <-> B (beta_f=1, beta_r=0, thermo=None) rate mismatch at T={T}: "
            f"got={got_r:.6e}, expected={true_r:.6e}"
        )


def test_butler_volmer_voltage_port_second_law_with_nonzero_v_offset() -> None:
    """Adversarial breaker: with Q_ext == 0 (no heat bath) and nonzero v_offset,
    to_port_system().port_entropy_flux MUST equal the exact positive overpotential entropy
    production Sigma = I * eta / T >= 0 (never negative!).
    """
    th = IdealMixtureThermo(u0=[0.0, 0.0], s0=[100.0, 100.0], cv=[25.0, 25.0])
    elec = ButlerVolmerElectrode(
        thermo=th,
        stoich=[-1.0, 1.0],
        exchange_current_density=1.0,
        v_offset=1.5,
    )
    psys = elec.to_port_system()
    c = jnp.array([1.0, 1.0], dtype=jnp.float64)
    T = jnp.float64(300.0)
    u = th.internal_energy(c, T)
    z = psys.state_space.flatten({"c": c, "u": u})

    v_eq = float(elec.equilibrium_potential(c, T))
    for eta in (-0.05, 0.05):
        v_app = jnp.float64(v_eq + eta)
        sigma = float(elec.entropy_production(c, T, v_app))
        port_s = float(psys.port_entropy_flux(z, u_ext=v_app))
        assert port_s >= 0.0, f"Second-law violation with v_offset=1.5, eta={eta}: dS/dt={port_s}"
        assert abs(port_s - sigma) / sigma < 1e-13, (
            f"to_port_system entropy flux {port_s:.6e} != Sigma=I*eta/T ({sigma:.6e})"
        )


def test_wegscheider_lewis_adr004_and_precision_breakers() -> None:
    # Detailed-balance cycle violation MUST raise ValueError
    with pytest.raises(ValueError, match="Wegscheider-Lewis"):
        ReactionNetwork.from_equations(
            ["A <-> B", "B <-> C", "C <-> A"],
            k_forward=[2.0, 3.0, 5.0],
            k_reverse=[1.0, 1.0, 1.0],
        )

    # One-way arrow without allow_open_chemostat MUST raise ValueError
    with pytest.raises(ValueError):
        ReactionNetwork.from_equations(["A -> B"], k_forward=[1.0])

    # Closed compilation of open cycle-violating network MUST raise ValueError (ADR-004)
    open_net = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C", "C <-> A"],
        k_forward=[2.0, 3.0, 5.0],
        k_reverse=[1.0, 1.0, 1.0],
        allow_open_chemostat=True,
    )
    with pytest.raises(ValueError):
        open_net.compile_generic()
    with pytest.raises(ValueError):
        open_net.compile_generalized()

    # Inconsistent explicit k_reverse vs thermo MUST raise ValueError
    th = IdealMixtureThermo(u0=[0.0, 0.0], s0=[100.0, 120.0], cv=[25.0, 25.0])
    with pytest.raises(ValueError):
        ReactionNetwork.from_equations(
            ["A <-> B"], thermo=th, k_forward=[1.0], k_reverse=[1.0]
        )

    # Strict float32 rejections
    net = ReactionNetwork.from_equations(["A <-> B"], thermo=th, k_forward=[1.0])
    with pytest.raises(PrecisionError):
        net.mass_action_rhs(jnp.array([1.0, 2.0], dtype=jnp.float32), jnp.float64(300.0))

    bv = ButlerVolmerElectrode(thermo=th, stoich=[-1.0, 1.0])
    with pytest.raises(PrecisionError):
        bv.current(jnp.array([1.0, 1.0], dtype=jnp.float32), jnp.float64(300.0), jnp.float64(0.1))

    # Invalid alpha / capacitance / NaN rejections
    for bad_alpha in (0.0, 1.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValueError):
            ButlerVolmerElectrode(thermo=th, stoich=[-1.0, 1.0], alpha=bad_alpha)
    with pytest.raises(ValueError):
        bv.to_double_layer_system(capacitance=0.0)
