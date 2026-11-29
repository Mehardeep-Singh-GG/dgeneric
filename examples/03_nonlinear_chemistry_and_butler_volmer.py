"""Example 03: Nonlinear adiabatic chemistry and Butler-Volmer electrochemistry.

Demonstrates:
  1. RegularSolutionThermo non-ideal chemical network compiled to both log-mean
     `GenericSystem` and Mielke cosh `GeneralizedGenericSystem`, verifying
     Wegscheider-Lewis detailed balance and exact mass-action equivalence.
  2. Unconditionally positive `PositivityLogIntegrator` rollout across stiff scales.
  3. ButlerVolmerElectrode double-layer Port-GENERIC system with Nernst equilibrium
     and Faradaic overpotential entropy production.
"""

from __future__ import annotations

import jax.numpy as jnp

from dgeneric.chemistry import (
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.integrators import DiscreteGradientIntegrator, PositivityLogIntegrator
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_system, audit_trajectory


def main() -> None:
    thermo = RegularSolutionThermo(
        u0=[12000.0, -5000.0, 3000.0],
        s0=[110.0, 140.0, 125.0],
        cv=[22.0, 28.0, 26.0],
        omega=[[0.0, 1400.0, -500.0], [1400.0, 0.0, 800.0], [-500.0, 800.0, 0.0]],
        interaction_type="mole_fraction",
    )
    net = ReactionNetwork.from_equations(
        ["2 A <-> B", "B <-> C"],
        species=["A", "B", "C"],
        thermo=thermo,
        arrhenius_forward=([5.0e2, 2.0e2], [0.0, 0.0], [12000.0, 10000.0]),
    )
    print(f"Wegscheider residual: {net.wegscheider_residual:.3e}, balanced={net.detailed_balanced}")

    sys_chem = net.compile_generic(state_var="u")
    sys_mielke = net.compile_generalized(state_var="u")

    c0 = as_f64([1.2, 0.05, 0.02])
    t0 = as_f64(360.0)
    u0 = thermo.internal_energy(c0, t0)
    z0 = sys_chem.state_space.flatten({"c": c0, "u": u0})

    audit_system(sys_chem, z0[None, :]).raise_if_failed()
    audit_system(sys_mielke, z0[None, :]).raise_if_failed()

    ts = jnp.linspace(0.0, 0.5, 21, dtype=jnp.float64)
    traj_chem = PositivityLogIntegrator().integrate(sys_chem, z0, ts)
    rep_chem = audit_trajectory(sys_chem, traj_chem)
    rep_chem.raise_if_failed()
    print("Chemistry (log-mean) rollout:")
    print(rep_chem.summary())

    # Butler-Volmer double-layer electrode under external current + heat flux
    th_el = IdealMixtureThermo(u0=[2000.0, -4000.0], s0=[100.0, 125.0], cv=[25.0, 28.0])
    elec = ButlerVolmerElectrode(
        thermo=th_el,
        stoich=[-1.0, 1.0],
        exchange_current_density=2.0,
        area=1.0,
        n_electrons=2.0,
        alpha=0.4,
        activation_energy=8000.0,
        v_offset=0.4,
    )
    dl_sys = elec.to_double_layer_system(capacitance=0.5)
    c_el = as_f64([0.8, 1.4])
    t_el = as_f64(310.0)
    v_eq = float(elec.equilibrium_potential(c_el, t_el))
    z_dl0 = dl_sys.state_space.flatten(
        {
            "c": c_el,
            "u": th_el.internal_energy(c_el, t_el),
            "q": as_f64(0.5 * (v_eq + 0.05)),
        }
    )
    traj_dl = DiscreteGradientIntegrator().integrate(
        dl_sys,
        z_dl0,
        jnp.linspace(0.0, 0.2, 11, dtype=jnp.float64),
        u_ext_fn=lambda _t: {"I_ext": as_f64(0.25), "Q_ext": as_f64(1.5)},
    )
    rep_dl = audit_trajectory(dl_sys, traj_dl)
    rep_dl.raise_if_failed()
    print("\nButler-Volmer double-layer Port-GENERIC rollout:")
    print(rep_dl.summary())


if __name__ == "__main__":
    main()
