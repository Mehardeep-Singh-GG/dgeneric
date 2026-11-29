"""Unit tests for ReversibleIrreversibleSplitting (Shang--Ottinger Strang RIS)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from dgeneric.core.operators import (
    ExplicitPoissonOperator,
    FourBracketOnsager,
    LiePoissonOperator,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.integrators import (
    DiscreteGradientIntegrator,
    Integrator,
    ReversibleIrreversibleSplitting,
)
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_trajectory


def _make_damped_anharmonic_oscillator(gamma: float = 0.35) -> GenericSystem:
    space = StateSpace.vector(dim=3)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: (
            0.5 * (z[1] ** 2) + 0.8 * (z[0] ** 2) + 0.25 * (z[0] ** 4) + jnp.exp(z[2] / 1.5)
        ),
        entropy_fn=lambda z, _p: z[2],
    )
    poisson = ExplicitPoissonOperator(
        matrix_fn=lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: jnp.sqrt(as_f64(gamma))
        * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        noise_dim=2,
    )
    return GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)


def _make_rigid_body_bath() -> GenericSystem:
    space = StateSpace.vector(dim=4)
    inv_i = as_f64([1.0, 0.6, 0.3])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * (z[:3] ** 2)) + jnp.exp(z[3]),
        entropy_fn=lambda z, _p: z[3],
        casimir_fns=(lambda z, _p: 0.5 * jnp.sum(z[:3] ** 2),),
    )

    def l_rb(z: jax.Array, _p: object) -> jax.Array:
        l3 = LiePoissonOperator.so3().dense(z[:3])
        return jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(l3)

    return GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(l_rb, is_canonical_jacobi=True),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: 0.3 * jnp.eye(4, dtype=jnp.float64),
            casimir_grad_fns=(lambda z, _p: jnp.concatenate([z[:3], as_f64([0.0])]),),
            noise_dim=4,
        ),
        state_space=space,
    )


@pytest.mark.parametrize("dt", [1e-3, 1.0])
def test_ris_discrete_gradient_closed_and_open_laws(dt: float) -> None:
    ris = ReversibleIrreversibleSplitting(reversible_mode="discrete_gradient")
    assert isinstance(ris, Integrator)

    sys_rb = _make_rigid_body_bath()
    z0_rb = as_f64([1.2, -0.9, 0.7, 0.25])
    ts = jnp.arange(501, dtype=jnp.float64) * dt
    traj_rb = ris.integrate(sys_rb, z0_rb, ts)
    rep_rb = audit_trajectory(sys_rb, traj_rb)
    rep_rb.raise_if_failed()
    assert rep_rb.metrics["energy_drift_max_rel"] < 1e-13
    assert rep_rb.metrics["delta_s_min"] >= -1e-15
    assert rep_rb.metrics["casimir_drift_max_rel"] < 1e-13

    # Open Port-GENERIC system under Strang RIS
    base_osc = _make_damped_anharmonic_oscillator(gamma=0.3)
    open_osc = PortGenericSystem(
        base=base_osc,
        port_operator_fn=lambda _z, u, _p, ge, _gs: jnp.stack([as_f64(0.0), u[0], u[1] / ge[2]]),
        port_power_fn=lambda z, u, _p: base_osc.potentials.grad_energy(z)[1] * u[0] + u[1],
        port_entropy_flux_fn=lambda z, u, _p: (
            base_osc.potentials.grad_entropy(z)[2] * (u[1] / base_osc.potentials.grad_energy(z)[2])
        ),
    )
    traj_open = ris.integrate(
        open_osc,
        as_f64([0.9, -0.6, 0.2]),
        ts,
        u_ext_fn=lambda t: jnp.stack([0.4 * jnp.sin(0.5 * t), as_f64(0.2)]),
    )
    rep_open = audit_trajectory(open_osc, traj_open)
    rep_open.raise_if_failed()


def test_ris_strang_second_order_accuracy_and_generalized_generic() -> None:
    sys = _make_damped_anharmonic_oscillator(gamma=0.4)
    z0 = as_f64([1.1, -0.7, 0.2])
    t_end = 1.0

    # High-resolution DiscreteGradientIntegrator reference
    z_ref = DiscreteGradientIntegrator().integrate(
        sys, z0, jnp.linspace(0.0, t_end, 1601, dtype=jnp.float64)
    ).zs[-1]

    ris = ReversibleIrreversibleSplitting()
    errs: list[float] = []
    for n in (20, 40, 80, 160):
        z_n = ris.integrate(sys, z0, jnp.linspace(0.0, t_end, n + 1, dtype=jnp.float64)).zs[-1]
        errs.append(float(jnp.linalg.norm(z_n - z_ref)))

    for i in range(len(errs) - 1):
        assert errs[i] / errs[i + 1] > 3.85

    # GeneralizedGenericSystem support
    sp = StateSpace.vector(dim=2, positive_mask=[True, True])
    stoich = as_f64([-1.0, 1.0])
    gen_sys = GeneralizedGenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: z[0] + z[1],
            entropy_fn=lambda z, _p: -jnp.sum(z * (jnp.log(z) - 1.0)),
        ),
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda z, xi, _p: (
            3.0 * jnp.sqrt(z[0] * z[1]) * (jnp.cosh(0.5 * jnp.dot(stoich, xi)) - 1.0)
        ),
        state_space=sp,
    )
    traj_g = ris.integrate(gen_sys, as_f64([1.8, 0.5]), jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64))
    audit_trajectory(gen_sys, traj_g).raise_if_failed()


def test_symplectic_midpoint_canonical_jacobian_and_modified_energy_correction() -> None:
    """Verify exact symplecticity on reversible phase space and O(dt^4) shadow energy conservation."""
    # 1. Purely reversible anharmonic oscillator (gamma=0): verify det(d(q',p')/d(q,p)) == 1
    #    and verify modified_energy is conserved to O(dt^4) vs raw energy O(dt^2)!
    sys_rev = _make_damped_anharmonic_oscillator(gamma=0.0)
    ris_symp = ReversibleIrreversibleSplitting(
        reversible_mode="symplectic_midpoint",
        modified_energy_correction=True,
    )
    z0 = as_f64([1.2, -0.8, 0.3])
    dt = 0.1

    jac_z = jax.jacrev(lambda z: ris_symp.step(sys_rev, z, dt))(z0)
    jac_qp = jac_z[:2, :2]
    symp_j = as_f64([[0.0, 1.0], [-1.0, 0.0]])
    # Canonical symplecticity condition: DF^T J DF == J
    assert float(jnp.max(jnp.abs(jac_qp.T @ symp_j @ jac_qp - symp_j))) < 1e-14
    assert abs(float(jnp.linalg.det(jac_qp)) - 1.0) < 1e-14

    # Shadow Hamiltonian E_tilde_dt conservation order: O(dt^4) global vs O(dt^2) for raw E
    mod_drifts: list[float] = []
    for h in (0.1, 0.05):
        ts_h = jnp.arange(round(2.0 / h) + 1, dtype=jnp.float64) * h
        traj_h = ris_symp.integrate(sys_rev, z0, ts_h)
        e_mod_vals = jax.vmap(lambda zz, step=h: ris_symp.modified_energy(sys_rev, zz, step))(
            traj_h.zs
        )
        mod_drifts.append(float(jnp.max(jnp.abs(e_mod_vals - e_mod_vals[0]))))

    # Halving h reduces shadow Hamiltonian oscillation by ~16x (4th order!)
    raw_e_vals = jax.vmap(sys_rev.potentials.energy)(traj_h.zs)
    raw_drift = float(jnp.max(jnp.abs(raw_e_vals - raw_e_vals[0])))
    assert mod_drifts[0] / mod_drifts[1] > 14.0
    assert mod_drifts[1] < 1e-5
    assert mod_drifts[1] < 0.01 * raw_drift

    # 2. Damped anharmonic oscillator: modified_energy_correction=True reduces shadow-energy
    #    drift on irreversible substeps to machine zero (< 1e-14)!
    sys_damped = _make_damped_anharmonic_oscillator(gamma=0.6)
    ris_uncorr = ReversibleIrreversibleSplitting(
        reversible_mode="symplectic_midpoint",
        modified_energy_correction=False,
    )
    dt_d = 0.15
    # Isolate single irreversible step via comparison on shadow Hamiltonian
    z_irr_corr, _, _, _ = ris_symp._irr_half_step(
        sys_damped, z0, as_f64(0.5 * dt_d), as_f64(dt_d), None
    )
    z_irr_uncorr, _, _, _ = ris_uncorr._irr_half_step(
        sys_damped, z0, as_f64(0.5 * dt_d), as_f64(dt_d), None
    )
    em_0 = float(ris_symp.modified_energy(sys_damped, z0, dt_d))
    em_corr = float(ris_symp.modified_energy(sys_damped, z_irr_corr, dt_d))
    em_uncorr = float(ris_symp.modified_energy(sys_damped, z_irr_uncorr, dt_d))

    assert abs(em_corr - em_0) < 1e-14
    assert abs(em_uncorr - em_0) > 1e-5
