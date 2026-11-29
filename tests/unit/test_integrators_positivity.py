"""Unit tests for PositivityLogIntegrator and log-coordinate GENERIC pullback."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from dgeneric.chemistry.logmean import log_mean
from dgeneric.core.operators import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    LiePoissonOperator,
    OnsagerChannel,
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
    Integrator,
    PositivityLogIntegrator,
    log_coords_to_z,
    pullback_system_to_log_coords,
    z_to_log_coords,
)
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_system, audit_trajectory


def _make_stiff_depletion_reaction(k_eq_ratio: float = 1e-12, rate: float = 2.0) -> GenericSystem:
    """Isothermal reversible reaction A <-> B with equilibrium c_A* / c_B* = k_eq_ratio (1e-12).

    Chemical potential mu_A = ln(c_A / k_eq_ratio), mu_B = ln(c_B).
    Total mass E(c) = c_A + c_B is conserved; free-energy-based concave entropy:
    S(c) = -(c_A (ln(c_A / k_eq_ratio) - 1) + c_B (ln(c_B) - 1)).
    At equilibrium grad S = [-ln(c_A / k_eq), -ln(c_B)] -> c_A* = k_eq * c_B* ~ 1e-12!
    Log-mean Onsager mobility Lambda(c_A / k_eq, c_B) reproduces exact mass-action kinetics:
    dc_A/dt = -rate * (c_A / k_eq - c_B) * k_eq = -rate * c_A + rate * k_eq * c_B!
    """
    space = StateSpace.vector(dim=2, positive_mask=[True, True])
    keq = as_f64(k_eq_ratio)
    k_fwd = as_f64(rate)
    stoich = as_f64([-1.0, 1.0])

    pots = ThermodynamicPotentials(
        energy_fn=lambda c, _p: c[0] + c[1],
        entropy_fn=lambda c, _p: -(
            c[0] * (jnp.log(c[0] / keq) - 1.0) + c[1] * (jnp.log(c[1]) - 1.0)
        ),
    )

    # Exact mass-action channel: C v = stoich^T v (annihilates grad E = [1, 1] identically!)
    # Gamma(c) = k_fwd * keq * log_mean(c_A / keq, c_B)
    ch = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda _z, v, _p, _ge: jnp.asarray([jnp.dot(stoich, v)], dtype=jnp.float64),
        apply_c_adj_fn=lambda _z, q, _p, _ge: q[0] * stoich,
        apply_gamma_fn=lambda z, q, _p: (k_fwd * keq * log_mean(z[0] / keq, z[1])) * q,
        apply_gamma_sqrt_fn=lambda z, dw, _p: jnp.sqrt(k_fwd * keq * log_mean(z[0] / keq, z[1]))
        * dw,
    )
    return GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )


def test_log_coordinate_pullback_preserves_all_generic_axioms_and_jacobi() -> None:
    """Audit pulled-back L_hat and M_hat directly via independent audit_system."""
    # 4D system with positive density/thermal coords z[3] > 0 and so(3)* angular momentum z[:3]
    space = StateSpace.vector(dim=4, positive_mask=[False, False, False, True])
    inv_i = as_f64([1.0, 0.5, 0.25])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * (z[:3] ** 2)) + z[3] ** 2,
        entropy_fn=lambda z, _p: jnp.log(z[3]),
        casimir_fns=(lambda z, _p: 0.5 * jnp.sum(z[:3] ** 2),),
    )

    def l_mat(z: jax.Array, _p: object) -> jax.Array:
        l3 = LiePoissonOperator.so3().dense(z[:3])
        return jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(l3)

    sys_z = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(l_mat, is_canonical_jacobi=True),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: 0.4 * jnp.eye(4, dtype=jnp.float64),
            casimir_grad_fns=(lambda z, _p: jnp.concatenate([z[:3], as_f64([0.0])]),),
            noise_dim=4,
        ),
        state_space=space,
    )

    sys_y = pullback_system_to_log_coords(sys_z)
    z_samples = as_f64([[1.2, -0.8, 0.5, 0.7], [-0.4, 1.5, -0.9, 1e-6]])
    y_samples = jax.vmap(lambda z: z_to_log_coords(z, space.positive_mask))(z_samples)

    # Verify round-trip coordinate map
    z_rec = jax.vmap(lambda y: log_coords_to_z(y, space.positive_mask))(y_samples)
    assert jnp.allclose(z_rec, z_samples, rtol=1e-15, atol=1e-16)

    # Independent audit_system on pulled-back system checks skew, Jacobi, PSD, degeneracy, & FDT!
    rep = audit_system(sys_y, y_samples)
    rep.raise_if_failed()
    assert rep.passed is True
    assert rep.checks["jacobi_identity"] is True
    assert rep.checks["onsager_degeneracy"] is True
    assert rep.checks["noise_fdt_factorization"] is True


def test_positivity_log_integrator_stiff_depletion_to_1e_minus_12() -> None:
    """Deplete species A across 12 decades (1.0 -> 1e-12) at large dt=1.5 without clipping/NaNs."""
    integ = PositivityLogIntegrator()
    assert isinstance(integ, Integrator)

    sys = _make_stiff_depletion_reaction(k_eq_ratio=1e-12, rate=2.0)
    z0 = as_f64([1.0, 1.0])
    # Large macro-steps dt=1.5 where explicit/naive linear midpoint would immediately cross c_A < 0!
    ts = jnp.linspace(0.0, 30.0, 21, dtype=jnp.float64)

    traj = integ.integrate(sys, z0, ts)
    rep = audit_trajectory(sys, traj)
    rep.raise_if_failed()

    assert rep.passed is True
    assert rep.checks["positivity"] is True
    # Total mass c_A + c_B == 2.0 -> equilibrium c_A* = 2.0 * 1e-12 / (1 + 1e-12) ~ 2e-12!
    c_a_final = float(traj.zs[-1, 0])
    c_b_final = float(traj.zs[-1, 1])
    assert c_a_final > 0.0
    assert abs(c_a_final - 2.0e-12) / 2.0e-12 < 1e-6
    assert abs((c_a_final + c_b_final) - 2.0) < 1e-14
    assert rep.metrics["energy_drift_max_rel"] < 1e-14
    assert rep.metrics["delta_s_min"] >= -1e-15

    # Verify bit-exact zero drift when starting directly at the 1e-12 equilibrium state!
    c_eq = as_f64([2.0e-12 / (1.0 + 1e-12), 2.0 / (1.0 + 1e-12)])
    traj_eq = integ.integrate(sys, c_eq, jnp.linspace(0.0, 5.0, 6, dtype=jnp.float64))
    audit_trajectory(sys, traj_eq).raise_if_failed()
    assert float(jnp.max(jnp.abs(traj_eq.zs - c_eq[None, :]))) < 1e-15


def test_positivity_log_integrator_generalized_mielke_and_open_port_and_validation() -> None:
    """Verify PositivityLogIntegrator on Mielke cosh GeneralizedGenericSystem and open chemostat."""
    sp = StateSpace.vector(dim=3, positive_mask=[True, True, False])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 2.0 * z[0] + 0.5 * z[1] + z[2],
        entropy_fn=lambda z, _p: -jnp.sum(z[:2] * (jnp.log(z[:2]) - 1.0)) + z[2],
    )
    # Non-isothermal reaction A <-> B exchanging reaction enthalpy with thermal energy z[2]
    # Stoichiometric enthalpy-conserving vector w = [-1, 1, 1.5] since grad E = [2.0, 0.5, 1.0] -> w . grad E = -2 + 0.5 + 1.5 = 0!
    w_vec = as_f64([-1.0, 1.0, 1.5])

    gen_sys = GeneralizedGenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda z, xi, _p: (
            2.5 * jnp.sqrt(z[0] * z[1]) * (jnp.cosh(0.5 * jnp.dot(w_vec, xi)) - 1.0)
        ),
        state_space=sp,
    )
    integ = PositivityLogIntegrator()
    z0 = as_f64([1.5, 0.2, 0.4])
    ts = jnp.linspace(0.0, 3.0, 16, dtype=jnp.float64)
    traj = integ.integrate(gen_sys, z0, ts)
    audit_trajectory(gen_sys, traj).raise_if_failed()

    # Open port injection into positive concentration z[0]
    open_sys = PortGenericSystem(
        base=gen_sys,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.stack(
            [u[0], as_f64(0.0), as_f64(0.0)]
        ),
        port_power_fn=lambda _z, u, _p: 2.0 * u[0],
        port_entropy_flux_fn=lambda z, u, _p: -jnp.log(z[0]) * u[0],
    )
    traj_open = integ.integrate(
        open_sys,
        z0,
        ts,
        u_ext_fn=lambda t: jnp.asarray([0.1 * (1.0 + jnp.cos(t))], dtype=jnp.float64),
    )
    audit_trajectory(open_sys, traj_open).raise_if_failed()

    # Reject non-positive initial condition on positive_mask
    with pytest.raises(ValueError, match="strict positivity"):
        integ.step(gen_sys, as_f64([0.0, 0.5, 0.1]), 0.1)


def test_exprel_value_first_and_second_derivatives_smooth_across_switch() -> None:
    """Verify _exprel value, d1, and d2 match 60-dps mpmath across 0 and switch boundaries."""
    import mpmath as mp

    from dgeneric.integrators.positivity import _exprel

    mp.mp.dps = 60
    d1_fn = jax.grad(_exprel)
    d2_fn = jax.grad(d1_fn)
    xs = [
        0.0,
        1e-14,
        -1e-12,
        1e-4 - 1e-11,
        1e-4 + 1e-11,
        0.08 - 1e-10,
        0.08 + 1e-10,
        0.25 - 1e-10,
        0.25 + 1e-10,
        -0.25 - 1e-10,
        -0.25 + 1e-10,
        1.5,
        -3.0,
    ]
    for xv in xs:
        xm = mp.mpf(str(xv))
        if xm == 0:
            v_ref, d1_ref, d2_ref = mp.mpf(1), mp.mpf("0.5"), mp.mpf(1) / 3
        else:
            f_mp = lambda t: (mp.exp(t) - 1) / t  # noqa: E731
            v_ref = f_mp(xm)
            d1_ref = mp.diff(f_mp, xm, 1)
            d2_ref = mp.diff(f_mp, xm, 2)
        xa = as_f64(xv)
        assert abs(float(_exprel(xa)) - float(v_ref)) < 1e-15
        assert abs(float(d1_fn(xa)) - float(d1_ref)) < 1e-15
        assert abs(float(d2_fn(xa)) - float(d2_ref)) < 1e-14
