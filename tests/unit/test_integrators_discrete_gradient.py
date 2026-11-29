"""Unit tests for DiscreteGradientIntegrator, base ledger/protocol, GMRES, and adaptive substeps."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from dgeneric.core.compose import PortCoupling, compose_systems
from dgeneric.core.discrete_grad import (
    AVFDiscreteGradient,
    GonzalezDiscreteGradient,
    ItohAbeDiscreteGradient,
)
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
    DiscreteGradientIntegrator,
    Integrator,
)
from dgeneric.precision import PrecisionError, as_f64
from dgeneric.verify.auditor import audit_trajectory


def _make_rigid_body_thermal_bath() -> GenericSystem:
    """Closed damped rigid body on so(3)* x S_th with Casimir C(z) = 0.5 ||m||^2."""
    space = StateSpace.vector(
        dim=4,
        slices={"m": slice(0, 3), "s": slice(3, 4)},
    )
    inv_inertia = as_f64([1.0, 0.5, 0.25])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_inertia * (z[:3] ** 2)) + jnp.exp(z[3] / 1.5),
        entropy_fn=lambda z, _p: z[3],
        casimir_fns=(lambda z, _p: 0.5 * jnp.sum(z[:3] ** 2),),
    )

    def l_rigid(z: jax.Array, _p: object) -> jax.Array:
        l3 = LiePoissonOperator.so3().dense(z[:3])
        return jnp.zeros((4, 4), dtype=jnp.float64).at[:3, :3].set(l3)

    poisson = ExplicitPoissonOperator(matrix_fn=l_rigid, is_canonical_jacobi=True)
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: 0.35 * jnp.eye(4, dtype=jnp.float64),
        casimir_grad_fns=(lambda z, _p: jnp.concatenate([z[:3], as_f64([0.0])]),),
        noise_dim=4,
    )
    return GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)


def _make_open_port_oscillator() -> PortGenericSystem:
    """Open anharmonic thermo-mechanical Port-GENERIC oscillator z = (q, p, s) with bath port."""
    space = StateSpace.vector(
        dim=3,
        slices={"q": slice(0, 1), "p": slice(1, 2), "s": slice(2, 3)},
    )
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: (
            0.5 * (z[1] ** 2) + 1.2 * (z[0] ** 2) + 0.1 * (z[0] ** 4) + 1.5 * jnp.exp(z[2] / 1.5)
        ),
        entropy_fn=lambda z, _p: z[2],
    )
    poisson = ExplicitPoissonOperator(
        matrix_fn=lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: 0.4 * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        noise_dim=2,
    )
    base = GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)
    return PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, ge, _gs: jnp.stack(
            [as_f64(0.0), u[0], 0.5 * (u[1] - ge[2]) / ge[2]]
        ),
        port_power_fn=lambda z, u, _p: (
            pots.grad_energy(z)[1] * u[0] + 0.5 * (u[1] - pots.grad_energy(z)[2])
        ),
        port_entropy_flux_fn=lambda z, u, _p: (
            pots.grad_entropy(z)[2]
            * (0.5 * (u[1] - pots.grad_energy(z)[2]) / pots.grad_energy(z)[2])
        ),
    )


def test_integrator_protocol_and_pytree_roundtrip_and_float64_guard() -> None:
    integ = DiscreteGradientIntegrator()
    assert isinstance(integ, Integrator)

    tree_template = {"mech": as_f64([0.5, -0.8]), "s": as_f64(0.2)}
    space = StateSpace.from_pytree(tree_template)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * (z[0] ** 2 + z[1] ** 2) + jnp.exp(z[2]),
        entropy_fn=lambda z, _p: z[2],
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=FourBracketOnsager(
            lambda _z, _p: 0.3 * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            noise_dim=2,
        ),
        state_space=space,
    )

    ts = jnp.linspace(0.0, 1.0, 11, dtype=jnp.float64)
    traj = integ.integrate(sys, tree_template, ts)
    assert isinstance(traj.final_state_tree, dict)
    assert traj.final_state_tree["mech"].dtype == jnp.float64
    assert jnp.allclose(space.flatten(traj.final_state_tree), traj.zs[-1], atol=1e-16)
    audit_trajectory(sys, traj).raise_if_failed()

    # Reject float32 state or timestamps
    bad_z0 = jnp.array([0.5, -0.8, 0.2], dtype=jnp.float32)
    with pytest.raises(PrecisionError):
        integ.step(sys, bad_z0, 0.1)


@pytest.mark.parametrize("dt", [1e-3, 1.0])
def test_closed_rigid_body_thermal_bath_10000_steps(dt: float) -> None:
    sys = _make_rigid_body_thermal_bath()
    z0 = as_f64([1.4, -0.9, 0.8, 0.2])
    ts = jnp.arange(10001, dtype=jnp.float64) * dt

    integ = DiscreteGradientIntegrator(GonzalezDiscreteGradient())
    traj = integ.integrate(sys, z0, ts)
    rep = audit_trajectory(sys, traj)
    rep.raise_if_failed()

    assert rep.passed is True
    assert rep.metrics["energy_drift_max_rel"] < 1e-13
    assert rep.metrics["delta_s_min"] >= -1e-15
    assert rep.metrics["casimir_drift_max_rel"] < 1e-13
    assert rep.metrics["newton_residual_max"] <= 1e-13


@pytest.mark.parametrize("dt", [1e-3, 1.0])
def test_open_port_generic_oscillator_10000_steps(dt: float) -> None:
    open_sys = _make_open_port_oscillator()
    z0 = as_f64([0.8, -0.5, 0.3])
    ts = jnp.arange(10001, dtype=jnp.float64) * dt

    def u_fn(t: jax.Array) -> jax.Array:
        return jnp.stack([0.8 * jnp.cos(0.7 * t), 1.5 + 0.3 * jnp.sin(0.2 * t)])

    integ = DiscreteGradientIntegrator(GonzalezDiscreteGradient())
    traj = integ.integrate(open_sys, z0, ts, u_ext_fn=u_fn)
    rep = audit_trajectory(open_sys, traj)
    rep.raise_if_failed()

    assert rep.passed is True
    assert rep.metrics["port_energy_balance_max_rel"] < 1e-13
    assert rep.metrics["sigma_int_step_min"] >= -1e-15
    assert rep.metrics["sigma_int_rate_min"] >= -1e-15
    assert rep.metrics["newton_residual_max"] <= 1e-13


def test_avf_and_itoh_abe_and_generalized_mielke_and_composed_systems() -> None:
    sys_rb = _make_rigid_body_thermal_bath()
    z0_rb = as_f64([1.1, -0.7, 0.9, 0.1])
    ts = jnp.linspace(0.0, 5.0, 26, dtype=jnp.float64)

    for dg in (AVFDiscreteGradient(num_quad=5), ItohAbeDiscreteGradient()):
        traj = DiscreteGradientIntegrator(dg).integrate(sys_rb, z0_rb, ts)
        rep = audit_trajectory(sys_rb, traj)
        rep.raise_if_failed()
        assert rep.metrics["energy_drift_max_rel"] < 1e-13
        assert rep.metrics["delta_s_min"] >= -1e-15

    # GeneralizedGenericSystem (Mielke cosh chemical isomerization)
    sp_chem = StateSpace.vector(dim=2, positive_mask=[True, True])
    pots_chem = ThermodynamicPotentials(
        energy_fn=lambda z, _p: z[0] + z[1],
        entropy_fn=lambda z, _p: -jnp.sum(z * (jnp.log(z) - 1.0)),
    )
    stoich = as_f64([-1.0, 1.0])
    gen_sys = GeneralizedGenericSystem(
        potentials=pots_chem,
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda z, xi, p: (
            4.0 * p[0] * jnp.sqrt(z[0] * z[1]) * (jnp.cosh(0.5 * jnp.dot(stoich, xi)) - 1.0)
        ),
        state_space=sp_chem,
    )
    traj_gen = DiscreteGradientIntegrator().integrate(
        gen_sys, as_f64([2.2, 0.4]), jnp.linspace(0.0, 4.0, 21, dtype=jnp.float64), params=as_f64([0.8])
    )
    audit_trajectory(gen_sys, traj_gen, params=as_f64([0.8])).raise_if_failed()

    # Composed system via compose_systems + thermal exchange
    osc_a = _make_open_port_oscillator().base
    osc_b = _make_open_port_oscillator().base
    heat = PortCoupling.thermal_exchange(
        0, 1, conductance=0.9, dir_a=as_f64([0.0, 0.0, 1.0]), dir_b=as_f64([0.0, 0.0, 1.0])
    )
    comp = compose_systems([osc_a, osc_b], [heat])
    traj_comp = DiscreteGradientIntegrator().integrate(
        comp,
        as_f64([0.7, -0.4, 0.8, -0.3, 0.5, -0.2]),
        jnp.linspace(0.0, 10.0, 21, dtype=jnp.float64),
    )
    audit_trajectory(comp, traj_comp, is_open=False).raise_if_failed()


def test_second_order_temporal_accuracy_convergence() -> None:
    sys = _make_rigid_body_thermal_bath()
    z0 = as_f64([1.3, -0.8, 0.6, 0.15])
    integ = DiscreteGradientIntegrator()
    t_end = 1.0

    ts_ref = jnp.linspace(0.0, t_end, 1281, dtype=jnp.float64)
    z_ref = integ.integrate(sys, z0, ts_ref).zs[-1]

    errs: list[float] = []
    ns = [20, 40, 80, 160]
    for n in ns:
        ts_n = jnp.linspace(0.0, t_end, n + 1, dtype=jnp.float64)
        z_n = integ.integrate(sys, z0, ts_n).zs[-1]
        errs.append(float(jnp.linalg.norm(z_n - z_ref)))

    # Ratios between halved dt must approach 4.0 (2nd-order global accuracy)
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    for ratio in ratios:
        assert ratio > 3.85


def test_matrix_free_gmres_large_dim_auto_dispatch_and_conservation() -> None:
    """Verify matrix-free GMRES path for N=270 (> 256) matches dense LU and preserves laws."""
    n_osc = 134  # 2 * 134 = 268 mechanical modes + 2 thermal energies = 270 > 256!
    dim = 2 * n_osc + 2
    space = StateSpace.vector(dim=dim)
    freqs = jnp.linspace(0.5, 2.0, n_osc, dtype=jnp.float64)

    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: (
            0.5 * jnp.sum(freqs * (z[:n_osc] ** 2) + z[n_osc : 2 * n_osc] ** 2)
            + z[-2]
            + z[-1]
        ),
        entropy_fn=lambda z, _p: jnp.log(z[-2]) + jnp.log(z[-1]),
    )

    class _SymplecticBlockPoisson(ExplicitPoissonOperator):
        pass

    # Matrix-free Poisson operator for N=270 without forming dense matrix during mv
    class _LargeSparsePoisson(jax.tree_util.Partial):  # dummy unused
        pass

    import equinox as eqx

    class _MatrixFreeHarmonicPoisson(eqx.Module):
        n_modes: int = eqx.field(static=True)
        is_canonical_jacobi: bool = eqx.field(default=True, static=True)

        def mv(
            self,
            z: jax.Array,
            v: jax.Array,
            params: object = None,
            grad_s: jax.Array | None = None,
        ) -> jax.Array:
            del z, params, grad_s
            m = self.n_modes
            return jnp.concatenate([v[m : 2 * m], -v[:m], as_f64([0.0, 0.0])], axis=0)

        def dense(
            self,
            z: jax.Array,
            params: object = None,
            grad_s: jax.Array | None = None,
        ) -> jax.Array:
            basis = jnp.eye(z.shape[0], dtype=jnp.float64)
            return jax.vmap(lambda e: self.mv(z, e, params, grad_s), out_axes=1)(basis)

    # Energy-conserving heat exchange channel between z[-2] and z[-1]
    ch = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda _z, v, _p, ge: jnp.asarray(
            [(ge[-1] if ge is not None else 1.0) * v[-2] - (ge[-2] if ge is not None else 1.0) * v[-1]],
            dtype=jnp.float64,
        ),
        apply_gamma_fn=lambda _z, q, _p: 0.8 * q,
    )
    sys_large = GenericSystem(
        potentials=pots,
        poisson=_MatrixFreeHarmonicPoisson(n_modes=n_osc),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )

    key = jax.random.PRNGKey(11)
    z0_mech = 0.2 * jax.random.normal(key, (2 * n_osc,), dtype=jnp.float64)
    z0 = jnp.concatenate([z0_mech, as_f64([1.5, 3.2])], axis=0)
    ts = jnp.linspace(0.0, 1.5, 6, dtype=jnp.float64)

    # linear_solver='auto' automatically selects GMRES since dim=270 > 256
    traj_auto = DiscreteGradientIntegrator(linear_solver="auto").integrate(sys_large, z0, ts)
    traj_dense = DiscreteGradientIntegrator(linear_solver="dense").integrate(sys_large, z0, ts)

    assert float(jnp.max(jnp.abs(traj_auto.zs - traj_dense.zs))) < 1e-12
    rep = audit_trajectory(sys_large, traj_auto)
    rep.raise_if_failed()


def test_adaptive_substepping_honest_logging_and_conservation() -> None:
    """Force coarse Newton non-convergence with tight max_newton_iters=5 so sub-stepping activates."""
    open_sys = _make_open_port_oscillator()
    sys = open_sys.base  # closed anharmonic thermo-oscillator with quartic stiffness
    z0 = as_f64([2.4, -2.8, 0.1])
    ts = as_f64([0.0, 2.0, 4.0])

    # With max_newton_iters=5 on a large nonlinear step dt=2.0, m=1 cannot reach 1e-13,
    # triggering adaptive fallback to m >= 2 substeps and logging exact substep counts honestly.
    integ = DiscreteGradientIntegrator(
        newton_tol=1e-13,
        max_newton_iters=5,
        max_substeps=8,
    )
    traj = integ.integrate(sys, z0, ts)
    assert float(jnp.max(traj.ledger.substeps)) >= 2.0

    rep = audit_trajectory(sys, traj)
    rep.raise_if_failed()
    assert rep.metrics["energy_drift_max_rel"] < 1e-13
    assert rep.metrics["delta_s_min"] >= -1e-15
