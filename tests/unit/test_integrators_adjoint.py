"""Unit tests for custom_vjp IFT adjoints, eqx.filter_grad, GMRES adjoints, and O(1) Newton memory."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from dgeneric.core.operators import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    FourBracketOnsager,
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
from dgeneric.inference.adjoint import trajectory_value_and_grad
from dgeneric.integrators import (
    DiscreteGradientIntegrator,
    PositivityLogIntegrator,
    ReversibleIrreversibleSplitting,
)
from dgeneric.precision import as_f64


def _fourth_order_central_fd_vec(
    fn: object,
    x: jax.Array,
    eps: float = 5e-4,
) -> jax.Array:
    """4th-order Richardson-extrapolated central finite-difference gradient ($O(\\varepsilon^4)$)."""
    f_call = fn  # type: ignore[assignment]
    dim = x.shape[0]
    grads: list[jax.Array] = []
    for i in range(dim):
        ei = jnp.zeros_like(x).at[i].set(1.0)
        f_p1 = f_call(x + eps * ei)  # type: ignore[operator]
        f_m1 = f_call(x - eps * ei)  # type: ignore[operator]
        f_p2 = f_call(x + 2.0 * eps * ei)  # type: ignore[operator]
        f_m2 = f_call(x - 2.0 * eps * ei)  # type: ignore[operator]
        deriv = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * eps)
        grads.append(deriv)
    return jnp.stack(grads)


def _make_parametric_thermo_oscillator() -> GenericSystem:
    """Parametric anharmonic thermo-oscillator with params = {'k': ..., 'anharm': ..., 'gamma': ...}."""
    space = StateSpace.vector(dim=3)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, p: (
            0.5 * (z[1] ** 2)
            + 0.5 * p["k"] * (z[0] ** 2)
            + 0.25 * p["anharm"] * (z[0] ** 4)
            + jnp.exp(z[2] / 1.5)
        ),
        entropy_fn=lambda z, _p: z[2],
    )
    poisson = ExplicitPoissonOperator(
        matrix_fn=lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, p: jnp.sqrt(p["gamma"])
        * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        noise_dim=2,
    )
    return GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)


def test_ift_trajectory_grad_matches_high_order_fd_to_1e_minus_10_all_integrators() -> None:
    """Verify < 1e-10 relative gradient match on BOTH z0 and params across all 3 integrators."""
    sys = _make_parametric_thermo_oscillator()
    z0 = as_f64([0.9, -0.6, 0.25])
    params = {"k": as_f64(1.7), "anharm": as_f64(0.35), "gamma": as_f64(0.45)}
    ts = jnp.linspace(0.0, 1.2, 9, dtype=jnp.float64)
    target = as_f64([0.2, 0.1, 0.5])

    for integ in (
        DiscreteGradientIntegrator(),
        ReversibleIrreversibleSplitting(reversible_mode="discrete_gradient"),
        ReversibleIrreversibleSplitting(
            reversible_mode="symplectic_midpoint", modified_energy_correction=True
        ),
    ):

        def rollout_loss(zz: jax.Array, pp: dict[str, jax.Array], _in: object = integ) -> jax.Array:
            traj = _in.integrate(sys, zz, ts, params=pp)  # type: ignore[attr-defined]
            diff = traj.zs[-1] - target
            return 0.5 * jnp.sum(diff**2) + 0.1 * jnp.mean(traj.zs[:, 0] ** 2)

        _loss, (gz_ad, gp_ad) = jax.jit(
            lambda zz, pp, fn=rollout_loss: trajectory_value_and_grad(fn, zz, pp)
        )(z0, params)

        gz_fd = _fourth_order_central_fd_vec(lambda zz, fn=rollout_loss: fn(zz, params), z0)
        rel_err_z = float(jnp.linalg.norm(gz_ad - gz_fd) / jnp.linalg.norm(gz_fd))
        assert rel_err_z < 1e-10

        p_vec = jnp.stack([params["k"], params["anharm"], params["gamma"]])
        gp_vec_ad = jnp.stack([gp_ad["k"], gp_ad["anharm"], gp_ad["gamma"]])
        gp_fd = _fourth_order_central_fd_vec(
            lambda pv, fn=rollout_loss: fn(
                z0, {"k": pv[0], "anharm": pv[1], "gamma": pv[2]}
            ),
            p_vec,
        )
        rel_err_p = float(jnp.linalg.norm(gp_vec_ad - gp_fd) / jnp.linalg.norm(gp_fd))
        assert rel_err_p < 1e-10


def test_positivity_log_integrator_ift_gradients_match_fd_and_complex_step_ode() -> None:
    """Verify IFT gradients through PositivityLogIntegrator on Mielke cosh chemical kinetics."""
    sp = StateSpace.vector(dim=2, positive_mask=[True, True])
    stoich = as_f64([-1.0, 1.0])
    gen_sys = GeneralizedGenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: z[0] + z[1],
            entropy_fn=lambda z, _p: -jnp.sum(z * (jnp.log(z) - 1.0)),
        ),
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda z, xi, p: (
            4.0 * p[0] * jnp.sqrt(z[0] * z[1]) * (jnp.cosh(0.5 * jnp.dot(stoich, xi)) - 1.0)
        ),
        state_space=sp,
    )
    integ = PositivityLogIntegrator()
    z0 = as_f64([1.8, 0.35])
    params = as_f64([0.9])
    ts = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64)

    def loss_fn(zz: jax.Array, pp: jax.Array) -> jax.Array:
        traj = integ.integrate(gen_sys, zz, ts, params=pp)
        return jnp.sum((traj.zs[-1] - as_f64([1.1, 1.05])) ** 2)

    _val, (gz_ad, gp_ad) = jax.jit(lambda zz, pp: trajectory_value_and_grad(loss_fn, zz, pp))(
        z0, params
    )
    gz_fd = _fourth_order_central_fd_vec(lambda zz: loss_fn(zz, params), z0)
    gp_fd = _fourth_order_central_fd_vec(lambda pp: loss_fn(z0, pp), params)

    assert float(jnp.linalg.norm(gz_ad - gz_fd) / jnp.linalg.norm(gz_fd)) < 1e-10
    assert float(jnp.linalg.norm(gp_ad - gp_fd) / jnp.linalg.norm(gp_fd)) < 1e-10

    # Also verify exact complex-step derivative (eps_cs = 1e-20, zero subtractive cancellation!)
    # against our IFT custom_vjp on the nonlinear implicit isomerization step equation!
    import numpy as np

    dt = 0.25

    def _complex_res(
        dy_v: np.ndarray, z_c: np.ndarray, p_c: np.ndarray
    ) -> np.ndarray:
        stoich_c = np.array([-1.0, 1.0], dtype=np.complex128)
        z_next = z_c * np.exp(dy_v)
        small = np.abs(dy_v) < 1e-5
        safe_dy = np.where(small, 1.0 + 0.0j, dy_v)
        bar_d = z_c * np.where(
            small,
            1.0 + dy_v * (0.5 + dy_v * (1.0 / 6.0 + dy_v / 24.0)),
            np.expm1(safe_dy) / safe_dy,
        )
        z_geom = z_c * np.exp(0.5 * dy_v)
        dz = z_next - z_c
        z_mid = 0.5 * (z_c + z_next)
        s_diff = -np.sum(z_next * (np.log(z_next) - 1.0)) + np.sum(z_c * (np.log(z_c) - 1.0))
        g_mid = -np.log(z_mid)
        norm2 = np.sum(dz * dz)
        bar_gs_z = g_mid + ((s_diff - np.sum(g_mid * dz)) / norm2) * dz
        bar_ge_eta = bar_d
        bar_gs_eta = bar_d * bar_gs_z
        u_e = bar_ge_eta / np.sqrt(np.sum(bar_ge_eta * bar_ge_eta))
        gs_eta_perp = bar_gs_eta - u_e * np.sum(u_e * bar_gs_eta)
        xi = gs_eta_perp / bar_d
        aff = np.sum(stoich_c * xi)
        m_z = 2.0 * p_c[0] * np.sqrt(z_geom[0] * z_geom[1]) * np.sinh(0.5 * aff) * stoich_c
        v_raw = m_z / bar_d
        v_eta = v_raw - u_e * np.sum(u_e * v_raw)
        return dy_v - dt * v_eta

    def _complex_step_implicit_isomerization(z_c: np.ndarray, p_c: np.ndarray) -> np.ndarray:
        # Independent complex128 Newton solver for PositivityLogIntegrator step on A <-> B
        dy = np.array([-0.15, 0.15], dtype=np.complex128)
        eps_j = 1e-8
        for _ in range(30):
            res = _complex_res(dy, z_c, p_c)
            j_cols = []
            for j in range(2):
                ej = np.zeros(2, dtype=np.complex128)
                ej[j] = eps_j
                j_cols.append((_complex_res(dy + ej, z_c, p_c) - res) / eps_j)
            jac_c = np.column_stack(j_cols)
            dy = dy - np.linalg.solve(jac_c, res)
        return z_c * np.exp(dy)

    jac_step_ad = jax.jacrev(lambda zz: integ.step(gen_sys, zz, dt, params))(z0)
    jac_step_p_ad = jax.jacrev(lambda pp: integ.step(gen_sys, z0, dt, pp))(params)

    eps_cs = 1e-20
    z0_np = np.asarray(z0, dtype=np.complex128)
    p0_np = np.asarray(params, dtype=np.complex128)
    jac_cs_z = np.column_stack(
        [
            np.imag(
                _complex_step_implicit_isomerization(
                    z0_np + 1j * eps_cs * np.eye(2)[j], p0_np
                )
            )
            / eps_cs
            for j in range(2)
        ]
    )
    jac_cs_p = (
        np.imag(_complex_step_implicit_isomerization(z0_np, p0_np + 1j * eps_cs))[:, None]
        / eps_cs
    )

    assert float(jnp.max(jnp.abs(jac_step_ad - as_f64(jac_cs_z)))) < 1e-13
    assert float(jnp.max(jnp.abs(jac_step_p_ad - as_f64(jac_cs_p)))) < 1e-13


class _LearnableEnergyMod(eqx.Module):
    stiffness: jax.Array

    def __call__(self, z: jax.Array, _p: object) -> jax.Array:
        return 0.5 * (z[1] ** 2) + 0.5 * self.stiffness * (z[0] ** 2) + jnp.exp(z[2])


class _LearnableMetricMod(eqx.Module):
    sqrt_gamma: jax.Array

    def __call__(self, _z: jax.Array, _p: object) -> jax.Array:
        return self.sqrt_gamma * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


class _LearnablePortOpMod(eqx.Module):
    gain: jax.Array

    def __call__(
        self, _z: jax.Array, u: jax.Array, _p: object, _ge: jax.Array, _gs: jax.Array
    ) -> jax.Array:
        return jnp.stack([as_f64(0.0), self.gain * u[0], as_f64(0.0)])


def test_eqx_filter_grad_through_learnable_port_generic_module() -> None:
    """Verify eqx.filter_grad differentiates cleanly into learnable Equinox system leaves."""
    sp = StateSpace.vector(dim=3)
    poisson = ExplicitPoissonOperator(
        lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )

    def build_model(k: jax.Array, sg: jax.Array, gain: jax.Array) -> PortGenericSystem:
        pots = ThermodynamicPotentials(
            energy_fn=_LearnableEnergyMod(k),
            entropy_fn=lambda z, _p: z[2],
        )
        base = GenericSystem(
            potentials=pots,
            poisson=poisson,
            onsager=FourBracketOnsager(_LearnableMetricMod(sg), noise_dim=2),
            state_space=sp,
        )
        return PortGenericSystem(
            base=base,
            port_operator_fn=_LearnablePortOpMod(gain),
            port_power_fn=lambda z, u, _p: z[1] * gain * u[0],
        )

    k0 = as_f64(1.8)
    sg0 = as_f64(0.5)
    gain0 = as_f64(0.7)
    model = build_model(k0, sg0, gain0)

    z0 = as_f64([0.6, -0.5, 0.2])
    ts = jnp.linspace(0.0, 0.8, 5, dtype=jnp.float64)

    def u_fn(t: jax.Array) -> jax.Array:
        return jnp.asarray([jnp.cos(t)], dtype=jnp.float64)

    integ = DiscreteGradientIntegrator()

    def model_loss(m: PortGenericSystem) -> jax.Array:
        traj = integ.integrate(m, z0, ts, u_ext_fn=u_fn)
        return jnp.sum(traj.zs[-1] ** 2)

    g_mod = eqx.filter_jit(eqx.filter_grad(model_loss))(model)
    gk_mod = g_mod.base.potentials.energy_fn.stiffness  # type: ignore[attr-defined]
    gsg_mod = g_mod.base.onsager.metric_factor_fn.sqrt_gamma  # type: ignore[union-attr]
    ggain_mod = g_mod.port_operator_fn.gain  # type: ignore[attr-defined]

    vec0 = jnp.stack([k0, sg0, gain0])
    g_fd = _fourth_order_central_fd_vec(
        lambda v: model_loss(build_model(v[0], v[1], v[2])),
        vec0,
    )
    g_ad = jnp.stack([gk_mod, gsg_mod, ggain_mod])
    assert float(jnp.linalg.norm(g_ad - g_fd) / jnp.linalg.norm(g_fd)) < 1e-10


def test_matrix_free_gmres_ift_adjoint_matches_dense_lu() -> None:
    """Verify matrix-free GMRES backward pass matches exact dense LU IFT gradients."""
    dim = 12
    space = StateSpace.vector(dim=dim)
    stiff = jnp.linspace(1.0, 3.0, 5, dtype=jnp.float64)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, p: (
            0.5 * jnp.sum((p[0] * stiff) * (z[:5] ** 2) + z[5:10] ** 2) + z[10] + z[11]
        ),
        entropy_fn=lambda z, _p: jnp.log(z[10]) + jnp.log(z[11]),
    )
    j_mat = jnp.zeros((dim, dim), dtype=jnp.float64)
    j_mat = j_mat.at[:5, 5:10].set(jnp.eye(5, dtype=jnp.float64))
    j_mat = j_mat.at[5:10, :5].set(-jnp.eye(5, dtype=jnp.float64))

    ch = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda _z, v, _p, _ge: jnp.asarray([v[10] - v[11]], dtype=jnp.float64),
        apply_gamma_fn=lambda _z, q, p: p[1] * q,
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(lambda _z, _p: j_mat),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )

    z0 = jnp.concatenate([jnp.linspace(-0.4, 0.5, 10, dtype=jnp.float64), as_f64([1.4, 2.6])])
    params = as_f64([1.2, 0.7])
    ts = jnp.linspace(0.0, 0.6, 5, dtype=jnp.float64)

    integ_gmres = DiscreteGradientIntegrator(linear_solver="gmres")
    integ_dense = DiscreteGradientIntegrator(linear_solver="dense")

    gz_gmres, gp_gmres = jax.grad(
        lambda zz, pp: jnp.sum(integ_gmres.integrate(sys, zz, ts, params=pp).zs[-1] ** 2),
        argnums=(0, 1),
    )(z0, params)
    gz_dense, gp_dense = jax.grad(
        lambda zz, pp: jnp.sum(integ_dense.integrate(sys, zz, ts, params=pp).zs[-1] ** 2),
        argnums=(0, 1),
    )(z0, params)

    assert float(jnp.max(jnp.abs(gz_gmres - gz_dense))) < 1e-11
    assert float(jnp.max(jnp.abs(gp_gmres - gp_dense))) < 1e-11


def test_o1_memory_invariance_wrt_max_newton_iters() -> None:
    """Verify backward residual tape size is strictly O(1) wrt max_newton_iters (10 vs 500)."""
    sys = _make_parametric_thermo_oscillator()
    z0 = as_f64([0.8, -0.5, 0.2])
    params = {"k": as_f64(1.5), "anharm": as_f64(0.25), "gamma": as_f64(0.4)}
    ts = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)

    integ_10 = DiscreteGradientIntegrator(max_newton_iters=10, max_substeps=1)
    integ_500 = DiscreteGradientIntegrator(max_newton_iters=500, max_substeps=1)

    # Extract residual PyTrees captured by jax.vjp on single step: must be identical
    # regardless of max_newton_iters (10 vs 500) because Newton runs inside while_loop
    # and custom_vjp saves ONLY (z_star, z_prev, dyn_theta)!
    prim_10, vjp_10 = jax.vjp(lambda zz, pp: integ_10.step(sys, zz, 0.2, pp), z0, params)
    prim_500, vjp_500 = jax.vjp(lambda zz, pp: integ_500.step(sys, zz, 0.2, pp), z0, params)

    assert jnp.allclose(prim_10, prim_500, atol=1e-15)
    leaves_10 = jax.tree_util.tree_leaves(vjp_10)
    leaves_500 = jax.tree_util.tree_leaves(vjp_500)
    bytes_10 = sum(x.nbytes for x in leaves_10 if hasattr(x, "nbytes"))
    bytes_500 = sum(x.nbytes for x in leaves_500 if hasattr(x, "nbytes"))
    assert len(leaves_10) == len(leaves_500)
    assert bytes_10 == bytes_500

    # Also verify full trajectory jaxpr equation count does NOT scale with max_newton_iters
    jaxpr_10 = jax.make_jaxpr(
        jax.grad(lambda zz: jnp.sum(integ_10.integrate(sys, zz, ts, params=params).zs[-1] ** 2))
    )(z0)
    jaxpr_500 = jax.make_jaxpr(
        jax.grad(lambda zz: jnp.sum(integ_500.integrate(sys, zz, ts, params=params).zs[-1] ** 2))
    )(z0)
    assert len(jaxpr_10.eqns) == len(jaxpr_500.eqns)


def test_ift_adjoint_through_ledger_sigma_int_port_power_and_entropy_flux() -> None:
    """Verify exact IFT gradients wrt z0 and params on ledger.{sigma_int,port_power,port_entropy_flux}."""
    base = _make_parametric_thermo_oscillator()
    open_sys = PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, p, ge, _gs: jnp.stack(
            [as_f64(0.0), p["k"] * u[0], u[1] / ge[2]]
        ),
        port_power_fn=lambda z, u, p: base.potentials.grad_energy(z, p)[1] * p["k"] * u[0] + u[1],
        port_entropy_flux_fn=lambda z, u, p: u[1] / base.potentials.grad_energy(z, p)[2],
    )
    z0 = as_f64([0.8, -0.6, 0.3])
    params = {"k": as_f64(1.5), "anharm": as_f64(0.3), "gamma": as_f64(0.5)}
    ts = jnp.linspace(0.0, 0.8, 5, dtype=jnp.float64)

    def u_fn(t: jax.Array) -> jax.Array:
        return jnp.stack([0.7 * jnp.cos(t), 0.25 + 0.1 * jnp.sin(t)])

    for integ in (
        DiscreteGradientIntegrator(),
        DiscreteGradientIntegrator(max_newton_iters=4, max_substeps=4),
        ReversibleIrreversibleSplitting(),
        PositivityLogIntegrator(),
    ):

        def ledger_loss(
            zz: jax.Array, pp: dict[str, jax.Array], _in: object = integ
        ) -> jax.Array:
            tr = _in.integrate(open_sys, zz, ts, params=pp, u_ext_fn=u_fn)  # type: ignore[attr-defined]
            return (
                1.3 * jnp.sum(tr.ledger.sigma_int)
                + 0.7 * jnp.sum(tr.ledger.port_power**2)
                - 0.4 * jnp.sum(tr.ledger.port_entropy_flux)
                + 0.2 * jnp.sum(tr.zs[-1] ** 2)
            )

        gz_ad, gp_ad = jax.grad(ledger_loss, argnums=(0, 1))(z0, params)
        gz_fd = _fourth_order_central_fd_vec(lambda zz, fn=ledger_loss: fn(zz, params), z0)
        pv = jnp.stack([params["k"], params["anharm"], params["gamma"]])
        gp_v = jnp.stack([gp_ad["k"], gp_ad["anharm"], gp_ad["gamma"]])
        gp_fd = _fourth_order_central_fd_vec(
            lambda v, fn=ledger_loss: fn(z0, {"k": v[0], "anharm": v[1], "gamma": v[2]}),
            pv,
        )
        assert float(jnp.linalg.norm(gz_ad - gz_fd) / jnp.linalg.norm(gz_fd)) < 1e-10
        assert float(jnp.linalg.norm(gp_v - gp_fd) / jnp.linalg.norm(gp_fd)) < 1e-10
