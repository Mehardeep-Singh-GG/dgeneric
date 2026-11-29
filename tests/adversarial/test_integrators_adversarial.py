"""Independent adversarial breaker tests for Phase 2 integrators & IFT adjoints."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from dgeneric.precision import PrecisionError

integ_mod = pytest.importorskip("dgeneric.integrators")
pos_mod = pytest.importorskip("dgeneric.integrators.positivity")

from dgeneric.core import (  # noqa: E402
    AVFDiscreteGradient,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    GenericSystem,
    PortGenericSystem,
    StateSpace,
    ThermodynamicPotentials,
)
from dgeneric.verify.auditor import audit_trajectory  # noqa: E402

DiscreteGradientIntegrator = integ_mod.DiscreteGradientIntegrator
PositivityLogIntegrator = integ_mod.PositivityLogIntegrator
ReversibleIrreversibleSplitting = integ_mod.ReversibleIrreversibleSplitting


def _build_port_oscillator() -> PortGenericSystem:
    def e_fn(z: Array, p: Any) -> Array:
        k = 1.5 if p is None else p["k"]
        return 0.5 * z[1] ** 2 + 0.5 * k * z[0] ** 2 + 0.25 * z[0] ** 4 + jnp.exp(z[2])

    def s_fn(z: Array, _p: Any) -> Array:
        return z[2]

    l_mat = jnp.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)

    def m_mat(z: Array, p: Any) -> Array:
        gam = 0.4 if p is None else p["gamma"]
        ge = jax.grad(lambda zz: e_fn(zz, p))(z)
        c = jnp.array([0.0, ge[2], -ge[1]], dtype=jnp.float64) / ge[2]
        return gam * jnp.outer(c, c)

    base = GenericSystem(
        potentials=ThermodynamicPotentials(e_fn, s_fn),
        poisson=ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
        onsager=ExplicitOnsagerOperator(m_mat, noise_dim=0),
        state_space=StateSpace.vector(3),
    )
    return PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.array(
            [0.0, u["F"], u["Q"]], dtype=jnp.float64
        ),
        port_power_fn=lambda z, u, _p: z[1] * u["F"] + jnp.exp(z[2]) * u["Q"],
        port_entropy_flux_fn=lambda _z, u, _p: u["Q"],
    )


def test_ift_adjoint_propagates_exact_gradients_through_ledger_sigma_int_and_port_power() -> None:
    """Adversarial breaker: differentiating a loss depending on ledger.sigma_int,
    ledger.port_power, or ledger.port_entropy_flux MUST return exact IFT gradients
    matching central FD (never silently drop cotangents[3:6] to 0.0!).
    """
    sys = _build_port_oscillator()
    z0 = jnp.array([1.2, -0.5, 0.3], dtype=jnp.float64)
    p0 = {"k": jnp.float64(1.5), "gamma": jnp.float64(0.4)}
    ts = jnp.linspace(0.0, 0.4, 5, dtype=jnp.float64)
    u_fn = lambda t: {"F": 0.3 * jnp.cos(t), "Q": 0.05 * jnp.sin(t)}  # noqa: E731
    dg = DiscreteGradientIntegrator(dg=AVFDiscreteGradient(num_quad=4))
    eps = 1e-6

    for field_name in ("sigma_int", "port_power"):
        loss_fn = lambda pp, fn=field_name: jnp.sum(  # noqa: E731
            getattr(dg.integrate(sys, z0, ts, params=pp, u_ext_fn=u_fn).ledger, fn)
        )
        g_ad = float(jax.grad(loss_fn)(p0)["k"])
        g_fd = (
            float(loss_fn({"k": p0["k"] + eps, "gamma": p0["gamma"]}))
            - float(loss_fn({"k": p0["k"] - eps, "gamma": p0["gamma"]}))
        ) / (2.0 * eps)
        assert abs(g_fd) > 1e-3
        assert abs(g_ad - g_fd) / abs(g_fd) < 1e-7, (
            f"ledger.{field_name} IFT gradient dropped/wrong: ad={g_ad:.6e} vs fd={g_fd:.6e}"
        )


def test_exprel_first_and_second_derivatives_smooth_across_switch_boundary() -> None:
    """Adversarial breaker: _exprel 1st & 2nd derivatives across small-x & switch
    boundaries must not suffer catastrophic cancellation from (x e^x - (e^x - 1))/x^2.
    """
    _exprel = pos_mod._exprel
    for xval in (
        0.0,
        1e-4 - 1e-11,
        1e-4 + 1e-11,
        -1e-4 - 1e-11,
        0.05,
        0.25 - 1e-10,
        0.25 + 1e-10,
        -0.25 - 1e-10,
        -0.25 + 1e-10,
    ):
        x = jnp.float64(xval)
        d1 = float(jax.grad(_exprel)(x))
        d2 = float(jax.grad(jax.grad(_exprel))(x))
        # Independent exact Taylor / closed-form reference
        if abs(xval) < 1e-2:
            t1 = 0.5 + xval / 3.0 + xval**2 / 8.0 + xval**3 / 30.0 + xval**4 / 144.0
            t2 = 1.0 / 3.0 + xval / 4.0 + xval**2 / 10.0 + xval**3 / 36.0
        else:
            ex = float(jnp.exp(xval))
            t1 = (xval * ex - (ex - 1.0)) / (xval**2)
            t2 = ((xval**2 - 2.0 * xval + 2.0) * ex - 2.0) / (xval**3)
        assert abs(d1 - t1) < 1e-13, f"_exprel d1 err at x={xval}: {abs(d1 - t1):.3e}"
        assert abs(d2 - t2) < 1e-11, f"_exprel d2 err at x={xval}: {abs(d2 - t2):.3e}"


def test_nonconvergent_newton_reported_honestly_and_rejected_by_audit_trajectory() -> None:
    """Verify a deliberately under-iterated nonlinear step honestly logs its large
    newton_residual so audit_trajectory catches and REJECTS it (zero silent failures).
    """
    sys = _build_port_oscillator().base
    dg_starved = DiscreteGradientIntegrator(
        dg=AVFDiscreteGradient(num_quad=4), max_newton_iters=1, max_substeps=1
    )
    traj = dg_starved.integrate(
        sys, jnp.array([1.5, -0.8, 0.3], dtype=jnp.float64), jnp.array([0.0, 2.0], dtype=jnp.float64)
    )
    rep = audit_trajectory(sys, traj)
    assert rep.passed is False
    assert rep.checks["newton_convergence"] is False
    assert rep.metrics["newton_residual_max"] > 1e-3


def test_integrators_strict_float32_positivity_and_time_grid_breakers() -> None:
    sys = _build_port_oscillator().base
    z0 = jnp.array([1.0, -0.5, 0.2], dtype=jnp.float64)
    ts = jnp.array([0.0, 0.1, 0.2], dtype=jnp.float64)

    for integ in (
        DiscreteGradientIntegrator(),
        PositivityLogIntegrator(),
        ReversibleIrreversibleSplitting(),
    ):
        with pytest.raises(PrecisionError):
            integ.integrate(sys, jnp.array([1.0, -0.5, 0.2], dtype=jnp.float32), ts)
        with pytest.raises(PrecisionError):
            integ.integrate(sys, z0, jnp.array([0.0, 0.1], dtype=jnp.float32))
        with pytest.raises(ValueError):
            integ.integrate(sys, z0, jnp.array([0.0, 0.2, 0.1], dtype=jnp.float64))
        with pytest.raises(ValueError):
            integ.step(sys, z0, -0.1)

    # Initial positivity breach MUST raise ValueError
    sys_pos = GenericSystem(
        potentials=sys.potentials,
        poisson=sys.poisson,
        onsager=sys.onsager,
        state_space=StateSpace.vector(3, positive_mask=[True, False, False]),
    )
    with pytest.raises(ValueError):
        PositivityLogIntegrator().step(sys_pos, jnp.array([0.0, -0.5, 0.2], dtype=jnp.float64), 0.1)
    with pytest.raises(ValueError):
        DiscreteGradientIntegrator().step(
            sys_pos, jnp.array([-0.1, -0.5, 0.2], dtype=jnp.float64), 0.1
        )
