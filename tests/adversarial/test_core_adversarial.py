"""Independent adversarial breaker tests for Phase 1 Core Algebraic IR (dgeneric.core)."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from dgeneric.precision import PrecisionError
from dgeneric.verify.auditor import AuditError, audit_system

core = pytest.importorskip("dgeneric.core")


def test_auditor_rejects_injected_non_jacobi_explicit_poisson_and_flags_4d_skew_projection() -> None:
    """Verify auditor.py REJECTS an injected non-Jacobi ExplicitPoissonOperator (with exact
    analytical Jacobiator = 2.0) and handles 4D SkewProjectionPoissonOperator per ADR-003.
    """
    def non_jacobi_3d(z: Array, _p: Any) -> Array:
        return jnp.array(
            [
                [0.0, 1.0, z[0]],
                [-1.0, 0.0, z[1]],
                [-z[0], -z[1], 0.0],
            ],
            dtype=jnp.float64,
        )

    bad_sys = core.GenericSystem(
        potentials=core.ThermodynamicPotentials(
            energy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
            entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
        ),
        poisson=core.ExplicitPoissonOperator(non_jacobi_3d, is_canonical_jacobi=True),
        onsager=core.ZeroOnsagerOperator(),
        state_space=core.StateSpace.vector(3),
    )
    rep_bad = audit_system(bad_sys, jnp.array([0.8, -1.4, 0.5], dtype=jnp.float64))
    assert rep_bad.passed is False
    assert rep_bad.checks["jacobi_identity"] is False
    assert rep_bad.checks["jacobi_label_honest"] is False
    assert abs(rep_bad.metrics["jacobi_max_abs"] - 2.0) < 1e-14
    with pytest.raises(AuditError):
        rep_bad.raise_if_failed()

    # 4D SkewProjectionPoissonOperator with nonlinear entropy violates Jacobi -> honest QuasiPoisson
    l0_4 = jnp.array(
        [
            [0.0, 1.0, 0.3, -0.7],
            [-1.0, 0.0, 0.5, 0.2],
            [-0.3, -0.5, 0.0, 1.1],
            [0.7, -0.2, -1.1, 0.0],
        ],
        dtype=jnp.float64,
    )
    proj_op = core.SkewProjectionPoissonOperator(raw_skew_fn=lambda _z, _p: l0_4)
    assert proj_op.is_canonical_jacobi is False
    proj_sys = core.GenericSystem(
        potentials=core.ThermodynamicPotentials(
            energy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
            entropy_fn=lambda z, _p: jnp.sum(z**3 / 3.0 + z**2 / 2.0),
        ),
        poisson=proj_op,
        onsager=core.ZeroOnsagerOperator(),
        state_space=core.StateSpace.vector(4),
    )
    z4 = jnp.array([1.1, -0.6, 0.9, 1.5], dtype=jnp.float64)
    rep_strict = audit_system(proj_sys, z4, require_jacobi=True)
    rep_quasi = audit_system(proj_sys, z4, require_jacobi=False)
    assert rep_strict.passed is False
    assert rep_strict.metrics["jacobi_max_abs"] > 0.1
    assert rep_quasi.passed is True
    assert rep_quasi.checks["poisson_degeneracy"] is True
    assert rep_quasi.checks["jacobi_label_honest"] is True


def test_gonzalez_and_itoh_abe_zero_step_smooth_first_and_second_order_ad() -> None:
    """Verify zero 0/0 NaNs at ||dz|| == 0 under 1st- and 2nd-order jax.grad / jax.hessian."""
    def fn(z: Array, p: dict[str, Array]) -> Array:
        return p["a"] * jnp.sum(z**3) + p["b"] * jnp.exp(0.4 * z[0] - 0.2 * z[1])

    z0 = jnp.array([0.8, -0.5], dtype=jnp.float64)
    p = {"a": jnp.float64(1.2), "b": jnp.float64(0.9)}
    g_exact = jax.grad(lambda zz: fn(zz, p))(z0)

    for dg in (
        core.GonzalezDiscreteGradient(),
        core.AVFDiscreteGradient(),
        core.ItohAbeDiscreteGradient(),
    ):
        val = dg(fn, z0, z0, p)
        assert float(jnp.max(jnp.abs(val - g_exact))) < 1e-15

        j_zp = jax.jacfwd(lambda zp, _dg=dg: _dg(fn, z0, zp, p))(z0)
        h_zp = jax.hessian(lambda zp, _dg=dg: jnp.sum(_dg(fn, z0, zp, p)))(z0)
        gp = jax.grad(lambda pp, _dg=dg: jnp.sum(_dg(fn, z0, z0, pp)))(p)

        assert bool(jnp.all(jnp.isfinite(j_zp)))
        assert bool(jnp.all(jnp.isfinite(h_zp)))
        assert bool(jnp.isfinite(gp["a"]) and jnp.isfinite(gp["b"]))


def test_four_bracket_onsager_zero_gradient_and_collinear_casimirs_stay_finite_under_ad() -> None:
    """Adversarial breaker: stationary energy point grad_E == 0 and collinear/near-collinear
    Casimirs must remain PSD, energy-conserving, and NaN-free under jax.grad.
    """
    b_mat = jnp.array([[1.0, 0.2], [-0.3, 0.9], [0.4, -0.5]], dtype=jnp.float64)
    op0 = core.FourBracketOnsager(
        metric_factor_fn=lambda z, _p: b_mat * (1.0 + 0.1 * z[0]),
        noise_dim=2,
    )
    z_zero = jnp.zeros((3,), dtype=jnp.float64)
    v = jnp.array([1.0, -2.0, 0.5], dtype=jnp.float64)
    dw = jnp.array([0.7, -0.3], dtype=jnp.float64)

    g_mv = jax.grad(lambda zz: jnp.sum(op0.mv(zz, v, grad_e=zz)))(z_zero)
    g_nmv = jax.grad(lambda zz: jnp.sum(op0.noise_mv(zz, dw, grad_e=zz)))(z_zero)
    assert bool(jnp.all(jnp.isfinite(g_mv)))
    assert bool(jnp.all(jnp.isfinite(g_nmv)))

    # Exact collinear Casimir (grad_C == grad_E)
    z1 = jnp.array([1.2, -0.7, 0.5], dtype=jnp.float64)
    op_col = core.FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: b_mat,
        casimir_grad_fns=(lambda zz, _p: zz,),
        noise_dim=2,
    )
    assert float(jnp.max(jnp.abs(op_col.mv(z1, z1, grad_e=z1)))) < 1e-15
    eigs = jnp.linalg.eigvalsh(op_col.dense(z1, grad_e=z1))
    assert float(jnp.min(eigs)) >= -1e-15
    g_col = jax.grad(lambda zz: jnp.sum(op_col.noise_mv(zz, dw, grad_e=zz)))(z1)
    assert bool(jnp.all(jnp.isfinite(g_col)))


def test_compose_systems_preserves_eqx_filter_grad_through_trainable_modules() -> None:
    """Adversarial breaker: eqx.filter_grad on a composed PortGenericSystem MUST propagate
    exact non-zero gradients to trainable eqx.Module parameters inside BOTH PortCoupling
    (coupling_L_fn) AND subsystem ThermodynamicPotentials (energy_fn).
    """

    class TrainableCoupling(eqx.Module):
        w: Array

        def __call__(self, z_a: Array, z_b: Array, _params: Any) -> Array:
            del z_a, z_b
            return self.w * jnp.array([[1.0, -0.5], [0.2, 0.7]], dtype=jnp.float64)

    class TrainableEnergy(eqx.Module):
        k: Array

        def __call__(self, z: Array, _params: Any) -> Array:
            return 0.5 * self.k * jnp.sum(z * z * jnp.array([1.0, 2.0], dtype=jnp.float64))

    def build_composed(w_val: Array, k_val: Array) -> Any:
        s0 = core.GenericSystem(
            core.ThermodynamicPotentials(
                TrainableEnergy(k=k_val),
                lambda z, _p: jnp.sum(jnp.log(z + 4.0)),
            ),
            core.ZeroPoissonOperator(),
            core.ZeroOnsagerOperator(),
            core.StateSpace.vector(2),
        )
        s1 = core.GenericSystem(
            core.ThermodynamicPotentials(
                lambda z, _p: 0.5 * jnp.sum(z * z * jnp.array([3.0, 0.5], dtype=jnp.float64)),
                lambda z, _p: jnp.sum(jnp.log(z + 4.0)),
            ),
            core.ZeroPoissonOperator(),
            core.ZeroOnsagerOperator(),
            core.StateSpace.vector(2),
        )
        coup = core.PortCoupling(0, 1, coupling_L_fn=TrainableCoupling(w=w_val))
        return core.compose_systems([s0, s1], [coup])

    w0 = jnp.float64(0.3)
    k0 = jnp.float64(1.7)
    z = jnp.array([1.1, -0.5, 0.8, 1.3], dtype=jnp.float64)
    comp = build_composed(w0, k0)

    # Exact reference gradients via direct construction
    ref_dw, ref_dk = jax.grad(
        lambda w, k: jnp.sum(build_composed(w, k).rhs(z) ** 2), argnums=(0, 1)
    )(w0, k0)

    # Differentiating the already-built composed Equinox PyTree must match ref_dw and ref_dk!
    g_mod = eqx.filter_grad(lambda m: jnp.sum(m.rhs(z) ** 2))(comp)
    grad_w = g_mod.base.poisson.couplings[0].coupling_L_fn.w
    assert abs(float(grad_w) - float(ref_dw)) / abs(float(ref_dw)) < 1e-13, (
        f"PortCoupling eqx.filter_grad dropped gradient: got {grad_w}, expected {ref_dw}"
    )

    # Verify trainable energy parameter k is preserved in the composed PyTree and receives ref_dk
    scalar_grads = [
        float(leaf)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(g_mod.base.potentials, eqx.is_array))
        if leaf.shape == ()
    ]
    assert any(abs(g - float(ref_dk)) / abs(float(ref_dk)) < 1e-13 for g in scalar_grads), (
        f"Composed potentials dropped trainable eqx.Module grad k (expected {ref_dk}, got {scalar_grads})"
    )


def test_core_strict_float32_and_invalid_input_rejections() -> None:
    sp = core.StateSpace.vector(3)
    with pytest.raises(PrecisionError):
        sp.flatten(jnp.ones((3,), dtype=jnp.float32))
    with pytest.raises(ValueError):
        core.StateSpace.from_pytree({"x": jnp.array([1.0, float("nan")], dtype=jnp.float64)})

    gonz = core.GonzalezDiscreteGradient()
    with pytest.raises(PrecisionError):
        gonz(
            lambda z, _p: jnp.sum(z * z),
            jnp.ones((2,), dtype=jnp.float32),
            jnp.ones((2,), dtype=jnp.float64),
        )

    with pytest.raises(ValueError):
        core.PortCoupling(0, 0)
    with pytest.raises(ValueError):
        core.PortCoupling.thermal_exchange(
            0, 1, conductance=-1.0, dir_a=jnp.ones((1,)), dir_b=jnp.ones((1,))
        )
