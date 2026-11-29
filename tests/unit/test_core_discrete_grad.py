"""Unit and Hypothesis property tests for Gonzalez, AVF, and Itoh-Abe discrete gradients."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from dgeneric.core.discrete_grad import (
    AVFDiscreteGradient,
    DiscreteGradient,
    GonzalezDiscreteGradient,
    ItohAbeDiscreteGradient,
)
from dgeneric.precision import as_f64


def _nonpoly_potential(z: jax.Array, params: object = None) -> jax.Array:
    scale = 1.0 if params is None else float(params)  # type: ignore[arg-type]
    return scale * (
        10.0
        + jnp.sum(jnp.sin(z) + 0.5 * (z**2) + 0.1 * (z**4))
        + 0.3 * z[0] * z[1] * jnp.cos(z[2])
    )


def _deg8_poly_potential(z: jax.Array, _params: object = None) -> jax.Array:
    return (
        jnp.sum(0.5 * z**2 - 0.25 * z**4 + 0.05 * z**6 + 0.01 * z**8)
        + 0.2 * (z[0] ** 3) * (z[1] ** 5)
        - 0.15 * z[0] * (z[2] ** 7)
    )


def test_protocol_conformance() -> None:
    assert isinstance(GonzalezDiscreteGradient(), DiscreteGradient)
    assert isinstance(AVFDiscreteGradient(), DiscreteGradient)
    assert isinstance(ItohAbeDiscreteGradient(), DiscreteGradient)


@pytest.mark.parametrize(
    "dg",
    [
        GonzalezDiscreteGradient(),
        ItohAbeDiscreteGradient(),
        AVFDiscreteGradient(num_quad=8),
    ],
)
@pytest.mark.parametrize(
    "eps",
    [0.0, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 0.5, 1.0],
)
def test_exact_chain_rule_across_all_scales(dg: DiscreteGradient, eps: float) -> None:
    z = as_f64([1.1, -0.7, 0.4])
    direction = as_f64([0.6, -0.8, 0.25])
    z_next = z + eps * direction
    dz = z_next - z

    gbar = jax.jit(lambda x, y: dg(_nonpoly_potential, x, y))(z, z_next)
    assert gbar.dtype == jnp.float64
    assert not bool(jnp.any(jnp.isnan(gbar)))

    lhs = jnp.dot(gbar, dz)
    rhs = _nonpoly_potential(z_next) - _nonpoly_potential(z)
    assert float(jnp.abs(lhs - rhs)) < 1e-14

    if eps == 0.0:
        true_grad = jax.grad(_nonpoly_potential)(z)
        assert float(jnp.max(jnp.abs(gbar - true_grad))) < 1e-15


def test_avf_4pt_exact_on_degree_8_polynomials_and_affine_covariant() -> None:
    avf = AVFDiscreteGradient(num_quad=4)
    z = as_f64([0.7, -0.9, 0.5])
    z_next = as_f64([-0.4, 0.8, -0.6])
    dz = z_next - z

    gbar = jax.jit(lambda x, y: avf(_deg8_poly_potential, x, y))(z, z_next)
    df = _deg8_poly_potential(z_next) - _deg8_poly_potential(z)
    assert float(jnp.abs(jnp.dot(gbar, dz) - df)) < 1e-14

    # Affine covariance: for z = A y, dg_y(F o A, y, y') == A^T dg_z(F, A y, A y')
    a_mat = as_f64([[1.2, -0.3, 0.1], [0.4, 0.9, -0.2], [-0.1, 0.5, 1.1]])
    y = jnp.linalg.solve(a_mat, z)
    y_next = jnp.linalg.solve(a_mat, z_next)
    gbar_y = avf(lambda w, _p: _nonpoly_potential(a_mat @ w), y, y_next)
    gbar_z = avf(_nonpoly_potential, z, z_next)
    assert float(jnp.max(jnp.abs(gbar_y - a_mat.T @ gbar_z))) < 1e-14


@pytest.mark.parametrize(
    "dg",
    [
        GonzalezDiscreteGradient(),
        AVFDiscreteGradient(num_quad=4),
        ItohAbeDiscreteGradient(),
    ],
)
def test_zero_dz_ad_smoothness_and_hessian_free_of_nans(dg: DiscreteGradient) -> None:
    z = as_f64([0.8, -1.1, 0.3])

    # 1st-order Jacobian wrt z_next AT exact z_next == z (||dz|| == 0)
    jac_fn = jax.jit(jax.jacfwd(lambda zn: dg(_nonpoly_potential, z, zn)))
    jac_at_zero = jac_fn(z)
    assert not bool(jnp.any(jnp.isnan(jac_at_zero)))
    assert not bool(jnp.any(jnp.isinf(jac_at_zero)))

    expected_j0 = 0.5 * jax.hessian(_nonpoly_potential)(z)
    if not isinstance(dg, ItohAbeDiscreteGradient):
        # Gonzalez and AVF both have exact symmetric Jacobian 0.5 * H(z) at z' = z
        assert float(jnp.max(jnp.abs(jac_at_zero - expected_j0))) < 1e-14
    else:
        # Itoh-Abe Jacobian at z' = z has 0.5 * diag(H) on diagonal and strict lower triangle of H!
        h_full = jax.hessian(_nonpoly_potential)(z)
        expected_ia = jnp.tril(h_full, k=-1) + 0.5 * jnp.diag(jnp.diag(h_full))
        assert float(jnp.max(jnp.abs(jac_at_zero - expected_ia))) < 1e-14

    # Verify Jacobian smoothness across microscopic steps ||dz|| in {1e-13, 1e-11, 1e-8}
    d = as_f64([0.6, -0.8, 0.0])
    for eps in (1e-13, 1e-11, 1e-8):
        j_eps = jac_fn(z + eps * d)
        assert not bool(jnp.any(jnp.isnan(j_eps)))
        assert float(jnp.max(jnp.abs(j_eps - jac_at_zero))) < 10.0 * eps * 20.0

    # Verify 2nd-order AD (Hessian of scalar loss wrt z_next at z_next == z) has zero NaNs!
    v_probe = as_f64([0.3, -0.5, 0.7])
    hess_at_zero = jax.jit(
        jax.hessian(lambda zn: jnp.dot(v_probe, dg(_nonpoly_potential, z, zn)))
    )(z)
    assert not bool(jnp.any(jnp.isnan(hess_at_zero)))
    assert not bool(jnp.any(jnp.isinf(hess_at_zero)))


def test_itoh_abe_mixed_zero_and_tiny_coordinates() -> None:
    ia = ItohAbeDiscreteGradient()
    z = as_f64([1.2, -0.5, 0.9])
    # Coordinate 0 moves macroscopically, coordinate 1 is bit-exact 0.0, coordinate 2 moves by 1e-11!
    dz = as_f64([0.75, 0.0, 1e-11])
    z_next = z + dz

    gbar = jax.jit(lambda x, y: ia(_nonpoly_potential, x, y))(z, z_next)
    df = _nonpoly_potential(z_next) - _nonpoly_potential(z)
    assert float(jnp.abs(jnp.dot(gbar, dz) - df)) < 1e-14

    jac = jax.jit(jax.jacrev(lambda zn: ia(_nonpoly_potential, z, zn)))(z_next)
    assert not bool(jnp.any(jnp.isnan(jac)))


@given(
    z_list=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ),
    dz_list=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ),
    log_scale=st.sampled_from([-15, -12, -9, -5, -2, 0]),
)
@settings(max_examples=45, deadline=None)
def test_property_gonzalez_and_itoh_abe_conservation(
    z_list: list[float],
    dz_list: list[float],
    log_scale: int,
) -> None:
    z = as_f64(z_list)
    dz = (10.0**log_scale) * as_f64(dz_list)
    z_next = z + dz
    df = _nonpoly_potential(z_next) - _nonpoly_potential(z)

    g_gonz = GonzalezDiscreteGradient()(_nonpoly_potential, z, z_next)
    g_ia = ItohAbeDiscreteGradient()(_nonpoly_potential, z, z_next)

    assert float(jnp.abs(jnp.dot(g_gonz, dz) - df)) < 1e-14
    assert float(jnp.abs(jnp.dot(g_ia, dz) - df)) < 1e-14
