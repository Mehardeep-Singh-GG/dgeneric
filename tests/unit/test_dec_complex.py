"""Comprehensive unit tests for 1D/2D/3D matrix-free StaggeredDECComplex."""

from __future__ import annotations

import math
from typing import cast

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from dgeneric.dec import BoundaryCondition, Form, StaggeredDECComplex, SymmetricTensor
from dgeneric.precision import PrecisionError

BCS: tuple[BoundaryCondition, ...] = ("periodic", "reflective", "open")


def _random_form(key: Array, dec: StaggeredDECComplex, k: int) -> Form:
    """Sample a unit-variance float64 random k-form with canonical shapes."""
    shapes = dec.form_shapes(k)
    if isinstance(shapes[0], int):
        return jax.random.normal(key, cast(tuple[int, ...], shapes), dtype=jnp.float64)
    shape_tuple = cast(tuple[tuple[int, ...], ...], shapes)
    keys = jax.random.split(key, len(shape_tuple))
    return tuple(
        jax.random.normal(subkey, shp, dtype=jnp.float64)
        for subkey, shp in zip(keys, shape_tuple, strict=True)
    )


def _dyadic_form(key: Array, dec: StaggeredDECComplex, k: int) -> Form:
    """Sample an exact dyadic-rational float64 k-form (multiples of 1/16)."""
    shapes = dec.form_shapes(k)
    if isinstance(shapes[0], int):
        ints = jax.random.randint(key, cast(tuple[int, ...], shapes), -32, 33)
        return jnp.asarray(ints, dtype=jnp.float64) / 16.0
    shape_tuple = cast(tuple[tuple[int, ...], ...], shapes)
    keys = jax.random.split(key, len(shape_tuple))
    return tuple(
        jnp.asarray(jax.random.randint(subkey, shp, -32, 33), dtype=jnp.float64) / 16.0
        for subkey, shp in zip(keys, shape_tuple, strict=True)
    )


def _max_abs_form(form: Form) -> float:
    if isinstance(form, tuple):
        return max(float(jnp.max(jnp.abs(c))) for c in form)
    return float(jnp.max(jnp.abs(form)))


def _convergence_rate(err_coarse: float, err_fine: float, ratio: float = 2.0) -> float:
    return math.log(err_coarse / err_fine) / math.log(ratio)


# ======================================================================
# 1. Exact Topological Coboundary Identities (d1 o d0 == 0, d2 o d1 == 0)
# ======================================================================


@pytest.mark.parametrize("bc", BCS)
def test_coboundary_d1_d0_bit_exact_2d(bc: BoundaryCondition) -> None:
    """d1(d0(phi)) == 0.0 bit-exact on dyadic/basis inputs and <1e-15 on arbitrary floats."""
    dec = StaggeredDECComplex(shape=(7, 9), spacing=(1.0 / 11.0, 1.0 / 13.0), bc=bc)
    key = jax.random.PRNGKey(101)

    # Bit-exact 0.0 on dyadic rational field (exact float64 arithmetic, anisotropic grid)
    phi_dyadic = cast(Array, _dyadic_form(key, dec, 0))
    curl_grad_dyadic = cast(Array, dec.d1(dec.d0(phi_dyadic)))
    assert bool(jnp.all(curl_grad_dyadic == 0.0))

    # Bit-exact 0.0 for unit basis probing across interior and boundary vertices
    for idx in ((0, 0), (0, 4), (3, 0), (3, 4), (6, 8)):
        e_vec = jnp.zeros(dec.shape, dtype=jnp.float64).at[idx].set(1.0)
        assert bool(jnp.all(cast(Array, dec.d1(dec.d0(e_vec))) == 0.0))

    # Arbitrary float64 random field: resolution-independent O(eps_mach)
    phi_rand = cast(Array, _random_form(jax.random.PRNGKey(102), dec, 0))
    res = _max_abs_form(dec.d1(dec.d0(phi_rand)))
    assert res < 1e-15

    # Dual coboundary exactness: d0_adj(d1_adj(f)) == 0 (scales as h^-4) and 2D MHD div_dual(curl_dual(f)) == 0 (scales as h^-2)
    f_rand = cast(Array, _random_form(jax.random.PRNGKey(103), dec, 2))
    dual_res = float(jnp.max(jnp.abs(dec.d0_adj(dec.d1_adj(f_rand)))))
    scale_h4 = float(jnp.max(jnp.abs(f_rand))) / (min(dec.spacing) ** 4)
    assert dual_res / scale_h4 < 1e-15

    div_curl_2d = float(jnp.max(jnp.abs(dec.div_dual(dec.curl_dual(f_rand)))))
    scale_h2 = float(jnp.max(jnp.abs(f_rand))) / (min(dec.spacing) ** 2)
    assert div_curl_2d / scale_h2 < 1e-15


@pytest.mark.parametrize("bc", BCS)
def test_coboundary_d1_d0_and_d2_d1_bit_exact_3d(bc: BoundaryCondition) -> None:
    """3D d1(d0(phi)) == 0.0 and d2(d1(A)) == 0.0 bit-exact on dyadic/basis & <1e-15 on floats."""
    dec = StaggeredDECComplex(
        shape=(5, 6, 7),
        spacing=(1.0 / 11.0, 1.0 / 13.0, 1.0 / 17.0),
        bc=bc,
    )

    # Dyadic fields: bit-exact 0.0 on EVERY cell (interior and boundary)
    phi_dyadic = cast(Array, _dyadic_form(jax.random.PRNGKey(201), dec, 0))
    d1d0_dyadic = dec.d1(dec.d0(phi_dyadic))
    assert isinstance(d1d0_dyadic, tuple)
    for comp in d1d0_dyadic:
        assert bool(jnp.all(comp == 0.0))

    a_dyadic = _dyadic_form(jax.random.PRNGKey(202), dec, 1)
    d2d1_dyadic = dec.d2(dec.d1(a_dyadic))
    assert bool(jnp.all(d2d1_dyadic == 0.0))

    # Basis-vector operator exactness: every tested column of D1@D0 and D2@D1 is 0.0
    for idx in ((0, 0, 0), (2, 3, 4), (4, 5, 6)):
        e0 = jnp.zeros(dec.shape, dtype=jnp.float64).at[idx].set(1.0)
        out = dec.d1(dec.d0(e0))
        assert isinstance(out, tuple)
        assert all(bool(jnp.all(c == 0.0)) for c in out)

    a_shapes = cast(tuple[tuple[int, ...], ...], dec.form_shapes(1))
    for comp_idx in range(3):
        zeros = [jnp.zeros(s, dtype=jnp.float64) for s in a_shapes]
        zeros[comp_idx] = zeros[comp_idx].at[0, 0, 0].set(1.0)
        assert bool(jnp.all(dec.d2(dec.d1(tuple(zeros))) == 0.0))
        zeros2 = [jnp.zeros(s, dtype=jnp.float64) for s in a_shapes]
        mid = tuple(s // 2 for s in a_shapes[comp_idx])
        zeros2[comp_idx] = zeros2[comp_idx].at[mid].set(1.0)
        assert bool(jnp.all(dec.d2(dec.d1(tuple(zeros2))) == 0.0))

    # Arbitrary float64 random fields: O(eps_mach) independent of h
    phi_rand = cast(Array, _random_form(jax.random.PRNGKey(203), dec, 0))
    a_rand = _random_form(jax.random.PRNGKey(204), dec, 1)
    assert _max_abs_form(dec.d1(dec.d0(phi_rand))) < 1e-15
    assert float(jnp.max(jnp.abs(dec.d2(dec.d1(a_rand))))) < 2e-15

    # Dual exactness: d0_adj(d1_adj(F)) == 0 and d1_adj(d2_adj(c)) == 0 (scale O(h^-4))
    f_rand = _random_form(jax.random.PRNGKey(205), dec, 2)
    c_rand = cast(Array, _random_form(jax.random.PRNGKey(206), dec, 3))
    scale_f = _max_abs_form(f_rand) / (min(dec.spacing) ** 4)
    scale_c = float(jnp.max(jnp.abs(c_rand))) / (min(dec.spacing) ** 4)
    assert float(jnp.max(jnp.abs(dec.d0_adj(dec.d1_adj(f_rand))))) / scale_f < 1e-15
    assert _max_abs_form(dec.d1_adj(dec.d2_adj(c_rand))) / scale_c < 1e-15


# ======================================================================
# 2. Exact Summation-by-Parts & Hodge Star Identities (< 1e-15)
# ======================================================================


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize(
    ("shape", "spacing"),
    [
        ((13,), (0.17,)),
        ((9, 11), (0.13, 0.29)),
        ((5, 6, 7), (0.11, 0.23, 0.37)),
    ],
)
def test_summation_by_parts_all_degrees(
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: BoundaryCondition,
) -> None:
    """Verify <d_k u, v>_{star_{k+1}} == <u, d_k^adj v>_{star_k} to < 1e-15 for all k."""
    dec = StaggeredDECComplex(shape=shape, spacing=spacing, bc=bc)
    key = jax.random.PRNGKey(300 + dec.ndim)

    # Check Hodge star invertibility & strict positivity
    for k in range(dec.ndim + 1):
        w = dec.star_weights(k)
        if isinstance(w, tuple):
            assert all(bool(jnp.all(c > 0.0)) for c in w)
        else:
            assert bool(jnp.all(w > 0.0))

        key, sub = jax.random.split(key)
        u = _random_form(sub, dec, k)
        roundtrip = dec.star_inv(k, dec.star(k, u))
        if isinstance(u, tuple) and isinstance(roundtrip, tuple):
            err = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(u, roundtrip, strict=True))
        else:
            err = float(jnp.max(jnp.abs(cast(Array, u) - cast(Array, roundtrip))))
        assert err < 1e-15

    # k = 0: <d0 u, v>_{star1} == <u, d0_adj v>_{star0}
    k1, k2 = jax.random.split(key)
    u0 = cast(Array, _random_form(k1, dec, 0))
    v1 = _random_form(k2, dec, 1)
    d0u = dec.d0(u0)
    lhs0 = float(dec.inner(1, d0u, v1))
    rhs0 = float(dec.inner(0, u0, dec.d0_adj(v1)))
    cs0 = float(dec.norm(1, d0u) * dec.norm(1, v1))
    assert abs(lhs0 - rhs0) / max(cs0, 1.0) < 1e-15

    # Physical grad / div_dual adjointness: <grad(phi), u>_{W_1} == -<phi, div_dual(u)>_{W_0}
    gu0 = dec.grad(u0)
    lhs_g = float(dec.inner_pointwise(1, gu0, v1))
    rhs_g = float(-dec.inner_pointwise(0, u0, dec.div_dual(v1)))
    cs_g = math.sqrt(float(dec.inner_pointwise(1, gu0, gu0) * dec.inner_pointwise(1, v1, v1)))
    assert abs(lhs_g - rhs_g) / max(cs_g, 1.0) < 1e-15

    if dec.ndim >= 2:
        k3, k4 = jax.random.split(k2)
        u1 = _random_form(k3, dec, 1)
        v2 = _random_form(k4, dec, 2)
        d1u = dec.d1(u1)
        lhs1 = float(dec.inner(2, d1u, v2))
        rhs1 = float(dec.inner(1, u1, dec.d1_adj(v2)))
        cs1 = float(dec.norm(2, d1u) * dec.norm(2, v2))
        assert abs(lhs1 - rhs1) / max(cs1, 1.0) < 1e-15

        # Physical curl / curl_dual adjointness
        cu1 = dec.curl(u1)
        lhs_c = float(dec.inner_pointwise(2, cu1, v2))
        rhs_c = float(dec.inner_pointwise(1, u1, dec.curl_dual(v2)))
        cs_c = math.sqrt(float(dec.inner_pointwise(2, cu1, cu1) * dec.inner_pointwise(2, v2, v2)))
        assert abs(lhs_c - rhs_c) / max(cs_c, 1.0) < 1e-15

    if dec.ndim == 3:
        k5, k6 = jax.random.split(k4)
        u2 = _random_form(k5, dec, 2)
        v3 = cast(Array, _random_form(k6, dec, 3))
        d2u = dec.d2(u2)
        lhs2 = float(dec.inner(3, d2u, v3))
        rhs2 = float(dec.inner(2, u2, dec.d2_adj(v3)))
        cs2 = float(dec.norm(3, d2u) * dec.norm(3, v3))
        assert abs(lhs2 - rhs2) / max(cs2, 1.0) < 1e-15

        # Physical 3D div / grad_dual adjointness
        div_u2 = dec.div(u2)
        lhs_d = float(dec.inner_pointwise(3, div_u2, v3))
        rhs_d = float(-dec.inner_pointwise(2, u2, dec.grad_dual(v3)))
        cs_d = math.sqrt(float(dec.inner_pointwise(3, div_u2, div_u2) * dec.inner_pointwise(3, v3, v3)))
        assert abs(lhs_d - rhs_d) / max(cs_d, 1.0) < 1e-15


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize(
    ("shape", "spacing"),
    [
        ((10,), (0.2,)),
        ((7, 8), (0.15, 0.25)),
        ((5, 5, 6), (0.15, 0.2, 0.3)),
    ],
)
def test_hodge_laplacian_symmetry_and_psd(
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: BoundaryCondition,
) -> None:
    """Hodge k-Laplacian is symmetric and positive semidefinite under <., .>_{star_k}."""
    dec = StaggeredDECComplex(shape=shape, spacing=spacing, bc=bc)
    key = jax.random.PRNGKey(400 + dec.ndim)
    for k in range(dec.ndim + 1):
        key, k1, k2 = jax.random.split(key, 3)
        u = _random_form(k1, dec, k)
        v = _random_form(k2, dec, k)
        lu = dec.hodge_laplacian(k, u)
        lv = dec.hodge_laplacian(k, v)
        lhs = float(dec.inner(k, u, lv))
        rhs = float(dec.inner(k, lu, v))
        cs = max(float(dec.norm(k, u) * dec.norm(k, lv)), float(dec.norm(k, lu) * dec.norm(k, v)), 1.0)
        assert abs(lhs - rhs) / cs < 1e-15
        quad = float(dec.inner(k, u, lu))
        assert quad >= -1e-14


# ======================================================================
# 3. Interpolation, Skew-Symmetric Advection & Strain-Rate Helpers
# ======================================================================


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize(
    ("shape", "spacing"),
    [
        ((12,), (0.15,)),
        ((8, 9), (0.13, 0.21)),
        ((5, 6, 7), (0.12, 0.19, 0.27)),
    ],
)
def test_interpolation_adjoints_and_constant_preservation(
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: BoundaryCondition,
) -> None:
    """Verify exact weighted adjointness of 0<->1 and cell<->face interpolators."""
    dec = StaggeredDECComplex(shape=shape, spacing=spacing, bc=bc)
    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(500), 4)

    phi = cast(Array, _random_form(k1, dec, 0))
    u = _random_form(k2, dec, 1)
    phi_to_1 = dec.interp_0_to_1(phi)
    lhs = float(dec.inner_pointwise(1, phi_to_1, u))
    u_to_0 = dec.interp_1_to_0(u)
    u_sum = sum(u_to_0[1:], u_to_0[0]) if isinstance(u_to_0, tuple) else u_to_0
    rhs = float(dec.inner_pointwise(0, phi, u_sum))
    cs = max(
        math.sqrt(
            max(float(dec.inner_pointwise(1, phi_to_1, phi_to_1)), 0.0)
            * max(float(dec.inner_pointwise(1, u, u)), 0.0)
        ),
        math.sqrt(
            max(float(dec.inner_pointwise(0, phi, phi)), 0.0)
            * max(float(dec.inner_pointwise(0, u_sum, u_sum)), 0.0)
        ),
        1.0,
    )
    assert abs(lhs - rhs) / cs < 1e-15

    # Cell <-> face weighted adjoint
    c = cast(Array, _random_form(k3, dec, dec.ndim))
    f = _random_form(k4, dec, dec.ndim - 1)
    c_to_f = dec.interp_cell_to_face(c)
    lhs_cf = float(dec.inner_pointwise(dec.ndim - 1, c_to_f, f))
    f_to_c = dec.interp_face_to_cell(f)
    f_sum = sum(f_to_c[1:], f_to_c[0]) if isinstance(f_to_c, tuple) else f_to_c
    rhs_cf = float(dec.inner_pointwise(dec.ndim, c, f_sum))
    cs_cf = max(
        math.sqrt(
            max(float(dec.inner_pointwise(dec.ndim - 1, c_to_f, c_to_f)), 0.0)
            * max(float(dec.inner_pointwise(dec.ndim - 1, f, f)), 0.0)
        ),
        math.sqrt(
            max(float(dec.inner_pointwise(dec.ndim, c, c)), 0.0)
            * max(float(dec.inner_pointwise(dec.ndim, f_sum, f_sum)), 0.0)
        ),
        1.0,
    )
    assert abs(lhs_cf - rhs_cf) / cs_cf < 1e-15

    # Constant preservation on periodic and reflective
    if bc in ("periodic", "reflective"):
        ones0 = jnp.ones(dec.shape, dtype=jnp.float64)
        i01 = dec.interp_0_to_1(ones0)
        if isinstance(i01, tuple):
            assert all(float(jnp.max(jnp.abs(a - 1.0))) < 1e-15 for a in i01)
        else:
            assert float(jnp.max(jnp.abs(i01 - 1.0))) < 1e-15

        i10 = dec.interp_1_to_0(i01)
        if isinstance(i10, tuple):
            assert all(float(jnp.max(jnp.abs(a - 1.0))) < 1e-15 for a in i10)
        else:
            assert float(jnp.max(jnp.abs(i10 - 1.0))) < 1e-15


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize(
    ("shape", "spacing"),
    [
        ((11,), (0.18,)),
        ((7, 8), (0.14, 0.22)),
        ((5, 5, 6), (0.13, 0.19, 0.29)),
    ],
)
def test_advection_skew_symmetry_and_conservation(
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: BoundaryCondition,
) -> None:
    """Skew-symmetric scalar & vector advection conserve quadratic energy to < 1e-15."""
    dec = StaggeredDECComplex(shape=shape, spacing=spacing, bc=bc)
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.PRNGKey(600), 5)

    phi = cast(Array, _random_form(k1, dec, 0))
    psi = cast(Array, _random_form(k2, dec, 0))
    vel = _random_form(k3, dec, 1)  # Arbitrary compressible velocity!

    # Scalar skew-symmetry: <psi, A_u phi> == -<A_u psi, phi>
    a_phi = dec.advect_scalar(phi, vel, mode="skew")
    a_psi = dec.advect_scalar(psi, vel, mode="skew")
    ip1 = float(dec.inner_pointwise(0, psi, a_phi))
    ip2 = float(dec.inner_pointwise(0, a_psi, phi))
    cs_s = max(
        math.sqrt(
            max(float(dec.inner_pointwise(0, psi, psi)), 0.0)
            * max(float(dec.inner_pointwise(0, a_phi, a_phi)), 0.0)
        ),
        math.sqrt(
            max(float(dec.inner_pointwise(0, a_psi, a_psi)), 0.0)
            * max(float(dec.inner_pointwise(0, phi, phi)), 0.0)
        ),
        1.0,
    )
    assert abs(ip1 + ip2) / cs_s < 1e-15

    # Scalar quadratic invariant conservation: <phi, A_u phi> == 0
    quad_s = float(dec.inner_pointwise(0, phi, a_phi))
    norm_s = float(dec.inner_pointwise(0, phi, phi)) * _max_abs_form(vel) / min(spacing)
    assert abs(quad_s) / max(norm_s, 1.0) < 1e-15

    # Conservative integral invariance & advective constant annihilation on closed/periodic BCs
    if bc in ("periodic", "reflective"):
        ones = jnp.ones(dec.shape, dtype=jnp.float64)
        cons = dec.advect_scalar(phi, vel, mode="conservative")
        integral = float(dec.inner_pointwise(0, ones, cons))
        assert abs(integral) / max(norm_s, 1.0) < 1e-14

        adv_const = dec.advect_scalar(ones, vel, mode="advective")
        assert float(jnp.max(jnp.abs(adv_const))) < 1e-14

    # Staggered vector skew-symmetry: <w, A_u v>_{W_1} == -<A_u w, v>_{W_1}
    v_vec = _random_form(k4, dec, 1)
    w_vec = _random_form(k5, dec, 1)
    av = dec.advect_vector(v_vec, vel, mode="skew")
    aw = dec.advect_vector(w_vec, vel, mode="skew")
    vip1 = float(dec.inner_pointwise(1, w_vec, av))
    vip2 = float(dec.inner_pointwise(1, aw, v_vec))
    cs_v = max(
        math.sqrt(
            max(float(dec.inner_pointwise(1, w_vec, w_vec)), 0.0)
            * max(float(dec.inner_pointwise(1, av, av)), 0.0)
        ),
        math.sqrt(
            max(float(dec.inner_pointwise(1, aw, aw)), 0.0)
            * max(float(dec.inner_pointwise(1, v_vec, v_vec)), 0.0)
        ),
        1.0,
    )
    assert abs(vip1 + vip2) / cs_v < 1e-15

    # Kinetic energy conservation for self-advection: <u, (u . grad) u>_{W_1} == 0
    au = dec.advect_vector(vel, vel, mode="skew")
    ke_rate = float(dec.inner_pointwise(1, vel, au))
    ke_scale = float(dec.inner_pointwise(1, vel, vel)) * _max_abs_form(vel) / min(spacing)
    assert abs(ke_rate) / max(ke_scale, 1.0) < 1e-15

    # Collocated vector advection helper smoke & skew check
    col_v = tuple(cast(Array, _random_form(jax.random.PRNGKey(650 + a), dec, 0)) for a in range(dec.ndim))
    col_adv = dec.advect_collocated_vector(col_v, vel, mode="skew")
    assert len(col_adv) == dec.ndim
    for c_in, c_out in zip(col_v, col_adv, strict=True):
        assert abs(float(dec.inner_pointwise(0, c_in, c_out))) / max(norm_s, 1.0) < 1e-15


@pytest.mark.parametrize("bc", BCS)
@pytest.mark.parametrize(
    ("shape", "spacing"),
    [
        ((12,), (0.16,)),
        ((8, 9), (0.13, 0.21)),
        ((5, 6, 7), (0.14, 0.19, 0.25)),
    ],
)
def test_strain_rate_and_div_stress_exact_adjoint(
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: BoundaryCondition,
) -> None:
    """Verify <strain_rate(u), tau>_{sym} == -<u, div_stress(tau)>_{W_1} to < 1e-15."""
    dec = StaggeredDECComplex(shape=shape, spacing=spacing, bc=bc)
    k1, k2 = jax.random.split(jax.random.PRNGKey(700))

    u = _random_form(k1, dec, 1)
    v = _random_form(k2, dec, 1)
    d_u = dec.strain_rate(u)
    tau = dec.strain_rate(v).scale(1.7)

    # Trace matches div_dual bit-exactly (same algebraic formula)
    assert bool(jnp.all(d_u.trace() == dec.div_dual(u)))

    # Deviatoric part is traceless
    dev = d_u.deviatoric()
    assert float(jnp.max(jnp.abs(dev.trace()))) < 1e-14

    # Symmetric component accessor
    for a in range(dec.ndim):
        for b in range(dec.ndim):
            assert bool(jnp.array_equal(d_u.component(a, b), d_u.component(b, a)))

    # Exact negative adjoint: <D(u), tau>_{sym} == -<u, div_stress(tau)>_{W_1}
    div_tau = dec.div_stress(tau)
    lhs = float(dec.inner_tensor(d_u, tau))
    rhs = float(-dec.inner_pointwise(1, u, div_tau))
    cs = max(
        math.sqrt(
            max(float(dec.inner_tensor(d_u, d_u)), 0.0)
            * max(float(dec.inner_tensor(tau, tau)), 0.0)
        ),
        math.sqrt(
            max(float(dec.inner_pointwise(1, u, u)), 0.0)
            * max(float(dec.inner_pointwise(1, div_tau, div_tau)), 0.0)
        ),
        1.0,
    )
    assert abs(lhs - rhs) / cs < 1e-15

    # Viscous dissipation is strictly non-positive
    visc_power = float(dec.inner_pointwise(1, u, dec.div_stress(d_u.scale(2.0))))
    diss_norm = 2.0 * float(dec.inner_tensor(d_u, d_u))
    assert abs(visc_power + diss_norm) / max(diss_norm, 1.0) < 1e-15
    assert visc_power <= 1e-15


# ======================================================================
# 4. 2nd-Order Convergence on Analytical Trig & Polynomial Fields
# ======================================================================


def test_convergence_1d_periodic_reflective_open() -> None:
    """Verify O(h^2) convergence in 1D across all 3 BCs and exact polynomial reproduction."""
    # Periodic trig on [0, 2*pi)
    errs_grad, errs_div, errs_lap, errs_adv = [], [], [], []
    for n in (32, 64, 128):
        dx = 2.0 * math.pi / n
        dec = StaggeredDECComplex((n,), (dx,), bc="periodic")
        (x0,) = dec.coords0()
        (x1,) = cast(tuple[Array, ...], dec.coords1())

        phi = jnp.sin(x0) + 0.5 * jnp.cos(2.0 * x0)
        dphi_exact = jnp.cos(x1) - jnp.sin(2.0 * x1)
        lap_exact = -jnp.sin(x0) - 2.0 * jnp.cos(2.0 * x0)
        u = jnp.cos(x1) + 0.3 * jnp.sin(2.0 * x1)
        du_exact = -jnp.sin(x0) + 0.6 * jnp.cos(2.0 * x0)
        # Skew advection = 0.5*(d_x(phi*u) + u*d_x(phi)) = u*phi' + 0.5*phi*u'
        u_at_0 = jnp.cos(x0) + 0.3 * jnp.sin(2.0 * x0)
        phi_p_0 = jnp.cos(x0) - jnp.sin(2.0 * x0)
        adv_exact = u_at_0 * phi_p_0 + 0.5 * phi * du_exact

        errs_grad.append(float(jnp.max(jnp.abs(cast(Array, dec.grad(phi)) - dphi_exact))))
        errs_div.append(float(jnp.max(jnp.abs(dec.div(u) - du_exact))))
        errs_lap.append(float(jnp.max(jnp.abs(dec.laplacian(phi) - lap_exact))))
        errs_adv.append(float(jnp.max(jnp.abs(dec.advect_scalar(phi, u, mode="skew") - adv_exact))))

    for errs in (errs_grad, errs_div, errs_lap, errs_adv):
        assert _convergence_rate(errs[0], errs[1]) > 1.95
        assert _convergence_rate(errs[1], errs[2]) > 1.98

    # Reflective (Neumann) cosine on [0, 1] — accurate up to and including boundary vertices!
    errs_ref_g, errs_ref_l = [], []
    for n in (17, 33, 65):
        dx = 1.0 / (n - 1)
        dec = StaggeredDECComplex((n,), (dx,), bc="reflective")
        (x0,) = dec.coords0()
        (x1,) = cast(tuple[Array, ...], dec.coords1())
        phi = jnp.cos(math.pi * x0) + 0.4 * jnp.cos(2.0 * math.pi * x0)
        dphi = -math.pi * jnp.sin(math.pi * x1) - 0.8 * math.pi * jnp.sin(2.0 * math.pi * x1)
        lap = -(math.pi**2) * jnp.cos(math.pi * x0) - 1.6 * (math.pi**2) * jnp.cos(2.0 * math.pi * x0)
        errs_ref_g.append(float(jnp.max(jnp.abs(cast(Array, dec.grad(phi)) - dphi))))
        errs_ref_l.append(float(jnp.max(jnp.abs(dec.laplacian(phi) - lap))))
    assert _convergence_rate(errs_ref_g[1], errs_ref_g[2]) > 1.98
    assert _convergence_rate(errs_ref_l[1], errs_ref_l[2]) > 1.98

    # Open (Dirichlet) sine on [0, 1]
    errs_open_g, errs_open_l = [], []
    for n in (15, 31, 63):
        dx = 1.0 / (n + 1)
        dec = StaggeredDECComplex((n,), (dx,), bc="open")
        (x0,) = dec.coords0()
        (x1,) = cast(tuple[Array, ...], dec.coords1())
        phi = jnp.sin(math.pi * x0) + 0.3 * jnp.sin(2.0 * math.pi * x0)
        dphi = math.pi * jnp.cos(math.pi * x1) + 0.6 * math.pi * jnp.cos(2.0 * math.pi * x1)
        lap = -(math.pi**2) * jnp.sin(math.pi * x0) - 1.2 * (math.pi**2) * jnp.sin(2.0 * math.pi * x0)
        errs_open_g.append(float(jnp.max(jnp.abs(cast(Array, dec.grad(phi)) - dphi))))
        errs_open_l.append(float(jnp.max(jnp.abs(dec.laplacian(phi) - lap))))
    assert _convergence_rate(errs_open_g[1], errs_open_g[2]) > 1.98
    assert _convergence_rate(errs_open_l[1], errs_open_l[2]) > 1.98

    # Exact quadratic polynomial reproduction on reflective interior
    dec_poly = StaggeredDECComplex((21,), (0.05,), bc="reflective")
    (x0,) = dec_poly.coords0()
    (x1,) = cast(tuple[Array, ...], dec_poly.coords1())
    poly = 2.5 * x0**2 - 1.3 * x0 + 0.7
    assert float(jnp.max(jnp.abs(cast(Array, dec_poly.grad(poly)) - (5.0 * x1 - 1.3)))) < 1e-13
    assert float(jnp.max(jnp.abs(dec_poly.laplacian(poly)[1:-1] - 5.0))) < 1e-11


def test_convergence_2d_periodic_reflective_open() -> None:
    """Verify O(h^2) convergence in 2D for grad, curl, curl_dual, div, laplacian, strain_rate, advection."""
    errs = {name: [] for name in ("grad", "curl", "curl_dual", "div", "lap", "strain", "div_stress", "adv_v")}
    for n in (16, 32, 64):
        dx = 2.0 * math.pi / n
        dy = 2.0 * math.pi / n
        dec = StaggeredDECComplex((n, n), (dx, dy), bc="periodic")
        x0, y0 = dec.coords0()
        (x1x, y1x), (x1y, y1y) = cast(tuple[tuple[Array, ...], ...], dec.coords1())
        x2, y2 = cast(tuple[Array, ...], dec.coords2())

        X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
        X1x, Y1x = jnp.meshgrid(x1x, y1x, indexing="ij")
        X1y, Y1y = jnp.meshgrid(x1y, y1y, indexing="ij")
        X2, Y2 = jnp.meshgrid(x2, y2, indexing="ij")

        phi = jnp.sin(X0) * jnp.cos(2.0 * Y0)
        gx, gy = cast(tuple[Array, Array], dec.grad(phi))
        errs["grad"].append(
            max(
                float(jnp.max(jnp.abs(gx - jnp.cos(X1x) * jnp.cos(2.0 * Y1x)))),
                float(jnp.max(jnp.abs(gy - (-2.0 * jnp.sin(X1y) * jnp.sin(2.0 * Y1y))))),
            )
        )
        errs["lap"].append(float(jnp.max(jnp.abs(dec.laplacian(phi) - (-5.0 * phi)))))

        # Vector field A = (sin(x)sin(y), cos(x)sin(2y))
        ax = jnp.sin(X1x) * jnp.sin(Y1x)
        ay = jnp.cos(X1y) * jnp.sin(2.0 * Y1y)
        curl_exact = -jnp.sin(X2) * jnp.sin(2.0 * Y2) - jnp.sin(X2) * jnp.cos(Y2)
        errs["curl"].append(float(jnp.max(jnp.abs(cast(Array, dec.curl((ax, ay))) - curl_exact))))

        div_exact = jnp.cos(X0) * jnp.sin(Y0) + 2.0 * jnp.cos(X0) * jnp.cos(2.0 * Y0)
        errs["div"].append(float(jnp.max(jnp.abs(dec.div((ax, ay)) - div_exact))))

        # 2D dual curl: nabla^perp omega = (d_y omega, -d_x omega)
        omega = jnp.sin(X2) * jnp.cos(Y2)
        cdx, cdy = cast(tuple[Array, Array], dec.curl_dual(omega))
        errs["curl_dual"].append(
            max(
                float(jnp.max(jnp.abs(cdx - (-jnp.sin(X1x) * jnp.sin(Y1x))))),
                float(jnp.max(jnp.abs(cdy - (-jnp.cos(X1y) * jnp.cos(Y1y))))),
            )
        )

        # Divergence-free Taylor-Green velocity u = (sin(x)cos(y), -cos(x)sin(y))
        ux = jnp.sin(X1x) * jnp.cos(Y1x)
        uy = -jnp.cos(X1y) * jnp.sin(Y1y)
        d_ten = dec.strain_rate((ux, uy))
        d00_ex = jnp.cos(X0) * jnp.cos(Y0)
        d11_ex = -jnp.cos(X0) * jnp.cos(Y0)
        d01_ex = 0.5 * (jnp.sin(X2) * jnp.sin(Y2) - jnp.sin(X2) * jnp.sin(Y2))  # 0 identically!
        errs["strain"].append(
            max(
                float(jnp.max(jnp.abs(d_ten.diag[0] - d00_ex))),
                float(jnp.max(jnp.abs(d_ten.diag[1] - d11_ex))),
                float(jnp.max(jnp.abs(d_ten.off_diag[0] - d01_ex))),
            )
        )
        # div(2*D(u)) = laplacian(u) = -2*u for div-free Taylor-Green
        visc_x, visc_y = cast(tuple[Array, Array], dec.div_stress(d_ten.scale(2.0)))
        errs["div_stress"].append(
            max(
                float(jnp.max(jnp.abs(visc_x - (-2.0 * ux)))),
                float(jnp.max(jnp.abs(visc_y - (-2.0 * uy)))),
            )
        )

        # Self-advection (u . grad) u for Taylor-Green: (0.5*sin(2x), 0.5*sin(2y))
        adv_x, adv_y = cast(tuple[Array, Array], dec.advect_vector((ux, uy), (ux, uy), mode="skew"))
        errs["adv_v"].append(
            max(
                float(jnp.max(jnp.abs(adv_x - 0.5 * jnp.sin(2.0 * X1x)))),
                float(jnp.max(jnp.abs(adv_y - 0.5 * jnp.sin(2.0 * Y1y)))),
            )
        )

    for name, vals in errs.items():
        rate = _convergence_rate(vals[1], vals[2])
        assert rate > 1.97, f"2D {name} convergence rate {rate:.3f} < 1.97 (errors={vals})"

    # Reflective (Neumann) 2D cosine convergence including edges & corners
    ref_errs = []
    for n in (17, 33):
        h = 1.0 / (n - 1)
        dec = StaggeredDECComplex((n, n), (h, h), bc="reflective")
        x0, y0 = dec.coords0()
        X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
        phi = jnp.cos(math.pi * X0) * jnp.cos(2.0 * math.pi * Y0)
        lap_exact = -5.0 * (math.pi**2) * phi
        ref_errs.append(float(jnp.max(jnp.abs(dec.laplacian(phi) - lap_exact))))
    assert _convergence_rate(ref_errs[0], ref_errs[1]) > 1.96

    # Open (Dirichlet) 2D sine convergence
    open_errs = []
    for n in (15, 31):
        h = 1.0 / (n + 1)
        dec = StaggeredDECComplex((n, n), (h, h), bc="open")
        x0, y0 = dec.coords0()
        X0, Y0 = jnp.meshgrid(x0, y0, indexing="ij")
        phi = jnp.sin(math.pi * X0) * jnp.sin(2.0 * math.pi * Y0)
        lap_exact = -5.0 * (math.pi**2) * phi
        open_errs.append(float(jnp.max(jnp.abs(dec.laplacian(phi) - lap_exact))))
    assert _convergence_rate(open_errs[0], open_errs[1]) > 1.96


def test_convergence_3d_all_operators() -> None:
    """Verify O(h^2) convergence in 3D for grad, curl, curl_dual, div, grad_dual, laplacian, strain."""
    errs = {name: [] for name in ("grad", "curl", "curl_dual", "div", "grad_dual", "lap", "strain")}
    for n in (8, 16, 32):
        h = 2.0 * math.pi / n
        dec = StaggeredDECComplex((n, n, n), (h, h, h), bc="periodic")
        x0, y0, z0 = dec.coords0()
        c1 = cast(tuple[tuple[Array, ...], ...], dec.coords1())
        c2 = cast(tuple[tuple[Array, ...], ...], dec.coords2())
        x3, y3, z3 = dec.coords3()

        X0, Y0, Z0 = jnp.meshgrid(x0, y0, z0, indexing="ij")
        X1x, Y1x, Z1x = jnp.meshgrid(*c1[0], indexing="ij")
        X1y, Y1y, Z1y = jnp.meshgrid(*c1[1], indexing="ij")
        X1z, Y1z, Z1z = jnp.meshgrid(*c1[2], indexing="ij")
        X2x, Y2x, Z2x = jnp.meshgrid(*c2[0], indexing="ij")
        X2y, Y2y, Z2y = jnp.meshgrid(*c2[1], indexing="ij")
        X2z, Y2z, Z2z = jnp.meshgrid(*c2[2], indexing="ij")
        X3, Y3, Z3 = jnp.meshgrid(x3, y3, z3, indexing="ij")

        # 0-form: phi = sin(x) cos(y) sin(z)
        phi = jnp.sin(X0) * jnp.cos(Y0) * jnp.sin(Z0)
        gx, gy, gz = cast(tuple[Array, Array, Array], dec.grad(phi))
        errs["grad"].append(
            max(
                float(jnp.max(jnp.abs(gx - jnp.cos(X1x) * jnp.cos(Y1x) * jnp.sin(Z1x)))),
                float(jnp.max(jnp.abs(gy - (-jnp.sin(X1y) * jnp.sin(Y1y) * jnp.sin(Z1y))))),
                float(jnp.max(jnp.abs(gz - jnp.sin(X1z) * jnp.cos(Y1z) * jnp.cos(Z1z)))),
            )
        )
        errs["lap"].append(float(jnp.max(jnp.abs(dec.laplacian(phi) - (-3.0 * phi)))))

        # 1-form: A = (sin(y)cos(z), sin(z)cos(x), sin(x)cos(y))
        ax = jnp.sin(Y1x) * jnp.cos(Z1x)
        ay = jnp.sin(Z1y) * jnp.cos(X1y)
        az = jnp.sin(X1z) * jnp.cos(Y1z)
        cx, cy, cz = cast(tuple[Array, Array, Array], dec.curl((ax, ay, az)))
        errs["curl"].append(
            max(
                float(jnp.max(jnp.abs(cx - (-jnp.sin(X2x) * jnp.sin(Y2x) - jnp.cos(X2x) * jnp.cos(Z2x))))),
                float(jnp.max(jnp.abs(cy - (-jnp.sin(Y2y) * jnp.sin(Z2y) - jnp.cos(Y2y) * jnp.cos(X2y))))),
                float(jnp.max(jnp.abs(cz - (-jnp.sin(Z2z) * jnp.sin(X2z) - jnp.cos(Z2z) * jnp.cos(Y2z))))),
            )
        )

        # 2-form: F = (sin(x)cos(y), sin(y)cos(z), sin(z)cos(x))
        fx = jnp.sin(X2x) * jnp.cos(Y2x)
        fy = jnp.sin(Y2y) * jnp.cos(Z2y)
        fz = jnp.sin(Z2z) * jnp.cos(X2z)
        div_ex = jnp.cos(X3) * jnp.cos(Y3) + jnp.cos(Y3) * jnp.cos(Z3) + jnp.cos(Z3) * jnp.cos(X3)
        errs["div"].append(float(jnp.max(jnp.abs(dec.div((fx, fy, fz)) - div_ex))))

        # 3D dual curl of F: (d_y F_z - d_z F_y, d_z F_x - d_x F_z, d_x F_y - d_y F_x)
        cdx, cdy, cdz = cast(tuple[Array, Array, Array], dec.curl_dual((fx, fy, fz)))
        errs["curl_dual"].append(
            max(
                float(jnp.max(jnp.abs(cdx - (jnp.sin(Y1x) * jnp.sin(Z1x))))),
                float(jnp.max(jnp.abs(cdy - (jnp.sin(Z1y) * jnp.sin(X1y))))),
                float(jnp.max(jnp.abs(cdz - (jnp.sin(X1z) * jnp.sin(Y1z))))),
            )
        )

        # 3-form dual gradient
        q = jnp.sin(X3) * jnp.sin(Y3) * jnp.cos(Z3)
        qgx, qgy, qgz = dec.grad_dual(q)
        errs["grad_dual"].append(
            max(
                float(jnp.max(jnp.abs(qgx - jnp.cos(X2x) * jnp.sin(Y2x) * jnp.cos(Z2x)))),
                float(jnp.max(jnp.abs(qgy - jnp.sin(X2y) * jnp.cos(Y2y) * jnp.cos(Z2y)))),
                float(jnp.max(jnp.abs(qgz - (-jnp.sin(X2z) * jnp.sin(Y2z) * jnp.sin(Z2z))))),
            )
        )

        # 3D strain rate of A
        d_ten = dec.strain_rate((ax, ay, az))
        d01_ex = 0.5 * (-jnp.sin(X2z) * jnp.sin(Z2z) + jnp.cos(Y2z) * jnp.cos(Z2z))
        errs["strain"].append(
            max(
                float(jnp.max(jnp.abs(d_ten.diag[0]))),
                float(jnp.max(jnp.abs(d_ten.off_diag[0] - d01_ex))),
            )
        )

    for name, vals in errs.items():
        rate = _convergence_rate(vals[1], vals[2])
        assert rate > 1.95, f"3D {name} convergence rate {rate:.3f} < 1.95 (errors={vals})"


# ======================================================================
# 5. JAX jit / grad / vmap Compatibility, Precision & Matrix-Free Scale
# ======================================================================


@pytest.mark.parametrize("bc", BCS)
def test_jax_jit_grad_and_vmap_compatibility(bc: BoundaryCondition) -> None:
    """Verify jax.jit, jax.grad (vs exact analytical & FD), and jax.vmap across BCs."""
    dec = StaggeredDECComplex((6, 7, 5), (0.15, 0.22, 0.31), bc=bc)
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(800), 3)
    phi = cast(Array, _random_form(k1, dec, 0))
    vel = _random_form(k2, dec, 1)
    a_form = _random_form(k3, dec, 1)

    # 1. Exact Dirichlet energy gradient: grad_phi (0.5 * <d0 phi, d0 phi>_{star1}) == star0(d0_adj(d0 phi))
    @jax.jit
    def dirichlet_energy(p: Array) -> Array:
        g = dec.d0(p)
        return 0.5 * dec.inner(1, g, g)

    grad_ad = jax.grad(dirichlet_energy)(phi)
    grad_exact = dec.star0(dec.d0_adj(dec.d0(phi)))
    assert float(jnp.max(jnp.abs(grad_ad - grad_exact))) / float(jnp.max(jnp.abs(grad_exact))) < 1e-14

    # 2. Composite loss through curl, div, strain_rate, div_stress, advection vs central FD
    @jax.jit
    def composite_loss(p: Array, u: Form, a: Form) -> Array:
        c = dec.d1(a)
        d = dec.d2(c)
        adv = dec.advect_scalar(p, u, mode="skew")
        d_ten = dec.strain_rate(u)
        force = dec.div_stress(d_ten.scale(1.5))
        return (
            0.5 * dec.inner(2, c, c)
            + 0.5 * dec.inner(3, d, d)
            + 0.5 * dec.inner_pointwise(0, adv, adv)
            + 0.5 * dec.inner_pointwise(1, force, force)
        )

    g_phi, g_u, g_a = jax.grad(composite_loss, argnums=(0, 1, 2))(phi, vel, a_form)
    eps = 1e-6
    dp = cast(Array, _random_form(jax.random.PRNGKey(810), dec, 0))
    du = _random_form(jax.random.PRNGKey(811), dec, 1)
    da = _random_form(jax.random.PRNGKey(812), dec, 1)

    # Directional derivative check via central FD
    loss_p = float(
        composite_loss(
            phi + eps * dp,
            tuple(u_c + eps * du_c for u_c, du_c in zip(cast(tuple[Array, ...], vel), cast(tuple[Array, ...], du), strict=True)),
            tuple(a_c + eps * da_c for a_c, da_c in zip(cast(tuple[Array, ...], a_form), cast(tuple[Array, ...], da), strict=True)),
        )
    )
    loss_m = float(
        composite_loss(
            phi - eps * dp,
            tuple(u_c - eps * du_c for u_c, du_c in zip(cast(tuple[Array, ...], vel), cast(tuple[Array, ...], du), strict=True)),
            tuple(a_c - eps * da_c for a_c, da_c in zip(cast(tuple[Array, ...], a_form), cast(tuple[Array, ...], da), strict=True)),
        )
    )
    fd_dir = (loss_p - loss_m) / (2.0 * eps)
    ad_dir = float(
        jnp.sum(g_phi * dp)
        + sum(jnp.sum(gu_c * du_c) for gu_c, du_c in zip(g_u, cast(tuple[Array, ...], du), strict=True))
        + sum(jnp.sum(ga_c * da_c) for ga_c, da_c in zip(g_a, cast(tuple[Array, ...], da), strict=True))
    )
    assert abs(ad_dir - fd_dir) / max(abs(ad_dir), abs(fd_dir), 1.0) < 1e-8

    # 3. jax.vmap over batched 0-forms
    batch_phi = jax.random.normal(jax.random.PRNGKey(820), (4, *dec.shape), dtype=jnp.float64)
    batched_lap = jax.vmap(dec.laplacian)(batch_phi)
    assert batched_lap.shape == batch_phi.shape
    assert float(jnp.max(jnp.abs(batched_lap[0] - dec.laplacian(batch_phi[0])))) < 1e-15


def test_matrix_free_large_3d_grid_and_precision_guards() -> None:
    """32^3 grid runs matrix-free without OOM; float32 inputs raise PrecisionError."""
    dec = StaggeredDECComplex((32, 32, 32), (0.1, 0.1, 0.1), bc="periodic")
    phi = jnp.ones((32, 32, 32), dtype=jnp.float64)
    g = jax.jit(dec.d0)(phi)
    c = jax.jit(dec.d1)(g)
    d = jax.jit(dec.d2)(c)
    assert float(jnp.max(jnp.abs(d))) == 0.0

    # Strict float32 and complex rejection
    phi_f32 = jnp.ones((32, 32, 32), dtype=jnp.float32)
    with pytest.raises(PrecisionError, match="float32"):
        dec.d0(phi_f32)
    with pytest.raises(PrecisionError, match="float32"):
        jax.jit(dec.star0)(phi_f32)
    phi_c128 = jnp.ones((32, 32, 32), dtype=jnp.complex128)
    with pytest.raises(PrecisionError, match="complex"):
        dec.d0(phi_c128)


def test_minimal_grids_coords_and_second_order_ad() -> None:
    """Verify minimal grid sizes, coords<->form_shapes consistency, and exact 2nd-order AD."""
    # Minimal valid grids: N=1 for periodic/open, N=2 for reflective
    for bc, shape in (("periodic", (1, 1)), ("open", (1, 1)), ("reflective", (2, 2))):
        dec = StaggeredDECComplex(shape, (0.25, 0.5), bc=bc)
        phi = cast(Array, _dyadic_form(jax.random.PRNGKey(900), dec, 0))
        assert bool(jnp.all(cast(Array, dec.d1(dec.d0(phi))) == 0.0))
        f = cast(Array, _dyadic_form(jax.random.PRNGKey(901), dec, 2))
        # Power-of-2 spacing + dyadic field => bit-exact dual coboundary 0.0!
        assert bool(jnp.all(dec.d0_adj(dec.d1_adj(f)) == 0.0))

    # Coordinates match form_shapes and float64 across 1D/2D/3D and all BCs
    for bc in BCS:
        dec3 = StaggeredDECComplex((3, 4, 5), (0.25, 0.5, 0.125), bc=bc)
        c0 = dec3.coords0()
        assert tuple(a.shape[0] for a in c0) == dec3.form_shapes(0)
        assert all(a.dtype == jnp.float64 for a in c0)
        c1 = cast(tuple[tuple[Array, ...], ...], dec3.coords1())
        assert tuple(tuple(a.shape[0] for a in comp) for comp in c1) == dec3.form_shapes(1)
        c2 = cast(tuple[tuple[Array, ...], ...], dec3.coords2())
        assert tuple(tuple(a.shape[0] for a in comp) for comp in c2) == dec3.form_shapes(2)
        c3 = dec3.coords3()
        assert tuple(a.shape[0] for a in c3) == dec3.form_shapes(3)

        # Physical curl(grad) and 3D div(curl) bit-exact on power-of-2 spacing + dyadic inputs
        phi = cast(Array, _dyadic_form(jax.random.PRNGKey(905), dec3, 0))
        a_vec = _dyadic_form(jax.random.PRNGKey(906), dec3, 1)
        cg = dec3.curl(dec3.grad(phi))
        assert isinstance(cg, tuple)
        assert all(bool(jnp.all(c == 0.0)) for c in cg)
        assert bool(jnp.all(dec3.div(dec3.curl(a_vec)) == 0.0))

    # Exact 2nd-order AD (Hessian of Dirichlet energy == star0 @ d0_adj @ d0)
    dec1 = StaggeredDECComplex((6,), (0.25,), bc="reflective")
    phi1 = jnp.linspace(0.1, 1.1, 6, dtype=jnp.float64)

    def energy(p: Array) -> Array:
        g = dec1.d0(p)
        return 0.5 * dec1.inner(1, g, g)

    hess = jax.hessian(energy)(phi1)
    # Apply Hessian to a probe vector v and compare with star0(d0_adj(d0(v)))
    v = jnp.array([0.3, -0.7, 1.2, -0.4, 0.9, -0.2], dtype=jnp.float64)
    expected_hv = dec1.star0(dec1.d0_adj(dec1.d0(v)))
    assert float(jnp.max(jnp.abs(hess @ v - expected_hv))) < 1e-14


def test_validation_and_error_handling() -> None:
    """Invalid dimensions, BCs, spacings, degrees, and shapes raise crisp ValueErrors."""
    with pytest.raises(ValueError, match="1D, 2D, or 3D"):
        StaggeredDECComplex((4, 4, 4, 4), (0.1, 0.1, 0.1, 0.1))
    with pytest.raises(ValueError, match="integers"):
        StaggeredDECComplex((True, 4), (0.1, 0.1))
    with pytest.raises(ValueError, match="positive real numbers"):
        StaggeredDECComplex((4,), (True,))
    with pytest.raises(ValueError, match="spacing length"):
        StaggeredDECComplex((4, 4), (0.1,))
    with pytest.raises(ValueError, match="Unsupported bc"):
        StaggeredDECComplex((4,), (0.1,), bc="dirichlet")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be >= 2"):
        StaggeredDECComplex((1, 4), (0.1, 0.1), bc="reflective")
    with pytest.raises(ValueError, match="finite and positive"):
        StaggeredDECComplex((4,), (0.0,))
    with pytest.raises(ValueError, match="finite and positive"):
        StaggeredDECComplex((4,), (math.nan,))
    with pytest.raises(ValueError, match="finite and positive"):
        StaggeredDECComplex((4,), (math.inf,))

    dec2 = StaggeredDECComplex((6, 6), (0.1, 0.1), bc="periodic")
    with pytest.raises(ValueError, match="invalid for a 2D"):
        dec2.d2((jnp.zeros((6, 6)), jnp.zeros((6, 6)), jnp.zeros((6, 6))))
    with pytest.raises(ValueError, match="shape"):
        dec2.d0(jnp.zeros((5, 6), dtype=jnp.float64))
    with pytest.raises(ValueError, match="Unsupported advection mode"):
        dec2.advect_scalar(
            jnp.zeros((6, 6), dtype=jnp.float64),
            (jnp.zeros((6, 6), dtype=jnp.float64), jnp.zeros((6, 6), dtype=jnp.float64)),
            mode="upwind",  # type: ignore[arg-type]
        )

    # Stacked array input convenience on periodic 2D
    stacked = jnp.zeros((2, 6, 6), dtype=jnp.float64)
    assert cast(Array, dec2.d1(stacked)).shape == (6, 6)

    # SymmetricTensor arithmetic checks
    t1 = dec2.strain_rate(stacked)
    t2 = t1 + t1
    t3 = t2 - t1
    assert isinstance(t3, SymmetricTensor)
    assert float(jnp.max(jnp.abs(t3.trace()))) == 0.0
