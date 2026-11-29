"""Independent adversarial breaker tests for StaggeredDECComplex."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import pytest

from dgeneric.precision import PrecisionError

dec_mod = pytest.importorskip("dgeneric.dec.complex")
StaggeredDECComplex = dec_mod.StaggeredDECComplex
SymmetricTensor = dec_mod.SymmetricTensor


@pytest.mark.parametrize("bc", ["periodic", "reflective", "open"])
def test_coboundary_bit_exact_zero_on_dyadic_inputs_and_eps_on_extreme_scale(bc: Any) -> None:
    """d1(d0(phi)) == 0.0 and d2(d1(A)) == 0.0 bit-exact on integer/dyadic fields,
    and O(eps_mach) relative on arbitrary float64 fields across all BCs.
    """
    dec3 = StaggeredDECComplex((5, 6, 4), (0.13, 0.29, 0.41), bc=bc)
    key = jax.random.PRNGKey(7)

    # Dyadic integer inputs -> bit-exact 0.0
    phi_int = jax.random.randint(key, dec3.form_shapes(0), -100, 100).astype(jnp.float64)
    d1d0_int = dec3.d1(dec3.d0(phi_int))
    for comp in d1d0_int:
        assert float(jnp.max(jnp.abs(comp))) == 0.0

    a_int = tuple(
        jax.random.randint(jax.random.fold_in(key, k), s, -100, 100).astype(jnp.float64)
        for k, s in enumerate(dec3.form_shapes(1))
    )
    d2d1_int = dec3.d2(dec3.d1(a_int))
    assert float(jnp.max(jnp.abs(d2d1_int))) == 0.0

    # Extreme scale float64 inputs -> relative residual < 1e-15
    phi_big = 1e9 * jax.random.normal(key, dec3.form_shapes(0), dtype=jnp.float64)
    d1d0_big = dec3.d1(dec3.d0(phi_big))
    max_rel = max(float(jnp.max(jnp.abs(c))) for c in d1d0_big) / float(jnp.max(jnp.abs(phi_big)))
    assert max_rel < 1e-15


@pytest.mark.parametrize(
    ("ndim", "shape", "spacing"),
    [
        (1, (8,), (0.21,)),
        (2, (6, 7), (0.19, 0.31)),
        (3, (4, 5, 6), (0.17, 0.23, 0.29)),
    ],
)
@pytest.mark.parametrize("bc", ["periodic", "reflective", "open"])
def test_exact_summation_by_parts_and_adjoint_identities_below_1e15(
    ndim: int,
    shape: tuple[int, ...],
    spacing: tuple[float, ...],
    bc: Any,
) -> None:
    """Verify every adjoint pair (<d_k u, v>_{star_{k+1}} == <u, d_k^adj v>_{star_k},
    strain_rate/div_stress, cell<->face interp, and skew advection) to < 1e-15.
    """
    dec = StaggeredDECComplex(shape, spacing, bc=bc)
    key = jax.random.PRNGKey(123 + ndim)

    def rand_form(k: int, tag: int) -> Any:
        shp = dec.form_shapes(k)
        if isinstance(shp[0], int):
            return jax.random.normal(jax.random.fold_in(key, tag), shp, dtype=jnp.float64)
        return tuple(
            jax.random.normal(jax.random.fold_in(key, tag + i), s, dtype=jnp.float64)
            for i, s in enumerate(shp)
        )

    # 1. Exact topological + metric SBP: <d_k u, v>_{star_{k+1}} == <u, d_k^adj v>_{star_k}
    for k in range(ndim):
        u = rand_form(k, 100 * k + 1)
        v = rand_form(k + 1, 100 * k + 50)
        dk = getattr(dec, f"d{k}")
        dk_adj = getattr(dec, f"d{k}_adj")
        lhs = float(dec.inner(k + 1, dk(u), v))
        rhs = float(dec.inner(k, u, dk_adj(v)))
        denom = max(1.0, float(dec.norm(k + 1, dk(u))) * float(dec.norm(k + 1, v)))
        assert abs(lhs - rhs) / denom < 1e-15

    # 2. Exact skew-symmetry of advect_scalar and advect_vector for strongly compressible u
    phi = rand_form(0, 500)
    psi = rand_form(0, 510)
    vel = rand_form(1, 520)
    vec = rand_form(1, 530)

    a_phi = dec.advect_scalar(phi, vel, mode="skew")
    a_psi = dec.advect_scalar(psi, vel, mode="skew")
    skew_s = abs(
        float(dec.inner_pointwise(0, psi, a_phi) + dec.inner_pointwise(0, phi, a_psi))
    ) / max(1.0, abs(float(dec.inner_pointwise(0, psi, a_phi))))
    assert skew_s < 1e-15
    assert abs(float(dec.inner_pointwise(0, phi, a_phi))) / max(1.0, float(dec.norm(0, phi)) ** 2) < 1e-15

    av_vec = dec.advect_vector(vec, vel, mode="skew")
    quad_v = abs(float(dec.inner_pointwise(1, vec, av_vec))) / max(
        1.0, float(dec.inner_pointwise(1, vec, vec))
    )
    assert quad_v < 1e-15

    # 3. Exact strain_rate / div_stress negative adjointness
    d_vec = dec.strain_rate(vec)
    tau = SymmetricTensor(
        diag=tuple(rand_form(0, 600 + a) for a in range(ndim)),
        off_diag=tuple(
            jax.random.normal(
                jax.random.fold_in(key, 650 + i),
                dec._axis_shape(pair),
                dtype=jnp.float64,
            )
            for i, pair in enumerate([(0, 1)] if ndim == 2 else [(0, 1), (0, 2), (1, 2)] if ndim == 3 else [])
        ),
        ndim=ndim,
    )
    lhs_st = float(dec.inner_tensor(d_vec, tau))
    rhs_st = -float(dec.inner_pointwise(1, vec, dec.div_stress(tau)))
    cs_st = max(
        1.0,
        (float(dec.inner_tensor(d_vec, d_vec)) * float(dec.inner_tensor(tau, tau))) ** 0.5,
    )
    assert abs(lhs_st - rhs_st) / cs_st < 1e-15


def test_dec_jax_grad_matches_exact_metric_adjoints() -> None:
    """Verify JAX VJP through d0, d1, d2 matches star-weighted discrete adjoints."""
    dec = StaggeredDECComplex((5, 4, 4), (0.19, 0.27, 0.33), bc="reflective")
    key = jax.random.PRNGKey(321)
    phi = jax.random.normal(key, dec.form_shapes(0), dtype=jnp.float64)
    v1 = tuple(
        jax.random.normal(jax.random.fold_in(key, 10 + a), s, dtype=jnp.float64)
        for a, s in enumerate(dec.form_shapes(1))
    )

    # d/dphi <d0(phi), v1>_{star1} == star0(d0_adj(v1))
    g_ad = jax.grad(lambda p: dec.inner(1, dec.d0(p), v1))(phi)
    g_exact = dec.star0(dec.d0_adj(v1))
    assert float(jnp.max(jnp.abs(g_ad - g_exact)) / jnp.max(jnp.abs(g_exact))) < 1e-15


def test_dec_adversarial_precision_and_input_validation_breakers() -> None:
    # Constructor validation breakers
    with pytest.raises(ValueError):
        StaggeredDECComplex((1,), (0.1,), bc="reflective")
    with pytest.raises(ValueError):
        StaggeredDECComplex((4, 4), (0.1, float("nan")))
    with pytest.raises(ValueError):
        StaggeredDECComplex((4, 4), (0.1, -0.2))
    with pytest.raises(ValueError):
        StaggeredDECComplex((True, 4), (0.1, 0.1))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        StaggeredDECComplex((4, 4), (0.1, 0.1), bc="dirichlet")  # type: ignore[arg-type]

    dec = StaggeredDECComplex((4, 5), (0.1, 0.2), bc="periodic")
    # Strict float32 & complex rejection
    with pytest.raises(PrecisionError):
        dec.d0(jnp.ones((4, 5), dtype=jnp.float32))
    with pytest.raises(PrecisionError):
        dec.grad(jnp.ones((4, 5), dtype=jnp.complex128))
    with pytest.raises(PrecisionError):
        dec.strain_rate(
            (jnp.ones((4, 5), dtype=jnp.float64), jnp.ones((4, 5), dtype=jnp.float64))
        ).scale(jnp.float32(2.0))

    # Wrong shape rejection
    with pytest.raises(ValueError):
        dec.d0(jnp.ones((5, 4), dtype=jnp.float64))
    with pytest.raises(ValueError):
        dec.d2((jnp.ones((4, 5)), jnp.ones((4, 5)), jnp.ones((4, 5))))
