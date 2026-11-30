"""Unit and Hypothesis property tests for Poisson and Onsager algebraic operators."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from hypothesis import given, settings
from hypothesis import strategies as st

from dgeneric.core.operators import (
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    LiePoissonOperator,
    OnsagerChannel,
    OnsagerOperator,
    PoissonOperator,
    SkewProjectionPoissonOperator,
    ZeroOnsagerOperator,
    ZeroPoissonOperator,
)
from dgeneric.precision import as_f64


class CustomDiffusiveChannel(OnsagerChannel):
    """Subclass test fixture exercising OnsagerChannel inheritance."""

    conductance: jax.Array
    noise_dim: int = 1

    def _c_vec(self, grad_e: jax.Array | None) -> jax.Array:
        assert grad_e is not None
        return as_f64([grad_e[1], -grad_e[0], 0.0])

    def apply_c(
        self,
        _z: jax.Array,
        v: jax.Array,
        _params: object = None,
        grad_e: jax.Array | None = None,
    ) -> jax.Array:
        return jnp.asarray([jnp.dot(self._c_vec(grad_e), v)], dtype=jnp.float64)

    def apply_c_adj(
        self,
        _z: jax.Array,
        q: jax.Array,
        _params: object = None,
        grad_e: jax.Array | None = None,
    ) -> jax.Array:
        return q[0] * self._c_vec(grad_e)

    def apply_gamma(
        self,
        _z: jax.Array,
        q: jax.Array,
        _params: object = None,
    ) -> jax.Array:
        return self.conductance * q

    def apply_gamma_sqrt(
        self,
        _z: jax.Array,
        dw_alpha: jax.Array,
        _params: object = None,
    ) -> jax.Array:
        return jnp.sqrt(self.conductance) * dw_alpha


def _jacobi_residual(op: PoissonOperator, z: jax.Array, grad_s: jax.Array | None = None) -> float:
    """Compute max Schouten-Nijenhuis Jacobi tensor residual sum_l (L_{il} d_l L_{jk} + cyc)."""
    l_mat = op.dense(z, grad_s=grad_s)
    dl_dz = jax.jacfwd(lambda x: op.dense(x, grad_s=grad_s))(z)  # shape (N, N, N): dl_dz[j, k, l]
    term1 = jnp.einsum("il,jkl->ijk", l_mat, dl_dz)
    term2 = jnp.einsum("jl,kil->ijk", l_mat, dl_dz)
    term3 = jnp.einsum("kl,ijl->ijk", l_mat, dl_dz)
    return float(jnp.max(jnp.abs(term1 + term2 + term3)))


def test_poisson_operators_skew_degeneracy_and_jacobi() -> None:
    z = as_f64([1.2, -0.8, 0.5])
    v = as_f64([-0.3, 0.9, 1.4])

    # 1. ZeroPoissonOperator & ExplicitPoissonOperator
    z_op = ZeroPoissonOperator()
    assert isinstance(z_op, PoissonOperator)
    assert z_op.is_canonical_jacobi is True
    assert jnp.allclose(z_op.mv(z, v), jnp.zeros(3))

    exp_op = ExplicitPoissonOperator(
        matrix_fn=lambda _x, _p: as_f64([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert isinstance(exp_op, PoissonOperator)
    assert exp_op.is_canonical_jacobi is True
    l_exp = exp_op.dense(z)
    assert float(jnp.max(jnp.abs(l_exp + l_exp.T))) == 0.0
    assert jnp.allclose(exp_op.mv(z, v), l_exp @ v, atol=1e-15)
    assert _jacobi_residual(exp_op, z) < 1e-15

    # 2. LiePoissonOperator on so(3)*
    so3 = LiePoissonOperator.so3()
    assert so3.is_canonical_jacobi is True
    l_so3 = so3.dense(z)
    assert float(jnp.max(jnp.abs(l_so3 + l_so3.T))) == 0.0
    assert jnp.allclose(so3.mv(z, v), jnp.cross(z, v), atol=1e-15)
    # Casimir C(m) = 0.5 ||m||^2 has grad = z -> L(z) z == 0
    assert float(jnp.max(jnp.abs(so3.mv(z, z)))) < 1e-15
    assert _jacobi_residual(so3, z) < 1e-15

    # 3. SkewProjectionPoissonOperator (honest is_canonical_jacobi == False)
    def raw_fn(x: jax.Array, _p: object) -> jax.Array:
        return as_f64([[0.0, 1.0 + x[0], -0.5 * x[2]], [-1.0, 0.0, 2.0 * x[1]], [0.5, -2.0, 0.0]])

    def c1_grad(x: jax.Array, _p: object) -> jax.Array:
        return as_f64([1.0, 1.0, x[2]])

    # Include an intentionally collinear second Casimir gradient to test rank-deficient MGS2!
    def c2_grad_collinear(x: jax.Array, _p: object) -> jax.Array:
        return 2.5 * as_f64([1.0, 1.0, x[2]])

    proj_op = SkewProjectionPoissonOperator(
        raw_skew_fn=raw_fn,
        casimir_grad_fns=(c1_grad, c2_grad_collinear),
    )
    assert proj_op.is_canonical_jacobi is False
    grad_s = as_f64([0.4, -0.7, 1.3])
    l_proj = jax.jit(lambda x, gs: proj_op.dense(x, grad_s=gs))(z, grad_s)
    assert float(jnp.max(jnp.abs(l_proj + l_proj.T))) < 1e-15
    assert jnp.allclose(proj_op.mv(z, v, grad_s=grad_s), l_proj @ v, atol=1e-15)
    assert float(jnp.max(jnp.abs(proj_op.mv(z, grad_s, grad_s=grad_s)))) < 1e-15
    assert float(jnp.max(jnp.abs(proj_op.mv(z, c1_grad(z, None), grad_s=grad_s)))) < 1e-15

    # Verify AD smoothness when grad_s == 0 identically!
    jac_zero_gs = jax.jit(
        jax.jacfwd(lambda gs: proj_op.mv(z, v, grad_s=gs))
    )(jnp.zeros(3, dtype=jnp.float64))
    assert not bool(jnp.any(jnp.isnan(jac_zero_gs)))


def test_four_bracket_onsager_multi_casimir_psd_and_exact_fdt_noise() -> None:
    z = as_f64([1.5, -0.4, 0.9, 2.1])
    grad_e = as_f64([2.0, -1.0, 0.5, 1.2])

    def c1_fn(_x: jax.Array, _p: object) -> jax.Array:
        return as_f64([1.0, 1.0, 1.0, 1.0])

    def c2_fn(x: jax.Array, _p: object) -> jax.Array:
        return as_f64([x[0], 0.0, -x[2], 2.0])

    # Collinear duplicate constraint to stress rank-deficiency handling
    def c3_dup(_x: jax.Array, _p: object) -> jax.Array:
        return as_f64([-2.0, -2.0, -2.0, -2.0])

    def b_fn(x: jax.Array, _p: object) -> jax.Array:
        return as_f64(
            [
                [1.0 + 0.1 * x[0], 0.2, -0.1, 0.3, 0.0],
                [-0.3, 1.2, 0.4, 0.0, 0.5],
                [0.2, -0.1, 0.9 + 0.2 * x[2], -0.4, 0.1],
                [0.0, 0.5, -0.2, 1.1, -0.3],
            ]
        )

    m4 = FourBracketOnsager(
        metric_factor_fn=b_fn,
        casimir_grad_fns=(c1_fn, c2_fn, c3_dup),
        noise_dim=5,
    )
    assert isinstance(m4, OnsagerOperator)
    assert m4.noise_dim == 5

    m_dense = jax.jit(lambda x, ge: m4.dense(x, grad_e=ge))(z, grad_e)
    v = as_f64([0.7, -1.1, 0.3, -0.8])
    assert float(jnp.max(jnp.abs(m_dense - m_dense.T))) < 1e-15
    assert float(jnp.max(jnp.abs(m4.mv(z, v, grad_e=grad_e) - m_dense @ v))) < 1e-14

    # PSD check (relative to spectral norm ||M||_2 under float64 LAPACK eigvalsh)
    eigvals = jnp.linalg.eigvalsh(m_dense)
    scale_m = max(1.0, float(jnp.max(jnp.abs(eigvals))))
    assert float(jnp.min(eigvals)) >= -1e-15 * scale_m

    # Exact annihilation of grad_e and all Casimirs
    assert float(jnp.max(jnp.abs(m4.mv(z, grad_e, grad_e=grad_e)))) < 1e-14
    assert float(jnp.max(jnp.abs(m4.mv(z, c1_fn(z, None), grad_e=grad_e)))) < 1e-14
    assert float(jnp.max(jnp.abs(m4.mv(z, c2_fn(z, None), grad_e=grad_e)))) < 1e-14

    # Exact noise factorization B_eff @ B_eff.T == M_4!
    b_eff = jax.vmap(
        lambda e_r: m4.noise_mv(z, e_r, grad_e=grad_e),
        out_axes=1,
    )(jnp.eye(5, dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(b_eff @ b_eff.T - m_dense))) < 1e-14

    # Pathwise conservation in single Monte Carlo realization
    dw = as_f64([1.7, -0.9, 2.3, -1.4, 0.8])
    noise_inc = m4.noise_mv(z, dw, grad_e=grad_e)
    assert float(jnp.abs(jnp.dot(grad_e, noise_inc))) < 1e-14
    assert float(jnp.abs(jnp.dot(c1_fn(z, None), noise_inc))) < 1e-14
    assert float(jnp.abs(jnp.dot(c2_fn(z, None), noise_inc))) < 1e-14

    # AD safety at zero constraint gradients
    m4_single = FourBracketOnsager(metric_factor_fn=b_fn, noise_dim=5)
    zero_ge = jnp.zeros(4, dtype=jnp.float64)
    jac_mv_zero = jax.jit(jax.jacfwd(lambda ge: m4_single.mv(z, v, grad_e=ge)))(zero_ge)
    jac_noise_zero = jax.jit(jax.jacfwd(lambda ge: m4_single.noise_mv(z, dw, grad_e=ge)))(zero_ge)
    assert not bool(jnp.any(jnp.isnan(jac_mv_zero)))
    assert not bool(jnp.any(jnp.isnan(jac_noise_zero)))


def test_channel_sum_onsager_matrix_free_and_auto_transpose() -> None:
    z = as_f64([1.0, 2.0, 3.0])
    grad_e = as_f64([0.5, -1.5, 2.0])

    ch1 = CustomDiffusiveChannel(conductance=as_f64(2.5))
    # Channel 2 uses OnsagerChannel.from_functions WITHOUT apply_c_adj_fn (auto linear_transpose!)
    ch2 = OnsagerChannel.from_functions(
        noise_dim=2,
        apply_c_fn=lambda _x, v, _p, ge: jnp.stack(
            [
                ge[2] * v[0] - ge[0] * v[2],  # type: ignore[index]
                ge[2] * v[1] - ge[1] * v[2],  # type: ignore[index]
            ]
        ),
        apply_gamma_fn=lambda _x, q, _p: as_f64([[3.0, 0.5], [0.5, 2.0]]) @ q,
        apply_gamma_sqrt_fn=lambda _x, dw, _p: jnp.linalg.cholesky(
            as_f64([[3.0, 0.5], [0.5, 2.0]])
        )
        @ dw,
    )

    op = ChannelSumOnsager(channels=(ch1, ch2))
    assert op.noise_dim == 3
    m_mat = jax.jit(lambda x, ge: op.dense(x, grad_e=ge))(z, grad_e)
    assert float(jnp.max(jnp.abs(m_mat - m_mat.T))) < 1e-15
    eigvals = jnp.linalg.eigvalsh(m_mat)
    scale_m = max(1.0, float(jnp.max(jnp.abs(eigvals))))
    assert float(jnp.min(eigvals)) >= -1e-15 * scale_m
    assert float(jnp.max(jnp.abs( op.mv(z, grad_e, grad_e=grad_e) ))) < 1e-15

    b_eff = jax.vmap(
        lambda e_r: op.noise_mv(z, e_r, grad_e=grad_e),
        out_axes=1,
    )(jnp.eye(3, dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(b_eff @ b_eff.T - m_mat))) < 1e-14

    dw = as_f64([-1.2, 0.7, 1.9])
    assert float(jnp.abs(jnp.dot(grad_e, op.noise_mv(z, dw, grad_e=grad_e)))) < 1e-14

    # Also exercise ZeroOnsagerOperator and ExplicitOnsagerOperator
    z_ons = ZeroOnsagerOperator()
    assert jnp.allclose(z_ons.mv(z, grad_e), jnp.zeros(3))
    assert jnp.allclose(z_ons.noise_mv(z, jnp.zeros(0)), jnp.zeros(3))

    b_static = as_f64([[1.0, 0.0], [0.5, 1.0], [-0.5, 0.2]])
    exp_ons = ExplicitOnsagerOperator(
        matrix_fn=lambda _x, _p: b_static @ b_static.T,
        noise_factor_fn=lambda _x, _p: b_static,
        noise_dim=2,
    )
    b_exp = jax.vmap(lambda e_r: exp_ons.noise_mv(z, e_r), out_axes=1)(jnp.eye(2))
    assert float(jnp.max(jnp.abs(b_exp @ b_exp.T - exp_ons.dense(z)))) < 1e-15


@given(
    b_entries=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=12,
        max_size=12,
    ),
    ge_entries=st.lists(
        st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ),
    v_entries=st.lists(
        st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=3,
    ),
)
@settings(max_examples=40, deadline=None)
def test_property_four_bracket_laws(
    b_entries: list[float],
    ge_entries: list[float],
    v_entries: list[float],
) -> None:
    b_mat = as_f64(b_entries).reshape(3, 4)
    ge = as_f64(ge_entries)
    v = as_f64(v_entries)
    z = as_f64([0.1, 0.2, 0.3])

    op = FourBracketOnsager(metric_factor_fn=lambda _x, _p: b_mat, noise_dim=4)
    mv_ge = op.mv(z, ge, grad_e=ge)
    mv_v = op.mv(z, v, grad_e=ge)
    m_mat = op.dense(z, grad_e=ge)

    m_scale = max(1.0, float(jnp.max(jnp.abs(m_mat))))
    ge_scale = max(1.0, float(jnp.max(jnp.abs(ge))))
    v_scale2 = max(1.0, float(jnp.dot(v, v)))

    assert float(jnp.max(jnp.abs(mv_ge))) < 1e-14 * m_scale * ge_scale
    assert float(jnp.dot(v, mv_v)) >= -1e-15 * m_scale * v_scale2
    b_eff = jax.vmap(lambda e_r: op.noise_mv(z, e_r, grad_e=ge), out_axes=1)(jnp.eye(4))
    assert float(jnp.max(jnp.abs(b_eff @ b_eff.T - m_mat))) < 1e-14 * m_scale
