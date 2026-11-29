"""Independent analytical ground-truth tests for Phase 1 Core Algebraic IR (dgeneric.core).

Independently derives exact closed forms, 80-digit mpmath references, analytical
Hessians, Morrison-Updike Kulkarni-Nomizu identities, multi-Casimir projections,
Jacobi identities, and composed Port-GENERIC thermodynamic balances without
copying any solver implementation code.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import pytest
from jaxtyping import Array

core = pytest.importorskip("dgeneric.core")
from dgeneric.verify.auditor import audit_system, check_jacobi_identity  # noqa: E402


def _mp_gonzalez_scalar_1d(z0: float, z1: float) -> tuple[float, float]:
    """80-digit mpmath ground truth for Gonzalez discrete gradient of f(z) = exp(z) + z^4 / 4
    and its derivative d(bar_grad f)/dz1.
    """
    with mp.workdps(80):
        a = mp.mpf(z0)
        b = mp.mpf(z1)
        if a == b:
            val = mp.exp(a) + a**3
            dval_db = mp.mpf("0.5") * (mp.exp(a) + 3 * a**2)
            return float(val), float(dval_db)
        f = lambda x: mp.exp(x) + x**4 / 4  # noqa: E731
        df = lambda x: mp.exp(x) + x**3  # noqa: E731
        dz = b - a
        val = (f(b) - f(a)) / dz
        dval_db = (df(b) * dz - (f(b) - f(a))) / (dz * dz)
        return float(val), float(dval_db)


@pytest.mark.parametrize(
    ("z0", "z1"),
    [
        (0.7, 0.7),
        (0.7, 0.7 + 1e-13),
        (0.7, 0.7 + 1e-8),
        (0.7, 0.7 + 1e-4),
        (0.7, 0.7 + 0.05),
        (0.7, 0.7 + 0.12 - 1e-9),
        (0.7, 0.7 + 0.12 + 1e-9),
        (0.7, 1.9),
    ],
)
def test_gonzalez_1d_matches_80digit_mpmath_value_and_jacobian(z0: float, z1: float) -> None:
    """Verify primal value and d(bar_grad F)/dz_next against 80-digit mpmath across all scales."""
    ref_val, ref_jac = _mp_gonzalez_scalar_1d(z0, z1)
    gonz = core.GonzalezDiscreteGradient()

    def fn(z: Array, _p: Any) -> Array:
        return jnp.exp(z[0]) + 0.25 * z[0] ** 4

    a = jnp.array([z0], dtype=jnp.float64)
    b = jnp.array([z1], dtype=jnp.float64)
    val = float(gonz(fn, a, b)[0])
    jac = float(jax.jacfwd(lambda zp: gonz(fn, a, zp))(b)[0, 0])

    assert abs(val - ref_val) / max(1.0, abs(ref_val)) < 1e-14
    assert abs(jac - ref_jac) / max(1.0, abs(ref_jac)) < 1e-12


def test_discrete_gradient_exact_identity_on_thermodynamic_logarithmic_entropy() -> None:
    """Hard gate #1 from MATH_SPEC.md: |bar_grad F . dz - dF| < 1e-14 on real chemical/gas
    entropies S(c) = -sum(c log c) + log(c0 + c1) across tiny AND moderate concentrations!
    """
    gonz = core.GonzalezDiscreteGradient()
    ia = core.ItohAbeDiscreteGradient()

    def thermo_s(z: Array, _p: Any) -> Array:
        return -jnp.sum(z * jnp.log(z)) + jnp.log(z[0] + z[1])

    pairs = [
        (jnp.array([1e-4, 2e-4], dtype=jnp.float64), jnp.array([5e-4, 1.5e-4], dtype=jnp.float64)),
        (jnp.array([0.01, 0.02], dtype=jnp.float64), jnp.array([0.05, 0.015], dtype=jnp.float64)),
        (jnp.array([0.02, 0.03], dtype=jnp.float64), jnp.array([0.02 + 1e-6, 0.03 - 1e-6], dtype=jnp.float64)),
        (jnp.array([1.2, 2.3], dtype=jnp.float64), jnp.array([1.2, 2.3], dtype=jnp.float64)),
        (jnp.array([0.5, 1.5], dtype=jnp.float64), jnp.array([2.1, 0.4], dtype=jnp.float64)),
    ]
    for z0, z1 in pairs:
        dz = z1 - z0
        df = float(thermo_s(z1, None) - thermo_s(z0, None))
        scale = max(1.0, abs(df))
        for name, dg in (("Gonzalez", gonz), ("ItohAbe", ia)):
            g = dg(thermo_s, z0, z1)
            err = abs(float(jnp.dot(g, dz)) - df)
            assert err / scale < 1e-14, f"{name} failed on {z0}->{z1}: |dg.dz - dF| = {err:.3e}"


def test_discrete_gradient_exact_identity_on_steep_oscillatory_and_exponential_potentials() -> None:
    """Verify Gonzalez and Itoh-Abe stay exact (< 1e-14) on high-curvature potentials even when ||dz|| < 0.12."""
    gonz = core.GonzalezDiscreteGradient()
    ia = core.ItohAbeDiscreteGradient()

    def steep(z: Array, _p: Any) -> Array:
        return jnp.sin(25.0 * z[0]) + jnp.exp(15.0 * z[1])

    z0 = jnp.array([0.1, 0.2], dtype=jnp.float64)
    z1 = jnp.array([0.16, 0.25], dtype=jnp.float64)
    dz = z1 - z0
    df = float(steep(z1, None) - steep(z0, None))

    for name, dg in (("Gonzalez", gonz), ("ItohAbe", ia)):
        g = dg(steep, z0, z1)
        rel = abs(float(jnp.dot(g, dz)) - df) / max(1.0, abs(df))
        assert rel < 1e-14, f"{name} steep rel_err = {rel:.3e}"


def test_avf_exact_for_degree_8_polynomial_and_diagonal_jacobian_all_dgs() -> None:
    """4-point Gauss-Legendre AVF is exact for polynomials of degree <= 2*4 = 8;
    all 3 discrete gradients satisfy d(bar_grad F)/dz'|_{z'=z} == 0.5 * Hess F(z).
    """
    def poly8(z: Array, _p: Any) -> Array:
        return (z[0] - 0.3 * z[1]) ** 8 + 0.5 * z[0] ** 5 * z[1] ** 3 + jnp.dot(z, z)

    z0 = jnp.array([0.4, -0.6], dtype=jnp.float64)
    z1 = jnp.array([1.1, 0.2], dtype=jnp.float64)
    dz = z1 - z0
    df = float(poly8(z1, None) - poly8(z0, None))

    avf = core.AVFDiscreteGradient(num_quad=4)
    g_avf = avf(poly8, z0, z1)
    assert abs(float(jnp.dot(g_avf, dz)) - df) / max(1.0, abs(df)) < 1e-14

    hess_exact = jax.hessian(lambda zz: poly8(zz, None))(z0)
    scale = float(jnp.max(jnp.abs(hess_exact)))
    # Symmetric discrete gradients (Gonzalez, AVF) have d(bar_grad F)/dz' = d/dz = 0.5 * H at z' = z
    for dg in (core.GonzalezDiscreteGradient(), avf):
        j_z1 = jax.jacfwd(lambda zp, _dg=dg: _dg(poly8, z0, zp))(z0)
        j_z0 = jax.jacfwd(lambda zm, _dg=dg: _dg(poly8, zm, z0))(z0)
        assert float(jnp.max(jnp.abs(j_z1 - 0.5 * hess_exact))) / scale < 1e-14
        assert float(jnp.max(jnp.abs(j_z0 - 0.5 * hess_exact))) / scale < 1e-14

    # Coordinate-incremental Itoh-Abe has J_{z'} = 0.5*diag(H) + strict_lower(H), J_z = 0.5*diag(H) + strict_upper(H)
    ia = core.ItohAbeDiscreteGradient()
    j_ia_z1 = jax.jacfwd(lambda zp: ia(poly8, z0, zp))(z0)
    j_ia_z0 = jax.jacfwd(lambda zm: ia(poly8, zm, z0))(z0)
    h_diag = jnp.diag(jnp.diag(hess_exact))
    expected_z1 = 0.5 * h_diag + jnp.tril(hess_exact, k=-1)
    expected_z0 = 0.5 * h_diag + jnp.triu(hess_exact, k=1)
    assert float(jnp.max(jnp.abs(j_ia_z1 - expected_z1))) / scale < 1e-14
    assert float(jnp.max(jnp.abs(j_ia_z0 - expected_z0))) / scale < 1e-14


def test_four_bracket_onsager_matches_morrison_updike_kn_and_multi_casimir_audits() -> None:
    """Independently verify Morrison-Updike Kulkarni-Nomizu M_4 = (g_E^T G g_E) G - (G g_E)(G g_E)^T,
    exact B_eff B_eff^T == M_4, PSD, and multi-Casimir annihilation via audit_system.
    """
    b_mat = jnp.array(
        [
            [1.2, -0.3, 0.5],
            [0.4, 0.8, -0.2],
            [-0.7, 0.1, 1.1],
            [0.2, -0.6, 0.9],
        ],
        dtype=jnp.float64,
    )
    g_mat = b_mat @ b_mat.T
    ge = jnp.array([1.3, -0.9, 0.4, 2.1], dtype=jnp.float64)
    m4_exact = jnp.dot(ge, g_mat @ ge) * g_mat - jnp.outer(g_mat @ ge, g_mat @ ge)

    op = core.FourBracketOnsager(lambda _z, _p: b_mat, noise_dim=3)
    m4_num = op.dense(jnp.ones((4,), dtype=jnp.float64), grad_e=ge)
    assert float(jnp.max(jnp.abs(m4_num - m4_exact)) / jnp.max(jnp.abs(m4_exact))) < 1e-14

    # Full 6D system with 2 Casimirs + Energy audited independently
    b6 = jnp.array(
        [
            [1.0, 0.2, -0.3, 0.4, 0.1],
            [0.0, 1.1, 0.5, -0.2, 0.3],
            [-0.2, 0.3, 0.9, 0.1, -0.4],
            [0.4, -0.1, 0.2, 1.2, 0.2],
            [0.1, 0.4, -0.5, 0.3, 0.8],
            [-0.3, 0.2, 0.1, -0.4, 1.0],
        ],
        dtype=jnp.float64,
    )
    pots = core.ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(z * z * jnp.array([1.0, 2.0, 3.0, 1.5, 2.5, 0.5])),
        entropy_fn=lambda z, _p: jnp.sum(jnp.log(z + 5.0)),
        casimir_fns=(lambda z, _p: jnp.sum(z[:3]), lambda z, _p: jnp.sum(z[3:])),
    )
    m6 = core.FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: b6,
        casimir_grad_fns=(
            lambda _z, _p: jnp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
            lambda _z, _p: jnp.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        ),
        noise_dim=5,
    )
    sys6 = core.GenericSystem(pots, core.ZeroPoissonOperator(), m6, core.StateSpace.vector(6))
    rep = audit_system(sys6, jnp.array([1.1, 0.8, -0.4, 0.9, -0.6, 1.3], dtype=jnp.float64))
    rep.raise_if_failed()
    assert rep.metrics["onsager_degeneracy_inf"] < 1e-14
    assert rep.metrics["onsager_casimir_inf"] < 1e-14
    assert rep.metrics["noise_fdt_rel"] < 1e-14
    assert rep.metrics["noise_casimir_orth_inf"] < 1e-14


def test_so3_damped_rigid_body_and_composed_port_generic_pass_independent_auditor() -> None:
    """Verify LiePoissonOperator.so3() + FourBracketOnsager and composed Port-GENERIC
    systems pass every gate of dgeneric.verify.auditor.audit_system.
    """
    inv_i = jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64)
    pots_rb = core.ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * z * z),
        entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
    )
    sys_rb = core.GenericSystem(
        potentials=pots_rb,
        poisson=core.LiePoissonOperator.so3(),
        onsager=core.FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: jnp.array(
                [[1.2, 0.3], [-0.4, 0.9], [0.5, -0.7]], dtype=jnp.float64
            ),
            noise_dim=2,
        ),
        state_space=core.StateSpace.vector(3),
    )
    rep_rb = audit_system(
        sys_rb,
        jnp.array([[1.3, -0.7, 0.9], [-0.5, 1.4, -0.8]], dtype=jnp.float64),
    )
    rep_rb.raise_if_failed()
    assert rep_rb.metrics["jacobi_max_abs"] < 1e-15

    # Two thermal reservoirs coupled by PortCoupling.thermal_exchange + external heating port
    def make_reservoir() -> Any:
        base = core.GenericSystem(
            core.ThermodynamicPotentials(lambda z, _p: z[0], lambda z, _p: jnp.log(z[0])),
            core.ZeroPoissonOperator(),
            core.ZeroOnsagerOperator(),
            core.StateSpace.vector(1, positive_mask=[True]),
        )
        return core.PortGenericSystem(
            base=base,
            port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.asarray([u], dtype=jnp.float64),
            port_power_fn=lambda _z, u, _p: jnp.asarray(u, dtype=jnp.float64),
            port_entropy_flux_fn=lambda z, u, _p: jnp.asarray(u, dtype=jnp.float64) / z[0],
        )

    r0 = make_reservoir()
    r1 = make_reservoir()
    coup = core.PortCoupling.thermal_exchange(
        0,
        1,
        conductance=1.7,
        dir_a=jnp.array([1.0], dtype=jnp.float64),
        dir_b=jnp.array([1.0], dtype=jnp.float64),
        stochastic=True,
    )
    comp = core.compose_systems([r0, r1], [coup])
    z_pair = jnp.array([2.0, 5.0], dtype=jnp.float64)
    u_ext = {"sys_0": jnp.float64(0.4), "sys_1": jnp.float64(-0.15)}
    rep_comp = audit_system(comp, z_pair, u_ext=u_ext)
    rep_comp.raise_if_failed()
    assert rep_comp.checks["port_power_identity"] is True
    assert rep_comp.checks["port_entropy_flux_identity"] is True
    assert rep_comp.checks["noise_fdt_factorization"] is True
    # Analytical thermal relaxation rate: dS/dt = kappa * (1/T0 - 1/T1)^2 = 1.7 * (0.5 - 0.2)^2
    sigma_exact = 1.7 * (0.5 - 0.2) ** 2
    assert abs(float(comp.entropy_production_rate(z_pair)) - sigma_exact) < 1e-14


def test_channel_sum_onsager_auto_transpose_and_hessian_vp_match_exact_ad() -> None:
    """Verify FunctionalOnsagerChannel linear_transpose gradients wrt z & params and
    ThermodynamicPotentials forward-over-reverse Hessian-vector products match exact dense Hessians.
    """
    ch = core.OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda z, vec, p, ge: jnp.array(
            [p["k"] * z[0] * (ge[1] * vec[0] - ge[0] * vec[1])], dtype=jnp.float64
        ),
        apply_gamma_fn=lambda z, q, _p: (1.0 + z[0] * z[0]) * q,
        apply_gamma_sqrt_fn=lambda z, dw, _p: jnp.sqrt(1.0 + z[0] * z[0]) * dw,
    )
    m_op = core.ChannelSumOnsager(channels=(ch,))
    z = jnp.array([1.5, 2.5], dtype=jnp.float64)
    v = jnp.array([0.8, -1.2], dtype=jnp.float64)
    p = {"k": jnp.float64(2.1)}
    ge = jnp.array([1.0, 1.3], dtype=jnp.float64)

    def analytic_mv(zz: Array, pp: dict[str, Array]) -> Array:
        c = pp["k"] * zz[0] * jnp.array([ge[1], -ge[0]], dtype=jnp.float64)
        return (1.0 + zz[0] * zz[0]) * jnp.dot(c, v) * c

    gz_num, gp_num = jax.grad(
        lambda zz, pp: jnp.sum(m_op.mv(zz, v, params=pp, grad_e=ge)), argnums=(0, 1)
    )(z, p)
    gz_ref, gp_ref = jax.grad(lambda zz, pp: jnp.sum(analytic_mv(zz, pp)), argnums=(0, 1))(z, p)
    assert float(jnp.max(jnp.abs(gz_num - gz_ref))) < 1e-13
    assert abs(float(gp_num["k"] - gp_ref["k"])) < 1e-13

    # Verify Hessian-vector products against dense jax.hessian
    pots = core.ThermodynamicPotentials(
        energy_fn=lambda zz, _pp: jnp.exp(0.3 * zz[0]) + zz[0] ** 2 * zz[1] ** 3,
        entropy_fn=lambda zz, _pp: jnp.log(zz[0] + 3.0) + jnp.sin(zz[1]),
    )
    h_e = jax.hessian(lambda zz: pots.energy(zz))(z)
    h_s = jax.hessian(lambda zz: pots.entropy(zz))(z)
    assert float(jnp.max(jnp.abs(pots.hessian_energy_vp(z, v) - h_e @ v))) < 1e-14
    assert float(jnp.max(jnp.abs(pots.hessian_entropy_vp(z, v) - h_s @ v))) < 1e-14


def test_state_space_nested_pytree_isomorphism_and_jit_grad() -> None:
    """Verify nested dict/tuple/eqx.Module StateSpace flatten/unflatten round-trip and AD."""

    class _SubBlock(eqx.Module):
        rho: Array
        mom: Array

    template = {
        "fluid": _SubBlock(
            rho=jnp.ones((2, 2), dtype=jnp.float64),
            mom=jnp.zeros((2,), dtype=jnp.float64),
        ),
        "temp": jnp.array(300.0, dtype=jnp.float64),
    }
    sp = core.StateSpace.from_pytree(template, positive_paths=("fluid.rho", "temp"))
    assert sp.dim == 7
    assert int(jnp.sum(sp.positive_mask)) == 5

    @jax.jit
    def roundtrip(tree: Any) -> Any:
        return sp.unflatten(sp.flatten(tree))

    out = roundtrip(template)
    assert float(jnp.max(jnp.abs(out["fluid"].rho - template["fluid"].rho))) == 0.0
    assert float(out["temp"]) == 300.0

    g_tree = jax.grad(lambda t: jnp.sum(sp.flatten(t) ** 2))(template)
    assert float(jnp.max(jnp.abs(g_tree["fluid"].rho - 2.0 * template["fluid"].rho))) == 0.0
    assert abs(float(g_tree["temp"]) - 600.0) < 1e-13

    # Verify check_jacobi_identity directly on LiePoissonOperator.so3
    jres = check_jacobi_identity(core.LiePoissonOperator.so3(), jnp.array([1.2, -0.4, 0.7]))
    assert jres.passed is True
    assert jres.max_abs_residual < 1e-15
