"""Unit and Hypothesis property tests for Wave 1 chemistry leaves (logmean & thermodynamics)."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import dgeneric  # noqa: F401  # ensures float64 mode
from dgeneric.chemistry import (
    IdealMixtureThermo,
    MixtureThermo,
    RegularSolutionThermo,
    log_mean,
)
from dgeneric.precision import PrecisionError


def _mp_log_mean(a: float, b: float) -> float:
    with mp.workdps(100):
        a_m = mp.mpf(repr(float(a)))
        b_m = mp.mpf(repr(float(b)))
        if a_m == b_m:
            return float(a_m)
        return float((a_m - b_m) / (mp.log(a_m) - mp.log(b_m)))


def _mp_log_mean_derivs_b(a: float, b: float) -> tuple[float, float]:
    with mp.workdps(100):
        a_m = mp.mpf(repr(float(a)))
        b_m = mp.mpf(repr(float(b)))
        if a_m == b_m:
            return 0.5, float(-mp.mpf(1) / (6 * a_m))
        L = mp.log(b_m) - mp.log(a_m)
        d1 = (b_m * L - (b_m - a_m)) / (b_m * L**2)
        d2 = (2 * (b_m - a_m) - (a_m + b_m) * L) / (b_m**2 * L**3)
        return float(d1), float(d2)


# ---------------------------------------------------------------------------
# log_mean tests
# ---------------------------------------------------------------------------


def test_log_mean_accuracy_across_regimes() -> None:
    pairs = [
        (1.0, 1.0),
        (1e-300, 1e-300),
        (1e308, 1e308),
        (1.0, 1.0 + 1e-15),
        (1.0, 1.0 + 1e-8),
        (1.0, 1.0 + 5e-4),
        (1.0, math.exp(2.0 * 0.999e-3)),
        (1.0, math.exp(2.0 * 1.001e-3)),
        (1e40, 1e40 * (1.0 + 2.5e-3)),
        (1.0, math.e),
        (0.05, 50.0),
        (1e-12, 1e12),
        (1e-200, 1e200),
        (1e200, 1e-200),
    ]
    for a, b in pairs:
        val = float(log_mean(a, b))
        ref = _mp_log_mean(a, b)
        rel_err = abs(val - ref) / abs(ref)
        assert rel_err < 1e-15, f"log_mean({a}, {b}) rel_err={rel_err:.3e}"


def test_log_mean_arrays_and_broadcasting() -> None:
    a = jnp.array([[1.0, 2.0, 1e-10], [3.0, 1e5, 4.0]])
    b = jnp.array([[1.0, 8.0, 1e-10 * (1.0 + 1e-5)], [3.0, 2e5, 4.0]])
    out = jax.jit(log_mean)(a, b)
    assert out.dtype == jnp.float64
    assert out.shape == (2, 3)

    for i in range(2):
        for j in range(3):
            ref = _mp_log_mean(float(a[i, j]), float(b[i, j]))
            assert abs(float(out[i, j]) - ref) / ref < 1e-15

    # Broadcasting: (3, 1) with (1, 2)
    col = jnp.array([[1.0], [2.0], [3.0]])
    row = jnp.array([[1.0, 4.0]])
    bcast = log_mean(col, row)
    assert bcast.shape == (3, 2)
    assert float(bcast[0, 0]) == pytest.approx(1.0, rel=1e-15, abs=0.0)


def test_log_mean_derivatives_smooth_at_diagonal() -> None:
    grad_fn = jax.jit(jax.grad(log_mean, argnums=(0, 1)))
    hess_fn = jax.jit(jax.hessian(log_mean, argnums=(0, 1)))
    d3_a_fn = jax.jit(
        jax.grad(lambda a, b: jax.grad(lambda u, v: jax.grad(log_mean, 0)(u, v), 0)(a, b), 0)
    )

    for a0 in [1e-6, 0.25, 1.0, 2.5, 1e6]:
        a_j = jnp.float64(a0)
        g_a, g_b = grad_fn(a_j, a_j)
        assert jnp.isfinite(g_a) and jnp.isfinite(g_b)
        assert float(g_a) == pytest.approx(0.5, rel=1e-15, abs=1e-15)
        assert float(g_b) == pytest.approx(0.5, rel=1e-15, abs=1e-15)

        h = hess_fn(a_j, a_j)
        h_aa = float(h[0][0])
        h_ab = float(h[0][1])
        h_ba = float(h[1][0])
        h_bb = float(h[1][1])
        expected_diag = -1.0 / (6.0 * a0)
        expected_off = 1.0 / (6.0 * a0)
        assert h_aa == pytest.approx(expected_diag, rel=1e-14, abs=0.0)
        assert h_bb == pytest.approx(expected_diag, rel=1e-14, abs=0.0)
        assert h_ab == pytest.approx(expected_off, rel=1e-14, abs=0.0)
        assert h_ba == pytest.approx(expected_off, rel=1e-14, abs=0.0)

        d3 = float(d3_a_fn(a_j, a_j))
        assert d3 == pytest.approx(1.0 / (4.0 * a0 * a0), rel=1e-14, abs=0.0)


def test_log_mean_derivatives_away_from_diagonal() -> None:
    g_ab_fn = jax.jit(jax.grad(log_mean, argnums=(0, 1)))
    h_aa_fn = jax.jit(jax.grad(lambda a, b: jax.grad(log_mean, argnums=0)(a, b), argnums=0))
    h_bb_fn = jax.jit(jax.grad(lambda a, b: jax.grad(log_mean, argnums=1)(a, b), argnums=1))

    test_pts = [
        (1.0, 1.0 + 1e-5),
        (1.0, math.exp(2.0 * (1e-3 - 1e-10))),
        (1.0, math.exp(2.0 * (1e-3 + 1e-10))),
        (1.0, math.exp(2.0 * (0.12 - 1e-9))),
        (1.0, math.exp(2.0 * (0.12 + 1e-9))),
        (1.0, 2.5),
        (2.0, 20.0),
        (10.0, 0.3),
    ]
    for a, b in test_pts:
        d1_b_ref, d2_b_ref = _mp_log_mean_derivs_b(a, b)
        d1_a_ref, d2_a_ref = _mp_log_mean_derivs_b(b, a)
        d1_a, d1_b = g_ab_fn(jnp.float64(a), jnp.float64(b))
        d2_a = float(h_aa_fn(jnp.float64(a), jnp.float64(b)))
        d2_b = float(h_bb_fn(jnp.float64(a), jnp.float64(b)))
        assert abs(float(d1_a) - d1_a_ref) / abs(d1_a_ref) < 1e-14
        assert abs(float(d1_b) - d1_b_ref) / abs(d1_b_ref) < 1e-14
        assert abs(d2_a - d2_a_ref) / abs(d2_a_ref) < 1e-12
        assert abs(d2_b - d2_b_ref) / abs(d2_b_ref) < 1e-12


def test_log_mean_extreme_dynamic_range_ad() -> None:
    g_fn = jax.jit(jax.grad(log_mean, argnums=(0, 1)))
    extreme_pairs = [
        (1e-170, 1e140),
        (1e140, 1e-170),
        (1e-200, 1e-200),
        (1e-300, 1e-260),
        (1e290, 1e260),
        (1e300, 1e300),
    ]
    for a, b in extreme_pairs:
        ga, gb = g_fn(jnp.float64(a), jnp.float64(b))
        assert jnp.isfinite(ga) and jnp.isfinite(gb), f"Non-finite grad for ({a}, {b}): {(ga, gb)}"
        ga_ref, _ = _mp_log_mean_derivs_b(b, a)
        gb_ref, _ = _mp_log_mean_derivs_b(a, b)
        assert abs(float(ga) - ga_ref) / abs(ga_ref) < 1e-14
        assert abs(float(gb) - gb_ref) / abs(gb_ref) < 1e-14


def test_log_mean_boundary_and_precision_errors() -> None:
    assert float(log_mean(0.0, 0.0)) == 0.0
    assert float(log_mean(0.0, 3.5)) == 0.0
    assert float(log_mean(3.5, 0.0)) == 0.0
    assert np.isnan(float(log_mean(-1.0, 2.0)))
    assert np.isnan(float(log_mean(-1.0, -2.0)))

    with pytest.raises(PrecisionError):
        log_mean(jnp.array([1.0], dtype=jnp.float32), jnp.array([2.0], dtype=jnp.float32))
    with pytest.raises(PrecisionError):
        log_mean(1.0 + 1.0j, 2.0)


@given(
    a=st.floats(min_value=1e-40, max_value=1e40, allow_nan=False, allow_infinity=False),
    ratio=st.floats(min_value=1e-8, max_value=1e8, allow_nan=False, allow_infinity=False),
)
@settings(deadline=None, max_examples=50)
def test_hypothesis_log_mean_properties(a: float, ratio: float) -> None:
    b = a * ratio
    val = float(log_mean(a, b))
    val_sym = float(log_mean(b, a))
    ref = _mp_log_mean(a, b)

    assert abs(val - ref) / ref < 1e-15
    assert val == pytest.approx(val_sym, rel=1e-15, abs=0.0)
    # Inequality: geometric mean <= logarithmic mean <= arithmetic mean
    geom = math.sqrt(a) * math.sqrt(b)
    arith = 0.5 * a + 0.5 * b
    assert geom * (1.0 - 1e-14) <= val <= arith * (1.0 + 1e-14)


# ---------------------------------------------------------------------------
# IdealMixtureThermo & RegularSolutionThermo tests
# ---------------------------------------------------------------------------


def _assert_maxwell_relations(thermo: MixtureThermo, c: jax.Array, T: float) -> None:
    T_j = jnp.float64(T)
    u = thermo.internal_energy(c, T_j)
    T_rec = thermo.temperature(c, u)
    assert float(T_rec) == pytest.approx(T, rel=1e-14, abs=0.0)

    # Operand scale for cancellation-aware float64 comparison
    dT = T_j - thermo.T_ref
    log_Tr = jnp.log1p(dT / thermo.T_ref)
    mu_term_scale = (
        jnp.abs(thermo.u0)
        + jnp.abs(thermo.cv * dT)
        + T_j * (jnp.abs(thermo.s0) + jnp.abs(thermo.cv * log_Tr) + thermo.R * jnp.abs(jnp.log(c / thermo.c_ref)) + thermo.R)
        + jnp.abs(thermo.excess_chemical_potential(c, T_j))
    )
    mu_atol = float(1e-14 * np.max(np.maximum(1.0, np.asarray(mu_term_scale))))

    # 1. Exact fundamental thermodynamic differential: dS/du|_c == 1/T, dS/dc_i|_u == -mu_i/T
    dS_dc, dS_du = jax.grad(thermo.entropy, argnums=(0, 1))(c, u)
    mu = thermo.chemical_potential(c, T_j)
    assert float(dS_du) == pytest.approx(1.0 / T, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(np.asarray(dS_dc), np.asarray(-mu / T), rtol=1e-14, atol=mu_atol / T)

    # 2. Helmholtz derivatives: df/dT|_c == -S_T(c, T), df/dc_i|_T == mu_i(c, T)
    df_dc, df_dT = jax.grad(thermo.helmholtz_energy, argnums=(0, 1))(c, T_j)
    S_T = thermo.entropy_from_T(c, T_j)
    s_term_scale = float(
        thermo.cv_background * jnp.abs(log_Tr)
        + jnp.sum(c * (jnp.abs(thermo.s0) + jnp.abs(thermo.cv * log_Tr) + thermo.R * jnp.abs(jnp.log(c / thermo.c_ref)) + thermo.R))
    )
    assert float(df_dT) == pytest.approx(-float(S_T), rel=1e-14, abs=1e-14 * max(1.0, s_term_scale))
    np.testing.assert_allclose(np.asarray(df_dc), np.asarray(mu), rtol=1e-14, atol=mu_atol)

    # 3. Gibbs-Helmholtz: d(f / T)/dT|_c == -u(c, T) / T^2
    d_f_over_T = jax.grad(lambda temp: thermo.helmholtz_energy(c, temp) / temp)(T_j)
    u_scale = float(jnp.sum(c * (jnp.abs(thermo.u0) + jnp.abs(thermo.cv * dT))) + jnp.abs(thermo.excess_internal_energy(c, T_j)))
    assert float(d_f_over_T) == pytest.approx(-float(u) / (T * T), rel=1e-14, abs=1e-14 * max(1.0, u_scale / (T * T)))

    # 4. Maxwell mixed-partial symmetry of entropy Hessian
    def S_flat(z: jax.Array) -> jax.Array:
        return thermo.entropy(z[:-1], z[-1])

    z = jnp.concatenate([c, jnp.array([u])])
    H_S = jax.hessian(S_flat)(z)
    np.testing.assert_allclose(np.asarray(H_S), np.asarray(H_S.T), rtol=1e-14, atol=1e-14)


def test_ideal_mixture_thermo_maxwell_and_concavity() -> None:
    thermo = IdealMixtureThermo(
        u0=[1200.0, -3400.0, 500.0],
        s0=[140.0, 175.0, 210.0],
        cv=[12.5, 20.8, 29.1],
        c_ref=[1.0, 2.5, 0.5],
        cv_background=15.0,
    )
    c = jnp.array([1.2, 0.7, 2.4])
    for T in [150.0, 298.15, 650.0]:
        _assert_maxwell_relations(thermo, c, T)

        u = thermo.internal_energy(c, T)
        z = jnp.concatenate([c, jnp.array([u])])
        H_S = jax.hessian(lambda vec: thermo.entropy(vec[:-1], vec[-1]))(z)
        max_eig = float(jnp.max(jnp.linalg.eigvalsh(H_S)))
        assert max_eig < 0.0, f"Ideal entropy must be strictly concave; max_eig={max_eig}"

    # Activity coefficients are identically 1 for ideal mixture
    np.testing.assert_allclose(np.asarray(thermo.activity_coefficients(c, 350.0)), np.ones(3), rtol=1e-15)


def test_sackur_tetrode_nist_helium_and_relations() -> None:
    # Helium molar mass = 4.002602e-3 kg/mol; 1 bar at 298.15 K
    M_He = 4.002602e-3
    R = 8.31446261815324
    T = 298.15
    c_1bar = 1.0e5 / (R * T)
    thermo = IdealMixtureThermo.sackur_tetrode([M_He], R=R, T_ref=T)

    c = jnp.array([c_1bar])
    u = thermo.internal_energy(c, T)
    assert float(u) == pytest.approx(1.5 * R * T * c_1bar, rel=1e-15)

    # Standard molar entropy S / c_1bar should match NIST 126.1529 J/(mol K)
    s_molar = float(thermo.entropy(c, u)) / c_1bar
    assert s_molar == pytest.approx(126.1529, abs=1e-3)

    # Exact chemical potential mu = R T ln(c * N_A * Lambda^3)
    Lambda = 6.62607015e-34 / math.sqrt(2.0 * math.pi * (M_He / 6.02214076e23) * 1.380649e-23 * T)
    mu_exact = R * T * math.log(c_1bar * 6.02214076e23 * Lambda**3)
    assert float(thermo.chemical_potential(c, T)[0]) == pytest.approx(mu_exact, rel=1e-14)
    assert float(thermo.chemical_potential_from_u(c, u)[0]) == pytest.approx(mu_exact, rel=1e-14)
    assert float(thermo.pressure(c, T)) == pytest.approx(1.0e5, rel=1e-14)
    _assert_maxwell_relations(thermo, c, T)
    _assert_maxwell_relations(thermo, jnp.array([2.7 * c_1bar]), 750.0)


def test_regular_solution_binary_analytical_and_spinodal() -> None:
    R = 8.31446261815324
    w = 6000.0  # J/mol repulsive parameter; T_c = w / (2 R) ~ 360.817 K
    T_c = w / (2.0 * R)
    thermo = RegularSolutionThermo(
        u0=[0.0, 0.0],
        s0=[100.0, 120.0],
        cv=[1.5 * R, 2.5 * R],
        omega=[[0.0, w], [w, 0.0]],
        R=R,
    )

    c = jnp.array([1.2, 0.8])
    c_tot = float(jnp.sum(c))
    x1, x2 = 1.2 / c_tot, 0.8 / c_tot

    for T in [300.0, 500.0]:
        _assert_maxwell_relations(thermo, c, T)
        mu_ex = thermo.excess_chemical_potential(c, T)
        assert float(mu_ex[0]) == pytest.approx(w * x2 * x2, rel=1e-15)
        assert float(mu_ex[1]) == pytest.approx(w * x1 * x1, rel=1e-15)
        gamma = thermo.activity_coefficients(c, T)
        assert float(gamma[0]) == pytest.approx(math.exp(w * x2 * x2 / (R * T)), rel=1e-15)
        assert float(gamma[1]) == pytest.approx(math.exp(w * x1 * x1 / (R * T)), rel=1e-15)
        assert float(thermo.excess_entropy(c, T)) == 0.0
        assert float(thermo.excess_internal_energy(c, T)) == pytest.approx(w * c_tot * x1 * x2, rel=1e-15)

    # Check exact spinodal concavity transition at symmetric composition x1 = x2 = 0.5
    c_sym = jnp.array([1.0, 1.0])
    for T_above in [T_c + 20.0, 2.0 * T_c]:
        u_a = thermo.internal_energy(c_sym, T_above)
        H_a = jax.hessian(lambda vec: thermo.entropy(vec[:-1], vec[-1]))(
            jnp.concatenate([c_sym, jnp.array([u_a])])
        )
        assert float(jnp.max(jnp.linalg.eigvalsh(H_a))) < 0.0

    T_below = T_c - 20.0
    u_b = thermo.internal_energy(c_sym, T_below)
    H_b = jax.hessian(lambda vec: thermo.entropy(vec[:-1], vec[-1]))(
        jnp.concatenate([c_sym, jnp.array([u_b])])
    )
    assert float(jnp.max(jnp.linalg.eigvalsh(H_b))) > 0.0


def test_regular_solution_variants_and_vant_hoff() -> None:
    ideal = IdealMixtureThermo(u0=[1000.0, -500.0], s0=[50.0, 70.0], cv=[20.0, 30.0], R=8.31446261815324)
    # Zero omega reproduces IdealMixtureThermo identically
    reg_zero = RegularSolutionThermo.from_ideal(ideal, omega=jnp.zeros((2, 2)))
    c = jnp.array([0.9, 1.7])
    u = ideal.internal_energy(c, 410.0)
    assert float(reg_zero.entropy(c, u)) == pytest.approx(float(ideal.entropy(c, u)), rel=1e-15)

    # Sub-regular (omega_s != 0) + quadratic mode
    reg_quad = RegularSolutionThermo.from_ideal(
        ideal,
        omega=[[400.0, 100.0], [100.0, 300.0]],
        omega_s=[[0.2, -0.1], [-0.1, 0.3]],
        interaction_type="quadratic",
    )
    _assert_maxwell_relations(reg_quad, c, 410.0)

    # Van 't Hoff identity: d/dT ln K_eq(T) == (nu^T u^0(T)) / (R T^2)
    nu = jnp.array([-2.0, 1.0])
    T = jnp.float64(450.0)
    d_ln_keq = float(jax.grad(lambda temp: jnp.log(ideal.equilibrium_constant(nu, temp)))(T))
    u0_T = ideal.u0 + ideal.cv * (T - ideal.T_ref)
    expected = float(jnp.dot(nu, u0_T)) / (ideal.R * float(T) ** 2)
    assert d_ln_keq == pytest.approx(expected, rel=1e-14)

    # Batch equilibrium_constant and Euler pressure identity sum_i c_i mu_i - f == p
    nu_mat = jnp.array([[-2.0, 1.0], [1.0, -1.0]])
    keq_mat = ideal.equilibrium_constant(nu_mat, jnp.array([300.0, 450.0]))
    assert keq_mat.shape == (2, 2)
    assert float(keq_mat[1, 0]) == pytest.approx(float(ideal.equilibrium_constant(nu, 450.0)), rel=1e-15)

    p_quad = reg_quad.pressure(c, 410.0)
    euler_p = jnp.sum(c * reg_quad.chemical_potential(c, 410.0)) - reg_quad.helmholtz_energy(c, 410.0)
    assert float(p_quad) == pytest.approx(float(euler_p), rel=1e-14)


def test_thermo_jit_grad_batching_and_validation() -> None:
    thermo = RegularSolutionThermo(
        u0=[0.0, 100.0],
        s0=[10.0, 20.0],
        cv=[1.5, 2.5],
        omega=[[0.0, -5.0], [-5.0, 0.0]],
        R=1.0,
        T_ref=1.0,
    )
    cs = jnp.array([[1.0, 2.0], [0.5, 1.5], [3.0, 0.8]])
    Ts = jnp.array([1.2, 2.5, 0.8])
    us = jax.jit(lambda m, c_b, T_b: m.internal_energy(c_b, T_b))(thermo, cs, Ts)
    Ts_rec = jax.jit(lambda m, c_b, u_b: m.temperature(c_b, u_b))(thermo, cs, us)
    np.testing.assert_allclose(np.asarray(Ts_rec), np.asarray(Ts), rtol=1e-14)

    # Differentiating through Equinox Module inside jax.jit/eqx.filter_grad
    @eqx.filter_grad
    def loss_params(m: RegularSolutionThermo) -> jax.Array:
        return m.entropy(jnp.array([1.0, 2.0]), jnp.float64(10.0))

    grads = loss_params(thermo)
    assert jnp.all(jnp.isfinite(grads.u0))
    assert jnp.all(jnp.isfinite(grads.omega))

    with pytest.raises(PrecisionError):
        IdealMixtureThermo(cv=jnp.array([1.5, 2.5], dtype=jnp.float32))
    with pytest.raises(PrecisionError):
        thermo.entropy(jnp.array([1.0, 2.0], dtype=jnp.float32), 5.0)
    with pytest.raises(ValueError):
        IdealMixtureThermo(cv=[-1.0, 2.0])
    with pytest.raises(ValueError):
        IdealMixtureThermo(cv=[float("nan"), 2.0])
    with pytest.raises(ValueError):
        IdealMixtureThermo(u0=[float("inf"), 0.0], cv=[1.5, 2.5])
    with pytest.raises(ValueError):
        IdealMixtureThermo(s0=[0.0, float("nan")], cv=[1.5, 2.5])
    with pytest.raises(ValueError):
        IdealMixtureThermo.sackur_tetrode([4.0e-3], k_B=float("nan"))
    with pytest.raises(ValueError):
        IdealMixtureThermo.sackur_tetrode([4.0e-3], h=float("inf"))
    with pytest.raises(ValueError):
        IdealMixtureThermo.sackur_tetrode([float("nan")])
    with pytest.raises(ValueError):
        IdealMixtureThermo.sackur_tetrode([4.0e-3], u0_offset=[float("inf")])
    with pytest.raises(ValueError):
        RegularSolutionThermo(cv=[1.5, 2.5], omega=[[0.0, float("nan")], [0.0, 0.0]])
    with pytest.raises(ValueError):
        RegularSolutionThermo(cv=[1.5, 2.5], omega_s=[[0.0, float("inf")], [0.0, 0.0]])

    # Exact cancellation regression case flagged by adversarial audit
    canc_thermo = IdealMixtureThermo(u0=[0.0, 0.0], s0=[18.0, 10.0], cv=[5.0, 5.0])
    _assert_maxwell_relations(canc_thermo, jnp.array([8.5, 1.0]), 289.0)


@given(
    n_species=st.integers(min_value=1, max_value=5),
    data=st.data(),
)
@settings(deadline=None, max_examples=30)
def test_hypothesis_thermo_laws_and_concavity(n_species: int, data: st.DataObject) -> None:
    u0 = np.array(
        data.draw(st.lists(st.floats(-5000.0, 5000.0, allow_nan=False), min_size=n_species, max_size=n_species)),
        dtype=np.float64,
    )
    s0 = np.array(
        data.draw(st.lists(st.floats(10.0, 300.0, allow_nan=False), min_size=n_species, max_size=n_species)),
        dtype=np.float64,
    )
    cv = np.array(
        data.draw(st.lists(st.floats(5.0, 80.0, allow_nan=False), min_size=n_species, max_size=n_species)),
        dtype=np.float64,
    )
    c1 = np.array(
        data.draw(st.lists(st.floats(0.05, 10.0, allow_nan=False), min_size=n_species, max_size=n_species)),
        dtype=np.float64,
    )
    c2 = np.array(
        data.draw(st.lists(st.floats(0.05, 10.0, allow_nan=False), min_size=n_species, max_size=n_species)),
        dtype=np.float64,
    )
    T1 = data.draw(st.floats(100.0, 2000.0, allow_nan=False))
    T2 = data.draw(st.floats(100.0, 2000.0, allow_nan=False))

    ideal = IdealMixtureThermo(u0=u0, s0=s0, cv=cv)
    c1_j, c2_j = jnp.asarray(c1), jnp.asarray(c2)
    _assert_maxwell_relations(ideal, c1_j, T1)

    # Joint concavity (Jensen midpoint inequality + negative definite Hessian)
    u1 = ideal.internal_energy(c1_j, T1)
    u2 = ideal.internal_energy(c2_j, T2)
    lam = 0.37
    s_mid = float(ideal.entropy(lam * c1_j + (1.0 - lam) * c2_j, lam * u1 + (1.0 - lam) * u2))
    s_lin = lam * float(ideal.entropy(c1_j, u1)) + (1.0 - lam) * float(ideal.entropy(c2_j, u2))
    assert s_mid >= s_lin - 1e-12 * max(1.0, abs(s_lin))

    z1 = jnp.concatenate([c1_j, jnp.array([u1])])
    H_S = jax.hessian(lambda vec: ideal.entropy(vec[:-1], vec[-1]))(z1)
    assert float(jnp.max(jnp.linalg.eigvalsh(H_S))) < 0.0
