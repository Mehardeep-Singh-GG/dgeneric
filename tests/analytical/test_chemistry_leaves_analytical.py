"""Independent analytical ground-truth tests for dgeneric.chemistry leaves.

All reference values are derived from first principles (100-digit mpmath,
statistical mechanics Sackur-Tetrode formula, exact analytical Hessians,
Gibbs-Duhem / Euler / van 't Hoff identities, and Hildebrand spinodal theory)
without copying any solver implementation formulas.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import mpmath as mp
import pytest

logmean_mod = pytest.importorskip("dgeneric.chemistry.logmean")
thermo_mod = pytest.importorskip("dgeneric.chemistry.thermodynamics")

log_mean = logmean_mod.log_mean
IdealMixtureThermo = thermo_mod.IdealMixtureThermo
RegularSolutionThermo = thermo_mod.RegularSolutionThermo


def _mp_log_mean_and_derivs(a: float, b: float) -> tuple[float, float, float, float]:
    """100-digit mpmath ground truth for Lambda(a, b), dLambda/da, dLambda/db, d^2Lambda/da^2."""
    with mp.workdps(100):
        ma = mp.mpf(a)
        mb = mp.mpf(b)
        if ma == mb:
            return float(ma), 0.5, 0.5, float(-mp.mpf(1) / (6 * ma))
        d = mp.log(mb) - mp.log(ma)
        val = (mb - ma) / d
        da = ((mb - ma) / ma - d) / (d * d)
        db = (d - (mb - ma) / mb) / (d * d)
        num = mb / ma - 1 - d
        daa = ((-mb / (ma * ma) + 1 / ma) * d * d - num * (-2 * d / ma)) / (d**4)
        return float(val), float(da), float(db), float(daa)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (1.0, 1.0),
        (2.5, 2.5),
        (1.0, 1.0 + 1e-15),
        (1.0, 1.0 + 1e-12),
        (1.0, 1.0 + 1e-8),
        (1.0, 1.0 + 1e-4),
        (1.0, math.exp(2.0 * (1e-3 - 1e-10))),
        (1.0, math.exp(2.0 * (1e-3 + 1e-10))),
        (1.0, math.exp(2.0 * 0.05)),
        (1.0, math.exp(2.0 * (0.12 - 1e-10))),
        (1.0, math.exp(2.0 * (0.12 + 1e-10))),
        (1.0, 2.718281828459045),
        (0.01, 100.0),
        (1e-12, 1e12),
        (1e-100, 1e100),
        (1e-160, 1e140),
        (1e140, 1e-160),
        (1e-300, 1e-300),
        (1e300, 1e300),
    ],
)
def test_log_mean_and_first_derivatives_match_100digit_mpmath(a: float, b: float) -> None:
    ref_val, ref_da, ref_db, ref_daa = _mp_log_mean_and_derivs(a, b)
    ja = jnp.float64(a)
    jb = jnp.float64(b)

    val = float(log_mean(ja, jb))
    ga, gb = jax.grad(log_mean, argnums=(0, 1))(ja, jb)
    ga_f, gb_f = float(ga), float(gb)

    rel_val = abs(val - ref_val) / max(abs(ref_val), 1e-300)
    rel_da = abs(ga_f - ref_da) / max(abs(ref_da), 1e-300)
    rel_db = abs(gb_f - ref_db) / max(abs(ref_db), 1e-300)

    assert rel_val < 1e-15, f"log_mean({a}, {b}) rel_err={rel_val:.3e}"
    assert rel_da < 1e-13, f"d/da log_mean({a}, {b}) rel_err={rel_da:.3e}"
    assert rel_db < 1e-13, f"d/db log_mean({a}, {b}) rel_err={rel_db:.3e}"

    if 1e-20 <= a <= 1e20 and 1e-20 <= b <= 1e20:
        gaa = float(jax.grad(jax.grad(lambda x: log_mean(x, jb)))(ja))
        rel_daa = abs(gaa - ref_daa) / max(abs(ref_daa), 1e-300)
        assert rel_daa < 1e-11, f"d^2/da^2 log_mean({a}, {b}) rel_err={rel_daa:.3e}"


def test_log_mean_exact_higher_derivatives_at_diagonal() -> None:
    """From eps / ln(1 + eps) = 1 + eps/2 - eps^2/12 + eps^3/24 - 19*eps^4/720:
    at a = b = a0:
      d1 = 1/2, d2 = -1/(6 a0), d3 = 1/(4 a0^2), d4 = -19/(30 a0^3),
      d2/(da db) = +1/(6 a0).
    """
    a0 = jnp.float64(3.2)
    f = lambda x: log_mean(x, a0)  # noqa: E731
    d1 = float(jax.grad(f)(a0))
    d2 = float(jax.grad(jax.grad(f))(a0))
    d3 = float(jax.grad(jax.grad(jax.grad(f)))(a0))
    d4 = float(jax.grad(jax.grad(jax.grad(jax.grad(f))))(a0))
    hess = jax.hessian(lambda xy: log_mean(xy[0], xy[1]))(jnp.array([a0, a0], dtype=jnp.float64))

    assert abs(d1 - 0.5) < 1e-15
    assert abs(d2 - (-1.0 / (6.0 * float(a0)))) < 1e-15
    assert abs(d3 - (1.0 / (4.0 * float(a0) ** 2))) < 1e-14
    assert abs(d4 - (-19.0 / (30.0 * float(a0) ** 3))) < 1e-13
    assert abs(float(hess[0, 1]) - (1.0 / (6.0 * float(a0)))) < 1e-15
    # Euler degree-1 homogeneity: a * L_aa + b * L_ab == 0
    assert abs(float(a0 * hess[0, 0] + a0 * hess[0, 1])) < 1e-15


def test_log_mean_geometric_arithmetic_bounds_and_homogeneity() -> None:
    a = jnp.array([1e-6, 0.3, 1.0, 7.5, 1e8], dtype=jnp.float64)
    b = jnp.array([2.0, 0.3, 4.0, 2.5, 3e8], dtype=jnp.float64)
    lm = log_mean(a, b)
    geom = jnp.sqrt(a * b)
    arith = 0.5 * (a + b)
    assert bool(jnp.all(lm >= geom - 1e-15 * arith))
    assert bool(jnp.all(lm <= arith + 1e-15 * arith))
    # Degree-1 homogeneity: Lambda(k*a, k*b) = k * Lambda(a, b)
    k = jnp.float64(13.7)
    assert float(jnp.max(jnp.abs(log_mean(k * a, k * b) - k * lm) / (k * lm))) < 1e-15


def test_sackur_tetrode_argon_matches_nist_statistical_mechanics() -> None:
    """NIST CODATA standard molar entropy of Ar(g) at 298.15 K, 1 bar is 154.845 J/(mol K)."""
    R = 8.31446261815324
    k_B = 1.380649e-23
    h = 6.62607015e-34
    N_A = 6.02214076e23
    M_Ar = 0.039948  # kg/mol
    T = 298.15
    P = 1.0e5
    c_Ar = P / (R * T)

    ar = IdealMixtureThermo.sackur_tetrode([M_Ar])
    s_molar = float(ar.entropy_from_T(jnp.array([c_Ar], dtype=jnp.float64), jnp.float64(T)) / c_Ar)

    # Independent first-principles Sackur-Tetrode formula:
    m = M_Ar / N_A
    lam = h / math.sqrt(2.0 * math.pi * m * k_B * T)
    n = c_Ar * N_A
    s_exact = R * (math.log(1.0 / (n * lam**3)) + 2.5)

    assert abs(s_molar - s_exact) < 1e-12
    assert abs(s_molar - 154.845659739) < 1e-6

    # Check exact statistical-mechanics chemical potential mu = R T ln(n * lambda^3)
    mu_calc = float(ar.chemical_potential(jnp.array([c_Ar], dtype=jnp.float64), jnp.float64(T))[0])
    mu_exact = R * T * math.log(n * lam**3)
    assert abs(mu_calc - mu_exact) / abs(mu_exact) < 1e-14


def test_ideal_mixture_closed_form_entropy_hessian_and_vant_hoff() -> None:
    """Compare AD Hessian of S(c, u) against independent exact rank-1 + diagonal analytical formula,
    and verify exact constant-volume van 't Hoff equation d(ln K_eq)/dT == (nu @ u^0(T)) / (R T^2).
    """
    R = 8.31446261815324
    T_ref = 300.0
    u0 = jnp.array([1200.0, -3400.0, 500.0], dtype=jnp.float64)
    s0 = jnp.array([110.0, 145.0, 180.0], dtype=jnp.float64)
    cv = jnp.array([1.5 * R, 2.5 * R, 3.0 * R], dtype=jnp.float64)
    cv_bg = 15.0
    thermo = IdealMixtureThermo(u0=u0, s0=s0, cv=cv, R=R, T_ref=T_ref, cv_background=cv_bg)

    c = jnp.array([0.8, 1.9, 0.45], dtype=jnp.float64)
    T = jnp.float64(420.0)
    u = thermo.internal_energy(c, T)
    z = jnp.concatenate([c, jnp.array([u], dtype=jnp.float64)])

    hess_ad = jax.hessian(lambda zz: thermo.entropy(zz[:3], zz[3]))(z)

    # Independent closed-form Hessian:
    # H = -diag(R/c_0, R/c_1, R/c_2, 0) - (1 / (C_v * T^2)) * [u_species(T), -1]^T [u_species(T), -1]
    cv_tot = cv_bg + jnp.sum(c * cv)
    u_species = u0 + cv * (T - T_ref)
    v = jnp.concatenate([u_species, jnp.array([-1.0], dtype=jnp.float64)])
    diag_block = jnp.diag(jnp.concatenate([R / c, jnp.array([0.0], dtype=jnp.float64)]))
    hess_exact = -diag_block - jnp.outer(v, v) / (cv_tot * T * T)

    rel_err = float(jnp.max(jnp.abs(hess_ad - hess_exact)) / jnp.max(jnp.abs(hess_exact)))
    assert rel_err < 1e-14

    # Exact negative-definiteness of entropy Hessian
    eigs = jnp.linalg.eigvalsh(0.5 * (hess_ad + hess_ad.T))
    assert float(jnp.max(eigs)) < 0.0

    # Constant-volume van 't Hoff identity: d(ln K_eq)/dT == nu . u^0(T) / (R T^2)
    nu = jnp.array([-1.0, -2.0, 1.0], dtype=jnp.float64)
    dlnk_dT = float(jax.grad(lambda tt: jnp.log(thermo.equilibrium_constant(nu, tt)))(T))
    delta_u0 = float(jnp.dot(nu, u_species))
    expected = delta_u0 / (R * float(T) ** 2)
    assert abs(dlnk_dT - expected) / max(1.0, abs(expected)) < 1e-14


@pytest.mark.parametrize("interaction_type", ["mole_fraction", "quadratic"])
def test_regular_solution_maxwell_gibbs_duhem_and_euler_identities(
    interaction_type: Any,
) -> None:
    """Verify exact Maxwell relations, isothermal & thermal Gibbs-Duhem, Euler identity,
    and fundamental entropy derivatives with non-zero omega AND omega_s.
    """
    th = RegularSolutionThermo(
        u0=[1500.0, -2200.0, 800.0],
        s0=[105.0, 132.0, 98.0],
        cv=[21.0, 29.0, 34.0],
        omega=[[0.0, 4200.0, -900.0], [4200.0, 0.0, 1100.0], [-900.0, 1100.0, 0.0]],
        omega_s=[[0.0, 3.5, -1.2], [3.5, 0.0, 0.8], [-1.2, 0.8, 0.0]],
        c_ref=[1.0, 1.5, 0.8],
        cv_background=0.0,
        interaction_type=interaction_type,
    )
    c = jnp.array([1.1, 0.65, 2.05], dtype=jnp.float64)
    T = jnp.float64(385.0)
    u = th.internal_energy(c, T)

    # 1. Exact fundamental entropy derivatives: dS/du == 1/T, dS/dc == -mu/T
    dS_dc, dS_du = jax.grad(th.entropy, argnums=(0, 1))(c, u)
    mu = th.chemical_potential(c, T)
    assert abs(float(dS_du - 1.0 / T)) / float(1.0 / T) < 1e-14
    assert float(jnp.max(jnp.abs(dS_dc + mu / T)) / jnp.max(jnp.abs(mu / T))) < 1e-14

    # 2. Helmholtz Legendre derivatives: df/dT == -S_T, df/dc == mu
    df_dc, df_dT = jax.grad(th.helmholtz_energy, argnums=(0, 1))(c, T)
    s_T = th.entropy_from_T(c, T)
    assert abs(float(df_dT + s_T)) / abs(float(s_T)) < 1e-14
    assert float(jnp.max(jnp.abs(df_dc - mu)) / jnp.max(jnp.abs(mu))) < 1e-14

    # 3. Maxwell symmetry: dmu_i/dc_j == dmu_j/dc_i and dmu_i/dT == -dS_T/dc_i
    dmu_dc = jax.jacfwd(th.chemical_potential, argnums=0)(c, T)
    dmu_dT = jax.jacfwd(th.chemical_potential, argnums=1)(c, T)
    dST_dc = jax.grad(th.entropy_from_T, argnums=0)(c, T)
    assert float(jnp.max(jnp.abs(dmu_dc - dmu_dc.T)) / jnp.max(jnp.abs(dmu_dc))) < 1e-14
    assert float(jnp.max(jnp.abs(dmu_dT + dST_dc)) / jnp.max(jnp.abs(dST_dc))) < 1e-14

    # 4. Exact Gibbs-Duhem relations: dp/dc == (dmu/dc)^T c, dp/dT == S_T + c . (dmu/dT)
    dp_dc = jax.grad(th.pressure, argnums=0)(c, T)
    dp_dT = jax.grad(th.pressure, argnums=1)(c, T)
    assert float(jnp.max(jnp.abs(dp_dc - dmu_dc.T @ c)) / jnp.max(jnp.abs(dp_dc))) < 1e-14
    assert abs(float(dp_dT - (s_T + jnp.dot(c, dmu_dT)))) / max(1.0, abs(float(dp_dT))) < 1e-14

    # 5. Exact Euler identity: u - T S == c . mu - p
    lhs = float(u - T * th.entropy(c, u))
    rhs = float(jnp.dot(c, mu) - th.pressure(c, T))
    assert abs(lhs - rhs) / max(1.0, abs(lhs)) < 1e-14


def test_binary_hildebrand_exact_spinodal_critical_temperature() -> None:
    """Analytical spinodal for binary mole-fraction regular solution: T_c = w / (2 R) at x = (0.5, 0.5)."""
    R = 8.31446261815324
    w = 9000.0
    T_c = w / (2.0 * R)

    reg = RegularSolutionThermo(
        u0=[0.0, 0.0],
        s0=[100.0, 100.0],
        cv=[20.0, 20.0],
        omega=[[0.0, w], [w, 0.0]],
        R=R,
        interaction_type="mole_fraction",
    )
    c_half = jnp.array([0.5, 0.5], dtype=jnp.float64)

    # Just above T_c: strictly concave S(c, u)
    u_above = reg.internal_energy(c_half, jnp.float64(1.005 * T_c))
    h_above = jax.hessian(lambda z: reg.entropy(z[:2], z[2]))(
        jnp.concatenate([c_half, jnp.array([u_above], dtype=jnp.float64)])
    )
    assert float(jnp.max(jnp.linalg.eigvalsh(0.5 * (h_above + h_above.T)))) < 0.0

    # Just below T_c: spinodal instability (positive eigenvalue in Hess(S))
    u_below = reg.internal_energy(c_half, jnp.float64(0.995 * T_c))
    h_below = jax.hessian(lambda z: reg.entropy(z[:2], z[2]))(
        jnp.concatenate([c_half, jnp.array([u_below], dtype=jnp.float64)])
    )
    assert float(jnp.max(jnp.linalg.eigvalsh(0.5 * (h_below + h_below.T)))) > 0.0
