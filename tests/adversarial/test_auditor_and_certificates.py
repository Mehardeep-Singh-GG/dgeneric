"""Independent analytical and adversarial tests for dgeneric.verify.{auditor,certificates}."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from jaxtyping import Array

from dgeneric.precision import PrecisionError, as_f64
from dgeneric.verify.auditor import (
    AuditError,
    AuditTolerances,
    audit_system,
    audit_trajectory,
    check_jacobi_identity,
)
from dgeneric.verify.certificates import (
    Certificate,
    CertificateError,
    load_certificate,
    save_certificate,
)

# ---------------------------------------------------------------------------
# Independent lightweight test fixtures (decoupled from solver core)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DummyStateSpace:
    dim: int
    positive_mask: Array


@dataclass(frozen=True)
class _DummyPotentials:
    energy_fn: Any
    entropy_fn: Any
    casimir_fns: tuple[Any, ...] = ()
    bad_grad_energy_offset: float = 0.0

    def energy(self, z: Array, params: Any = None) -> Array:
        return self.energy_fn(z, params)

    def entropy(self, z: Array, params: Any = None) -> Array:
        return self.entropy_fn(z, params)

    def casimirs(self, z: Array, params: Any = None) -> tuple[Array, ...]:
        return tuple(fn(z, params) for fn in self.casimir_fns)

    def grad_energy(self, z: Array, params: Any = None) -> Array:
        g = jax.grad(lambda zz: self.energy_fn(zz, params))(z)
        return g + self.bad_grad_energy_offset

    def grad_entropy(self, z: Array, params: Any = None) -> Array:
        return jax.grad(lambda zz: self.entropy_fn(zz, params))(z)

    def grad_casimirs(self, z: Array, params: Any = None) -> tuple[Array, ...]:
        return tuple(jax.grad(lambda zz, fn=fn: fn(zz, params))(z) for fn in self.casimir_fns)


@dataclass(frozen=True)
class _FuncPoisson:
    matrix_fn: Any
    is_canonical_jacobi: bool = True
    mv_bias: float = 0.0

    def dense(self, z: Array, params: Any = None, grad_s: Array | None = None) -> Array:
        return self.matrix_fn(z, params, grad_s)

    def mv(
        self, z: Array, v: Array, params: Any = None, grad_s: Array | None = None
    ) -> Array:
        return self.dense(z, params=params, grad_s=grad_s) @ v + self.mv_bias


@dataclass(frozen=True)
class _FuncOnsager:
    matrix_fn: Any
    noise_mv_fn: Any = None
    noise_dim: int = 0
    mv_bias: float = 0.0

    def dense(self, z: Array, params: Any = None, grad_e: Array | None = None) -> Array:
        return self.matrix_fn(z, params, grad_e)

    def mv(
        self, z: Array, v: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array:
        return self.dense(z, params=params, grad_e=grad_e) @ v + self.mv_bias

    def noise_mv(
        self, z: Array, dW: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array:
        assert self.noise_mv_fn is not None
        return self.noise_mv_fn(z, dW, params, grad_e)


@dataclass(frozen=True)
class _DummyGenericSystem:
    potentials: _DummyPotentials
    poisson: _FuncPoisson
    onsager: _FuncOnsager
    state_space: _DummyStateSpace


@dataclass(frozen=True)
class _DummyGeneralizedSystem:
    potentials: _DummyPotentials
    poisson: _FuncPoisson
    dissipation_potential_fn: Any
    state_space: _DummyStateSpace

    def grad_xi_dissipation(self, z: Array, xi: Array, params: Any = None) -> Array:
        return jax.grad(lambda x: self.dissipation_potential_fn(z, x, params))(xi)


@dataclass(frozen=True)
class _DummyPortSystem:
    base: _DummyGenericSystem
    port_operator_fn: Any
    port_power_fn: Any
    port_entropy_flux_fn: Any


@dataclass(frozen=True)
class _DummyLedger:
    energy: Array | None = None
    entropy: Array | None = None
    delta_e: Array | None = None
    delta_s: Array | None = None
    sigma_int: Array | None = None
    port_power: Array | None = None
    port_entropy_flux: Array | None = None
    casimir_drift: Array | None = None
    newton_residual: Array | None = None


@dataclass(frozen=True)
class _DummyTrajectory:
    ts: Array
    zs: Array
    ledger: _DummyLedger | None = None


def _so3_matrix(z: Array, params: Any = None, grad_s: Array | None = None) -> Array:
    """Exact SO(3) Lie-Poisson bivector L_{ij} = -eps_{ijk} z_k."""
    del params, grad_s
    return jnp.array(
        [
            [0.0, -z[2], z[1]],
            [z[2], 0.0, -z[0]],
            [-z[1], z[0], 0.0],
        ],
        dtype=jnp.float64,
    )


def _helicity_non_jacobi_3d(
    z: Array, params: Any = None, grad_s: Array | None = None
) -> Array:
    """Skew 3D bivector with dual vector v=(z1, -z0, 1); analytical Jacobiator J_012 = 2.0."""
    del params, grad_s
    return jnp.array(
        [
            [0.0, 1.0, z[0]],
            [-1.0, 0.0, z[1]],
            [-z[0], -z[1], 0.0],
        ],
        dtype=jnp.float64,
    )


def _build_valid_so3_generic(
    *,
    poisson: _FuncPoisson | None = None,
    onsager_sign: float = 1.0,
    noise_scale: float = 1.0,
    bad_grad_offset: float = 0.0,
    casimir_fns: tuple[Any, ...] = (),
) -> _DummyGenericSystem:
    """Valid 3D damped rigid body GENERIC system:
    E(z) = 0.5 * (z0^2/I0 + z1^2/I1 + z2^2/I2), S(z) = 0.5 * ||z||^2 (SO(3) Casimir!).
    L(z) = SO(3) satisfies L grad_S = z x z = 0 and exact Jacobi.
    M_4(z; g_E) = (g_E^T g_E) I - g_E g_E^T satisfies M_4 g_E = 0, PSD, exact B B^T = M_4.
    """
    inv_inertia = jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64)

    def energy_fn(z: Array, params: Any = None) -> Array:
        del params
        return 0.5 * jnp.sum(inv_inertia * z * z)

    def entropy_fn(z: Array, params: Any = None) -> Array:
        del params
        return 0.5 * jnp.dot(z, z)

    def m4_mat(z: Array, params: Any = None, grad_e: Array | None = None) -> Array:
        del params
        ge = inv_inertia * z if grad_e is None else grad_e
        g2 = jnp.dot(ge, ge)
        return onsager_sign * (g2 * jnp.eye(3, dtype=jnp.float64) - jnp.outer(ge, ge))

    def m4_noise_mv(
        z: Array, dW: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array:
        del params
        ge = inv_inertia * z if grad_e is None else grad_e
        g_norm = jnp.linalg.norm(ge)
        u = ge / jnp.maximum(g_norm, 1e-30)
        proj = dW - jnp.dot(u, dW) * u
        return noise_scale * g_norm * proj

    pots = _DummyPotentials(
        energy_fn=energy_fn,
        entropy_fn=entropy_fn,
        casimir_fns=casimir_fns,
        bad_grad_energy_offset=bad_grad_offset,
    )
    l_op = _FuncPoisson(_so3_matrix, is_canonical_jacobi=True) if poisson is None else poisson
    m_op = _FuncOnsager(m4_mat, noise_mv_fn=m4_noise_mv, noise_dim=3)
    space = _DummyStateSpace(dim=3, positive_mask=jnp.zeros((3,), dtype=jnp.bool_))
    return _DummyGenericSystem(potentials=pots, poisson=l_op, onsager=m_op, state_space=space)


# ---------------------------------------------------------------------------
# 1. Jacobi identity analytical & adversarial tests
# ---------------------------------------------------------------------------


def test_jacobi_so3_passes_exact_and_randomized_modes() -> None:
    z = as_f64([1.3, -0.7, 2.1])
    op = _FuncPoisson(_so3_matrix, is_canonical_jacobi=True)

    exact = check_jacobi_identity(op, z, exact_max_dim=16)
    assert exact.passed is True
    assert exact.jacobi_satisfied is True
    assert exact.label_honest is True
    assert exact.mode == "exact"
    assert exact.max_abs_residual < 1e-15

    probes = check_jacobi_identity(op, z, exact_max_dim=1, num_probes=12, seed=7)
    assert probes.passed is True
    assert probes.jacobi_satisfied is True
    assert probes.mode == "randomized_probes"
    assert probes.max_abs_residual < 1e-14


def test_jacobi_rejects_known_non_jacobi_skew_matrix_with_exact_analytical_value() -> None:
    z = as_f64([0.8, -1.4, 0.5])
    bad_op = _FuncPoisson(_helicity_non_jacobi_3d, is_canonical_jacobi=True)

    exact = check_jacobi_identity(bad_op, z, exact_max_dim=16)
    assert exact.passed is False
    assert exact.jacobi_satisfied is False
    assert exact.label_honest is False
    # Independent analytical derivation: J_012 = -v . (curl v) = 2.0 everywhere
    assert abs(exact.max_abs_residual - 2.0) < 1e-14

    probes = check_jacobi_identity(bad_op, z, exact_max_dim=1, num_probes=16, seed=3)
    assert probes.passed is False
    assert probes.jacobi_satisfied is False
    assert probes.max_abs_residual > 1e-2


def test_jacobi_rejects_tiny_scaled_non_jacobi_evasion() -> None:
    """Scaling a non-Jacobi matrix by 1e-8 yields J ~ 1e-16, but relative residual is O(1)."""
    z = as_f64([0.8, -1.4, 0.5])

    def tiny_bad(zz: Array) -> Array:
        return 1e-8 * _helicity_non_jacobi_3d(zz)

    res = check_jacobi_identity(tiny_bad, z)
    assert res.passed is False
    assert res.jacobi_satisfied is False
    assert res.relative_residual > 0.5


def test_jacobi_differentiates_state_dependent_grad_s_projection_in_4d() -> None:
    """In 4D, P(grad S(z)) L_0 P(grad S(z)) with nonlinear S violates Jacobi.

    Verifies:
    1) grad_s_fn(z) is differentiated inside jacfwd (not frozen).
    2) Dishonest is_canonical_jacobi=True is ALWAYS rejected.
    3) Honest is_canonical_jacobi=False is rejected when require_jacobi=True
       and allowed only when require_jacobi=False with exact nonzero residual logged.
    """
    l0 = jnp.array(
        [
            [0.0, 1.0, 0.3, -0.7],
            [-1.0, 0.0, 0.5, 0.2],
            [-0.3, -0.5, 0.0, 1.1],
            [0.7, -0.2, -1.1, 0.0],
        ],
        dtype=jnp.float64,
    )

    def grad_s_fn(z: Array) -> Array:
        # Nonlinear entropy gradient: S(z) = sum(z_i^3 / 3 + z_i^2 / 2)
        return z * z + z

    def projected_l(z: Array, params: Any = None, grad_s: Array | None = None) -> Array:
        del params
        gs = grad_s_fn(z) if grad_s is None else grad_s
        u = gs / jnp.linalg.norm(gs)
        p = jnp.eye(4, dtype=jnp.float64) - jnp.outer(u, u)
        return p @ l0 @ p

    z = as_f64([1.1, -0.6, 0.9, 1.5])

    dishonest = _FuncPoisson(projected_l, is_canonical_jacobi=True)
    res_dishonest_strict = check_jacobi_identity(
        dishonest, z, grad_s_fn=grad_s_fn, require_jacobi=True
    )
    res_dishonest_relaxed = check_jacobi_identity(
        dishonest, z, grad_s_fn=grad_s_fn, require_jacobi=False
    )
    assert res_dishonest_strict.passed is False
    assert res_dishonest_relaxed.passed is False
    assert res_dishonest_relaxed.label_honest is False
    assert res_dishonest_relaxed.max_abs_residual > 1e-2

    honest = _FuncPoisson(projected_l, is_canonical_jacobi=False)
    res_honest_strict = check_jacobi_identity(
        honest, z, grad_s_fn=grad_s_fn, require_jacobi=True
    )
    res_honest_relaxed = check_jacobi_identity(
        honest, z, grad_s_fn=grad_s_fn, require_jacobi=False
    )
    assert res_honest_strict.passed is False
    assert res_honest_strict.label_honest is True
    assert res_honest_relaxed.passed is True
    assert res_honest_relaxed.jacobi_satisfied is False
    assert res_honest_relaxed.max_abs_residual > 1e-2


# ---------------------------------------------------------------------------
# 2. audit_system valid + adversarial breaker tests
# ---------------------------------------------------------------------------


def test_audit_system_passes_valid_so3_generic_with_noise_fdt() -> None:
    sys = _build_valid_so3_generic()
    zs = as_f64([[1.2, -0.8, 0.5], [-0.4, 1.7, -1.1]])
    report = audit_system(sys, zs)
    report.raise_if_failed()

    assert report.passed is True
    assert report.checks["jacobi_identity"] is True
    assert report.checks["onsager_psd"] is True
    assert report.checks["onsager_degeneracy"] is True
    assert report.checks["poisson_degeneracy"] is True
    assert report.checks["noise_fdt_factorization"] is True
    assert report.checks["noise_energy_orthogonality"] is True
    assert report.metrics["jacobi_max_abs"] < 1e-15
    assert report.metrics["onsager_degeneracy_inf"] < 1e-14
    assert report.metrics["noise_fdt_rel"] < 1e-14
    assert "PASS" in report.summary()


def test_audit_system_rejects_injected_non_jacobi_skew_matrix() -> None:
    bad_poisson = _FuncPoisson(_helicity_non_jacobi_3d, is_canonical_jacobi=True)
    sys = _build_valid_so3_generic(poisson=bad_poisson)
    z = as_f64([0.9, -0.5, 1.2])

    report = audit_system(sys, z)
    assert report.passed is False
    assert report.checks["jacobi_identity"] is False
    assert report.checks["jacobi_label_honest"] is False
    assert abs(report.metrics["jacobi_max_abs"] - 2.0) < 1e-14
    with pytest.raises(AuditError, match="jacobi_identity"):
        report.raise_if_failed()


def test_audit_system_rejects_non_skew_poisson() -> None:
    def non_skew(z: Array, params: Any = None, grad_s: Array | None = None) -> Array:
        return _so3_matrix(z, params, grad_s) + 1e-3 * jnp.eye(3, dtype=jnp.float64)

    sys = _build_valid_so3_generic(poisson=_FuncPoisson(non_skew, is_canonical_jacobi=True))
    report = audit_system(sys, as_f64([1.0, 2.0, -0.5]))
    assert report.passed is False
    assert report.checks["poisson_skew_symmetry"] is False


def test_audit_system_rejects_negative_definite_onsager() -> None:
    sys = _build_valid_so3_generic(onsager_sign=-1.0)
    report = audit_system(sys, as_f64([1.0, -0.6, 0.8]))
    assert report.passed is False
    assert report.checks["onsager_psd"] is False
    assert report.checks["entropy_production_nonneg"] is False
    assert report.metrics["onsager_min_eigenvalue"] < -0.1


def test_audit_system_rejects_broken_noise_fdt_factorization() -> None:
    sys = _build_valid_so3_generic(noise_scale=0.5)
    report = audit_system(sys, as_f64([1.0, -0.6, 0.8]))
    assert report.passed is False
    assert report.checks["noise_fdt_factorization"] is False
    assert report.metrics["noise_fdt_rel"] > 0.5


def test_audit_system_rejects_broken_grad_energy_and_mv_dense_mismatch() -> None:
    sys_bad_grad = _build_valid_so3_generic(bad_grad_offset=1e-4)
    rep_grad = audit_system(sys_bad_grad, as_f64([1.0, 0.5, -0.3]))
    assert rep_grad.passed is False
    assert rep_grad.checks["grad_consistency"] is False

    bad_mv_poisson = _FuncPoisson(_so3_matrix, is_canonical_jacobi=True, mv_bias=1e-5)
    sys_bad_mv = _build_valid_so3_generic(poisson=bad_mv_poisson)
    rep_mv = audit_system(sys_bad_mv, as_f64([1.0, 0.5, -0.3]))
    assert rep_mv.passed is False
    assert rep_mv.checks["poisson_mv_dense_consistency"] is False


def test_audit_system_rejects_float32_state() -> None:
    sys = _build_valid_so3_generic()
    with pytest.raises(PrecisionError, match="float32"):
        audit_system(sys, jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32))


def test_audit_system_generalized_generic_valid_and_nonconvex_breaker() -> None:
    """Mielke cosh-like convex dissipation orthogonal to grad_E passes; concave fails."""
    inv_inertia = jnp.array([1.0, 0.5, 0.25], dtype=jnp.float64)

    def energy_fn(z: Array, params: Any = None) -> Array:
        del params
        return 0.5 * jnp.sum(inv_inertia * z * z)

    def entropy_fn(z: Array, params: Any = None) -> Array:
        del params
        return 0.5 * jnp.dot(z, z)

    def valid_psi(z: Array, xi: Array, params: Any = None) -> Array:
        del params
        ge = inv_inertia * z
        u = ge / jnp.linalg.norm(ge)
        xi_perp = xi - jnp.dot(u, xi) * u
        return jnp.sum(jnp.cosh(xi_perp) - 1.0)

    def bad_concave_psi(z: Array, xi: Array, params: Any = None) -> Array:
        return -valid_psi(z, xi, params)

    pots = _DummyPotentials(energy_fn=energy_fn, entropy_fn=entropy_fn)
    poisson = _FuncPoisson(_so3_matrix, is_canonical_jacobi=True)
    space = _DummyStateSpace(dim=3, positive_mask=jnp.zeros((3,), dtype=jnp.bool_))

    good_sys = _DummyGeneralizedSystem(
        potentials=pots, poisson=poisson, dissipation_potential_fn=valid_psi, state_space=space
    )
    good_rep = audit_system(good_sys, as_f64([1.1, -0.7, 0.4]))
    assert good_rep.passed is True
    assert good_rep.checks["dissipation_convex"] is True
    assert good_rep.checks["dissipation_energy_orthogonality"] is True

    bad_sys = _DummyGeneralizedSystem(
        potentials=pots,
        poisson=poisson,
        dissipation_potential_fn=bad_concave_psi,
        state_space=space,
    )
    bad_rep = audit_system(bad_sys, as_f64([1.1, -0.7, 0.4]))
    assert bad_rep.passed is False
    assert bad_rep.checks["dissipation_convex"] is False
    assert bad_rep.checks["dissipation_nonneg"] is False


def test_audit_system_port_power_and_entropy_flux_identities() -> None:
    base = _build_valid_so3_generic()

    def port_op(z: Array, u_ext: Array, params: Any, grad_e: Array, grad_s: Array) -> Array:
        del z, params, grad_e, grad_s
        return u_ext

    def port_power(z: Array, u_ext: Array, params: Any) -> Array:
        return jnp.dot(base.potentials.grad_energy(z, params), u_ext)

    def port_entropy(z: Array, u_ext: Array, params: Any) -> Array:
        return jnp.dot(base.potentials.grad_entropy(z, params), u_ext)

    port_sys = _DummyPortSystem(
        base=base,
        port_operator_fn=port_op,
        port_power_fn=port_power,
        port_entropy_flux_fn=port_entropy,
    )
    z = as_f64([1.0, -0.4, 0.7])
    u = as_f64([0.2, -0.1, 0.3])

    rep_ok = audit_system(port_sys, z, u_ext=u)
    assert rep_ok.passed is True
    assert rep_ok.checks["port_power_identity"] is True
    assert rep_ok.checks["port_entropy_flux_identity"] is True

    bad_port_sys = _DummyPortSystem(
        base=base,
        port_operator_fn=port_op,
        port_power_fn=lambda zz, uu, pp: port_power(zz, uu, pp) + 0.05,
        port_entropy_flux_fn=port_entropy,
    )
    rep_bad = audit_system(bad_port_sys, z, u_ext=u)
    assert rep_bad.passed is False
    assert rep_bad.checks["port_power_identity"] is False


def test_audit_system_matrix_free_large_dim_path() -> None:
    """Exercise the matrix-free path (dim > exact_max_dim) for valid and broken operators."""
    dim = 10
    j_block = jnp.zeros((dim, dim), dtype=jnp.float64)
    for k in range(0, dim - 2, 2):
        j_block = j_block.at[k, k + 1].set(1.0).at[k + 1, k].set(-1.0)
    # Last two components are pure thermal/entropy coordinates orthogonal to L

    def energy_fn(z: Array, params: Any = None) -> Array:
        del params
        return 0.5 * jnp.sum(z[: dim - 2] ** 2) + z[dim - 2] + z[dim - 1]

    def entropy_fn(z: Array, params: Any = None) -> Array:
        del params
        return jnp.log(z[dim - 2]) + jnp.log(z[dim - 1])

    def l_mat(z: Array, params: Any = None, grad_s: Array | None = None) -> Array:
        del z, params, grad_s
        return j_block

    # Simple thermal heat-exchange Onsager channel between last two components:
    # C = [0,...,0, 1, -1] so C @ grad_E = 1 - 1 = 0!
    c_vec = jnp.zeros((dim,), dtype=jnp.float64).at[dim - 2].set(1.0).at[dim - 1].set(-1.0)
    m_const = jnp.outer(c_vec, c_vec)

    def m_mat(z: Array, params: Any = None, grad_e: Array | None = None) -> Array:
        del z, params, grad_e
        return m_const

    def b_mv(z: Array, dW: Array, params: Any = None, grad_e: Array | None = None) -> Array:
        del z, params, grad_e
        return c_vec * dW[0]

    sys = _DummyGenericSystem(
        potentials=_DummyPotentials(energy_fn=energy_fn, entropy_fn=entropy_fn),
        poisson=_FuncPoisson(l_mat, is_canonical_jacobi=True),
        onsager=_FuncOnsager(m_mat, noise_mv_fn=b_mv, noise_dim=1),
        state_space=_DummyStateSpace(dim=dim, positive_mask=jnp.zeros((dim,), dtype=jnp.bool_)),
    )
    z = as_f64([0.3, -0.5, 0.7, 0.2, -0.4, 0.8, 0.1, -0.2, 2.0, 3.0])
    rep = audit_system(sys, z, exact_max_dim=4, num_probes=12)
    assert rep.passed is True
    assert rep.metadata["jacobi_mode"] == "randomized_probes"
    assert rep.checks["noise_fdt_factorization"] is True


# ---------------------------------------------------------------------------
# 3. audit_trajectory valid + forged ledger / breaker tests
# ---------------------------------------------------------------------------


def test_audit_trajectory_closed_valid_and_detects_forged_ledger() -> None:
    """Two-body thermal exchange: E = z0 + z1 conserved, S = ln(z0) + ln(z1) increases."""

    def energy_fn(z: Array, params: Any = None) -> Array:
        del params
        return z[0] + z[1]

    def entropy_fn(z: Array, params: Any = None) -> Array:
        del params
        return jnp.log(z[0]) + jnp.log(z[1])

    def casimir_fn(z: Array, params: Any = None) -> Array:
        del params
        return z[2]

    pots = _DummyPotentials(
        energy_fn=energy_fn, entropy_fn=entropy_fn, casimir_fns=(casimir_fn,)
    )
    zero_op = _FuncPoisson(lambda z, p, gs: jnp.zeros((3, 3), dtype=jnp.float64))
    zero_m = _FuncOnsager(lambda z, p, ge: jnp.zeros((3, 3), dtype=jnp.float64))
    space = _DummyStateSpace(dim=3, positive_mask=jnp.array([True, True, False]))
    sys = _DummyGenericSystem(pots, zero_op, zero_m, space)

    # Exact closed relaxation toward z0 = z1 = 2.0 with z0 + z1 = 4.0 and z2 = 5.0
    ts = as_f64([0.0, 0.5, 1.0, 1.5])
    zs = as_f64(
        [
            [1.0, 3.0, 5.0],
            [1.4, 2.6, 5.0],
            [1.7, 2.3, 5.0],
            [1.9, 2.1, 5.0],
        ]
    )
    es = jax.vmap(lambda zz: energy_fn(zz))(zs)
    ss = jax.vmap(lambda zz: entropy_fn(zz))(zs)
    good_ledger = _DummyLedger(
        delta_e=jnp.diff(es),
        delta_s=jnp.diff(ss),
        newton_residual=as_f64([1e-15, 2e-15, 1e-15]),
    )
    good_rep = audit_trajectory(sys, _DummyTrajectory(ts=ts, zs=zs, ledger=good_ledger))
    good_rep.raise_if_failed()
    assert good_rep.passed is True
    assert good_rep.checks["energy_conservation"] is True
    assert good_rep.checks["entropy_monotonicity"] is True
    assert good_rep.checks["casimir_conservation"] is True
    assert good_rep.checks["positivity"] is True
    assert good_rep.checks["ledger_consistency"] is True

    # Adversarial forged ledger: inject energy drift into zs while claiming delta_e == 0!
    zs_drifted = zs.at[2, 0].add(1e-8)
    forged_ledger = _DummyLedger(
        delta_e=jnp.zeros((3,), dtype=jnp.float64),
        delta_s=jnp.diff(ss),
        newton_residual=as_f64([1e-15, 1e-15, 1e-15]),
    )
    bad_rep = audit_trajectory(sys, _DummyTrajectory(ts=ts, zs=zs_drifted, ledger=forged_ledger))
    assert bad_rep.passed is False
    assert bad_rep.checks["energy_conservation"] is False
    assert bad_rep.checks["ledger_consistency"] is False

    # Adversarial entropy decrease (reverse time)
    bad_s_rep = audit_trajectory(sys, _DummyTrajectory(ts=ts, zs=zs[::-1], ledger=None))
    assert bad_s_rep.passed is False
    assert bad_s_rep.checks["entropy_monotonicity"] is False

    # Adversarial positivity violation
    zs_neg = zs.at[3, 0].set(-1e-6).at[3, 1].set(4.0 + 1e-6)
    bad_pos_rep = audit_trajectory(sys, _DummyTrajectory(ts=ts, zs=zs_neg, ledger=None))
    assert bad_pos_rep.passed is False
    assert bad_pos_rep.checks["positivity"] is False

    # Adversarial failed Newton residual
    bad_nr_ledger = _DummyLedger(
        delta_e=jnp.diff(es),
        delta_s=jnp.diff(ss),
        newton_residual=as_f64([1e-15, 1e-6, 1e-15]),
    )
    bad_nr_rep = audit_trajectory(sys, _DummyTrajectory(ts=ts, zs=zs, ledger=bad_nr_ledger))
    assert bad_nr_rep.passed is False
    assert bad_nr_rep.checks["newton_convergence"] is False


def test_audit_trajectory_open_port_energy_and_entropy_balance() -> None:
    def energy_fn(z: Array, params: Any = None) -> Array:
        del params
        return z[0] + z[1]

    def entropy_fn(z: Array, params: Any = None) -> Array:
        del params
        return jnp.log(z[0]) + jnp.log(z[1])

    base = _DummyGenericSystem(
        potentials=_DummyPotentials(energy_fn=energy_fn, entropy_fn=entropy_fn),
        poisson=_FuncPoisson(lambda z, p, gs: jnp.zeros((2, 2), dtype=jnp.float64)),
        onsager=_FuncOnsager(lambda z, p, ge: jnp.zeros((2, 2), dtype=jnp.float64)),
        state_space=_DummyStateSpace(dim=2, positive_mask=jnp.array([True, True])),
    )
    port_sys = _DummyPortSystem(
        base=base,
        port_operator_fn=lambda z, u, p, ge, gs: u,
        port_power_fn=lambda z, u, p: jnp.sum(u),
        port_entropy_flux_fn=lambda z, u, p: jnp.sum(u / z),
    )

    ts = as_f64([0.0, 0.5, 1.0])
    zs = as_f64([[1.0, 2.0], [1.5, 2.2], [2.0, 2.5]])
    dts = jnp.diff(ts)
    es = jax.vmap(lambda zz: energy_fn(zz))(zs)
    ss = jax.vmap(lambda zz: entropy_fn(zz))(zs)
    de = jnp.diff(es)
    ds = jnp.diff(ss)

    # Exact port power and slightly smaller external entropy flux so sigma_int > 0
    ledger_ok = _DummyLedger(
        delta_e=de,
        delta_s=ds,
        port_power=de / dts,
        port_entropy_flux=(ds - 0.01) / dts,
        newton_residual=as_f64([1e-15, 1e-15]),
    )
    rep_ok = audit_trajectory(port_sys, _DummyTrajectory(ts=ts, zs=zs, ledger=ledger_ok))
    rep_ok.raise_if_failed()
    assert rep_ok.checks["port_energy_balance"] is True
    assert rep_ok.checks["internal_entropy_production"] is True

    # Negative internal entropy production must be rejected
    ledger_bad_s = _DummyLedger(
        delta_e=de,
        delta_s=ds,
        port_power=de / dts,
        port_entropy_flux=(ds + 0.05) / dts,
        newton_residual=as_f64([1e-15, 1e-15]),
    )
    rep_bad_s = audit_trajectory(port_sys, _DummyTrajectory(ts=ts, zs=zs, ledger=ledger_bad_s))
    assert rep_bad_s.passed is False
    assert rep_bad_s.checks["internal_entropy_production"] is False


# ---------------------------------------------------------------------------
# 4. Certificate provenance, exact round-trip, and tamper detection tests
# ---------------------------------------------------------------------------


def test_certificate_save_load_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    sys = _build_valid_so3_generic()
    report = audit_system(sys, as_f64([1.2, -0.7, 0.9]), tolerances=AuditTolerances())

    cert = Certificate.from_audit_report(
        "so3_damped_rigid_body_audit",
        report,
        seeds=(0, 42, 1337),
        metadata={"n_ens": 1, "note": "independent redteam audit"},
    )
    assert cert.passed is True
    assert cert.jax_x64_enabled is True
    assert len(cert.git_sha) >= 7
    assert cert.seeds == (0, 42, 1337)
    assert cert.hardware["cpu_count"] >= 1
    assert cert.verify_digest() is True

    cert_file = tmp_path / "certs" / "so3_audit.json"
    saved_path = save_certificate(cert, cert_file)
    assert saved_path.exists()

    loaded = load_certificate(saved_path, verify_digest=True)
    assert loaded == cert
    assert loaded.raw_residuals == cert.raw_residuals
    assert loaded.git_sha == cert.git_sha
    assert loaded.jax_version == cert.jax_version

    # Tamper with a residual in the JSON file -> must fail digest verification!
    raw_doc = json.loads(saved_path.read_text(encoding="utf-8"))
    raw_doc["raw_residuals"]["jacobi_max_abs"] = 0.0 if raw_doc["raw_residuals"]["jacobi_max_abs"] != 0.0 else 1e-16
    saved_path.write_text(json.dumps(raw_doc, indent=2), encoding="utf-8")

    with pytest.raises(CertificateError, match="digest mismatch"):
        load_certificate(saved_path, verify_digest=True)


def test_certificate_preserves_nonfinite_failure_residuals_in_strict_json(
    tmp_path: Path,
) -> None:
    cert = Certificate(
        name="adversarial_nan_inf_failure",
        passed=False,
        raw_residuals={"nan_res": float("nan"), "inf_res": float("inf"), "ninf": float("-inf")},
        tolerances={"nan_res": 1e-13},
        checks={"finite": False},
        seeds=(99,),
    )
    cert_file = tmp_path / "nonfinite.json"
    save_certificate(cert, cert_file)

    # Confirm strict RFC-8259 JSON (parse_constant raises on bare NaN/Infinity)
    def _forbid_nonfinite(tok: str) -> Any:
        raise AssertionError(f"Non-RFC-8259 JSON token found: {tok}")

    json.loads(cert_file.read_text(encoding="utf-8"), parse_constant=_forbid_nonfinite)

    loaded = load_certificate(cert_file, verify_digest=True)
    assert math.isnan(loaded.raw_residuals["nan_res"])
    assert math.isinf(loaded.raw_residuals["inf_res"]) and loaded.raw_residuals["inf_res"] > 0
    assert math.isinf(loaded.raw_residuals["ninf"]) and loaded.raw_residuals["ninf"] < 0
