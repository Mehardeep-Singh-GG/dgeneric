"""Independent algebraic, Jacobi, thermodynamic, and trajectory auditors for dGENERIC.

This module intentionally uses structural ``Protocol`` interfaces rather than
importing concrete solver implementations so that verification remains strictly
independent of the code under test.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.precision import as_f64, assert_float64, enable_float64

__all__ = [
    "AuditError",
    "AuditReport",
    "AuditTolerances",
    "JacobiAuditResult",
    "audit_system",
    "audit_trajectory",
    "check_jacobi_identity",
]


class AuditError(AssertionError):
    """Raised when a certified thermodynamic or geometric audit fails."""


@dataclass(frozen=True)
class AuditTolerances:
    """Hard quantitative pass thresholds from ``docs/context/MATH_SPEC.md``."""

    skew: float = 1e-14
    symmetry: float = 1e-14
    degeneracy: float = 1e-14
    psd: float = 1e-15
    jacobi: float = 1e-13
    casimir: float = 1e-14
    noise_fdt: float = 1e-14
    grad_consistency: float = 1e-13
    mv_dense_consistency: float = 1e-14
    dissipation_convexity: float = 1e-13
    energy_balance: float = 1e-13
    entropy_production: float = 1e-15
    trajectory_casimir: float = 1e-13
    ledger_consistency: float = 1e-13
    newton_residual: float = 1e-12
    port_balance: float = 1e-13

    def to_dict(self) -> dict[str, float]:
        """Return tolerances as a plain dictionary."""
        return {
            "skew": self.skew,
            "symmetry": self.symmetry,
            "degeneracy": self.degeneracy,
            "psd": self.psd,
            "jacobi": self.jacobi,
            "casimir": self.casimir,
            "noise_fdt": self.noise_fdt,
            "grad_consistency": self.grad_consistency,
            "mv_dense_consistency": self.mv_dense_consistency,
            "dissipation_convexity": self.dissipation_convexity,
            "energy_balance": self.energy_balance,
            "entropy_production": self.entropy_production,
            "trajectory_casimir": self.trajectory_casimir,
            "ledger_consistency": self.ledger_consistency,
            "newton_residual": self.newton_residual,
            "port_balance": self.port_balance,
        }


@dataclass(frozen=True)
class JacobiAuditResult:
    """Raw output of an independent Jacobi identity verification."""

    passed: bool
    jacobi_satisfied: bool
    declared_canonical_jacobi: bool
    label_honest: bool
    max_abs_residual: float
    relative_residual: float
    operator_scale: float
    tolerance: float
    mode: Literal["exact", "randomized_probes"]
    num_probes: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "passed": self.passed,
            "jacobi_satisfied": self.jacobi_satisfied,
            "declared_canonical_jacobi": self.declared_canonical_jacobi,
            "label_honest": self.label_honest,
            "max_abs_residual": self.max_abs_residual,
            "relative_residual": self.relative_residual,
            "operator_scale": self.operator_scale,
            "tolerance": self.tolerance,
            "mode": self.mode,
            "num_probes": self.num_probes,
        }


@dataclass(frozen=True)
class AuditReport:
    """Structured audit verdict containing exact unrounded residuals."""

    passed: bool
    kind: Literal["system", "trajectory", "jacobi"]
    checks: dict[str, bool]
    metrics: dict[str, float]
    tolerances: dict[str, float]
    messages: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` with full diagnostics if any gate failed."""
        if not self.passed:
            failed = [name for name, ok in self.checks.items() if not ok]
            details = "; ".join(self.messages) if self.messages else "see metrics"
            raise AuditError(
                f"dGENERIC {self.kind} audit FAILED on gates {failed}: {details} | "
                f"metrics={self.metrics}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "passed": self.passed,
            "kind": self.kind,
            "checks": dict(self.checks),
            "metrics": dict(self.metrics),
            "tolerances": dict(self.tolerances),
            "messages": list(self.messages),
            "metadata": dict(self.metadata),
        }

    def summary(self) -> str:
        """Return a compact human-readable report of all checks and raw residuals."""
        status = "PASS" if self.passed else "FAIL"
        lines = [f"[{status}] dGENERIC {self.kind} audit"]
        for name, ok in self.checks.items():
            mark = "OK" if ok else "FAIL"
            lines.append(f"  - {name}: {mark}")
        for key, val in sorted(self.metrics.items()):
            lines.append(f"  * {key} = {val:.6e}")
        for msg in self.messages:
            lines.append(f"  ! {msg}")
        return "\n".join(lines)


@runtime_checkable
class _PotentialsLike(Protocol):
    casimir_fns: tuple[Any, ...]

    def energy(self, z: Array, params: Any = None) -> Array: ...
    def entropy(self, z: Array, params: Any = None) -> Array: ...
    def casimirs(self, z: Array, params: Any = None) -> tuple[Array, ...]: ...
    def grad_energy(self, z: Array, params: Any = None) -> Array: ...
    def grad_entropy(self, z: Array, params: Any = None) -> Array: ...
    def grad_casimirs(self, z: Array, params: Any = None) -> tuple[Array, ...]: ...


@runtime_checkable
class _PoissonLike(Protocol):
    is_canonical_jacobi: bool

    def mv(
        self, z: Array, v: Array, params: Any = None, grad_s: Array | None = None
    ) -> Array: ...
    def dense(
        self, z: Array, params: Any = None, grad_s: Array | None = None
    ) -> Array: ...


@runtime_checkable
class _OnsagerLike(Protocol):
    noise_dim: int

    def mv(
        self, z: Array, v: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array: ...
    def dense(
        self, z: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array: ...
    def noise_mv(
        self, z: Array, dW: Array, params: Any = None, grad_e: Array | None = None
    ) -> Array: ...


def _is_f64_array(x: Any) -> bool:
    """Return True if x is an array with strict IEEE-754 float64 dtype."""
    return hasattr(x, "dtype") and jnp.dtype(x.dtype) == jnp.float64


def _is_all_finite(x: Any) -> bool:
    """Return True if all array leaves in a PyTree are finite."""
    leaves = jax.tree_util.tree_leaves(x)
    for leaf in leaves:
        if hasattr(leaf, "dtype") and not bool(jnp.all(jnp.isfinite(jnp.asarray(leaf)))):
            return False
    return True


def _eval_poisson_dense(
    poisson: _PoissonLike | Callable[..., Array],
    z: Array,
    params: Any,
    grad_s_fn: Callable[[Array], Array] | None,
) -> Array:
    """Evaluate the dense Poisson matrix L(z) keeping z-dependence traced."""
    if isinstance(poisson, _PoissonLike):
        grad_s = grad_s_fn(z) if grad_s_fn is not None else None
        return poisson.dense(z, params=params, grad_s=grad_s)
    if hasattr(poisson, "dense"):
        grad_s = grad_s_fn(z) if grad_s_fn is not None else None
        dense_fn: Any = poisson.dense
        return dense_fn(z, params=params, grad_s=grad_s)  # type: ignore[no-any-return]
    # Plain callable fallback: L_fn(z) or L_fn(z, params)
    if params is None:
        try:
            return poisson(z)
        except TypeError:
            return poisson(z, params)
    return poisson(z, params)


def _eval_poisson_mv(
    poisson: _PoissonLike | Callable[..., Array],
    z: Array,
    v: Array,
    params: Any,
    grad_s_fn: Callable[[Array], Array] | None,
) -> Array:
    """Evaluate L(z) @ v matrix-free while keeping z-dependence traced."""
    if isinstance(poisson, _PoissonLike):
        grad_s = grad_s_fn(z) if grad_s_fn is not None else None
        return poisson.mv(z, v, params=params, grad_s=grad_s)
    if hasattr(poisson, "mv"):
        grad_s = grad_s_fn(z) if grad_s_fn is not None else None
        mv_callable: Any = poisson.mv
        return mv_callable(z, v, params=params, grad_s=grad_s)  # type: ignore[no-any-return]
    mat = _eval_poisson_dense(poisson, z, params, grad_s_fn)
    return mat @ v


def check_jacobi_identity(
    poisson: _PoissonLike | Callable[..., Array],
    z: ArrayLike,
    params: Any = None,
    *,
    grad_s_fn: Callable[[Array], Array] | None = None,
    tol: float = 1e-13,
    require_jacobi: bool = True,
    exact_max_dim: int = 32,
    num_probes: int = 16,
    seed: int = 0,
) -> JacobiAuditResult:
    """Independently verify the Jacobi identity for a Poisson operator ``L(z)``.

    Evaluates the cyclic Schouten--Nijenhuis tensor:
    ``J_{ijk}(z) = sum_l (L_{il} d_l L_{jk} + L_{jl} d_l L_{ki} + L_{kl} d_l L_{ij})``.

    When ``N <= exact_max_dim``, the full ``(N, N, N)`` Jacobiator tensor is
    computed exactly via forward-mode AD (``jax.jacfwd``). For larger state
    dimensions, matrix-free directional probes evaluate
    ``u^T D_z(L(.) v)[L(z) w] + cyclic`` via ``jax.jvp`` without ever forming
    an ``N x N`` matrix.

    Crucially, ``grad_s_fn`` is evaluated *inside* the differentiated function
    so state-dependent projections (e.g., ``P(grad S(z)) L_0 P(grad S(z))``)
    have their true Jacobian accounted for rather than being frozen.
    """
    enable_float64()
    assert_float64(z, name="z")
    assert_float64(params, name="params")
    z_arr = as_f64(z)
    if z_arr.ndim != 1:
        raise ValueError(f"Expected 1D state vector z, got shape {z_arr.shape}.")
    dim = int(z_arr.shape[0])

    declared_canonical = bool(getattr(poisson, "is_canonical_jacobi", True))

    if dim <= exact_max_dim:
        mode: Literal["exact", "randomized_probes"] = "exact"

        def l_fn(zz: Array) -> Array:
            return _eval_poisson_dense(poisson, zz, params, grad_s_fn)

        l_mat = l_fn(z_arr)
        dl_mat = jax.jacfwd(l_fn)(z_arr)  # shape (N, N, N): dl_mat[j, k, l] = dL_{jk}/dz_l

        term = jnp.einsum("il,jkl->ijk", l_mat, dl_mat)
        jacobi_tensor = (
            term
            + jnp.einsum("jki->ijk", term)
            + jnp.einsum("kij->ijk", term)
        )
        max_abs = float(jnp.max(jnp.abs(jacobi_tensor))) if dim > 0 else 0.0
        norm_l = float(jnp.max(jnp.abs(l_mat))) if dim > 0 else 0.0
        norm_dl = float(jnp.max(jnp.abs(dl_mat))) if dim > 0 else 0.0
        scale = norm_l * norm_dl
        effective_probes = 0
    else:
        mode = "randomized_probes"
        key = jax.random.PRNGKey(seed)
        raw_vecs = jax.random.normal(key, shape=(num_probes, 3, dim), dtype=jnp.float64)
        norms = jnp.linalg.norm(raw_vecs, axis=-1, keepdims=True)
        unit_vecs = raw_vecs / jnp.maximum(norms, 1e-30)

        def mv_fn(zz: Array, vec: Array) -> Array:
            return _eval_poisson_mv(poisson, zz, vec, params, grad_s_fn)

        max_abs = 0.0
        max_term_scale = 0.0
        max_l_norm = 0.0
        for p in range(num_probes):
            u = unit_vecs[p, 0]
            v = unit_vecs[p, 1]
            w = unit_vecs[p, 2]

            lu = mv_fn(z_arr, u)
            lv = mv_fn(z_arr, v)
            lw = mv_fn(z_arr, w)

            _, d_lv_lw = jax.jvp(lambda zz, vec=v: mv_fn(zz, vec), (z_arr,), (lw,))
            _, d_lw_lu = jax.jvp(lambda zz, vec=w: mv_fn(zz, vec), (z_arr,), (lu,))
            _, d_lu_lv = jax.jvp(lambda zz, vec=u: mv_fn(zz, vec), (z_arr,), (lv,))

            t1 = float(jnp.dot(u, d_lv_lw))
            t2 = float(jnp.dot(v, d_lw_lu))
            t3 = float(jnp.dot(w, d_lu_lv))

            jac_val = abs(t1 + t2 + t3)
            max_abs = max(max_abs, jac_val)
            max_term_scale = max(max_term_scale, abs(t1), abs(t2), abs(t3))
            max_l_norm = max(
                max_l_norm,
                float(jnp.linalg.norm(lu)),
                float(jnp.linalg.norm(lv)),
                float(jnp.linalg.norm(lw)),
            )

        norm_l = max_l_norm
        scale = max_term_scale
        effective_probes = num_probes

    if not jnp.isfinite(max_abs) or not jnp.isfinite(scale):
        rel_res = float("inf")
        jacobi_satisfied = False
    elif scale <= 1e-15 * norm_l * norm_l:
        # Operator is constant (dL == 0 up to machine roundoff).
        rel_res = 0.0 if max_abs == 0.0 else max_abs / max(1.0, norm_l * norm_l)
        jacobi_satisfied = max_abs <= tol * max(1.0, norm_l * norm_l)
    else:
        rel_res = max_abs / scale
        jacobi_satisfied = (rel_res <= tol) and (max_abs <= tol * max(1.0, scale))

    label_honest = not (declared_canonical and not jacobi_satisfied)
    passed = (jacobi_satisfied and label_honest) if require_jacobi else label_honest

    return JacobiAuditResult(
        passed=passed,
        jacobi_satisfied=jacobi_satisfied,
        declared_canonical_jacobi=declared_canonical,
        label_honest=label_honest,
        max_abs_residual=max_abs,
        relative_residual=rel_res,
        operator_scale=scale,
        tolerance=tol,
        mode=mode,
        num_probes=effective_probes,
    )


def _normalize_states(z: ArrayLike) -> list[Array]:
    """Convert a 1D state vector or 2D batch of states into a list of 1D f64 vectors."""
    arr = as_f64(z)
    if arr.ndim == 1:
        return [arr]
    if arr.ndim == 2:
        return [arr[i] for i in range(arr.shape[0])]
    raise ValueError(f"Expected 1D state or 2D batch of states, got shape {arr.shape}.")


def audit_system(
    system: Any,
    z: ArrayLike,
    params: Any = None,
    *,
    u_ext: Any = None,
    tolerances: AuditTolerances | None = None,
    require_jacobi: bool = True,
    check_noise_fdt: bool = True,
    exact_max_dim: int = 32,
    num_probes: int = 16,
    seed: int = 0,
) -> AuditReport:
    """Independently audit a GenericSystem, GeneralizedGenericSystem, or PortGenericSystem.

    Verifies at every supplied state ``z`` (1D vector or 2D batch ``(K, N)``):
    - Strict IEEE-754 ``float64`` precision and finiteness.
    - Independent autodiff verification of ``grad_energy``, ``grad_entropy``, and ``grad_casimirs``.
    - Poisson operator skew-symmetry ``L^T = -L``, degeneracy ``L grad_S = 0``,
      Casimir annihilation ``L grad_C = 0``, and Jacobi identity (with honest ADR-003 flag check).
    - Onsager operator symmetry ``M^T = M``, PSD ``lambda_min(M) >= -tol``,
      degeneracy ``M grad_E = 0``, Casimir annihilation ``M grad_C = 0``,
      and stochastic noise factorization ``B B^T = M`` with pathwise ``grad_E^T B = 0``
      (when ``noise_dim > 0``).
    - For ``GeneralizedGenericSystem``: zero-origin, non-negativity, AD consistency,
      convexity (PSD Hessian / monotonicity), First-Law orthogonality, and Second-Law
      entropy production of ``Psi*(z, xi)``.
    - For ``PortGenericSystem`` with ``u_ext``: exact First-Law power and Second-Law
      entropy-flux identities of the port operator.
    """
    enable_float64()
    tols = tolerances if tolerances is not None else AuditTolerances()
    assert_float64(z, name="z")
    assert_float64(params, name="params")
    if u_ext is not None:
        assert_float64(u_ext, name="u_ext")

    states = _normalize_states(z)
    dim = int(states[0].shape[0])

    is_port = hasattr(system, "base") and hasattr(system, "port_operator_fn")
    base_sys = system.base if is_port else system
    potentials: _PotentialsLike = base_sys.potentials
    poisson: _PoissonLike = base_sys.poisson
    is_generalized = hasattr(base_sys, "dissipation_potential_fn") and not hasattr(
        base_sys, "onsager"
    )
    onsager: _OnsagerLike | None = None if is_generalized else base_sys.onsager

    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    messages: list[str] = []

    all_f64 = True
    all_finite = True

    max_grad_err = 0.0
    max_skew_err = 0.0
    max_skew_rel_err = 0.0
    max_l_mv_dense_err = 0.0
    max_l_degen = 0.0
    max_l_degen_rel = 0.0
    max_l_energy_quad = 0.0
    max_l_energy_quad_rel = 0.0
    max_l_casimir = 0.0
    max_l_casimir_rel = 0.0
    max_jacobi_abs = 0.0
    max_jacobi_rel = 0.0
    jacobi_all_satisfied = True
    jacobi_all_honest = True
    jacobi_all_passed = True
    jacobi_mode: Literal["exact", "randomized_probes"] = (
        "exact" if dim <= exact_max_dim else "randomized_probes"
    )
    declared_canonical = bool(getattr(poisson, "is_canonical_jacobi", True))

    # Onsager metrics
    max_m_sym_err = 0.0
    max_m_mv_dense_err = 0.0
    min_m_eig = float("inf")
    max_m_abs_eig = 0.0
    max_m_degen = 0.0
    max_m_degen_rel = 0.0
    min_entropy_prod = float("inf")
    max_m_casimir = 0.0
    max_m_casimir_rel = 0.0
    max_noise_fdt_err = 0.0
    max_noise_fdt_rel = 0.0
    max_noise_e_orth = 0.0
    max_noise_e_orth_rel = 0.0
    max_noise_c_orth = 0.0
    max_noise_c_orth_rel = 0.0
    has_noise = False
    noise_dim = 0

    # Generalized dissipation metrics
    max_psi0_abs = 0.0
    max_dpsi0_abs = 0.0
    max_dpsi_ad_err = 0.0
    min_psi_val = float("inf")
    min_psi_hess_eig = float("inf")
    max_psi_hess_abs_eig = 0.0
    max_psi_energy_orth = 0.0
    max_psi_energy_orth_rel = 0.0
    min_psi_entropy_prod = float("inf")

    # Port metrics
    max_port_power_err = 0.0
    max_port_entropy_err = 0.0
    has_casimirs = len(getattr(potentials, "casimir_fns", ())) > 0

    def grad_s_fn(zz: Array) -> Array:
        return potentials.grad_entropy(zz, params)

    for idx, z_i in enumerate(states):
        # 1. Potential & independent AD gradient checks
        e_val = potentials.energy(z_i, params)
        s_val = potentials.entropy(z_i, params)
        g_e = potentials.grad_energy(z_i, params)
        g_s = potentials.grad_entropy(z_i, params)

        g_e_ad = jax.grad(lambda zz: potentials.energy(zz, params))(z_i)
        g_s_ad = jax.grad(lambda zz: potentials.entropy(zz, params))(z_i)

        for item in (e_val, s_val, g_e, g_s, g_e_ad, g_s_ad):
            all_f64 = all_f64 and _is_f64_array(item)
            all_finite = all_finite and _is_all_finite(item)

        e_scale = max(1.0, float(jnp.max(jnp.abs(g_e_ad)))) if dim > 0 else 1.0
        s_scale = max(1.0, float(jnp.max(jnp.abs(g_s_ad)))) if dim > 0 else 1.0
        max_grad_err = max(
            max_grad_err,
            float(jnp.max(jnp.abs(g_e - g_e_ad))) / e_scale,
            float(jnp.max(jnp.abs(g_s - g_s_ad))) / s_scale,
        )

        cas_grads: tuple[Array, ...] = ()
        if has_casimirs:
            cas_vals = potentials.casimirs(z_i, params)
            cas_grads = potentials.grad_casimirs(z_i, params)
            for c_idx, (c_val, c_g) in enumerate(zip(cas_vals, cas_grads, strict=True)):
                all_f64 = all_f64 and _is_f64_array(c_val) and _is_f64_array(c_g)
                all_finite = all_finite and _is_all_finite(c_val) and _is_all_finite(c_g)
                c_fn = potentials.casimir_fns[c_idx]
                c_g_ad = jax.grad(lambda zz, fn=c_fn: fn(zz, params))(z_i)
                c_scale = max(1.0, float(jnp.max(jnp.abs(c_g_ad)))) if dim > 0 else 1.0
                max_grad_err = max(
                    max_grad_err,
                    float(jnp.max(jnp.abs(c_g - c_g_ad))) / c_scale,
                )

        # 2. Poisson operator checks
        key = jax.random.PRNGKey(seed + 1009 * idx)
        l_op_scale = 1.0
        if dim <= exact_max_dim:
            l_mat = poisson.dense(z_i, params=params, grad_s=g_s)
            all_f64 = all_f64 and _is_f64_array(l_mat)
            all_finite = all_finite and _is_all_finite(l_mat)

            l_norm = max(1.0, float(jnp.max(jnp.abs(l_mat)))) if dim > 0 else 1.0
            l_op_scale = l_norm
            skew_raw = float(jnp.max(jnp.abs(l_mat + l_mat.T))) if dim > 0 else 0.0
            max_skew_err = max(max_skew_err, skew_raw)
            max_skew_rel_err = max(max_skew_rel_err, skew_raw / l_norm)

            probe_v = jax.random.normal(key, shape=(dim,), dtype=jnp.float64)
            mv_v = poisson.mv(z_i, probe_v, params=params, grad_s=g_s)
            all_f64 = all_f64 and _is_f64_array(mv_v)
            all_finite = all_finite and _is_all_finite(mv_v)
            mv_err = float(jnp.max(jnp.abs(mv_v - l_mat @ probe_v))) if dim > 0 else 0.0
            max_l_mv_dense_err = max(
                max_l_mv_dense_err,
                mv_err / max(1.0, l_norm * float(jnp.linalg.norm(probe_v))),
            )
        else:
            k1, k2 = jax.random.split(key)
            us = jax.random.normal(k1, shape=(num_probes, dim), dtype=jnp.float64)
            vs = jax.random.normal(k2, shape=(num_probes, dim), dtype=jnp.float64)
            us = us / jnp.maximum(jnp.linalg.norm(us, axis=-1, keepdims=True), 1e-30)
            vs = vs / jnp.maximum(jnp.linalg.norm(vs, axis=-1, keepdims=True), 1e-30)
            for p in range(num_probes):
                lv = poisson.mv(z_i, vs[p], params=params, grad_s=g_s)
                lu = poisson.mv(z_i, us[p], params=params, grad_s=g_s)
                all_f64 = all_f64 and _is_f64_array(lv) and _is_f64_array(lu)
                all_finite = all_finite and _is_all_finite(lv) and _is_all_finite(lu)
                err = abs(float(jnp.dot(us[p], lv) + jnp.dot(vs[p], lu)))
                scale = max(1.0, float(jnp.linalg.norm(lv)), float(jnp.linalg.norm(lu)))
                l_op_scale = max(l_op_scale, scale)
                max_skew_err = max(max_skew_err, err)
                max_skew_rel_err = max(max_skew_rel_err, err / scale)

        l_gs = poisson.mv(z_i, g_s, params=params, grad_s=g_s)
        l_ge = poisson.mv(z_i, g_e, params=params, grad_s=g_s)
        all_f64 = all_f64 and _is_f64_array(l_gs) and _is_f64_array(l_ge)
        all_finite = all_finite and _is_all_finite(l_gs) and _is_all_finite(l_ge)
        ge_inf = max(1.0, float(jnp.max(jnp.abs(g_e)))) if dim > 0 else 1.0
        gs_inf = max(1.0, float(jnp.max(jnp.abs(g_s)))) if dim > 0 else 1.0
        l_degen_raw = float(jnp.max(jnp.abs(l_gs))) if dim > 0 else 0.0
        max_l_degen = max(max_l_degen, l_degen_raw)
        max_l_degen_rel = max(max_l_degen_rel, l_degen_raw / (l_op_scale * gs_inf))
        l_eq_raw = abs(float(jnp.dot(g_e, l_ge)))
        max_l_energy_quad = max(max_l_energy_quad, l_eq_raw)
        max_l_energy_quad_rel = max(
            max_l_energy_quad_rel, l_eq_raw / (l_op_scale * ge_inf * ge_inf)
        )

        for c_g in cas_grads:
            l_cg = poisson.mv(z_i, c_g, params=params, grad_s=g_s)
            cg_inf = max(1.0, float(jnp.max(jnp.abs(c_g)))) if dim > 0 else 1.0
            l_c_raw = float(jnp.max(jnp.abs(l_cg))) if dim > 0 else 0.0
            max_l_casimir = max(max_l_casimir, l_c_raw)
            max_l_casimir_rel = max(max_l_casimir_rel, l_c_raw / (l_op_scale * cg_inf))

        jac_res = check_jacobi_identity(
            poisson,
            z_i,
            params=params,
            grad_s_fn=grad_s_fn,
            tol=tols.jacobi,
            require_jacobi=require_jacobi,
            exact_max_dim=exact_max_dim,
            num_probes=num_probes,
            seed=seed + 17 * idx,
        )
        max_jacobi_abs = max(max_jacobi_abs, jac_res.max_abs_residual)
        max_jacobi_rel = max(max_jacobi_rel, jac_res.relative_residual)
        jacobi_all_satisfied = jacobi_all_satisfied and jac_res.jacobi_satisfied
        jacobi_all_honest = jacobi_all_honest and jac_res.label_honest
        jacobi_all_passed = jacobi_all_passed and jac_res.passed
        jacobi_mode = jac_res.mode

        # 3. Onsager OR Generalized Dissipation checks
        if onsager is not None:
            m_ge = onsager.mv(z_i, g_e, params=params, grad_e=g_e)
            m_gs = onsager.mv(z_i, g_s, params=params, grad_e=g_e)
            all_f64 = all_f64 and _is_f64_array(m_ge) and _is_f64_array(m_gs)
            all_finite = all_finite and _is_all_finite(m_ge) and _is_all_finite(m_gs)

            min_entropy_prod = min(min_entropy_prod, float(jnp.dot(g_s, m_gs)))

            m_mat: Array | None = None
            m_op_scale = 1.0
            if dim <= exact_max_dim:
                m_mat = onsager.dense(z_i, params=params, grad_e=g_e)
                all_f64 = all_f64 and _is_f64_array(m_mat)
                all_finite = all_finite and _is_all_finite(m_mat)

                m_norm = max(1.0, float(jnp.max(jnp.abs(m_mat)))) if dim > 0 else 1.0
                m_op_scale = m_norm
                sym_raw = float(jnp.max(jnp.abs(m_mat - m_mat.T))) if dim > 0 else 0.0
                max_m_sym_err = max(max_m_sym_err, sym_raw / m_norm)

                m_sym = 0.5 * (m_mat + m_mat.T)
                eigs = jnp.linalg.eigvalsh(m_sym)
                min_m_eig = min(min_m_eig, float(jnp.min(eigs)))
                max_m_abs_eig = max(max_m_abs_eig, float(jnp.max(jnp.abs(eigs))))

                k_mv = jax.random.PRNGKey(seed + 2027 * idx + 1)
                probe_v = jax.random.normal(k_mv, shape=(dim,), dtype=jnp.float64)
                mv_v = onsager.mv(z_i, probe_v, params=params, grad_e=g_e)
                mv_err = float(jnp.max(jnp.abs(mv_v - m_mat @ probe_v))) if dim > 0 else 0.0
                max_m_mv_dense_err = max(
                    max_m_mv_dense_err,
                    mv_err / max(1.0, m_norm * float(jnp.linalg.norm(probe_v))),
                )
            else:
                k1, k2 = jax.random.split(jax.random.PRNGKey(seed + 2027 * idx + 2))
                us = jax.random.normal(k1, shape=(num_probes, dim), dtype=jnp.float64)
                vs = jax.random.normal(k2, shape=(num_probes, dim), dtype=jnp.float64)
                us = us / jnp.maximum(jnp.linalg.norm(us, axis=-1, keepdims=True), 1e-30)
                vs = vs / jnp.maximum(jnp.linalg.norm(vs, axis=-1, keepdims=True), 1e-30)
                for p in range(num_probes):
                    mv_u = onsager.mv(z_i, us[p], params=params, grad_e=g_e)
                    mv_v = onsager.mv(z_i, vs[p], params=params, grad_e=g_e)
                    sym_diff = abs(float(jnp.dot(us[p], mv_v) - jnp.dot(vs[p], mv_u)))
                    scale = max(1.0, float(jnp.linalg.norm(mv_u)), float(jnp.linalg.norm(mv_v)))
                    m_op_scale = max(m_op_scale, scale)
                    max_m_sym_err = max(max_m_sym_err, sym_diff / scale)
                    rayleigh = float(jnp.dot(us[p], mv_u))
                    min_m_eig = min(min_m_eig, rayleigh)
                    max_m_abs_eig = max(max_m_abs_eig, abs(rayleigh))

            m_degen_raw = float(jnp.max(jnp.abs(m_ge))) if dim > 0 else 0.0
            max_m_degen = max(max_m_degen, m_degen_raw)
            max_m_degen_rel = max(max_m_degen_rel, m_degen_raw / (m_op_scale * ge_inf))

            for c_g in cas_grads:
                m_cg = onsager.mv(z_i, c_g, params=params, grad_e=g_e)
                cg_inf = max(1.0, float(jnp.max(jnp.abs(c_g)))) if dim > 0 else 1.0
                m_c_raw = float(jnp.max(jnp.abs(m_cg))) if dim > 0 else 0.0
                max_m_casimir = max(max_m_casimir, m_c_raw)
                max_m_casimir_rel = max(max_m_casimir_rel, m_c_raw / (m_op_scale * cg_inf))

            # Stochastic noise factorization check: B @ B.T == M and grad_E^T B == 0
            noise_dim = int(getattr(onsager, "noise_dim", 0))
            if check_noise_fdt and noise_dim > 0:
                has_noise = True
                if dim <= exact_max_dim and noise_dim <= 256 and m_mat is not None:
                    b_mat = jax.jacfwd(
                        lambda dw, zz=z_i, ge=g_e: onsager.noise_mv(
                            zz, dw, params=params, grad_e=ge
                        )
                    )(jnp.zeros((noise_dim,), dtype=jnp.float64))
                    all_f64 = all_f64 and _is_f64_array(b_mat)
                    all_finite = all_finite and _is_all_finite(b_mat)
                    bbt = b_mat @ b_mat.T
                    fdt_err = float(jnp.max(jnp.abs(bbt - m_mat)))
                    m_scale = max(1.0, float(jnp.max(jnp.abs(m_mat))))
                    b_scale = max(1.0, float(jnp.max(jnp.abs(b_mat))))
                    max_noise_fdt_err = max(max_noise_fdt_err, fdt_err)
                    max_noise_fdt_rel = max(max_noise_fdt_rel, fdt_err / m_scale)
                    ne_raw = float(jnp.max(jnp.abs(g_e @ b_mat)))
                    max_noise_e_orth = max(max_noise_e_orth, ne_raw)
                    max_noise_e_orth_rel = max(
                        max_noise_e_orth_rel, ne_raw / (b_scale * ge_inf)
                    )
                    for c_g in cas_grads:
                        cg_inf = max(1.0, float(jnp.max(jnp.abs(c_g)))) if dim > 0 else 1.0
                        nc_raw = float(jnp.max(jnp.abs(c_g @ b_mat)))
                        max_noise_c_orth = max(max_noise_c_orth, nc_raw)
                        max_noise_c_orth_rel = max(
                            max_noise_c_orth_rel, nc_raw / (b_scale * cg_inf)
                        )
                else:
                    # Matrix-free FDT check via VJP: B (B^T v) == M v
                    k_fdt = jax.random.PRNGKey(seed + 3037 * idx)
                    vs = jax.random.normal(k_fdt, shape=(num_probes, dim), dtype=jnp.float64)
                    vs = vs / jnp.maximum(jnp.linalg.norm(vs, axis=-1, keepdims=True), 1e-30)
                    zero_dw = jnp.zeros((noise_dim,), dtype=jnp.float64)
                    _, vjp_b = jax.vjp(
                        lambda dw, zz=z_i, ge=g_e: onsager.noise_mv(
                            zz, dw, params=params, grad_e=ge
                        ),
                        zero_dw,
                    )
                    for p in range(num_probes):
                        (bt_v,) = vjp_b(vs[p])
                        bbt_v = onsager.noise_mv(z_i, bt_v, params=params, grad_e=g_e)
                        m_v = onsager.mv(z_i, vs[p], params=params, grad_e=g_e)
                        err = float(jnp.max(jnp.abs(bbt_v - m_v)))
                        scale = max(1.0, float(jnp.max(jnp.abs(m_v))))
                        max_noise_fdt_err = max(max_noise_fdt_err, err)
                        max_noise_fdt_rel = max(max_noise_fdt_rel, err / scale)

                    k_dw = jax.random.PRNGKey(seed + 4049 * idx)
                    dws = jax.random.normal(
                        k_dw, shape=(num_probes, noise_dim), dtype=jnp.float64
                    )
                    b_scale = max(1.0, m_op_scale**0.5)
                    for p in range(num_probes):
                        b_dw = onsager.noise_mv(z_i, dws[p], params=params, grad_e=g_e)
                        dw_norm = max(1.0, float(jnp.linalg.norm(dws[p])))
                        ne_raw = abs(float(jnp.dot(g_e, b_dw))) / dw_norm
                        max_noise_e_orth = max(max_noise_e_orth, ne_raw)
                        max_noise_e_orth_rel = max(
                            max_noise_e_orth_rel, ne_raw / (b_scale * ge_inf)
                        )
                        for c_g in cas_grads:
                            cg_inf = max(1.0, float(jnp.max(jnp.abs(c_g)))) if dim > 0 else 1.0
                            nc_raw = abs(float(jnp.dot(c_g, b_dw))) / dw_norm
                            max_noise_c_orth = max(max_noise_c_orth, nc_raw)
                            max_noise_c_orth_rel = max(
                                max_noise_c_orth_rel, nc_raw / (b_scale * cg_inf)
                            )
        else:
            # GeneralizedGenericSystem: convex dissipation potential Psi*(z, xi)
            psi_fn = base_sys.dissipation_potential_fn
            grad_xi_fn = base_sys.grad_xi_dissipation
            zero_xi = jnp.zeros_like(z_i)

            psi_0 = psi_fn(z_i, zero_xi, params)
            dpsi_0 = grad_xi_fn(z_i, zero_xi, params)
            psi_gs = psi_fn(z_i, g_s, params)
            dpsi_gs = grad_xi_fn(z_i, g_s, params)
            dpsi_gs_ad = jax.grad(lambda xi, fn=psi_fn, zz=z_i: fn(zz, xi, params))(g_s)

            for item in (psi_0, dpsi_0, psi_gs, dpsi_gs, dpsi_gs_ad):
                all_f64 = all_f64 and _is_f64_array(item)
                all_finite = all_finite and _is_all_finite(item)

            max_psi0_abs = max(max_psi0_abs, abs(float(psi_0)))
            max_dpsi0_abs = max(max_dpsi0_abs, float(jnp.max(jnp.abs(dpsi_0))))
            dpsi_scale = max(1.0, float(jnp.max(jnp.abs(dpsi_gs_ad))))
            max_dpsi_ad_err = max(
                max_dpsi_ad_err,
                float(jnp.max(jnp.abs(dpsi_gs - dpsi_gs_ad))) / dpsi_scale,
            )
            min_psi_val = min(min_psi_val, float(psi_gs))
            psi_e_orth_raw = abs(float(jnp.dot(g_e, dpsi_gs)))
            psi_e_scale = max(
                1.0, float(jnp.linalg.norm(g_e)) * float(jnp.linalg.norm(dpsi_gs))
            )
            max_psi_energy_orth = max(max_psi_energy_orth, psi_e_orth_raw)
            max_psi_energy_orth_rel = max(
                max_psi_energy_orth_rel, psi_e_orth_raw / psi_e_scale
            )
            min_psi_entropy_prod = min(
                min_psi_entropy_prod, float(jnp.dot(g_s, dpsi_gs))
            )

            if dim <= exact_max_dim:
                hess_0 = jax.hessian(lambda xi, fn=psi_fn, zz=z_i: fn(zz, xi, params))(
                    zero_xi
                )
                hess_gs = jax.hessian(lambda xi, fn=psi_fn, zz=z_i: fn(zz, xi, params))(
                    g_s
                )
                eigs_0 = jnp.linalg.eigvalsh(0.5 * (hess_0 + hess_0.T))
                eigs_gs = jnp.linalg.eigvalsh(0.5 * (hess_gs + hess_gs.T))
                min_psi_hess_eig = min(
                    min_psi_hess_eig, float(jnp.min(eigs_0)), float(jnp.min(eigs_gs))
                )
                max_psi_hess_abs_eig = max(
                    max_psi_hess_abs_eig,
                    float(jnp.max(jnp.abs(eigs_0))),
                    float(jnp.max(jnp.abs(eigs_gs))),
                )
            else:
                # Directional monotonicity test for convexity
                k_c = jax.random.PRNGKey(seed + 5051 * idx)
                deltas = jax.random.normal(k_c, shape=(num_probes, dim), dtype=jnp.float64)
                deltas = deltas / jnp.maximum(
                    jnp.linalg.norm(deltas, axis=-1, keepdims=True), 1e-30
                )
                for p in range(num_probes):
                    xi_p = g_s + 1e-3 * deltas[p]
                    dpsi_p = grad_xi_fn(z_i, xi_p, params)
                    mono = float(jnp.dot(dpsi_p - dpsi_gs, xi_p - g_s)) / (1e-3**2)
                    min_psi_hess_eig = min(min_psi_hess_eig, mono)
                    max_psi_hess_abs_eig = max(max_psi_hess_abs_eig, abs(mono))

        # 4. Port-GENERIC power and entropy flux checks (when u_ext supplied)
        if is_port and u_ext is not None:
            port_rhs = system.port_operator_fn(z_i, u_ext, params, g_e, g_s)
            p_ext = system.port_power_fn(z_i, u_ext, params)
            phi_s = system.port_entropy_flux_fn(z_i, u_ext, params)
            for item in (port_rhs, p_ext, phi_s):
                all_f64 = all_f64 and _is_f64_array(item)
                all_finite = all_finite and _is_all_finite(item)
            p_rhs = float(jnp.dot(g_e, port_rhs))
            s_rhs = float(jnp.dot(g_s, port_rhs))
            p_ext_f = float(p_ext)
            phi_s_f = float(phi_s)
            max_port_power_err = max(
                max_port_power_err, abs(p_rhs - p_ext_f) / max(1.0, abs(p_ext_f))
            )
            max_port_entropy_err = max(
                max_port_entropy_err, abs(s_rhs - phi_s_f) / max(1.0, abs(phi_s_f))
            )

    # Assemble checks & metrics
    checks["float64"] = all_f64
    checks["finite"] = all_finite
    checks["grad_consistency"] = max_grad_err <= tols.grad_consistency
    checks["poisson_skew_symmetry"] = max_skew_rel_err <= tols.skew
    if dim <= exact_max_dim:
        checks["poisson_mv_dense_consistency"] = (
            max_l_mv_dense_err <= tols.mv_dense_consistency
        )
    checks["poisson_degeneracy"] = max_l_degen_rel <= tols.degeneracy
    checks["poisson_energy_invariance"] = max_l_energy_quad_rel <= tols.degeneracy
    checks["jacobi_identity"] = jacobi_all_passed
    checks["jacobi_label_honest"] = jacobi_all_honest

    metrics["grad_consistency_err"] = max_grad_err
    metrics["poisson_skew_abs"] = max_skew_err
    metrics["poisson_skew_rel"] = max_skew_rel_err
    if dim <= exact_max_dim:
        metrics["poisson_mv_dense_err"] = max_l_mv_dense_err
    metrics["poisson_degeneracy_inf"] = max_l_degen
    metrics["poisson_degeneracy_rel"] = max_l_degen_rel
    metrics["poisson_energy_quad_abs"] = max_l_energy_quad
    metrics["jacobi_max_abs"] = max_jacobi_abs
    metrics["jacobi_relative"] = max_jacobi_rel

    if not jacobi_all_honest:
        messages.append(
            f"Operator declares is_canonical_jacobi=True but violates Jacobi identity "
            f"(max_abs={max_jacobi_abs:.3e}, rel={max_jacobi_rel:.3e} > tol={tols.jacobi:.3e})."
        )
    elif not jacobi_all_satisfied:
        if require_jacobi:
            messages.append(
                f"Jacobi identity violated (max_abs={max_jacobi_abs:.3e}, "
                f"rel={max_jacobi_rel:.3e} > tol={tols.jacobi:.3e})."
            )
        else:
            messages.append(
                f"Quasi-Poisson operator (is_canonical_jacobi=False): "
                f"Jacobi residual max_abs={max_jacobi_abs:.3e}, rel={max_jacobi_rel:.3e}."
            )

    if has_casimirs:
        checks["poisson_casimir_annihilation"] = max_l_casimir_rel <= tols.casimir
        metrics["poisson_casimir_inf"] = max_l_casimir
        metrics["poisson_casimir_rel"] = max_l_casimir_rel

    if onsager is not None:
        psd_scale = max(1.0, max_m_abs_eig)
        checks["onsager_symmetry"] = max_m_sym_err <= tols.symmetry
        if dim <= exact_max_dim:
            checks["onsager_mv_dense_consistency"] = (
                max_m_mv_dense_err <= tols.mv_dense_consistency
            )
            metrics["onsager_mv_dense_err"] = max_m_mv_dense_err
        checks["onsager_psd"] = min_m_eig >= -tols.psd * psd_scale
        checks["onsager_degeneracy"] = max_m_degen_rel <= tols.degeneracy
        checks["entropy_production_nonneg"] = min_entropy_prod >= -tols.psd * psd_scale

        metrics["onsager_symmetry_rel"] = max_m_sym_err
        metrics["onsager_min_eigenvalue"] = min_m_eig
        metrics["onsager_degeneracy_inf"] = max_m_degen
        metrics["onsager_degeneracy_rel"] = max_m_degen_rel
        metrics["entropy_production_min"] = min_entropy_prod

        if has_casimirs:
            checks["onsager_casimir_annihilation"] = max_m_casimir_rel <= tols.casimir
            metrics["onsager_casimir_inf"] = max_m_casimir
            metrics["onsager_casimir_rel"] = max_m_casimir_rel

        if has_noise:
            checks["noise_fdt_factorization"] = max_noise_fdt_rel <= tols.noise_fdt
            checks["noise_energy_orthogonality"] = max_noise_e_orth_rel <= tols.degeneracy
            metrics["noise_fdt_abs"] = max_noise_fdt_err
            metrics["noise_fdt_rel"] = max_noise_fdt_rel
            metrics["noise_energy_orth_inf"] = max_noise_e_orth
            metrics["noise_energy_orth_rel"] = max_noise_e_orth_rel
            if has_casimirs:
                checks["noise_casimir_orthogonality"] = (
                    max_noise_c_orth_rel <= tols.casimir
                )
                metrics["noise_casimir_orth_inf"] = max_noise_c_orth
                metrics["noise_casimir_orth_rel"] = max_noise_c_orth_rel
    else:
        psi_hess_scale = max(1.0, max_psi_hess_abs_eig)
        checks["dissipation_zero_at_origin"] = (
            max_psi0_abs <= tols.degeneracy and max_dpsi0_abs <= tols.degeneracy
        )
        checks["dissipation_ad_consistency"] = max_dpsi_ad_err <= tols.grad_consistency
        checks["dissipation_nonneg"] = min_psi_val >= -tols.psd * psi_hess_scale
        checks["dissipation_convex"] = (
            min_psi_hess_eig >= -tols.dissipation_convexity * psi_hess_scale
        )
        checks["dissipation_energy_orthogonality"] = (
            max_psi_energy_orth_rel <= tols.degeneracy
        )
        checks["entropy_production_nonneg"] = (
            min_psi_entropy_prod >= -tols.psd * psi_hess_scale
        )

        metrics["dissipation_psi0_abs"] = max_psi0_abs
        metrics["dissipation_dpsi0_inf"] = max_dpsi0_abs
        metrics["dissipation_ad_err"] = max_dpsi_ad_err
        metrics["dissipation_min_val"] = min_psi_val
        metrics["dissipation_min_hess_eig"] = min_psi_hess_eig
        metrics["dissipation_energy_orth_abs"] = max_psi_energy_orth
        metrics["dissipation_energy_orth_rel"] = max_psi_energy_orth_rel
        metrics["entropy_production_min"] = min_psi_entropy_prod

    if is_port and u_ext is not None:
        checks["port_power_identity"] = max_port_power_err <= tols.port_balance
        checks["port_entropy_flux_identity"] = max_port_entropy_err <= tols.port_balance
        metrics["port_power_identity_err"] = max_port_power_err
        metrics["port_entropy_flux_identity_err"] = max_port_entropy_err

    for gate_name, ok in checks.items():
        if not ok and gate_name not in ("jacobi_identity", "jacobi_label_honest"):
            messages.append(f"Gate '{gate_name}' failed.")

    passed = all(checks.values())
    return AuditReport(
        passed=passed,
        kind="system",
        checks=checks,
        metrics=metrics,
        tolerances=tols.to_dict(),
        messages=tuple(messages),
        metadata={
            "state_dim": dim,
            "num_states_audited": len(states),
            "is_port_system": is_port,
            "is_generalized": is_generalized,
            "declared_canonical_jacobi": declared_canonical,
            "jacobi_satisfied": jacobi_all_satisfied,
            "jacobi_mode": jacobi_mode,
            "has_casimirs": has_casimirs,
            "noise_dim": noise_dim,
        },
    )


def audit_trajectory(
    system: Any,
    trajectory: Any,
    params: Any = None,
    *,
    tolerances: AuditTolerances | None = None,
    is_open: bool | None = None,
    check_positivity: bool = True,
    check_newton: bool = True,
    check_ledger: bool = True,
) -> AuditReport:
    """Independently audit a trajectory rollout without trusting its ledger blindly.

    Recomputes ``E(z_n)``, ``S(z_n)``, and Casimirs ``C_k(z_n)`` directly from
    ``system.potentials`` at every trajectory state ``z_n``, cross-checks any
    recorded ledger against the recomputed values, and enforces the hard
    quantitative First-Law, Second-Law, Casimir, positivity, and Newton residual
    bounds from ``docs/context/MATH_SPEC.md``.
    """
    enable_float64()
    tols = tolerances if tolerances is not None else AuditTolerances()
    assert_float64(params, name="params")

    ts = as_f64(trajectory.ts)
    zs = as_f64(trajectory.zs)
    assert_float64(trajectory.ts, name="trajectory.ts")
    assert_float64(trajectory.zs, name="trajectory.zs")

    if ts.ndim != 1:
        raise ValueError(f"Expected 1D trajectory.ts, got shape {ts.shape}.")
    if zs.ndim != 2:
        raise ValueError(f"Expected 2D trajectory.zs of shape (T, N), got {zs.shape}.")
    if zs.shape[0] != ts.shape[0]:
        raise ValueError(
            f"Length mismatch: len(ts)={ts.shape[0]} vs zs.shape[0]={zs.shape[0]}."
        )
    if ts.shape[0] < 2:
        raise ValueError("Trajectory must contain at least 2 time points (1 step).")

    n_points = int(ts.shape[0])
    n_steps = n_points - 1
    dts = jnp.diff(ts)

    is_port = hasattr(system, "base") and hasattr(system, "port_operator_fn")
    base_sys = system.base if is_port else system
    potentials: _PotentialsLike = base_sys.potentials
    state_space = getattr(base_sys, "state_space", None)
    ledger = getattr(trajectory, "ledger", None)

    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {}
    messages: list[str] = []

    all_f64 = _is_f64_array(trajectory.ts) and _is_f64_array(trajectory.zs)
    all_finite = _is_all_finite(ts) and _is_all_finite(zs)

    if ledger is not None:
        for attr in (
            "energy",
            "entropy",
            "delta_e",
            "delta_s",
            "sigma_int",
            "port_power",
            "port_entropy_flux",
            "casimir_drift",
            "newton_residual",
        ):
            val = getattr(ledger, attr, None)
            if val is not None:
                all_f64 = all_f64 and _is_f64_array(val)
                all_finite = all_finite and _is_all_finite(val)

    # Independently recompute energies, entropies, and Casimirs along zs
    energies = jax.vmap(lambda zz: potentials.energy(zz, params))(zs)
    entropies = jax.vmap(lambda zz: potentials.entropy(zz, params))(zs)
    all_f64 = all_f64 and _is_f64_array(energies) and _is_f64_array(entropies)
    all_finite = all_finite and _is_all_finite(energies) and _is_all_finite(entropies)

    delta_e_true = jnp.diff(energies)
    delta_s_true = jnp.diff(entropies)
    e0_scale = max(1.0, abs(float(energies[0])))

    # Determine whether trajectory has active external ports
    port_power: Array | None = getattr(ledger, "port_power", None) if ledger is not None else None
    port_s_flux: Array | None = (
        getattr(ledger, "port_entropy_flux", None) if ledger is not None else None
    )
    if is_open is None:
        has_nonzero_port = False
        if port_power is not None and float(jnp.max(jnp.abs(as_f64(port_power)))) > 0.0:
            has_nonzero_port = True
        if port_s_flux is not None and float(jnp.max(jnp.abs(as_f64(port_s_flux)))) > 0.0:
            has_nonzero_port = True
        open_mode = is_port or has_nonzero_port
    else:
        open_mode = is_open

    # 1. First Law: Energy conservation (closed) or port energy balance (open)
    if not open_mode:
        cumulative_drift_abs = float(jnp.max(jnp.abs(energies - energies[0])))
        cumulative_drift_rel = cumulative_drift_abs / e0_scale
        step_drift_abs = float(jnp.max(jnp.abs(delta_e_true)))
        step_drift_rel = step_drift_abs / e0_scale

        checks["energy_conservation"] = cumulative_drift_rel <= tols.energy_balance
        metrics["energy_drift_max_abs"] = cumulative_drift_abs
        metrics["energy_drift_max_rel"] = cumulative_drift_rel
        metrics["energy_step_max_abs"] = step_drift_abs
        metrics["energy_step_max_rel"] = step_drift_rel
    else:
        if port_power is None:
            messages.append("Open trajectory audit requires ledger.port_power.")
            checks["port_energy_balance"] = False
            metrics["port_energy_balance_max_abs"] = float("inf")
            metrics["port_energy_balance_max_rel"] = float("inf")
        else:
            p_arr = as_f64(port_power)
            energy_residual = jnp.abs(delta_e_true - dts * p_arr)
            step_scale = jnp.maximum(1.0, jnp.maximum(abs(float(energies[0])), jnp.abs(dts * p_arr)))
            max_bal_abs = float(jnp.max(energy_residual))
            max_bal_rel = float(jnp.max(energy_residual / step_scale))
            checks["port_energy_balance"] = max_bal_rel <= tols.energy_balance
            metrics["port_energy_balance_max_abs"] = max_bal_abs
            metrics["port_energy_balance_max_rel"] = max_bal_rel

    # 2. Second Law: Entropy monotonicity (closed) or non-negative internal entropy production (open)
    s_scale = max(1.0, float(jnp.max(jnp.abs(entropies))))
    if not open_mode:
        min_ds = float(jnp.min(delta_s_true))
        min_ds_rel = min_ds / s_scale
        total_ds = float(entropies[-1] - entropies[0])
        checks["entropy_monotonicity"] = min_ds_rel >= -tols.entropy_production
        metrics["delta_s_min"] = min_ds
        metrics["delta_s_min_rel"] = min_ds_rel
        metrics["delta_s_total"] = total_ds
    else:
        if port_s_flux is None:
            messages.append("Open trajectory audit requires ledger.port_entropy_flux.")
            checks["internal_entropy_production"] = False
            metrics["sigma_int_min"] = float("-inf")
        else:
            phi_arr = as_f64(port_s_flux)
            sigma_step = delta_s_true - dts * phi_arr
            min_sigma_step = float(jnp.min(sigma_step))
            step_s_scale = max(s_scale, float(jnp.max(jnp.abs(dts * phi_arr))))
            # Check both step-integrated and rate forms so dt < 1 or dt > 1 cannot hide violations
            sigma_rate = sigma_step / jnp.maximum(dts, 1e-30)
            min_sigma_rate = float(jnp.min(sigma_rate))
            rate_s_scale = max(
                s_scale / max(1e-30, float(jnp.min(dts))),
                float(jnp.max(jnp.abs(phi_arr))),
            )
            checks["internal_entropy_production"] = (
                (min_sigma_step / step_s_scale) >= -tols.entropy_production
                and (min_sigma_rate / rate_s_scale) >= -tols.entropy_production
            )
            metrics["sigma_int_step_min"] = min_sigma_step
            metrics["sigma_int_rate_min"] = min_sigma_rate

    # 3. Casimir conservation (independently recomputed)
    casimir_fns: Sequence[Any] = getattr(potentials, "casimir_fns", ())
    if len(casimir_fns) > 0:
        max_c_abs = 0.0
        max_c_rel = 0.0
        for c_fn in casimir_fns:
            c_traj = jax.vmap(lambda zz, fn=c_fn: fn(zz, params))(zs)
            all_f64 = all_f64 and _is_f64_array(c_traj)
            all_finite = all_finite and _is_all_finite(c_traj)
            c0_scale = max(1.0, abs(float(c_traj[0])))
            c_abs = float(jnp.max(jnp.abs(c_traj - c_traj[0])))
            max_c_abs = max(max_c_abs, c_abs)
            max_c_rel = max(max_c_rel, c_abs / c0_scale)
        checks["casimir_conservation"] = max_c_rel <= tols.trajectory_casimir
        metrics["casimir_drift_max_abs"] = max_c_abs
        metrics["casimir_drift_max_rel"] = max_c_rel

    # 4. Strict positivity invariance
    if check_positivity and state_space is not None:
        pos_mask = getattr(state_space, "positive_mask", None)
        if pos_mask is not None:
            mask_arr = jnp.asarray(pos_mask, dtype=jnp.bool_)
            if bool(jnp.any(mask_arr)):
                pos_vals = zs[:, mask_arr]
                min_pos = float(jnp.min(pos_vals))
                checks["positivity"] = bool(jnp.isfinite(min_pos) and min_pos > 0.0)
                metrics["min_positive_component"] = min_pos

    # 5. Independent ledger consistency cross-check (detects forged/stale ledgers)
    if check_ledger and ledger is not None:
        max_ledger_err = 0.0
        if hasattr(ledger, "delta_e") and ledger.delta_e is not None:
            le_de = as_f64(ledger.delta_e)
            if le_de.shape != (n_steps,):
                messages.append(
                    f"ledger.delta_e shape {le_de.shape} != expected ({n_steps},)."
                )
                max_ledger_err = float("inf")
            else:
                max_ledger_err = max(
                    max_ledger_err,
                    float(jnp.max(jnp.abs(le_de - delta_e_true))) / e0_scale,
                )
        if hasattr(ledger, "delta_s") and ledger.delta_s is not None:
            le_ds = as_f64(ledger.delta_s)
            s_scale = max(1.0, float(jnp.max(jnp.abs(entropies))))
            if le_ds.shape != (n_steps,):
                messages.append(
                    f"ledger.delta_s shape {le_ds.shape} != expected ({n_steps},)."
                )
                max_ledger_err = float("inf")
            else:
                max_ledger_err = max(
                    max_ledger_err,
                    float(jnp.max(jnp.abs(le_ds - delta_s_true))) / s_scale,
                )
        checks["ledger_consistency"] = max_ledger_err <= tols.ledger_consistency
        metrics["ledger_consistency_err"] = max_ledger_err

    # 6. Newton residual check
    if check_newton and ledger is not None and getattr(ledger, "newton_residual", None) is not None:
        nr = as_f64(ledger.newton_residual)
        max_nr = float(jnp.max(jnp.abs(nr)))
        checks["newton_convergence"] = max_nr <= tols.newton_residual
        metrics["newton_residual_max"] = max_nr

    checks["float64"] = all_f64
    checks["finite"] = all_finite
    checks["monotone_time"] = bool(jnp.all(dts > 0.0))

    for gate_name, ok in checks.items():
        if not ok:
            messages.append(f"Trajectory gate '{gate_name}' failed.")

    passed = all(checks.values())
    return AuditReport(
        passed=passed,
        kind="trajectory",
        checks=checks,
        metrics=metrics,
        tolerances=tols.to_dict(),
        messages=tuple(messages),
        metadata={
            "n_steps": n_steps,
            "state_dim": int(zs.shape[1]),
            "t_start": float(ts[0]),
            "t_end": float(ts[-1]),
            "open_mode": open_mode,
        },
    )
