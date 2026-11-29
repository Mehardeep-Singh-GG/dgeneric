"""Statistical, Fokker--Planck, discrete structure-factor, and Jarzynski/Crooks auditors.

All statistical tests, bootstrap confidence intervals, Fourier structure factors, and
stationary Fokker--Planck PDE residuals are evaluated strictly in IEEE-754 ``float64``
with explicit PRNG seeds, sample counts, degrees of freedom, and unrounded p-values.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike
from scipy import optimize, special, stats

from dgeneric.core.operators import ZeroOnsagerOperator
from dgeneric.core.system import GeneralizedGenericSystem, GenericSystem
from dgeneric.integrators.base import AnySystem, unpack_system
from dgeneric.integrators.stochastic import (
    _row_divergence_exact,
    compute_onsager_divergence_exact,
    compute_poisson_divergence_exact,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64
from dgeneric.verify.auditor import AuditError

__all__ = [
    "BootstrapCIResult",
    "FokkerPlanckAuditResult",
    "JarzynskiCrooksResult",
    "KSAuditResult",
    "PowerLawFitResult",
    "StructureFactorResult",
    "audit_fokker_planck_residual",
    "audit_jarzynski_crooks",
    "audit_ks_equilibrium",
    "bootstrap_ci",
    "fit_power_law_ci",
    "static_structure_factor",
]


def _to_f64_numpy(x: ArrayLike, name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Validate strict float64 (rejecting float32/complex) and return a NumPy float64 array."""
    enable_float64()
    if isinstance(x, (jax.Array, np.ndarray)) or hasattr(x, "dtype"):
        assert_float64(x, name=name)
    arr = np.asarray(as_f64(x), dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Input '{name}' contains NaN or Inf.")
    return arr


@dataclass(frozen=True)
class BootstrapCIResult:
    """Reproducible percentile bootstrap confidence interval for a scalar statistic."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_samples: int
    n_bootstrap: int
    seed: int

    def contains(self, value: float) -> bool:
        """Return True if ``value`` lies within ``[ci_low, ci_high]``."""
        return bool(self.ci_low <= value <= self.ci_high)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "estimate": self.estimate,
            "se": self.se,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "confidence_level": self.confidence_level,
            "n_samples": self.n_samples,
            "n_bootstrap": self.n_bootstrap,
            "seed": self.seed,
        }


def bootstrap_ci(
    samples: ArrayLike,
    stat_fn: Callable[[np.ndarray[Any, np.dtype[np.float64]]], float],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> BootstrapCIResult:
    """Compute a reproducible float64 percentile bootstrap CI for ``stat_fn(samples)``."""
    data = _to_f64_numpy(samples, name="samples")
    if data.ndim != 1 or data.size < 2:
        raise ValueError(f"samples must be 1D with at least 2 entries, got shape {data.shape}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must lie in (0, 1), got {confidence_level!r}.")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be an integer >= 100, got {n_bootstrap!r}.")

    estimate = float(stat_fn(data))
    rng = np.random.default_rng(seed)
    n = int(data.size)
    boot_vals = np.empty((n_bootstrap,), dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_vals[b] = float(stat_fn(data[idx]))

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_vals, 0.5 * alpha))
    ci_high = float(np.quantile(boot_vals, 1.0 - 0.5 * alpha))
    se = float(np.std(boot_vals, ddof=1))
    return BootstrapCIResult(
        estimate=estimate,
        se=se,
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        n_samples=n,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


@dataclass(frozen=True)
class KSAuditResult:
    """One-sample Kolmogorov--Smirnov equilibrium distribution test result."""

    passed: bool
    ks_stat: float
    p_value: float
    alpha: float
    n_samples: int
    sample_mean: float
    sample_std: float

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` if the KS test rejected the reference CDF."""
        if not self.passed:
            raise AuditError(
                f"KS equilibrium audit FAILED: D={self.ks_stat:.6e}, p={self.p_value:.6e} "
                f"<= alpha={self.alpha:.4f} (n={self.n_samples})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "ks_stat": self.ks_stat,
            "p_value": self.p_value,
            "alpha": self.alpha,
            "n_samples": self.n_samples,
            "sample_mean": self.sample_mean,
            "sample_std": self.sample_std,
        }


def audit_ks_equilibrium(
    samples: ArrayLike,
    cdf_fn: Callable[[np.ndarray[Any, np.dtype[np.float64]]], np.ndarray[Any, np.dtype[np.float64]]],
    *,
    alpha: float = 0.05,
) -> KSAuditResult:
    """Run an exact float64 one-sample Kolmogorov--Smirnov test against ``cdf_fn``."""
    data = _to_f64_numpy(samples, name="samples")
    if data.ndim != 1 or data.size < 2:
        raise ValueError(f"samples must be 1D with >= 2 values, got shape {data.shape}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}.")

    res = stats.kstest(data, cdf_fn)
    ks_stat = float(res.statistic)
    p_val = float(res.pvalue)
    return KSAuditResult(
        passed=bool(p_val > alpha),
        ks_stat=ks_stat,
        p_value=p_val,
        alpha=alpha,
        n_samples=int(data.size),
        sample_mean=float(np.mean(data)),
        sample_std=float(np.std(data, ddof=1)),
    )


def _independent_real_fft_mask_and_var_factor(
    grid_shape: tuple[int, ...],
    *,
    exclude_zero_mode: bool,
) -> tuple[np.ndarray[Any, np.dtype[np.bool_]], np.ndarray[Any, np.dtype[np.float64]]]:
    """Identify independent FFT modes of a real field and Gaussian power variance factors.

    For a real field on an n-dimensional periodic grid:
      - Self-conjugate modes (``m == (-m) mod N``, e.g. Nyquist corners) have purely real
        Fourier coefficients, so ``|phi_hat|^2 ~ S * chi2_1`` has variance ``2 * S^2``.
      - Conjugate pairs ``(m, -m mod N)`` with ``m != -m mod N`` share identical ``|phi_hat|^2``
        distributed as ``S * Exp(1)`` with variance ``1 * S^2``; only the lexicographically
        smaller representative is marked independent so chi-square DOF is exact.
    """
    mask = np.zeros(grid_shape, dtype=bool)
    var_factor = np.ones(grid_shape, dtype=np.float64)
    zero_idx = (0,) * len(grid_shape)

    for idx in np.ndindex(grid_shape):
        conj = tuple((-m) % n for m, n in zip(idx, grid_shape, strict=True))
        if idx == conj:
            var_factor[idx] = 2.0
            if not (exclude_zero_mode and idx == zero_idx):
                mask[idx] = True
        else:
            var_factor[idx] = 1.0
            if idx < conj:
                mask[idx] = True

    return mask, var_factor


@dataclass(frozen=True)
class StructureFactorResult:
    """Discrete static structure factor :math:`S(\\mathbf{k})` with MC bands and chi-square diagnostics."""

    s_mean: np.ndarray[Any, np.dtype[np.float64]]
    s_se: np.ndarray[Any, np.dtype[np.float64]]
    s_exact: np.ndarray[Any, np.dtype[np.float64]] | None
    s_mc_se: np.ndarray[Any, np.dtype[np.float64]] | None
    k_components: tuple[np.ndarray[Any, np.dtype[np.float64]], ...]
    k_norm: np.ndarray[Any, np.dtype[np.float64]]
    k_eff_norm: np.ndarray[Any, np.dtype[np.float64]]
    independent_mask: np.ndarray[Any, np.dtype[np.bool_]]
    z_scores: np.ndarray[Any, np.dtype[np.float64]] | None
    z_scores_empirical: np.ndarray[Any, np.dtype[np.float64]] | None
    max_abs_z: float | None
    max_abs_z_empirical: float | None
    chi2_stat: float | None
    chi2_dof: int
    chi2_reduced: float | None
    chi2_pvalue: float | None
    n_samples: int
    z_threshold: float
    all_within_band: bool | None
    passed: bool

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` if any wavevector exceeds the MC band."""
        if not self.passed:
            raise AuditError(
                f"Static structure factor audit FAILED: max|z|={self.max_abs_z} "
                f"(threshold={self.z_threshold}), chi2/dof={self.chi2_reduced}, "
                f"chi2_p={self.chi2_pvalue}, n_samples={self.n_samples}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar summary diagnostics to a plain dictionary."""
        return {
            "passed": self.passed,
            "all_within_band": self.all_within_band,
            "max_abs_z": self.max_abs_z,
            "max_abs_z_empirical": self.max_abs_z_empirical,
            "chi2_stat": self.chi2_stat,
            "chi2_dof": self.chi2_dof,
            "chi2_reduced": self.chi2_reduced,
            "chi2_pvalue": self.chi2_pvalue,
            "n_samples": self.n_samples,
            "z_threshold": self.z_threshold,
            "grid_shape": list(self.s_mean.shape),
        }


def static_structure_factor(
    samples: ArrayLike,
    *,
    spacing: float | Sequence[float] = 1.0,
    s_exact_fn: Callable[[np.ndarray[Any, np.dtype[np.float64]]], np.ndarray[Any, np.dtype[np.float64]]]
    | None = None,
    s_exact: ArrayLike | None = None,
    exclude_zero_mode: bool = True,
    z_threshold: float = 3.0,
    subtract_mean: bool = False,
) -> StructureFactorResult:
    """Compute discrete static structure factor :math:`S(\\mathbf{k}) = \\Delta V\\,\\mathbb{E}[|\\hat{\\phi}_{\\mathbf{k}}|^2]`.

    Parameters
    ----------
    samples:
        Real-valued ``float64`` ensemble snapshots of shape ``(N_samples, *grid_shape)``
        in 1D, 2D, or 3D.
    spacing:
        Grid spacing ``h`` (scalar or per-axis tuple matching ``grid_shape``).
    s_exact_fn:
        Optional callable mapping modified discrete wavenumber norm ``k_eff_norm``
        (:math:`|\\hat{\\mathbf{k}}| = \\sqrt{\\sum_a (2/h_a)^2 \\sin^2(k_a h_a / 2)}`)
        to analytical discrete :math:`S_{\\text{exact}}(\\mathbf{k})`.
    s_exact:
        Optional precomputed analytical :math:`S_{\\text{exact}}(\\mathbf{k})` array of shape
        ``grid_shape`` (mutually exclusive with ``s_exact_fn``).
    exclude_zero_mode:
        Whether to exclude :math:`\\mathbf{k} = \\mathbf{0}` (conserved mean mode) from
        z-score and chi-square gates.
    z_threshold:
        Maximum allowed ``|z(k)|`` across all independent wavevectors (default ``3.0``).
    subtract_mean:
        If True, subtract the ensemble sample mean field before taking the FFT.
    """
    arr = _to_f64_numpy(samples, name="samples")
    if arr.ndim < 2 or arr.ndim > 4:
        raise ValueError(
            f"samples must have shape (N_samples, *grid_shape) in 1D-3D, got shape {arr.shape}."
        )
    if arr.shape[0] < 2:
        raise ValueError(f"Need at least 2 samples to estimate standard error, got {arr.shape[0]}.")
    if s_exact_fn is not None and s_exact is not None:
        raise ValueError("Provide at most one of 's_exact_fn' or 's_exact', not both.")
    if not math.isfinite(z_threshold) or z_threshold <= 0.0:
        raise ValueError(f"z_threshold must be finite and positive, got {z_threshold!r}.")

    n_samples = int(arr.shape[0])
    grid_shape = tuple(int(n) for n in arr.shape[1:])
    ndim = len(grid_shape)

    if isinstance(spacing, (int, float)):
        spacing_t = (float(spacing),) * ndim
    else:
        spacing_t = tuple(float(h) for h in spacing)
        if len(spacing_t) != ndim:
            raise ValueError(
                f"spacing length ({len(spacing_t)}) must match spatial ndim ({ndim})."
            )
    if any((not math.isfinite(h)) or h <= 0.0 for h in spacing_t):
        raise ValueError(f"All grid spacings must be finite and positive, got {spacing_t}.")

    dv = float(math.prod(spacing_t))
    fields = arr - np.mean(arr, axis=0, keepdims=True) if subtract_mean else arr

    spatial_axes = tuple(range(1, ndim + 1))
    phi_hat = np.fft.fftn(fields, axes=spatial_axes, norm="ortho")
    power = dv * (phi_hat.real ** 2 + phi_hat.imag ** 2)
    s_mean = np.mean(power, axis=0, dtype=np.float64)
    s_se = np.std(power, axis=0, ddof=1, dtype=np.float64) / math.sqrt(float(n_samples))

    k_1d = [
        2.0 * math.pi * np.fft.fftfreq(n_a, d=h_a).astype(np.float64)
        for n_a, h_a in zip(grid_shape, spacing_t, strict=True)
    ]
    k_eff_1d = [
        (2.0 / h_a) * np.sin(0.5 * k_a * h_a)
        for k_a, h_a in zip(k_1d, spacing_t, strict=True)
    ]
    k_grids = tuple(
        np.asarray(g, dtype=np.float64) for g in np.meshgrid(*k_1d, indexing="ij")
    )
    k_eff_grids = tuple(
        np.asarray(g, dtype=np.float64) for g in np.meshgrid(*k_eff_1d, indexing="ij")
    )
    k_norm = np.sqrt(sum((kg ** 2 for kg in k_grids), start=np.zeros(grid_shape, dtype=np.float64)))
    k_eff_norm = np.sqrt(
        sum((kg ** 2 for kg in k_eff_grids), start=np.zeros(grid_shape, dtype=np.float64))
    )

    indep_mask, var_factor = _independent_real_fft_mask_and_var_factor(
        grid_shape, exclude_zero_mode=exclude_zero_mode
    )
    dof = int(np.sum(indep_mask))

    exact_arr: np.ndarray[Any, np.dtype[np.float64]] | None = None
    if s_exact is not None:
        exact_arr = _to_f64_numpy(s_exact, name="s_exact")
        if exact_arr.shape != grid_shape:
            raise ValueError(
                f"s_exact shape {exact_arr.shape} does not match grid_shape {grid_shape}."
            )
    elif s_exact_fn is not None:
        exact_arr = _to_f64_numpy(s_exact_fn(k_eff_norm), name="s_exact")
        if exact_arr.shape != grid_shape:
            raise ValueError(
                f"s_exact_fn returned shape {exact_arr.shape}, expected {grid_shape}."
            )

    if exact_arr is None:
        return StructureFactorResult(
            s_mean=s_mean,
            s_se=s_se,
            s_exact=None,
            s_mc_se=None,
            k_components=k_grids,
            k_norm=k_norm,
            k_eff_norm=k_eff_norm,
            independent_mask=indep_mask,
            z_scores=None,
            z_scores_empirical=None,
            max_abs_z=None,
            max_abs_z_empirical=None,
            chi2_stat=None,
            chi2_dof=dof,
            chi2_reduced=None,
            chi2_pvalue=None,
            n_samples=n_samples,
            z_threshold=z_threshold,
            all_within_band=None,
            passed=True,
        )

    if bool(np.any(exact_arr < 0.0)):
        raise ValueError(
            "Analytical structure factor s_exact must be non-negative on all modes; "
            f"got min(s_exact) = {float(np.min(exact_arr)):.6e}."
        )

    # Analytical Gaussian MC standard error per mode: S_exact(k) * sqrt(var_factor / N_samples)
    zero_mode_tol = 1e-24
    s_mc_se = exact_arr * np.sqrt(var_factor / float(n_samples))

    pos_exact = s_mc_se > 0.0
    safe_mc_se = np.where(pos_exact, s_mc_se, 1.0)
    z_zero_exact = np.where(np.abs(s_mean) <= zero_mode_tol, 0.0, np.inf)
    z_exact = np.where(
        indep_mask,
        np.where(pos_exact, (s_mean - exact_arr) / safe_mc_se, z_zero_exact),
        0.0,
    )

    pos_emp = s_se > 0.0
    safe_emp_se = np.where(pos_emp, s_se, 1.0)
    z_zero_emp = np.where(np.abs(s_mean - exact_arr) <= zero_mode_tol, 0.0, np.inf)
    z_emp = np.where(
        indep_mask,
        np.where(pos_emp, (s_mean - exact_arr) / safe_emp_se, z_zero_emp),
        0.0,
    )

    z_indep = z_exact[indep_mask]
    z_emp_indep = z_emp[indep_mask]
    max_abs_z = float(np.max(np.abs(z_indep))) if dof > 0 else 0.0
    max_abs_z_emp = float(np.max(np.abs(z_emp_indep))) if dof > 0 else 0.0

    chi2_stat = float(np.sum(z_indep ** 2)) if dof > 0 else 0.0
    chi2_red = chi2_stat / float(dof) if dof > 0 else 0.0
    chi2_p = float(stats.chi2.sf(chi2_stat, df=dof)) if (dof > 0 and math.isfinite(chi2_stat)) else (
        1.0 if dof == 0 else 0.0
    )
    within_band = bool(math.isfinite(max_abs_z) and max_abs_z <= z_threshold)

    return StructureFactorResult(
        s_mean=s_mean,
        s_se=s_se,
        s_exact=exact_arr,
        s_mc_se=s_mc_se,
        k_components=k_grids,
        k_norm=k_norm,
        k_eff_norm=k_eff_norm,
        independent_mask=indep_mask,
        z_scores=z_exact,
        z_scores_empirical=z_emp,
        max_abs_z=max_abs_z,
        max_abs_z_empirical=max_abs_z_emp,
        chi2_stat=chi2_stat,
        chi2_dof=dof,
        chi2_reduced=chi2_red,
        chi2_pvalue=chi2_p,
        n_samples=n_samples,
        z_threshold=z_threshold,
        all_within_band=within_band,
        passed=within_band,
    )


@dataclass(frozen=True)
class FokkerPlanckAuditResult:
    """Exact stationary Fokker--Planck PDE residual audit at probe states."""

    passed: bool
    max_abs_residual: float
    max_rel_residual: float
    residuals: np.ndarray[Any, np.dtype[np.float64]]
    relative_residuals: np.ndarray[Any, np.dtype[np.float64]]
    tolerance: float
    n_probes: int
    k_B: float
    include_div_m: bool
    include_div_l: bool

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` if the stationary Fokker--Planck residual exceeds tolerance."""
        if not self.passed:
            raise AuditError(
                f"Fokker--Planck stationarity audit FAILED: max_abs={self.max_abs_residual:.6e}, "
                f"max_rel={self.max_rel_residual:.6e} > tol={self.tolerance:.6e} "
                f"(include_div_m={self.include_div_m}, include_div_l={self.include_div_l})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary metrics to a plain JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "max_abs_residual": self.max_abs_residual,
            "max_rel_residual": self.max_rel_residual,
            "tolerance": self.tolerance,
            "n_probes": self.n_probes,
            "k_B": self.k_B,
            "include_div_m": self.include_div_m,
            "include_div_l": self.include_div_l,
        }


def audit_fokker_planck_residual(
    system: AnySystem,
    probe_states: ArrayLike,
    *,
    log_rho_eq_fn: Callable[[Array, Any], Array] | None = None,
    k_B: float = 1.0,
    params: Any = None,
    include_div_m: bool = True,
    include_div_l: bool = True,
    tol: float = 1e-12,
) -> FokkerPlanckAuditResult:
    """Evaluate exact normalized stationary Fokker--Planck residual :math:`(\\mathcal{L}^*\\rho_{\\text{eq}})/\\rho_{\\text{eq}}`.

    Working in log-density :math:`\\phi(z) = \\ln \\rho_{\\text{eq}}(z)` avoids numerical overflow/underflow:
    the probability current velocity is

    .. math::

        v_J(z) = \\frac{J(z)}{\\rho_{\\text{eq}}(z)}
               = f_{\\text{ito}}(z) - k_B (\\nabla \\cdot M)(z) - k_B M(z)\\nabla \\phi(z),

    and the exact normalized Fokker--Planck residual is

    .. math::

        r_{\\text{FP}}(z) = \\frac{(\\mathcal{L}^* \\rho_{\\text{eq}})(z)}{\\rho_{\\text{eq}}(z)}
                         = -\\nabla \\cdot v_J(z) - v_J(z)^\\top \\nabla \\phi(z),

    computed via exact ``jax.jacfwd`` in IEEE-754 ``float64``.
    """
    enable_float64()
    if k_B <= 0.0 or not math.isfinite(k_B):
        raise ValueError(f"k_B must be finite and positive for Fokker-Planck audit, got {k_B!r}.")
    if tol <= 0.0 or not math.isfinite(tol):
        raise ValueError(f"tol must be finite and positive, got {tol!r}.")
    if params is not None:
        assert_float64(params, name="params")

    probes_arr = as_f64(assert_float64(probe_states, name="probe_states"))
    if probes_arr.ndim == 1:
        probes_arr = probes_arr[None, :]
    if probes_arr.ndim != 2:
        raise ValueError(
            f"probe_states must have shape (N_probes, N) or (N,), got {probes_arr.shape}."
        )

    base_raw, _ = unpack_system(system)
    if isinstance(base_raw, GeneralizedGenericSystem):
        raise TypeError(
            "audit_fokker_planck_residual requires a GenericSystem (or PortGenericSystem "
            "wrapping a GenericSystem) with a linear OnsagerOperator."
        )
    base_sys: GenericSystem = base_raw
    pots = base_sys.potentials
    poisson = base_sys.poisson
    onsager = base_sys.onsager
    kb_f64 = as_f64(k_B)

    def _log_rho(zz: Array) -> Array:
        if log_rho_eq_fn is None:
            return pots.entropy(zz, params) / kb_f64
        val = as_f64(assert_float64(log_rho_eq_fn(zz, params), name="log_rho_eq"))
        if val.shape != ():
            raise ValueError(f"log_rho_eq_fn must return scalar (), got shape {val.shape}.")
        return val

    def _ito_drift_fn(zz: Array) -> Array:
        ge = pots.grad_energy(zz, params)
        gs = pots.grad_entropy(zz, params)
        f = poisson.mv(zz, ge, params=params, grad_s=gs) + onsager.mv(
            zz, gs, params=params, grad_e=ge
        )
        if include_div_m:
            f = f + kb_f64 * compute_onsager_divergence_exact(system, zz, params=params)
        if include_div_l:
            f = f + kb_f64 * compute_poisson_divergence_exact(system, zz, params=params)
        return assert_float64(f, name="fp_ito_drift")

    noise_dim = int(onsager.noise_dim)
    has_noise_factor = (not isinstance(onsager, ZeroOnsagerOperator)) and (noise_dim > 0)

    def _d_half_mv(zz: Array, vec: Array) -> Array:
        """Apply actual SDE diffusion tensor D_half(z) = B(z) B(z)^T strictly via noise_mv."""
        if not has_noise_factor:
            return jnp.zeros_like(vec)
        ge = pots.grad_energy(zz, params)
        xi_zero = jnp.zeros((noise_dim,), dtype=jnp.float64)
        _, vjp_fn = jax.vjp(
            lambda xi: onsager.noise_mv(zz, xi, params=params, grad_e=ge),
            xi_zero,
        )
        (bt_v,) = vjp_fn(vec)
        out = onsager.noise_mv(zz, as_f64(bt_v), params=params, grad_e=ge)
        return assert_float64(out, name="fp_d_half_mv")

    def _current_velocity(zz: Array) -> Array:
        grad_phi: Array = jax.grad(_log_rho)(zz)
        f_ito = _ito_drift_fn(zz)
        # True Fokker-Planck diffusion operator uses actual SDE noise tensor D_half = B B^T
        # (independent of M and include_div_m), catching broken FDT (B B^T != M) directly!
        if has_noise_factor:
            div_d_half = _row_divergence_exact(_d_half_mv, zz)
            diff_grad = _d_half_mv(zz, grad_phi)
        else:
            div_d_half = jnp.zeros_like(zz)
            diff_grad = jnp.zeros_like(zz)
        return assert_float64(
            f_ito - kb_f64 * div_d_half - kb_f64 * diff_grad,
            name="fp_current_velocity",
        )

    def _residual_and_scale(zz: Array) -> tuple[Array, Array]:
        grad_phi: Array = jax.grad(_log_rho)(zz)
        v_j = _current_velocity(zz)
        jac_vj: Array = jax.jacfwd(_current_velocity)(zz)
        div_vj = jnp.trace(jac_vj)
        r_fp = -(div_vj + jnp.dot(v_j, grad_phi))

        # Reference scale from the individual drift/diffusion terms at zz
        f_ito = _ito_drift_fn(zz)
        jac_f: Array = jax.jacfwd(_ito_drift_fn)(zz)
        scale = jnp.maximum(
            1.0,
            jnp.abs(jnp.trace(jac_f))
            + jnp.linalg.norm(f_ito) * jnp.linalg.norm(grad_phi)
            + jnp.linalg.norm(v_j) * jnp.linalg.norm(grad_phi),
        )
        return r_fp, scale

    res_arr, scale_arr = jax.vmap(_residual_and_scale)(probes_arr)
    res_np = np.asarray(res_arr, dtype=np.float64)
    scale_np = np.asarray(scale_arr, dtype=np.float64)
    rel_np = np.abs(res_np) / scale_np

    max_abs = float(np.max(np.abs(res_np)))
    max_rel = float(np.max(rel_np))
    passed = bool(np.all(np.isfinite(res_np)) and max_rel <= tol)

    return FokkerPlanckAuditResult(
        passed=passed,
        max_abs_residual=max_abs,
        max_rel_residual=max_rel,
        residuals=res_np,
        relative_residuals=rel_np,
        tolerance=tol,
        n_probes=int(probes_arr.shape[0]),
        k_B=k_B,
        include_div_m=include_div_m,
        include_div_l=include_div_l,
    )


def _jarzynski_delta_f(work: np.ndarray[Any, np.dtype[np.float64]], beta: float) -> float:
    """Numerically stable log-sum-exp Jarzynski free-energy estimator."""
    lse = float(special.logsumexp(-beta * work))
    return -(lse - math.log(float(work.size))) / beta


def _boltzmann_ess(work: np.ndarray[Any, np.dtype[np.float64]], beta: float) -> float:
    """Kish effective sample size of exponential Boltzmann weights ``exp(-beta * W)``."""
    lw = -beta * work
    lw_shift = lw - float(np.max(lw))
    w = np.exp(lw_shift)
    denom = float(np.sum(w ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(w) ** 2) / denom)


def _solve_bar_delta_f(
    work_f: np.ndarray[Any, np.dtype[np.float64]],
    work_r: np.ndarray[Any, np.dtype[np.float64]],
    beta: float,
) -> float:
    """Solve Bennett Acceptance Ratio (BAR) Crooks MLE equation via Brent's method."""
    n_f = float(work_f.size)
    n_r = float(work_r.size)
    log_ratio = math.log(n_f / n_r)

    def _bar_residual(df: float) -> float:
        arg_f = beta * (work_f - df) + log_ratio
        arg_r = beta * (work_r + df) - log_ratio
        lhs = float(np.sum(special.expit(-arg_f)))
        rhs = float(np.sum(special.expit(-arg_r)))
        return lhs - rhs

    # Residual is strictly increasing in df:
    # as df -> -inf, arg_f -> +inf (lhs -> 0) and arg_r -> -inf (rhs -> n_r), so res -> -n_r < 0;
    # as df -> +inf, arg_f -> -inf (lhs -> n_f) and arg_r -> +inf (rhs -> 0), so res -> +n_f > 0.
    w_min = float(min(np.min(work_f), -np.max(work_r)))
    w_max = float(max(np.max(work_f), -np.min(work_r)))
    span = max(1.0, w_max - w_min)
    lo = w_min - 5.0 * span - 20.0 / beta
    hi = w_max + 5.0 * span + 20.0 / beta

    while _bar_residual(lo) > 0.0:
        lo -= 10.0 * span
    while _bar_residual(hi) < 0.0:
        hi += 10.0 * span

    root = cast(float, optimize.brentq(_bar_residual, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))
    return float(root)


def _crooks_histogram_fit(
    work_f: np.ndarray[Any, np.dtype[np.float64]],
    work_r: np.ndarray[Any, np.dtype[np.float64]],
    *,
    n_bins: int,
    min_bin_count: int = 5,
    confidence_level: float = 0.95,
) -> tuple[float | None, tuple[float, float] | None, float | None, tuple[float, float] | None, float | None, int]:
    """Fit ``ln(P_F(W) / P_R(-W)) = slope * W + intercept`` over overlapping histogram bins."""
    neg_wr = -work_r
    lo = max(float(np.min(work_f)), float(np.min(neg_wr)))
    hi = min(float(np.max(work_f)), float(np.max(neg_wr)))
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        return None, None, None, None, None, 0

    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cnt_f, _ = np.histogram(work_f, bins=edges)
    cnt_r, _ = np.histogram(neg_wr, bins=edges)

    valid = (cnt_f >= min_bin_count) & (cnt_r >= min_bin_count)
    n_valid = int(np.sum(valid))
    if n_valid < 3:
        return None, None, None, None, None, n_valid

    x = centers[valid]
    nf_v = cnt_f[valid].astype(np.float64)
    nr_v = cnt_r[valid].astype(np.float64)
    # Normalize by total sample counts so log-ratio matches ln(P_F(W) / P_R(-W))
    y = np.log(nf_v / float(work_f.size)) - np.log(nr_v / float(work_r.size))
    # Asymptotic variance of log(n_F / n_R) under Poisson/multinomial counts
    var_y = (1.0 / nf_v) + (1.0 / nr_v)
    w = 1.0 / var_y

    # Weighted least squares: y = a + b * x (slope b = beta, crossing W* = -a / b = Delta F)
    sw = float(np.sum(w))
    sx = float(np.sum(w * x))
    sy = float(np.sum(w * y))
    sxx = float(np.sum(w * x * x))
    sxy = float(np.sum(w * x * y))
    det = sw * sxx - sx * sx
    if det <= 0.0:
        return None, None, None, None, None, n_valid

    slope = (sw * sxy - sx * sy) / det
    intercept = (sxx * sy - sx * sxy) / det
    if abs(slope) < 1e-12:
        return None, None, None, None, None, n_valid

    # Covariance matrix of (intercept, slope)
    cov_aa = sxx / det
    cov_bb = sw / det
    cov_ab = -sx / det

    resid = y - (intercept + slope * x)
    chi2_stat = float(np.sum(w * (resid ** 2)))
    dof = n_valid - 2
    chi2_p = float(stats.chi2.sf(chi2_stat, df=dof)) if dof > 0 else 1.0

    # Delta-method standard error of zero-crossing W* = -intercept / slope
    crossing = -intercept / slope
    d_a = -1.0 / slope
    d_b = intercept / (slope ** 2)
    var_cross = max(0.0, (d_a ** 2) * cov_aa + 2.0 * d_a * d_b * cov_ab + (d_b ** 2) * cov_bb)
    se_cross = math.sqrt(var_cross)
    se_slope = math.sqrt(max(0.0, cov_bb))

    z_crit = float(stats.norm.ppf(0.5 * (1.0 + confidence_level)))
    cross_ci = (crossing - z_crit * se_cross, crossing + z_crit * se_cross)
    slope_ci = (slope - z_crit * se_slope, slope + z_crit * se_slope)
    return crossing, cross_ci, slope, slope_ci, chi2_p, n_valid


@dataclass(frozen=True)
class JarzynskiCrooksResult:
    """Comprehensive Jarzynski equality and Crooks fluctuation theorem audit result."""

    passed: bool
    beta: float
    delta_f_exact: float | None
    jarzynski_forward: BootstrapCIResult
    jarzynski_exp_mean: float
    exp_neg_beta_df_exact: float | None
    forward_ess: float
    mean_work_forward: float
    jarzynski_reverse: BootstrapCIResult | None
    reverse_ess: float | None
    mean_work_reverse: float | None
    bar_delta_f: BootstrapCIResult | None
    crooks_crossing: float | None
    crooks_crossing_ci: tuple[float, float] | None
    crooks_slope: float | None
    crooks_slope_ci: tuple[float, float] | None
    crooks_chi2_pvalue: float | None
    n_overlap_bins: int
    checks: dict[str, bool]

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` if any Jarzynski/Crooks statistical gate failed."""
        if not self.passed:
            failed = [k for k, ok in self.checks.items() if not ok]
            raise AuditError(
                f"Jarzynski/Crooks audit FAILED on gates {failed}: "
                f"dF_exact={self.delta_f_exact}, dF_J_F={self.jarzynski_forward.estimate:.6f} "
                f"CI=[{self.jarzynski_forward.ci_low:.6f}, {self.jarzynski_forward.ci_high:.6f}], "
                f"dF_BAR={None if self.bar_delta_f is None else self.bar_delta_f.estimate}, "
                f"crooks_W*={self.crooks_crossing}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize all estimators, CIs, and check gates to a plain dictionary."""
        return {
            "passed": self.passed,
            "beta": self.beta,
            "delta_f_exact": self.delta_f_exact,
            "jarzynski_forward": self.jarzynski_forward.to_dict(),
            "jarzynski_exp_mean": self.jarzynski_exp_mean,
            "exp_neg_beta_df_exact": self.exp_neg_beta_df_exact,
            "forward_ess": self.forward_ess,
            "mean_work_forward": self.mean_work_forward,
            "jarzynski_reverse": None
            if self.jarzynski_reverse is None
            else self.jarzynski_reverse.to_dict(),
            "reverse_ess": self.reverse_ess,
            "mean_work_reverse": self.mean_work_reverse,
            "bar_delta_f": None if self.bar_delta_f is None else self.bar_delta_f.to_dict(),
            "crooks_crossing": self.crooks_crossing,
            "crooks_crossing_ci": None
            if self.crooks_crossing_ci is None
            else list(self.crooks_crossing_ci),
            "crooks_slope": self.crooks_slope,
            "crooks_slope_ci": None
            if self.crooks_slope_ci is None
            else list(self.crooks_slope_ci),
            "crooks_chi2_pvalue": self.crooks_chi2_pvalue,
            "n_overlap_bins": self.n_overlap_bins,
            "checks": dict(self.checks),
        }


def audit_jarzynski_crooks(
    work_forward: ArrayLike,
    beta: float,
    *,
    work_reverse: ArrayLike | None = None,
    delta_f_exact: float | None = None,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 0,
    n_bins: int = 25,
    min_bin_count: int = 5,
) -> JarzynskiCrooksResult:
    """Audit Jarzynski's equality and Crooks' fluctuation theorem with bootstrap CIs.

    Computes:
      1. Forward Jarzynski estimator :math:`\\widehat{\\Delta F}_J^F = -\\beta^{-1}\\ln\\langle e^{-\\beta W_F}\\rangle`
         and percentile bootstrap CI.
      2. If ``work_reverse`` is supplied:
         - Reverse Jarzynski estimator :math:`\\widehat{\\Delta F}_J^R = +\\beta^{-1}\\ln\\langle e^{-\\beta W_R}\\rangle`
           and percentile bootstrap CI.
         - Exact Bennett Acceptance Ratio (BAR) Crooks MLE :math:`\\widehat{\\Delta F}_{\\text{BAR}}`
           and percentile bootstrap CI.
         - Direct Crooks histogram log-ratio fit :math:`\\ln(P_F(W)/P_R(-W)) = \\hat{\\beta}(W - \\widehat{W}^*)`
           with asymptotic CI for both crossing :math:`\\widehat{W}^*` and slope :math:`\\hat{\\beta}`.
    """
    wf = _to_f64_numpy(work_forward, name="work_forward")
    if wf.ndim != 1 or wf.size < 10:
        raise ValueError(f"work_forward must be 1D with >= 10 samples, got shape {wf.shape}.")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be a finite positive float, got {beta!r}.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must lie in (0, 1), got {confidence_level!r}.")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be an integer >= 100, got {n_bootstrap!r}.")

    beta_f = float(beta)
    alpha = 1.0 - confidence_level
    rng = np.random.default_rng(seed)
    n_f = int(wf.size)

    # Vectorized bootstrap for forward Jarzynski
    df_jf = _jarzynski_delta_f(wf, beta_f)
    exp_mean_f = math.exp(-beta_f * df_jf)
    ess_f = _boltzmann_ess(wf, beta_f)
    mean_wf = float(np.mean(wf))

    boot_jf = np.empty((n_bootstrap,), dtype=np.float64)
    for b in range(n_bootstrap):
        idx_f = rng.integers(0, n_f, size=n_f)
        boot_jf[b] = _jarzynski_delta_f(wf[idx_f], beta_f)
    jf_ci = BootstrapCIResult(
        estimate=df_jf,
        se=float(np.std(boot_jf, ddof=1)),
        ci_low=float(np.quantile(boot_jf, 0.5 * alpha)),
        ci_high=float(np.quantile(boot_jf, 1.0 - 0.5 * alpha)),
        confidence_level=confidence_level,
        n_samples=n_f,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    jr_ci: BootstrapCIResult | None = None
    ess_r: float | None = None
    mean_wr: float | None = None
    bar_ci: BootstrapCIResult | None = None
    cross_val: float | None = None
    cross_ci: tuple[float, float] | None = None
    slope_val: float | None = None
    slope_ci: tuple[float, float] | None = None
    crooks_p: float | None = None
    n_overlap = 0

    if work_reverse is not None:
        wr = _to_f64_numpy(work_reverse, name="work_reverse")
        if wr.ndim != 1 or wr.size < 10:
            raise ValueError(f"work_reverse must be 1D with >= 10 samples, got shape {wr.shape}.")
        n_r = int(wr.size)
        df_jr = -_jarzynski_delta_f(wr, beta_f)
        ess_r = _boltzmann_ess(wr, beta_f)
        mean_wr = float(np.mean(wr))

        df_bar = _solve_bar_delta_f(wf, wr, beta_f)
        boot_jr = np.empty((n_bootstrap,), dtype=np.float64)
        boot_bar = np.empty((n_bootstrap,), dtype=np.float64)
        for b in range(n_bootstrap):
            idx_f = rng.integers(0, n_f, size=n_f)
            idx_r = rng.integers(0, n_r, size=n_r)
            wf_b = wf[idx_f]
            wr_b = wr[idx_r]
            boot_jr[b] = -_jarzynski_delta_f(wr_b, beta_f)
            boot_bar[b] = _solve_bar_delta_f(wf_b, wr_b, beta_f)

        jr_ci = BootstrapCIResult(
            estimate=df_jr,
            se=float(np.std(boot_jr, ddof=1)),
            ci_low=float(np.quantile(boot_jr, 0.5 * alpha)),
            ci_high=float(np.quantile(boot_jr, 1.0 - 0.5 * alpha)),
            confidence_level=confidence_level,
            n_samples=n_r,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        bar_ci = BootstrapCIResult(
            estimate=df_bar,
            se=float(np.std(boot_bar, ddof=1)),
            ci_low=float(np.quantile(boot_bar, 0.5 * alpha)),
            ci_high=float(np.quantile(boot_bar, 1.0 - 0.5 * alpha)),
            confidence_level=confidence_level,
            n_samples=n_f + n_r,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        cross_val, cross_ci, slope_val, slope_ci, crooks_p, n_overlap = _crooks_histogram_fit(
            wf,
            wr,
            n_bins=n_bins,
            min_bin_count=min_bin_count,
            confidence_level=confidence_level,
        )

    checks: dict[str, bool] = {}
    exp_exact: float | None = None
    if delta_f_exact is not None:
        df_ex = float(delta_f_exact)
        exp_exact = math.exp(-beta_f * df_ex)
        checks["jarzynski_forward_in_ci"] = jf_ci.contains(df_ex)
        checks["second_law_forward"] = bool(mean_wf >= df_ex)
        if jr_ci is not None:
            checks["jarzynski_reverse_in_ci"] = jr_ci.contains(df_ex)
            assert mean_wr is not None
            checks["second_law_reverse"] = bool(-mean_wr <= df_ex)
        if bar_ci is not None:
            checks["bar_in_ci"] = bar_ci.contains(df_ex)
        if cross_ci is not None:
            checks["crooks_crossing_in_ci"] = bool(cross_ci[0] <= df_ex <= cross_ci[1])
    elif bar_ci is not None:
        # Without exact Delta F, check internal consistency between Jarzynski and BAR
        checks["forward_bar_consistent"] = jf_ci.contains(bar_ci.estimate) or bar_ci.contains(
            jf_ci.estimate
        )

    passed = all(checks.values()) if checks else True
    return JarzynskiCrooksResult(
        passed=passed,
        beta=beta_f,
        delta_f_exact=delta_f_exact,
        jarzynski_forward=jf_ci,
        jarzynski_exp_mean=exp_mean_f,
        exp_neg_beta_df_exact=exp_exact,
        forward_ess=ess_f,
        mean_work_forward=mean_wf,
        jarzynski_reverse=jr_ci,
        reverse_ess=ess_r,
        mean_work_reverse=mean_wr,
        bar_delta_f=bar_ci,
        crooks_crossing=cross_val,
        crooks_crossing_ci=cross_ci,
        crooks_slope=slope_val,
        crooks_slope_ci=slope_ci,
        crooks_chi2_pvalue=crooks_p,
        n_overlap_bins=n_overlap,
        checks=checks,
    )


@dataclass(frozen=True)
class PowerLawFitResult:
    """Log-log power-law regression :math:`S(k) = A\\,k^{\\alpha}` with exact Student-t CIs."""

    passed: bool
    exponent: float
    exponent_se: float
    exponent_ci: tuple[float, float]
    prefactor: float
    prefactor_ci: tuple[float, float]
    r_squared: float
    n_points: int
    confidence_level: float
    expected_exponent: float | None
    expected_prefactor: float | None
    checks: dict[str, bool]

    def raise_if_failed(self) -> None:
        """Raise :class:`AuditError` if expected exponent or prefactor falls outside CI."""
        if not self.passed:
            raise AuditError(
                f"Power-law scaling audit FAILED: exponent={self.exponent:.4f} "
                f"CI={self.exponent_ci} (expected={self.expected_exponent}), "
                f"prefactor={self.prefactor:.6e} CI={self.prefactor_ci} "
                f"(expected={self.expected_prefactor})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "exponent": self.exponent,
            "exponent_se": self.exponent_se,
            "exponent_ci": list(self.exponent_ci),
            "prefactor": self.prefactor,
            "prefactor_ci": list(self.prefactor_ci),
            "r_squared": self.r_squared,
            "n_points": self.n_points,
            "confidence_level": self.confidence_level,
            "expected_exponent": self.expected_exponent,
            "expected_prefactor": self.expected_prefactor,
            "checks": dict(self.checks),
        }


def fit_power_law_ci(
    k_vals: ArrayLike,
    s_vals: ArrayLike,
    s_se: ArrayLike | None = None,
    *,
    expected_exponent: float | None = None,
    expected_prefactor: float | None = None,
    confidence_level: float = 0.95,
) -> PowerLawFitResult:
    """Fit :math:`S(k) = A\\,k^{\\alpha}` via (weighted) log-log regression with exact CIs.

    When ``s_se`` (standard error of ``s_vals``) is provided, uses weighted least squares in
    log-space with weights ``w_i = (S_i / se_i)^2`` and scales the parameter covariance by
    ``max(1.0, chi2_red)`` so CIs are never anticonservative when residuals exceed nominal SE.
    """
    kv = _to_f64_numpy(k_vals, name="k_vals")
    sv = _to_f64_numpy(s_vals, name="s_vals")
    if kv.ndim != 1 or sv.shape != kv.shape or kv.size < 3:
        raise ValueError(
            f"k_vals and s_vals must be matching 1D arrays with >= 3 points, got {kv.shape} and {sv.shape}."
        )
    if not bool(np.all(kv > 0.0)) or not bool(np.all(sv > 0.0)):
        raise ValueError("k_vals and s_vals must be strictly positive for log-log power-law fit.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must lie in (0, 1), got {confidence_level!r}.")

    x = np.log(kv)
    y = np.log(sv)
    n = int(kv.size)
    dof = n - 2

    if s_se is not None:
        se_arr = _to_f64_numpy(s_se, name="s_se")
        if se_arr.shape != sv.shape or not bool(np.all(se_arr > 0.0)):
            raise ValueError("s_se must match s_vals shape and be strictly positive.")
        log_se = se_arr / sv
        w = 1.0 / (log_se ** 2)
    else:
        w = np.ones((n,), dtype=np.float64)

    sw = float(np.sum(w))
    sx = float(np.sum(w * x))
    sy = float(np.sum(w * y))
    sxx = float(np.sum(w * x * x))
    sxy = float(np.sum(w * x * y))
    det = sw * sxx - sx * sx
    if det <= 0.0:
        raise ValueError("Degenerate k_vals in power-law fit (all k values identical).")

    slope = (sw * sxy - sx * sy) / det
    intercept = (sxx * sy - sx * sxy) / det
    y_hat = intercept + slope * x
    resid = y - y_hat

    y_bar = sy / sw
    ss_res = float(np.sum(w * (resid ** 2)))
    ss_tot = float(np.sum(w * ((y - y_bar) ** 2)))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    if s_se is not None:
        scale = max(1.0, ss_res / float(dof))
        crit = float(stats.t.ppf(0.5 * (1.0 + confidence_level), df=dof))
    else:
        scale = ss_res / float(dof)
        crit = float(stats.t.ppf(0.5 * (1.0 + confidence_level), df=dof))

    se_slope = math.sqrt(max(0.0, scale * sw / det))
    se_intercept = math.sqrt(max(0.0, scale * sxx / det))

    exp_ci = (slope - crit * se_slope, slope + crit * se_slope)
    prefactor = math.exp(intercept)
    pref_ci = (math.exp(intercept - crit * se_intercept), math.exp(intercept + crit * se_intercept))

    checks: dict[str, bool] = {}
    if expected_exponent is not None:
        checks["exponent_in_ci"] = bool(exp_ci[0] <= expected_exponent <= exp_ci[1])
    if expected_prefactor is not None:
        checks["prefactor_in_ci"] = bool(pref_ci[0] <= expected_prefactor <= pref_ci[1])

    passed = all(checks.values()) if checks else True
    return PowerLawFitResult(
        passed=passed,
        exponent=slope,
        exponent_se=se_slope,
        exponent_ci=exp_ci,
        prefactor=prefactor,
        prefactor_ci=pref_ci,
        r_squared=r2,
        n_points=n,
        confidence_level=confidence_level,
        expected_exponent=expected_exponent,
        expected_prefactor=expected_prefactor,
        checks=checks,
    )
