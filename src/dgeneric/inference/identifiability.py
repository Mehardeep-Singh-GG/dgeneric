"""Exact Gauss--Newton Fisher Information Matrix (FIM) and SVD identifiability analysis.

Evaluates :math:`F(\\theta) = J(\\theta)^\\top \\Sigma^{-1} J(\\theta)` via exact JAX AD
through Phase 2 IFT adjoints (``jax.jacrev``), extracts the SVD singular value
spectrum of the whitened Jacobian :math:`\\Sigma^{-1/2} J(\\theta)` in IEEE-754 ``float64``
(avoiding condition-number squaring in the small singular-value tail), computes
Cram\\'er--Rao uncertainty bounds :math:`\\sqrt{\\operatorname{diag}(F^{-1})}`, and
explicitly flags sloppy and structurally/numerically unidentifiable parameter
directions.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike
from scipy import linalg as sp_linalg

from dgeneric.core.system import GeneralizedGenericSystem, GenericSystem, PortGenericSystem
from dgeneric.inference.mori_zwanzig import (
    AnySystem,
    StructuredGenericModel,
    TrajectoryObservation,
    _normalize_observations,
    _predict_observations_grouped,
    _resolve_system_from_model,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64

if TYPE_CHECKING:
    from dgeneric.integrators.base import Integrator

PyTree: TypeAlias = Any
JacMode: TypeAlias = Literal["rev", "fwd"]


def _infer_param_names(dyn_params: PyTree, n_params: int) -> tuple[str, ...]:
    """Generate deterministic human-readable names for every scalar leaf coordinate."""
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(dyn_params)
    names: list[str] = []
    for path, leaf in path_leaves:
        if path:
            parts: list[str] = []
            for entry in path:
                if isinstance(entry, jax.tree_util.DictKey):
                    parts.append(str(entry.key))
                elif isinstance(entry, jax.tree_util.GetAttrKey):
                    parts.append(str(entry.name))
                elif isinstance(entry, jax.tree_util.SequenceKey):
                    parts.append(str(entry.idx))
                else:
                    parts.append(str(entry).strip(".[]'\""))
            base = ".".join(parts)
        else:
            base = "theta"

        arr = np.asarray(leaf)
        if arr.ndim == 0:
            names.append(base)
        else:
            for idx in np.ndindex(arr.shape):
                idx_str = ",".join(str(i) for i in idx)
                names.append(f"{base}[{idx_str}]")

    if len(names) != n_params:
        return tuple(f"theta[{i}]" for i in range(n_params))
    return tuple(names)


def _whiten_jacobian(
    jac_np: np.ndarray[Any, np.dtype[np.float64]],
    sigma: ArrayLike,
    obs_shape: tuple[int, ...],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Compute $\\Sigma^{-1/2} J$ supporting scalar std, diagonal std vector, or full SPD covariance."""
    m_dim = jac_np.shape[0]
    if isinstance(sigma, (jax.Array, np.ndarray)) or hasattr(sigma, "dtype"):
        assert_float64(sigma, name="sigma")
    sig_np = np.asarray(as_f64(sigma), dtype=np.float64)
    if not bool(np.all(np.isfinite(sig_np))):
        raise ValueError("sigma contains NaN or Inf.")

    if sig_np.ndim == 0:
        s_val = float(sig_np)
        if s_val <= 0.0:
            raise ValueError(f"Scalar observation std sigma must be > 0, got {s_val!r}.")
        return np.asarray(jac_np / s_val, dtype=np.float64)

    if sig_np.shape == obs_shape and sig_np.ndim >= 1:
        sig_flat = sig_np.reshape((m_dim,))
        if bool(np.any(sig_flat <= 0.0)):
            raise ValueError("Per-observation std vector sigma must be strictly positive.")
        return np.asarray(jac_np / sig_flat[:, None], dtype=np.float64)

    if sig_np.ndim == 1 and sig_np.shape == (m_dim,):
        if bool(np.any(sig_np <= 0.0)):
            raise ValueError("Per-observation std vector sigma must be strictly positive.")
        return np.asarray(jac_np / sig_np[:, None], dtype=np.float64)

    if sig_np.ndim == 2 and sig_np.shape == (m_dim, m_dim):
        sym_sig = 0.5 * (sig_np + sig_np.T)
        if float(np.max(np.abs(sig_np - sym_sig))) > 1e-12 * max(1.0, float(np.max(np.abs(sig_np)))):
            raise ValueError("Covariance matrix sigma must be symmetric.")
        try:
            chol_l = np.linalg.cholesky(sym_sig)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Covariance matrix sigma must be strictly positive definite.") from exc
        whitened = sp_linalg.solve_triangular(chol_l, jac_np, lower=True, check_finite=True)
        return np.asarray(whitened, dtype=np.float64)

    raise ValueError(
        f"Unsupported sigma shape {sig_np.shape} for observation shape {obs_shape} (flattened M={m_dim})."
    )


def _mode_param_mask(
    vt_rows: np.ndarray[Any, np.dtype[np.float64]],
    col_norms: np.ndarray[Any, np.dtype[np.float64]],
    tol: float,
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """Map singular vectors onto affected parameters robustly across unit scales."""
    p_dim = col_norms.shape[0]
    if vt_rows.shape[0] == 0:
        return np.zeros((p_dim,), dtype=np.bool_)
    raw_loadings = np.abs(vt_rows)
    mask: np.ndarray[Any, np.dtype[np.bool_]] = np.asarray(np.max(raw_loadings, axis=0) > tol, dtype=np.bool_)
    weighted = raw_loadings * col_norms[None, :]
    row_norms = np.linalg.norm(weighted, axis=1)
    valid_rows = row_norms > 0.0
    if bool(np.any(valid_rows)):
        rel_contrib = weighted[valid_rows, :] / row_norms[valid_rows, None]
        mask = np.asarray(mask | (np.max(rel_contrib, axis=0) > tol), dtype=np.bool_)
    return mask


@dataclass(frozen=True)
class FisherIdentifiabilityResult:
    """Result of Gauss--Newton Fisher Information SVD identifiability diagnostics."""

    fisher_matrix: np.ndarray[Any, np.dtype[np.float64]]
    jacobian: np.ndarray[Any, np.dtype[np.float64]]
    whitened_jacobian: np.ndarray[Any, np.dtype[np.float64]]
    jacobian_singular_values: np.ndarray[Any, np.dtype[np.float64]]
    fim_singular_values: np.ndarray[Any, np.dtype[np.float64]]
    right_singular_vectors: np.ndarray[Any, np.dtype[np.float64]]
    jacobian_condition_number: float
    fim_condition_number: float
    effective_rank: int
    cramer_rao_bounds: np.ndarray[Any, np.dtype[np.float64]]
    pinv_cramer_rao_bounds: np.ndarray[Any, np.dtype[np.float64]]
    covariance_pinv: np.ndarray[Any, np.dtype[np.float64]]
    param_names: tuple[str, ...]
    param_values: np.ndarray[Any, np.dtype[np.float64]]
    identifiable_params: np.ndarray[Any, np.dtype[np.bool_]]
    sloppy_params: np.ndarray[Any, np.dtype[np.bool_]]
    unidentifiable_mode_mask: np.ndarray[Any, np.dtype[np.bool_]]
    sloppy_mode_mask: np.ndarray[Any, np.dtype[np.bool_]]
    unidentifiable_directions: np.ndarray[Any, np.dtype[np.float64]]
    sloppy_directions: np.ndarray[Any, np.dtype[np.float64]]
    flagged_unidentifiable: bool
    flagged_sloppy: bool
    warnings: tuple[str, ...]

    def cramer_rao_dict(self) -> dict[str, float]:
        """Return mapping ``param_name -> Cramér-Rao 1-sigma uncertainty bound``."""
        return {
            name: float(val)
            for name, val in zip(self.param_names, self.cramer_rao_bounds, strict=True)
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar and spectrum summaries into a JSON-compatible dictionary."""
        return {
            "param_names": list(self.param_names),
            "param_values": [float(v) for v in self.param_values],
            "jacobian_singular_values": [float(v) for v in self.jacobian_singular_values],
            "fim_singular_values": [float(v) for v in self.fim_singular_values],
            "jacobian_condition_number": float(self.jacobian_condition_number),
            "fim_condition_number": float(self.fim_condition_number),
            "effective_rank": int(self.effective_rank),
            "cramer_rao_bounds": [float(v) for v in self.cramer_rao_bounds],
            "pinv_cramer_rao_bounds": [float(v) for v in self.pinv_cramer_rao_bounds],
            "identifiable_params": [bool(v) for v in self.identifiable_params],
            "sloppy_params": [bool(v) for v in self.sloppy_params],
            "flagged_unidentifiable": bool(self.flagged_unidentifiable),
            "flagged_sloppy": bool(self.flagged_sloppy),
            "warnings": list(self.warnings),
        }

    def summary(self) -> str:
        """Return a human-readable summary of FIM spectrum, CRBs, and flagged directions."""
        lines = [
            "Fisher Information SVD Identifiability Report",
            f"  params={len(self.param_names)}, effective_rank={self.effective_rank}, "
            f"cond(J)={self.jacobian_condition_number:.3e}, cond(F)={self.fim_condition_number:.3e}",
            f"  flagged_unidentifiable={self.flagged_unidentifiable}, flagged_sloppy={self.flagged_sloppy}",
        ]
        for idx, name in enumerate(self.param_names):
            crb = self.cramer_rao_bounds[idx]
            crb_str = "inf (UNIDENTIFIABLE)" if not math.isfinite(crb) else f"{crb:.6e}"
            flag = "SLOPPY" if self.sloppy_params[idx] and self.identifiable_params[idx] else (
                "OK" if self.identifiable_params[idx] else "UNIDENTIFIABLE"
            )
            lines.append(
                f"  - {name} = {self.param_values[idx]:.6e} | CRB_1sigma = {crb_str} [{flag}]"
            )
        for msg in self.warnings:
            lines.append(f"  ! {msg}")
        return "\n".join(lines)


def fisher_information_svd(
    predict_fn: Callable[[PyTree], Array],
    params: PyTree,
    *,
    sigma: ArrayLike = 1.0,
    param_names: Sequence[str] | None = None,
    filter_spec: PyTree | Callable[[Any], bool] | None = None,
    unidentifiable_rtol: float = 1e-8,
    sloppy_rtol: float = 1e-3,
    direction_loading_tol: float = 1e-3,
    jac_mode: JacMode = "rev",
) -> FisherIdentifiabilityResult:
    """Compute exact Gauss--Newton FIM ``J^T Sigma^-1 J`` and SVD identifiability diagnostics.

    Uses ``jax.jacrev`` by default so predictions built on Phase 2 ``@jax.custom_vjp``
    IFT integrators differentiate cleanly without requiring forward-mode ``custom_jvp``.
    """
    enable_float64()
    if unidentifiable_rtol < 0.0 or not math.isfinite(unidentifiable_rtol):
        raise ValueError(f"unidentifiable_rtol must be finite and >= 0, got {unidentifiable_rtol!r}.")
    if sloppy_rtol < unidentifiable_rtol or not math.isfinite(sloppy_rtol):
        raise ValueError(
            f"sloppy_rtol must be finite and >= unidentifiable_rtol ({unidentifiable_rtol!r}), "
            f"got {sloppy_rtol!r}."
        )
    if direction_loading_tol < 0.0 or direction_loading_tol > 1.0:
        raise ValueError(
            f"direction_loading_tol must lie in [0, 1], got {direction_loading_tol!r}."
        )
    if jac_mode not in ("rev", "fwd"):
        raise ValueError(f"jac_mode must be 'rev' or 'fwd', got {jac_mode!r}.")

    spec = eqx.is_inexact_array if filter_spec is None else filter_spec
    dyn_params, static_params = eqx.partition(params, spec)
    assert_float64(dyn_params, name="params")
    theta0, unravel_fn = ravel_pytree(dyn_params)
    p_dim = int(theta0.shape[0])
    if p_dim < 1:
        raise ValueError("params contains no differentiable float64 leaves.")
    if not bool(np.all(np.isfinite(np.asarray(theta0, dtype=np.float64)))):
        raise ValueError("params contains NaN or Inf.")

    y0 = as_f64(assert_float64(predict_fn(params), name="predict_fn(params)"))
    obs_shape = tuple(int(d) for d in y0.shape)
    m_dim = int(y0.size)
    if m_dim < 1:
        raise ValueError("predict_fn(params) returned an empty observation array.")
    if not bool(np.all(np.isfinite(np.asarray(y0, dtype=np.float64)))):
        raise ValueError("predict_fn(params) contains NaN or Inf.")

    def _flat_predict(theta_vec: Array) -> Array:
        p_full = eqx.combine(unravel_fn(theta_vec), static_params)
        pred = as_f64(predict_fn(p_full))
        return jnp.ravel(pred)

    jac_fn = jax.jacrev(_flat_predict) if jac_mode == "rev" else jax.jacfwd(_flat_predict)
    jac_raw = jax.jit(jac_fn)(as_f64(theta0))
    assert_float64(jac_raw, name="fim_jacobian")
    jac_np = np.asarray(jac_raw, dtype=np.float64).reshape((m_dim, p_dim))
    if not bool(np.all(np.isfinite(jac_np))):
        raise ValueError("Jacobian contains NaN or Inf.")

    j_white = _whiten_jacobian(jac_np, sigma=sigma, obs_shape=obs_shape)
    fim_np = j_white.T @ j_white
    fim_np = 0.5 * (fim_np + fim_np.T)

    # SVD of whitened Jacobian avoids squaring the condition number in small singular values.
    _u, s_raw, vt_full = np.linalg.svd(j_white, full_matrices=True)
    s_jac = np.zeros((p_dim,), dtype=np.float64)
    s_jac[: s_raw.shape[0]] = s_raw
    fim_sv = s_jac * s_jac

    s_max = float(s_jac[0])
    s_min = float(s_jac[-1])
    if s_max <= 0.0 or not math.isfinite(s_max):
        cond_j = float("inf")
        cond_f = float("inf")
        unid_modes = np.ones((p_dim,), dtype=bool)
        slop_modes = np.ones((p_dim,), dtype=bool)
    else:
        cond_j = float("inf") if s_min == 0.0 else float(s_max / s_min)
        cond_f = float("inf") if fim_sv[-1] == 0.0 else float(fim_sv[0] / fim_sv[-1])
        num_tol = max(unidentifiable_rtol, max(m_dim, p_dim) * float(np.finfo(np.float64).eps))
        unid_modes = s_jac <= (num_tol * s_max)
        slop_modes = s_jac <= (max(sloppy_rtol, num_tol) * s_max)

    ident_modes = ~unid_modes
    effective_rank = int(np.sum(ident_modes))

    if effective_rank > 0:
        v_ident = vt_full[ident_modes, :]
        inv_sv = 1.0 / fim_sv[ident_modes]
        cov_pinv = (v_ident.T * inv_sv[None, :]) @ v_ident
        cov_pinv = 0.5 * (cov_pinv + cov_pinv.T)
    else:
        cov_pinv = np.zeros((p_dim, p_dim), dtype=np.float64)

    pinv_crb = np.sqrt(np.maximum(np.diag(cov_pinv), 0.0))

    ident_params = np.ones((p_dim,), dtype=bool)
    slop_params = np.zeros((p_dim,), dtype=bool)
    crb = pinv_crb.copy()

    col_norms = np.linalg.norm(j_white, axis=0)
    if bool(np.any(unid_modes)):
        unid_param_mask = _mode_param_mask(vt_full[unid_modes, :], col_norms, direction_loading_tol)
        if s_max <= 0.0:
            unid_param_mask[:] = True
        ident_params = ~unid_param_mask
        crb[unid_param_mask] = np.inf

    if bool(np.any(slop_modes)):
        slop_params = _mode_param_mask(vt_full[slop_modes, :], col_norms, direction_loading_tol)

    if param_names is None:
        resolved_names = _infer_param_names(dyn_params, p_dim)
    else:
        resolved_names = tuple(str(n) for n in param_names)
        if len(resolved_names) != p_dim:
            raise ValueError(
                f"Expected {p_dim} param_names to match flattened parameter count, got {len(resolved_names)}."
            )

    unid_dirs = vt_full[unid_modes, :]
    slop_dirs = vt_full[slop_modes, :]
    flagged_unid = bool(np.any(unid_modes))
    flagged_slop = bool(np.any(slop_modes))

    warnings_list: list[str] = []
    if flagged_unid:
        bad_names = [n for n, ok in zip(resolved_names, ident_params, strict=True) if not ok]
        warnings_list.append(
            f"Detected {int(np.sum(unid_modes))} unidentifiable singular direction(s) "
            f"(effective_rank={effective_rank}/{p_dim}); affected parameters: {bad_names}."
        )
    if flagged_slop:
        slop_names = [n for n, fl in zip(resolved_names, slop_params, strict=True) if fl]
        warnings_list.append(
            f"Detected {int(np.sum(slop_modes))} sloppy/ill-conditioned singular direction(s) "
            f"(cond(J)={cond_j:.3e}, cond(F)={cond_f:.3e}); affected parameters: {slop_names}."
        )

    return FisherIdentifiabilityResult(
        fisher_matrix=fim_np,
        jacobian=jac_np,
        whitened_jacobian=j_white,
        jacobian_singular_values=s_jac,
        fim_singular_values=fim_sv,
        right_singular_vectors=vt_full,
        jacobian_condition_number=cond_j,
        fim_condition_number=cond_f,
        effective_rank=effective_rank,
        cramer_rao_bounds=crb,
        pinv_cramer_rao_bounds=pinv_crb,
        covariance_pinv=cov_pinv,
        param_names=resolved_names,
        param_values=np.asarray(theta0, dtype=np.float64),
        identifiable_params=ident_params,
        sloppy_params=slop_params,
        unidentifiable_mode_mask=unid_modes,
        sloppy_mode_mask=slop_modes,
        unidentifiable_directions=unid_dirs,
        sloppy_directions=slop_dirs,
        flagged_unidentifiable=flagged_unid,
        flagged_sloppy=flagged_slop,
        warnings=tuple(warnings_list),
    )


def trajectory_fisher_information_svd(
    model: StructuredGenericModel | AnySystem | Callable[[PyTree], AnySystem],
    observations: TrajectoryObservation | Sequence[TrajectoryObservation] | tuple[ArrayLike, ArrayLike],
    *,
    params: PyTree = None,
    integrator: Integrator | None = None,
    obs_fn: Callable[[Array], Array] | None = None,
    sigma: ArrayLike = 1.0,
    param_names: Sequence[str] | None = None,
    filter_spec: PyTree | Callable[[Any], bool] | None = None,
    unidentifiable_rtol: float = 1e-8,
    sloppy_rtol: float = 1e-3,
    direction_loading_tol: float = 1e-3,
    jac_mode: JacMode = "rev",
) -> FisherIdentifiabilityResult:
    """Evaluate Gauss--Newton FIM identifiability along trajectory rollouts via IFT adjoints."""
    enable_float64()
    if integrator is None:
        from dgeneric.integrators.discrete_gradient import DiscreteGradientIntegrator

        integ: Integrator = DiscreteGradientIntegrator()
    else:
        integ = integrator
    obs_tuple = _normalize_observations(observations)
    is_builder = callable(model) and not isinstance(
        model, (StructuredGenericModel, GenericSystem, GeneralizedGenericSystem, PortGenericSystem)
    )

    if params is None:
        if is_builder:
            raise ValueError("params must be supplied when model is a callable builder(params).")
        target = model
        resolved_spec = (
            model.trainable_filter_spec()
            if filter_spec is None and isinstance(model, StructuredGenericModel)
            else filter_spec
        )

        def _predict_from_model(m: Any) -> Array:
            sys = _resolve_system_from_model(m, None)
            preds = _predict_observations_grouped(
                integ, sys, obs_tuple, pass_params=None, obs_fn=obs_fn
            )
            return jnp.concatenate([jnp.ravel(p) for p in preds], axis=0)

        return fisher_information_svd(
            _predict_from_model,
            target,
            sigma=sigma,
            param_names=param_names,
            filter_spec=resolved_spec,
            unidentifiable_rtol=unidentifiable_rtol,
            sloppy_rtol=sloppy_rtol,
            direction_loading_tol=direction_loading_tol,
            jac_mode=jac_mode,
        )

    assert_float64(params, name="params")

    def _predict_from_params(p: PyTree) -> Array:
        sys = _resolve_system_from_model(model, p)
        pass_params = None if is_builder else p
        preds = _predict_observations_grouped(
            integ, sys, obs_tuple, pass_params=pass_params, obs_fn=obs_fn
        )
        return jnp.concatenate([jnp.ravel(p_arr) for p_arr in preds], axis=0)

    return fisher_information_svd(
        _predict_from_params,
        params,
        sigma=sigma,
        param_names=param_names,
        filter_spec=filter_spec,
        unidentifiable_rtol=unidentifiable_rtol,
        sloppy_rtol=sloppy_rtol,
        direction_loading_tol=direction_loading_tol,
        jac_mode=jac_mode,
    )


__all__ = [
    "FisherIdentifiabilityResult",
    "JacMode",
    "fisher_information_svd",
    "trajectory_fisher_information_svd",
]
