"""Stochastic GENERIC integrators with exact/RFD Ito drift and discrete-FDT balance.

Implements the Ito Stochastic GENERIC SDE (Ottinger 1998, 2005; Delong et al. 2013, 2014;
Shang & Ottinger 2020):

.. math::

    \\mathrm{d}z = \\Big(L(z)\\nabla E(z) + M(z)\\nabla S(z)
        + k_B \\nabla \\cdot M(z) + k_B \\nabla \\cdot L(z)
        + G_{\\text{port}}(z, u_{\\text{ext}})\\Big)\\,\\mathrm{d}t
        + \\sqrt{2 k_B}\\,B(z)\\,\\mathrm{d}W_t,

where :math:`B(z) B(z)^\\top = M(z)` is evaluated strictly matrix-free via
``onsager.noise_mv(z, dW, params=params, grad_e=grad_e)`` so pathwise degeneracy
:math:`\\nabla E^\\top B\\,\\mathrm{d}W = 0` holds in every realization.

Divergence convention (column contraction :math:`(\\nabla \\cdot A)_j = \\sum_i \\partial_i A_{ij}`):
  - For symmetric :math:`M = M^\\top`: :math:`(\\nabla \\cdot M)_i = \\sum_j \\partial_j M_{ij}`.
  - For skew-symmetric :math:`L = -L^\\top`: :math:`(\\nabla \\cdot L)_j = \\sum_i \\partial_i L_{ij} = -\\sum_i \\partial_i L_{ji}`.

With this convention, the stationary Fokker--Planck current vanishes identically for both
microcanonical GENERIC equilibria (:math:`\\nabla \\cdot L = 0`, :math:`\\rho_{\\text{eq}} \\propto \\delta(E - E_0) e^{S / k_B}`)
and canonical/isothermal equilibria (:math:`\\rho_{\\text{eq}} \\propto e^{(S - E)/k_B}` or :math:`e^{-H / k_B}`)
even when :math:`L(z)` has non-zero state-dependent divergence.
"""

from __future__ import annotations

import math
from typing import Any, Literal, TypeAlias, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.core.discrete_grad import DiscreteGradient, GonzalezDiscreteGradient
from dgeneric.core.operators import (
    OnsagerOperator,
    PoissonOperator,
    ZeroOnsagerOperator,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import wrap_pytree_callable
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.inference.adjoint import (
    LinearSolverMode,
    solve_linear_operator,
    validate_solver_settings,
)
from dgeneric.integrators.base import (
    AnySystem,
    EnergyEntropyLedger,
    PortInputFn,
    coerce_flat_state,
    max_casimir_drift,
    unpack_system,
    validate_dt,
    validate_time_grid,
)
from dgeneric.integrators.discrete_gradient import (
    discrete_generic_flux_and_rates,
    validate_initial_positivity,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree: TypeAlias = Any
DriftMode: TypeAlias = Literal["exact", "rfd"]
RFDDistribution: TypeAlias = Literal["rademacher", "normal"]
StochasticMethod: TypeAlias = Literal[
    "implicit_midpoint",
    "explicit_midpoint",
    "euler_maruyama",
    "sris",
]
IrreversibleStochasticMethod: TypeAlias = Literal[
    "implicit_midpoint",
    "explicit_midpoint",
    "euler_maruyama",
]
StochasticReversibleMode: TypeAlias = Literal["implicit_midpoint", "discrete_gradient"]

_EXACT_DIV_VMAP_CUTOFF: int = 128


def _unpack_stochastic_system(
    system: AnySystem,
) -> tuple[GenericSystem, PortGenericSystem | None]:
    """Extract ``GenericSystem`` base and optional ``PortGenericSystem`` wrapper."""
    base_sys, port_sys = unpack_system(system)
    if isinstance(base_sys, GeneralizedGenericSystem):
        raise TypeError(
            "Stochastic GENERIC integrators require a GenericSystem (or PortGenericSystem "
            "wrapping a GenericSystem) with a linear OnsagerOperator implementing noise_mv; "
            "got GeneralizedGenericSystem."
        )
    return base_sys, port_sys


def _validate_noise_support(base_sys: GenericSystem, k_B: float) -> None:
    """Validate that an active thermal bath (k_B > 0) has a compatible noise factor."""
    if (
        k_B > 0.0
        and not isinstance(base_sys.onsager, ZeroOnsagerOperator)
        and base_sys.onsager.noise_dim < 1
    ):
        raise ValueError(
            f"Stochastic integration with k_B={k_B} requires onsager.noise_dim >= 1 "
            f"for FDT-consistent noise (or ZeroOnsagerOperator for purely reversible flow); "
            f"got {type(base_sys.onsager).__name__} with noise_dim={base_sys.onsager.noise_dim}."
        )


def _resolve_prng_key(
    default_key: Array | None,
    key: Array | None,
    seed: int | None,
) -> tuple[Array, int | None]:
    """Resolve explicit ``key`` / ``seed`` or fall back to module-stored ``default_key``."""
    if key is not None and seed is not None:
        raise ValueError("Provide at most one of 'key' or 'seed', not both.")
    if key is not None:
        if not isinstance(key, jax.Array):
            raise TypeError(f"PRNG key must be a JAX Array, got {type(key)!r}.")
        return key, None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an integer, got {seed!r}.")
        return jax.random.PRNGKey(seed), seed
    if default_key is not None:
        return default_key, None
    raise ValueError(
        "A JAX PRNG key is required for stochastic integration: pass key=..., seed=..., "
        "or configure key=... on the integrator."
    )


def _sample_rfd_probe(
    key: Array,
    dim: int,
    distribution: RFDDistribution,
) -> Array:
    """Draw a zero-mean, identity-covariance float64 RFD probe vector of shape ``(dim,)``."""
    if distribution == "rademacher":
        bits = jax.random.bernoulli(key, p=0.5, shape=(dim,))
        probe = jnp.where(bits, 1.0, -1.0).astype(jnp.float64)
        return assert_float64(probe, name="rfd_probe")
    if distribution == "normal":
        probe = jax.random.normal(key, shape=(dim,), dtype=jnp.float64)
        return assert_float64(probe, name="rfd_probe")
    raise ValueError(
        f"rfd_distribution must be 'rademacher' or 'normal', got {distribution!r}."
    )


def _sample_wiener_normal(key: Array, noise_dim: int) -> Array:
    """Draw standard Gaussian ``W ~ N(0, I_{noise_dim})`` strictly in IEEE-754 float64."""
    if noise_dim == 0:
        return jnp.zeros((0,), dtype=jnp.float64)
    w = jax.random.normal(key, shape=(noise_dim,), dtype=jnp.float64)
    return assert_float64(w, name="wiener_normal")


def _row_divergence_exact(
    mv_of_z_v: Any,
    z: Array,
) -> Array:
    """Compute exact row divergence ``sum_k d(A(z) e_k)/dz_k`` via ``jax.jvp`` in O(N^2) or O(N) RAM."""
    dim = int(z.shape[0])
    if dim <= _EXACT_DIV_VMAP_CUTOFF:
        basis = jnp.eye(dim, dtype=jnp.float64)

        def _dir_deriv(e_k: Array) -> Array:
            _, jv = jax.jvp(lambda zz: mv_of_z_v(zz, e_k), (z,), (e_k,))
            return jnp.asarray(jv, dtype=jnp.float64)

        div_vec = jnp.sum(jax.vmap(_dir_deriv)(basis), axis=0)
        return assert_float64(div_vec, name="exact_row_divergence")

    # Matrix-free O(N) memory path for larger state dimensions
    def _body(idx: Array, acc: Array) -> Array:
        e_k = jnp.zeros((dim,), dtype=jnp.float64).at[idx].set(1.0)
        _, jv = jax.jvp(lambda zz: mv_of_z_v(zz, e_k), (z,), (e_k,))
        return acc + jnp.asarray(jv, dtype=jnp.float64)

    init = jnp.zeros((dim,), dtype=jnp.float64)
    div_loop: Array = jnp.asarray(jax.lax.fori_loop(0, dim, _body, init), dtype=jnp.float64)
    return assert_float64(div_loop, name="exact_row_divergence")


def compute_onsager_divergence_exact(
    system: AnySystem,
    z: Array,
    params: PyTree = None,
) -> Array:
    """Compute exact Onsager divergence :math:`(\\nabla \\cdot M)_i(z) = \\sum_j \\partial_j M_{ij}(z; \\nabla E(z))`.

    Differentiates through both explicit state dependence of ``M`` and implicit state dependence
    via ``grad_e = potentials.grad_energy(z, params)``. If the operator exposes an analytical
    ``divergence(z, params=..., grad_e=...)`` method, it is used directly.
    """
    enable_float64()
    base_sys, _ = _unpack_stochastic_system(system)
    assert_float64(z, name="z")
    if params is not None:
        assert_float64(params, name="params")
    z_f64 = as_f64(z)

    onsager: OnsagerOperator = base_sys.onsager
    if isinstance(onsager, ZeroOnsagerOperator):
        return jnp.zeros_like(z_f64)

    pots = base_sys.potentials
    analytical_fn = getattr(onsager, "divergence", None)
    if callable(analytical_fn):
        grad_e = pots.grad_energy(z_f64, params)
        out = analytical_fn(z_f64, params=params, grad_e=grad_e)
        return as_f64(assert_float64(out, name="onsager_div_analytical"))

    def _m_mv(zz: Array, vec: Array) -> Array:
        ge = pots.grad_energy(zz, params)
        return onsager.mv(zz, vec, params=params, grad_e=ge)

    return assert_float64(_row_divergence_exact(_m_mv, z_f64), name="onsager_div_exact")


def compute_poisson_divergence_exact(
    system: AnySystem,
    z: Array,
    params: PyTree = None,
) -> Array:
    """Compute exact Poisson column divergence :math:`(\\nabla \\cdot L)_j(z) = \\sum_i \\partial_i L_{ij}(z; \\nabla S(z))`.

    Because :math:`L^\\top = -L`, column divergence equals the negative of row divergence:
    :math:`\\sum_i \\partial_i L_{ij} = -\\sum_i \\partial_i L_{ji}`. Differentiates through
    both explicit state dependence of ``L`` and implicit dependence via ``grad_s``.
    """
    enable_float64()
    base_sys, _ = _unpack_stochastic_system(system)
    assert_float64(z, name="z")
    if params is not None:
        assert_float64(params, name="params")
    z_f64 = as_f64(z)

    poisson: PoissonOperator = base_sys.poisson
    if isinstance(poisson, ZeroPoissonOperator):
        return jnp.zeros_like(z_f64)

    pots = base_sys.potentials
    analytical_fn = getattr(poisson, "divergence", None)
    if callable(analytical_fn):
        grad_s = pots.grad_entropy(z_f64, params)
        out = analytical_fn(z_f64, params=params, grad_s=grad_s)
        return as_f64(assert_float64(out, name="poisson_div_analytical"))

    def _l_mv(zz: Array, vec: Array) -> Array:
        gs = pots.grad_entropy(zz, params)
        return poisson.mv(zz, vec, params=params, grad_s=gs)

    # Column divergence of skew-symmetric L equals -row_divergence(L)
    return assert_float64(-_row_divergence_exact(_l_mv, z_f64), name="poisson_div_exact")


def _stochastic_newton_solve(
    residual_fn: Any,
    z_init: Array,
    *,
    newton_tol: float = 1e-13,
    max_newton_iters: int = 25,
    linear_solver: LinearSolverMode = "auto",
    dense_cutoff: int = 256,
    positive_mask: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Damped Newton solver with iterative refinement for stiff implicit stochastic steps.

    Unlike unscaled residual checks that stall at ``O(kappa * eps_mach)`` on high-CFL
    stiff linear/nonlinear systems, this solver performs iterative refinement until the
    Newton update ``||delta||_inf <= 1e-14 * (1 + ||z||_inf)`` (reducing forward solution
    error from ``O(kappa * eps_mach)`` to ``O(eps_mach)`` in 2-3 iterations) while strictly
    enforcing ``positive_mask`` and finite Armijo progress.
    """
    enable_float64()
    assert_float64(z_init, name="z_init")

    r0: Array = jnp.asarray(residual_fn(z_init), dtype=jnp.float64)
    assert_float64(r0, name="initial_residual")
    res0_inf = jnp.max(jnp.abs(r0))
    res_scale = jnp.maximum(jnp.asarray(1.0, dtype=jnp.float64), res0_inf)
    init_done = res0_inf <= 1e-15 * (1.0 + jnp.max(jnp.abs(z_init)))

    def _domain_valid(z_cand: Array) -> Array:
        finite_z = jnp.all(jnp.isfinite(z_cand))
        if positive_mask is None:
            return finite_z
        pos_ok = jnp.all(jnp.where(positive_mask, z_cand > 0.0, True))
        return finite_z & pos_ok

    init_state = (
        z_init,
        r0,
        res0_inf,
        jnp.asarray(0, dtype=jnp.int32),
        init_done,
    )

    def _cond(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        _z_c, _r_c, _res_c, it_c, done_c = state
        return (~done_c) & (it_c < max_newton_iters)

    def _body(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        z_c, r_c, res_c, it_c, _done_c = state

        def _jvp_mv(v: Array) -> Array:
            _, jv = jax.jvp(residual_fn, (z_c,), (v,))
            return jnp.asarray(jv, dtype=jnp.float64)

        def _dense_jac() -> Array:
            jac: Array = jax.jacfwd(residual_fn)(z_c)
            return jnp.asarray(jac, dtype=jnp.float64)

        delta = solve_linear_operator(
            _jvp_mv,
            r_c,
            dense_matrix_fn=_dense_jac,
            linear_solver=linear_solver,
            dense_cutoff=dense_cutoff,
            gmres_tol=min(1e-13, 0.01 * newton_tol),
            regularize_singular=True,
        )
        delta_finite = jnp.all(jnp.isfinite(delta))
        safe_delta = jnp.where(delta_finite, delta, jnp.zeros_like(z_c))

        ls_init = (
            jnp.asarray(1.0, dtype=jnp.float64),
            z_c,
            r_c,
            res_c,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(False),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def _ls_cond(
            ls_state: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> Array:
            _alpha, _zb, _rb, _resb, _stepb, accepted, ls_it = ls_state
            return (~accepted) & (ls_it < 12) & delta_finite

        def _ls_body(
            ls_state: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            alpha, z_best, r_best, res_best, step_best, _accepted, ls_it = ls_state
            step_vec = alpha * safe_delta
            z_cand = z_c - step_vec
            dom_ok = _domain_valid(z_cand)

            def _eval_cand(_: None) -> tuple[Array, Array]:
                r_try: Array = jnp.asarray(residual_fn(z_cand), dtype=jnp.float64)
                res_try = jnp.max(jnp.abs(r_try))
                valid_try = jnp.all(jnp.isfinite(r_try))
                return (
                    jnp.where(valid_try, r_try, r_c),
                    jnp.where(valid_try, res_try, jnp.asarray(jnp.inf, dtype=jnp.float64)),
                )

            r_cand, res_cand = jax.lax.cond(
                dom_ok,
                _eval_cand,
                lambda _: (r_c, jnp.asarray(jnp.inf, dtype=jnp.float64)),
                operand=None,
            )
            step_norm = jnp.max(jnp.abs(step_vec))
            z_scale = 1.0 + jnp.max(jnp.abs(z_c))
            armijo_ok = dom_ok & (
                (res_cand <= (1.0 - 1e-4 * alpha) * res_c)
                | (res_cand <= newton_tol)
                | ((step_norm <= 1e-14 * z_scale) & (res_cand <= 2.0 * res_c))
            )
            improved = dom_ok & (res_cand < res_best)
            take = armijo_ok | improved

            return (
                0.5 * alpha,
                jnp.where(take, z_cand, z_best),
                jnp.where(take, r_cand, r_best),
                jnp.where(take, res_cand, res_best),
                jnp.where(take, step_norm, step_best),
                armijo_ok,
                ls_it + 1,
            )

        _fa, z_next, r_next, res_next, step_taken, accepted_ls, _ls_it = jax.lax.while_loop(
            _ls_cond, _ls_body, ls_init
        )
        z_scale_next = 1.0 + jnp.max(jnp.abs(z_next))
        exact_zero = res_next <= 1e-15 * z_scale_next
        refined_ok = (step_taken <= 1e-14 * z_scale_next) & (
            res_next <= jnp.maximum(newton_tol, 1e-13 * res_scale)
        )
        made_progress = accepted_ls | (res_next < res_c)
        stalled = (~delta_finite) | (~made_progress)
        done_next = exact_zero | refined_ok | stalled
        return z_next, r_next, res_next, it_c + 1, done_next

    z_star, _r_star, res_star, iters_i32, _done = jax.lax.while_loop(_cond, _body, init_state)
    return (
        assert_float64(z_star, name="z_star"),
        assert_float64(jnp.asarray(iters_i32, dtype=jnp.float64), name="newton_iters"),
        assert_float64(jnp.asarray(res_star, dtype=jnp.float64), name="newton_residual"),
    )


def compute_onsager_divergence_rfd(
    system: AnySystem,
    z: Array,
    key: Array,
    *,
    params: PyTree = None,
    rfd_eps: float = 1e-6,
    distribution: RFDDistribution = "rademacher",
    rfd_samples: int = 1,
) -> Array:
    """Centered 2nd-order O(N) Delong--Donev Random Finite Difference estimator for :math:`\\nabla \\cdot M`.

    Evaluates:

    .. math::

        \\widehat{\\nabla \\cdot M}_{\\text{RFD}}(z; \\tilde{W})
        = \\frac{M(z + \\delta \\tilde{W})\\tilde{W} - M(z - \\delta \\tilde{W})\\tilde{W}}{2\\delta},

    with :math:`\\mathbb{E}[\\tilde{W}\\tilde{W}^\\top] = I_N`, strictly matrix-free in two ``mv``
    evaluations per probe with :math:`O(\\delta^2)` bias and exact pathwise linear-invariant
    conservation. Setting ``rfd_samples > 1`` averages ``rfd_samples`` independent probes via
    ``jax.vmap`` to reduce RFD variance by ``1 / rfd_samples``.
    """
    enable_float64()
    base_sys, _ = _unpack_stochastic_system(system)
    assert_float64(z, name="z")
    if params is not None:
        assert_float64(params, name="params")
    z_f64 = as_f64(z)

    onsager = base_sys.onsager
    if isinstance(onsager, ZeroOnsagerOperator):
        return jnp.zeros_like(z_f64)

    eps = as_f64(rfd_eps)
    dim = int(z_f64.shape[0])
    pots = base_sys.potentials

    def _single_probe(subkey: Array) -> Array:
        w_tilde = _sample_rfd_probe(subkey, dim, distribution)
        z_plus = z_f64 + eps * w_tilde
        z_minus = z_f64 - eps * w_tilde
        ge_plus = pots.grad_energy(z_plus, params)
        ge_minus = pots.grad_energy(z_minus, params)
        mv_plus = onsager.mv(z_plus, w_tilde, params=params, grad_e=ge_plus)
        mv_minus = onsager.mv(z_minus, w_tilde, params=params, grad_e=ge_minus)
        return (mv_plus - mv_minus) / (2.0 * eps)

    if rfd_samples == 1:
        return assert_float64(_single_probe(key), name="onsager_div_rfd")
    subkeys = jax.random.split(key, rfd_samples)
    est = jnp.mean(jax.vmap(_single_probe)(subkeys), axis=0)
    return assert_float64(est, name="onsager_div_rfd")


def compute_poisson_divergence_rfd(
    system: AnySystem,
    z: Array,
    key: Array,
    *,
    params: PyTree = None,
    rfd_eps: float = 1e-6,
    distribution: RFDDistribution = "rademacher",
    rfd_samples: int = 1,
) -> Array:
    """Centered 2nd-order O(N) Delong--Donev RFD estimator for Poisson column divergence :math:`\\nabla \\cdot L`.

    Evaluates:

    .. math::

        \\widehat{\\nabla \\cdot L}_{\\text{RFD}}(z; \\tilde{W})
        = -\\frac{L(z + \\delta \\tilde{W})\\tilde{W} - L(z - \\delta \\tilde{W})\\tilde{W}}{2\\delta},

    matching the skew-symmetric column contraction :math:`(\\nabla \\cdot L)_j = \\sum_i \\partial_i L_{ij}`.
    """
    enable_float64()
    base_sys, _ = _unpack_stochastic_system(system)
    assert_float64(z, name="z")
    if params is not None:
        assert_float64(params, name="params")
    z_f64 = as_f64(z)

    poisson = base_sys.poisson
    if isinstance(poisson, ZeroPoissonOperator):
        return jnp.zeros_like(z_f64)

    eps = as_f64(rfd_eps)
    dim = int(z_f64.shape[0])
    pots = base_sys.potentials

    def _single_probe(subkey: Array) -> Array:
        w_tilde = _sample_rfd_probe(subkey, dim, distribution)
        z_plus = z_f64 + eps * w_tilde
        z_minus = z_f64 - eps * w_tilde
        gs_plus = pots.grad_entropy(z_plus, params)
        gs_minus = pots.grad_entropy(z_minus, params)
        lv_plus = poisson.mv(z_plus, w_tilde, params=params, grad_s=gs_plus)
        lv_minus = poisson.mv(z_minus, w_tilde, params=params, grad_s=gs_minus)
        return -(lv_plus - lv_minus) / (2.0 * eps)

    if rfd_samples == 1:
        return assert_float64(_single_probe(key), name="poisson_div_rfd")
    subkeys = jax.random.split(key, rfd_samples)
    est = jnp.mean(jax.vmap(_single_probe)(subkeys), axis=0)
    return assert_float64(est, name="poisson_div_rfd")


def compute_ito_drift(
    system: AnySystem,
    z: Array,
    *,
    k_B: float,
    drift_mode: DriftMode = "exact",
    key: Array | None = None,
    params: PyTree = None,
    rfd_eps: float = 1e-6,
    rfd_distribution: RFDDistribution = "rademacher",
    rfd_samples: int = 1,
    include_div_m: bool = True,
    include_div_l: bool = True,
) -> Array:
    """Evaluate total Ito thermal divergence drift :math:`k_B \\nabla \\cdot M(z) + k_B \\nabla \\cdot L(z)`."""
    enable_float64()
    assert_float64(z, name="z")
    z_f64 = as_f64(z)
    if k_B == 0.0 or (not include_div_m and not include_div_l):
        return jnp.zeros_like(z_f64)

    kb_f64 = as_f64(k_B)
    if drift_mode == "exact":
        acc = jnp.zeros_like(z_f64)
        if include_div_m:
            acc = acc + compute_onsager_divergence_exact(system, z_f64, params=params)
        if include_div_l:
            acc = acc + compute_poisson_divergence_exact(system, z_f64, params=params)
        return assert_float64(kb_f64 * acc, name="ito_drift_exact")

    if drift_mode == "rfd":
        if key is None:
            raise ValueError("key must be provided when drift_mode='rfd'.")
        k_m, k_l = jax.random.split(key, 2)
        acc = jnp.zeros_like(z_f64)
        if include_div_m:
            acc = acc + compute_onsager_divergence_rfd(
                system,
                z_f64,
                k_m,
                params=params,
                rfd_eps=rfd_eps,
                distribution=rfd_distribution,
                rfd_samples=rfd_samples,
            )
        if include_div_l:
            acc = acc + compute_poisson_divergence_rfd(
                system,
                z_f64,
                k_l,
                params=params,
                rfd_eps=rfd_eps,
                distribution=rfd_distribution,
                rfd_samples=rfd_samples,
            )
        return assert_float64(kb_f64 * acc, name="ito_drift_rfd")

    raise ValueError(f"drift_mode must be 'exact' or 'rfd', got {drift_mode!r}.")


def apply_channel_noise(
    system: AnySystem,
    z: Array,
    dW: Array,
    *,
    k_B: float,
    params: PyTree = None,
    grad_e: Array | None = None,
) -> Array:
    """Apply channel-factored pathwise-conserving noise :math:`\\sqrt{2 k_B}\\,B(z; g_E)\\,\\mathrm{d}W`."""
    enable_float64()
    base_sys, _ = _unpack_stochastic_system(system)
    assert_float64(z, name="z")
    assert_float64(dW, name="dW")
    z_f64 = as_f64(z)
    if k_B == 0.0 or isinstance(base_sys.onsager, ZeroOnsagerOperator):
        return jnp.zeros_like(z_f64)

    ge = (
        base_sys.potentials.grad_energy(z_f64, params)
        if grad_e is None
        else as_f64(assert_float64(grad_e, name="grad_e"))
    )
    scale = jnp.sqrt(as_f64(2.0 * k_B))
    b_dw = base_sys.onsager.noise_mv(z_f64, as_f64(dW), params=params, grad_e=ge)
    return assert_float64(scale * b_dw, name="channel_noise")


def _resolve_u_ext(
    t_eval: Array,
    u_const: PyTree,
    u_fn: PortInputFn | None,
) -> PyTree:
    u_val = u_fn(t_eval) if u_fn is not None else u_const
    if u_val is not None:
        assert_float64(u_val, name="u_ext")
    return u_val


def _det_rhs_and_ports(
    system: AnySystem,
    z: Array,
    params: PyTree,
    u_ext: PyTree,
    *,
    include_reversible: bool = True,
    include_irreversible: bool = True,
    include_ports: bool = True,
) -> tuple[Array, Array, Array]:
    """Evaluate continuous deterministic GENERIC vector field and port power/entropy flux."""
    base_sys, port_sys = _unpack_stochastic_system(system)
    pots = base_sys.potentials
    ge = pots.grad_energy(z, params)
    gs = pots.grad_entropy(z, params)

    v = jnp.zeros_like(z)
    if include_reversible:
        v = v + base_sys.poisson.mv(z, ge, params=params, grad_s=gs)
    if include_irreversible:
        v = v + base_sys.onsager.mv(z, gs, params=params, grad_e=ge)

    if include_ports and port_sys is not None and u_ext is not None:
        v_port = port_sys.port_rhs(z, u_ext=u_ext, params=params, grad_e=ge, grad_s=gs)
        v = v + v_port
        p_ext = port_sys.port_power(z, u_ext=u_ext, params=params)
        phi_s = port_sys.port_entropy_flux(z, u_ext=u_ext, params=params)
    else:
        p_ext = jnp.asarray(0.0, dtype=jnp.float64)
        phi_s = jnp.asarray(0.0, dtype=jnp.float64)

    return (
        assert_float64(v, name="det_rhs"),
        assert_float64(p_ext, name="port_power"),
        assert_float64(phi_s, name="port_entropy_flux"),
    )


class StochasticStepDiagnostics(eqx.Module):
    """Per-step scalar float64 thermodynamic, pathwise-conservation, and solver diagnostics."""

    energy: Array
    entropy: Array
    delta_e: Array
    delta_s: Array
    port_power: Array
    port_work: Array
    port_entropy_flux: Array
    casimir_drift: Array
    noise_energy_leak: Array
    newton_iters: Array
    newton_residual: Array

    def __check_init__(self) -> None:
        enable_float64()
        for name in (
            "energy",
            "entropy",
            "delta_e",
            "delta_s",
            "port_power",
            "port_work",
            "port_entropy_flux",
            "casimir_drift",
            "noise_energy_leak",
            "newton_iters",
            "newton_residual",
        ):
            val = getattr(self, name)
            assert_float64(val, name=f"StochasticStepDiagnostics.{name}")
            if not isinstance(val, jax.Array) or val.shape != ():
                raise ValueError(
                    f"StochasticStepDiagnostics.{name} must be a scalar () float64 JAX Array, "
                    f"got {type(val)!r} with shape {getattr(val, 'shape', None)!r}."
                )


class StochasticTrajectoryResult(eqx.Module):
    """Stochastic rollout trajectory with energy/entropy/pathwise diagnostics and PRNG tracking."""

    ts: Array
    zs: Array
    energy: Array
    entropy: Array
    delta_e: Array
    delta_s: Array
    port_power: Array
    port_work: Array
    port_entropy_flux: Array
    casimir_drift: Array
    noise_energy_leak: Array
    newton_iters: Array
    newton_residual: Array
    prng_key: Array
    final_key: Array
    final_state_tree: PyTree = None
    k_B: float = eqx.field(default=1.0, static=True)
    drift_mode: DriftMode = eqx.field(default="exact", static=True)
    seed: int | None = eqx.field(default=None, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        for name in (
            "ts",
            "zs",
            "energy",
            "entropy",
            "delta_e",
            "delta_s",
            "port_power",
            "port_work",
            "port_entropy_flux",
            "casimir_drift",
            "noise_energy_leak",
            "newton_iters",
            "newton_residual",
        ):
            assert_float64(getattr(self, name), name=f"StochasticTrajectoryResult.{name}")
        if self.final_state_tree is not None:
            assert_float64(self.final_state_tree, name="StochasticTrajectoryResult.final_state_tree")

        if not isinstance(self.ts, jax.Array) or self.ts.ndim != 1:
            raise ValueError(f"ts must be 1D float64 array, got shape {getattr(self.ts, 'shape', None)!r}.")
        if not isinstance(self.zs, jax.Array) or self.zs.ndim != 2:
            raise ValueError(
                f"zs must be 2D float64 array of shape (T, N), got shape {getattr(self.zs, 'shape', None)!r}."
            )
        if self.zs.shape[0] != self.ts.shape[0]:
            raise ValueError(
                f"Length mismatch: ts has {self.ts.shape[0]} points, zs has {self.zs.shape[0]} rows."
            )
        n_steps = self.ts.shape[0] - 1
        if self.energy.shape != (self.ts.shape[0],) or self.entropy.shape != (self.ts.shape[0],):
            raise ValueError(
                f"energy/entropy must have shape ({self.ts.shape[0]},), got "
                f"{self.energy.shape} and {self.entropy.shape}."
            )
        for name in (
            "delta_e",
            "delta_s",
            "port_power",
            "port_work",
            "port_entropy_flux",
            "casimir_drift",
            "noise_energy_leak",
            "newton_iters",
            "newton_residual",
        ):
            arr = getattr(self, name)
            if arr.shape != (n_steps,):
                raise ValueError(f"{name} must have shape ({n_steps},), got {arr.shape}.")

    @property
    def total_work(self) -> Array:
        """Total accumulated external port work :math:`\\sum_n \\Delta t_n P_{\\text{ext}, n}`."""
        return assert_float64(jnp.sum(self.port_work), name="total_work")

    @property
    def max_energy_drift(self) -> Array:
        """Maximum pathwise absolute energy deviation :math:`\\max_n |E(z_n) - E(z_0)|`."""
        return assert_float64(jnp.max(jnp.abs(self.energy - self.energy[0])), name="max_energy_drift")

    @property
    def max_casimir_drift(self) -> Array:
        """Maximum pathwise Casimir invariant drift across the trajectory."""
        return assert_float64(jnp.max(self.casimir_drift), name="max_casimir_drift")

    @property
    def max_noise_energy_leak(self) -> Array:
        """Maximum per-step energy-gradient leakage :math:`\\max_n |\\nabla E^\\top (\\sqrt{2 k_B \\Delta t}\\,B W_n)|`."""
        return assert_float64(jnp.max(self.noise_energy_leak), name="max_noise_energy_leak")

    @property
    def ledger(self) -> EnergyEntropyLedger:
        """Construct an ``EnergyEntropyLedger`` view of the trajectory step diagnostics."""
        n_steps = int(self.delta_e.shape[0])
        return EnergyEntropyLedger(
            energy=self.energy[1:],
            entropy=self.entropy[1:],
            delta_e=self.delta_e,
            delta_s=self.delta_s,
            sigma_int=self.delta_s - jnp.diff(self.ts) * self.port_entropy_flux,
            port_power=self.port_power,
            port_entropy_flux=self.port_entropy_flux,
            casimir_drift=self.casimir_drift,
            newton_iters=self.newton_iters,
            newton_residual=self.newton_residual,
            substeps=jnp.ones((n_steps,), dtype=jnp.float64),
        )


class StochasticEnsembleResult(eqx.Module):
    """Vectorized Monte Carlo ensemble rollout output with full PRNG and conservation tracking."""

    ts: Array
    z_final: Array
    zs: Array | None
    total_work: Array
    final_energy: Array
    final_entropy: Array
    max_energy_drift: Array
    max_casimir_drift: Array
    max_noise_energy_leak: Array
    max_newton_residual: Array
    prng_keys: Array
    final_keys: Array
    n_ens: int = eqx.field(static=True)
    seed: int | None = eqx.field(default=None, static=True)
    k_B: float = eqx.field(default=1.0, static=True)
    drift_mode: DriftMode = eqx.field(default="exact", static=True)


@eqx.filter_jit
def _stoch_step_jitted(
    integrator: StochasticGENERICIntegrator,
    system: AnySystem,
    z_arr: Array,
    t_arr: Array,
    dt_arr: Array,
    params: PyTree,
    u_ext: PyTree,
    wrapped_u_fn: PortInputFn | None,
    key: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    return integrator._step_core(
        system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn, key
    )


@eqx.filter_jit
def _stoch_integrate_jitted(
    integrator: StochasticGENERICIntegrator,
    system: AnySystem,
    z0_flat: Array,
    ts_arr: Array,
    params: PyTree,
    wrapped_u_fn: PortInputFn | None,
    key: Array,
    seed: int | None,
) -> StochasticTrajectoryResult:
    base_sys, _ = _unpack_stochastic_system(system)
    space = base_sys.state_space
    pots = base_sys.potentials
    cas0 = pots.casimirs(z0_flat, params)
    t_starts = ts_arr[:-1]
    dts = jnp.diff(ts_arr)

    def _scan_step(
        carry: tuple[Array, Array],
        step_inputs: tuple[Array, Array],
    ) -> tuple[
        tuple[Array, Array],
        tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    ]:
        z_c, key_c = carry
        t_c, dt_c = step_inputs
        z_n, p_ext, w_step, phi_s, leak, iters, res, key_next = integrator._step_core(
            system, z_c, t_c, dt_c, params, None, wrapped_u_fn, key_c
        )
        c_drift = max_casimir_drift(pots, z_n, cas0, params)
        return (z_n, key_next), (z_n, p_ext, w_step, phi_s, c_drift, leak, iters, res)

    (z_final, final_key), (
        zs_tail,
        pwr_arr,
        wrk_arr,
        phi_arr,
        cdr_arr,
        leak_arr,
        it_arr,
        res_arr,
    ) = jax.lax.scan(_scan_step, (z0_flat, key), (t_starts, dts))

    zs = jnp.concatenate([z0_flat[None, :], zs_tail], axis=0)
    energies_all = jax.vmap(lambda zz: pots.energy(zz, params))(zs)
    entropies_all = jax.vmap(lambda zz: pots.entropy(zz, params))(zs)

    return StochasticTrajectoryResult(
        ts=ts_arr,
        zs=zs,
        energy=energies_all,
        entropy=entropies_all,
        delta_e=jnp.diff(energies_all),
        delta_s=jnp.diff(entropies_all),
        port_power=pwr_arr,
        port_work=wrk_arr,
        port_entropy_flux=phi_arr,
        casimir_drift=cdr_arr,
        noise_energy_leak=leak_arr,
        newton_iters=it_arr,
        newton_residual=res_arr,
        prng_key=key,
        final_key=final_key,
        final_state_tree=space.unflatten(z_final),
        k_B=integrator.k_B,
        drift_mode=integrator.drift_mode,
        seed=seed,
    )


@eqx.filter_jit
def _stoch_ensemble_final_jitted(
    integrator: StochasticGENERICIntegrator,
    system: AnySystem,
    z0_batch: Array,
    ts_arr: Array,
    params: PyTree,
    wrapped_u_fn: PortInputFn | None,
    keys_batch: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    base_sys, _ = _unpack_stochastic_system(system)
    pots = base_sys.potentials
    t_starts = ts_arr[:-1]
    dts = jnp.diff(ts_arr)

    def _single_rollout(
        z0_single: Array,
        key_single: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        e0 = pots.energy(z0_single, params)
        cas0 = pots.casimirs(z0_single, params)
        zero = jnp.asarray(0.0, dtype=jnp.float64)

        def _scan_body(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            step_in: tuple[Array, Array],
        ) -> tuple[tuple[Array, Array, Array, Array, Array, Array, Array], None]:
            z_c, k_c, acc_w, max_ed, max_cd, max_lk, max_rs = carry
            t_c, dt_c = step_in
            z_n, _p_ext, w_step, _phi_s, leak, _iters, res, k_next = integrator._step_core(
                system, z_c, t_c, dt_c, params, None, wrapped_u_fn, k_c
            )
            e_n = pots.energy(z_n, params)
            c_drift = max_casimir_drift(pots, z_n, cas0, params)
            new_carry = (
                z_n,
                k_next,
                acc_w + w_step,
                jnp.maximum(max_ed, jnp.abs(e_n - e0)),
                jnp.maximum(max_cd, c_drift),
                jnp.maximum(max_lk, leak),
                jnp.maximum(max_rs, res),
            )
            return new_carry, None

        init_carry = (z0_single, key_single, zero, zero, zero, zero, zero)
        (z_fin, k_fin, tot_w, max_ed, max_cd, max_lk, max_rs), _ = jax.lax.scan(
            _scan_body, init_carry, (t_starts, dts)
        )
        e_fin = pots.energy(z_fin, params)
        s_fin = pots.entropy(z_fin, params)
        return z_fin, tot_w, e_fin, s_fin, max_ed, max_cd, max_lk, max_rs, k_fin

    out: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array] = jax.vmap(
        _single_rollout
    )(z0_batch, keys_batch)
    return out


@eqx.filter_jit
def _stoch_ensemble_full_jitted(
    integrator: StochasticGENERICIntegrator,
    system: AnySystem,
    z0_batch: Array,
    ts_arr: Array,
    params: PyTree,
    wrapped_u_fn: PortInputFn | None,
    keys_batch: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    base_sys, _ = _unpack_stochastic_system(system)
    pots = base_sys.potentials
    t_starts = ts_arr[:-1]
    dts = jnp.diff(ts_arr)

    def _single_full(
        z0_single: Array,
        key_single: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        e0 = pots.energy(z0_single, params)
        cas0 = pots.casimirs(z0_single, params)

        def _scan_body(
            carry: tuple[Array, Array],
            step_in: tuple[Array, Array],
        ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array, Array, Array]]:
            z_c, k_c = carry
            t_c, dt_c = step_in
            z_n, _p_ext, w_step, _phi_s, leak, _iters, res, k_next = integrator._step_core(
                system, z_c, t_c, dt_c, params, None, wrapped_u_fn, k_c
            )
            c_drift = max_casimir_drift(pots, z_n, cas0, params)
            return (z_n, k_next), (z_n, w_step, c_drift, leak, res)

        (z_fin, k_fin), (zs_tail, w_arr, cd_arr, lk_arr, rs_arr) = jax.lax.scan(
            _scan_body, (z0_single, key_single), (t_starts, dts)
        )
        zs = jnp.concatenate([z0_single[None, :], zs_tail], axis=0)
        energies = jax.vmap(lambda zz: pots.energy(zz, params))(zs)
        e_fin = energies[-1]
        s_fin = pots.entropy(z_fin, params)
        max_ed = jnp.max(jnp.abs(energies - e0))
        return (
            z_fin,
            zs,
            jnp.sum(w_arr),
            e_fin,
            s_fin,
            max_ed,
            jnp.max(cd_arr),
            jnp.max(lk_arr),
            jnp.max(rs_arr),
            k_fin,
        )

    out: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array] = jax.vmap(
        _single_full
    )(z0_batch, keys_batch)
    return out


class StochasticGENERICIntegrator(eqx.Module):
    """Unified Stochastic GENERIC integrator with exact/RFD Ito drift and FDT-consistent noise.

    Serves both as a configurable entry point (selecting ``method`` from ``"implicit_midpoint"``,
    ``"explicit_midpoint"``, ``"euler_maruyama"``, or ``"sris"``) and as the shared base class
    for :class:`DelongDonevImplicitMidpoint`, :class:`DelongDonevExplicitMidpoint`, and
    :class:`StochasticRIS`.
    """

    k_B: float = eqx.field(default=1.0, static=True)
    drift_mode: DriftMode = eqx.field(default="exact", static=True)
    rfd_eps: float = eqx.field(default=1e-6, static=True)
    rfd_distribution: RFDDistribution = eqx.field(default="rademacher", static=True)
    rfd_samples: int = eqx.field(default=1, static=True)
    key: Array | None = eqx.field(default=None)
    method: StochasticMethod = eqx.field(default="implicit_midpoint", static=True)
    include_div_m: bool = eqx.field(default=True, static=True)
    include_div_l: bool = eqx.field(default=True, static=True)
    use_discrete_gradient: bool = eqx.field(default=False, static=True)
    dg: DiscreteGradient = eqx.field(default_factory=GonzalezDiscreteGradient)
    newton_tol: float = eqx.field(default=1e-13, static=True)
    max_newton_iters: int = eqx.field(default=25, static=True)
    linear_solver: LinearSolverMode = eqx.field(default="auto", static=True)
    dense_cutoff: int = eqx.field(default=256, static=True)
    irreversible_method: IrreversibleStochasticMethod = eqx.field(
        default="implicit_midpoint", static=True
    )
    reversible_mode: StochasticReversibleMode = eqx.field(
        default="implicit_midpoint", static=True
    )

    def __check_init__(self) -> None:
        enable_float64()
        if (
            isinstance(self.k_B, bool)
            or not isinstance(self.k_B, (int, float))
            or not math.isfinite(self.k_B)
            or self.k_B < 0.0
        ):
            raise ValueError(
                f"{type(self).__name__}.k_B must be a finite non-negative float, got {self.k_B!r}."
            )
        if self.drift_mode not in ("exact", "rfd"):
            raise ValueError(
                f"{type(self).__name__}.drift_mode must be 'exact' or 'rfd', got {self.drift_mode!r}."
            )
        if (
            isinstance(self.rfd_eps, bool)
            or not isinstance(self.rfd_eps, (int, float))
            or not math.isfinite(self.rfd_eps)
            or self.rfd_eps <= 0.0
        ):
            raise ValueError(
                f"{type(self).__name__}.rfd_eps must be a finite positive float, got {self.rfd_eps!r}."
            )
        if self.rfd_distribution not in ("rademacher", "normal"):
            raise ValueError(
                f"{type(self).__name__}.rfd_distribution must be 'rademacher' or 'normal', "
                f"got {self.rfd_distribution!r}."
            )
        if (
            isinstance(self.rfd_samples, bool)
            or not isinstance(self.rfd_samples, int)
            or self.rfd_samples < 1
        ):
            raise ValueError(
                f"{type(self).__name__}.rfd_samples must be an integer >= 1, "
                f"got {self.rfd_samples!r}."
            )
        if self.method not in ("implicit_midpoint", "explicit_midpoint", "euler_maruyama", "sris"):
            raise ValueError(
                f"{type(self).__name__}.method must be 'implicit_midpoint', 'explicit_midpoint', "
                f"'euler_maruyama', or 'sris', got {self.method!r}."
            )
        if self.irreversible_method not in (
            "implicit_midpoint",
            "explicit_midpoint",
            "euler_maruyama",
        ):
            raise ValueError(
                f"{type(self).__name__}.irreversible_method must be 'implicit_midpoint', "
                f"'explicit_midpoint', or 'euler_maruyama', got {self.irreversible_method!r}."
            )
        if self.reversible_mode not in ("implicit_midpoint", "discrete_gradient"):
            raise ValueError(
                f"{type(self).__name__}.reversible_mode must be 'implicit_midpoint' or "
                f"'discrete_gradient', got {self.reversible_mode!r}."
            )
        if not isinstance(self.include_div_m, bool) or not isinstance(self.include_div_l, bool):
            raise TypeError("include_div_m and include_div_l must be booleans.")
        if not isinstance(self.use_discrete_gradient, bool):
            raise TypeError("use_discrete_gradient must be a boolean.")
        if not callable(self.dg):
            raise TypeError(f"dg must be a callable DiscreteGradient, got {type(self.dg)!r}.")
        validate_solver_settings(
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            max_substeps=1,
            cls_name=type(self).__name__,
        )
        if (
            isinstance(self.dense_cutoff, bool)
            or not isinstance(self.dense_cutoff, int)
            or self.dense_cutoff < 1
        ):
            raise ValueError(f"dense_cutoff must be an integer >= 1, got {self.dense_cutoff!r}.")

    def _eval_ito_drift(
        self,
        system: AnySystem,
        z: Array,
        params: PyTree,
        key: Array,
        *,
        include_div_m: bool,
        include_div_l: bool,
    ) -> Array:
        return compute_ito_drift(
            system,
            z,
            k_B=self.k_B,
            drift_mode=self.drift_mode,
            key=key,
            params=params,
            rfd_eps=self.rfd_eps,
            rfd_distribution=self.rfd_distribution,
            rfd_samples=self.rfd_samples,
            include_div_m=include_div_m,
            include_div_l=include_div_l,
        )

    def _implicit_midpoint_stage(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
        key: Array,
        *,
        include_reversible: bool = True,
        include_irreversible: bool = True,
        include_ports: bool = True,
        include_div_m: bool | None = None,
        include_div_l: bool | None = None,
        use_dg: bool | None = None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        base_sys, port_sys = _unpack_stochastic_system(system)
        pots = base_sys.potentials
        pos_mask = base_sys.state_space.positive_mask
        use_div_m = self.include_div_m if include_div_m is None else include_div_m
        use_div_l = self.include_div_l if include_div_l is None else include_div_l
        dg_flag = self.use_discrete_gradient if use_dg is None else use_dg

        k_next, k_noise, k_rfd = jax.random.split(key, 3)

        # Ito noise and Ito divergence drift evaluated at z^n (non-anticipating -> zero Stratonovich bias)
        ge_n = pots.grad_energy(z, params)
        if include_irreversible and self.k_B > 0.0:
            w_n = _sample_wiener_normal(k_noise, base_sys.onsager.noise_dim)
            noise_inc = jnp.sqrt(dt) * apply_channel_noise(
                system, z, w_n, k_B=self.k_B, params=params, grad_e=ge_n
            )
            leak = jnp.abs(jnp.dot(ge_n, noise_inc))
        else:
            noise_inc = jnp.zeros_like(z)
            leak = jnp.asarray(0.0, dtype=jnp.float64)

        ito_drift = self._eval_ito_drift(
            system,
            z,
            params,
            k_rfd,
            include_div_m=use_div_m and include_irreversible,
            include_div_l=use_div_l and include_reversible,
        )

        t_mid = t_start + 0.5 * dt
        u_mid = _resolve_u_ext(t_mid, u_ext, u_ext_fn) if include_ports else None
        rhs_const = z + dt * ito_drift + noise_inc

        def _residual(z_prime: Array) -> Array:
            if dg_flag:
                v_det, _sig, _pwr, _phi = discrete_generic_flux_and_rates(
                    self.dg,
                    system,
                    z,
                    z_prime,
                    params=params,
                    u_ext=u_mid,
                    include_reversible=include_reversible,
                    include_irreversible=include_irreversible,
                    include_ports=include_ports,
                )
            else:
                z_mid = 0.5 * (z + z_prime)
                v_det, _pwr, _phi = _det_rhs_and_ports(
                    system,
                    z_mid,
                    params,
                    u_mid,
                    include_reversible=include_reversible,
                    include_irreversible=include_irreversible,
                    include_ports=include_ports,
                )
            return assert_float64(z_prime - rhs_const - dt * v_det, name="stoch_imp_residual")

        # Start Newton at z (always inside valid/positive domain, avoids stiff residual blow-up)
        z_next, iters, res = _stochastic_newton_solve(
            _residual,
            z,
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            dense_cutoff=self.dense_cutoff,
            positive_mask=pos_mask,
        )

        if include_ports and port_sys is not None and u_mid is not None:
            if dg_flag:
                _v, _sig, p_ext, phi_s = discrete_generic_flux_and_rates(
                    self.dg,
                    system,
                    z,
                    z_next,
                    params=params,
                    u_ext=u_mid,
                    include_reversible=include_reversible,
                    include_irreversible=include_irreversible,
                    include_ports=True,
                )
            else:
                z_mid = 0.5 * (z + z_next)
                p_ext = port_sys.port_power(z_mid, u_ext=u_mid, params=params)
                phi_s = port_sys.port_entropy_flux(z_mid, u_ext=u_mid, params=params)
        else:
            p_ext = jnp.asarray(0.0, dtype=jnp.float64)
            phi_s = jnp.asarray(0.0, dtype=jnp.float64)

        w_step = dt * p_ext
        return z_next, p_ext, w_step, phi_s, leak, iters, res, k_next

    def _explicit_midpoint_stage(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
        key: Array,
        *,
        include_reversible: bool = True,
        include_irreversible: bool = True,
        include_ports: bool = True,
        include_div_m: bool | None = None,
        include_div_l: bool | None = None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        """Delong--Donev two-noise Explicit Midpoint (PRE 87, 033302 Eq. 17-19 + JCP 140 RFD)."""
        base_sys, _ = _unpack_stochastic_system(system)
        pots = base_sys.potentials
        use_div_m = self.include_div_m if include_div_m is None else include_div_m
        use_div_l = self.include_div_l if include_div_l is None else include_div_l

        k_next, k_w1, k_w2, k_rfd1, k_rfd2 = jax.random.split(key, 5)
        dt_half = 0.5 * dt
        t_mid = t_start + dt_half

        u_start = _resolve_u_ext(t_start, u_ext, u_ext_fn) if include_ports else None
        u_mid = _resolve_u_ext(t_mid, u_ext, u_ext_fn) if include_ports else None

        ge_n = pots.grad_energy(z, params)
        if include_irreversible and self.k_B > 0.0:
            w1 = _sample_wiener_normal(k_w1, base_sys.onsager.noise_dim)
            w2 = _sample_wiener_normal(k_w2, base_sys.onsager.noise_dim)
            # Half-step noise sqrt(2 k_B (dt/2)) B(z^n) W_1 = sqrt(k_B dt) B(z^n) W_1
            noise_1 = jnp.sqrt(dt_half) * apply_channel_noise(
                system, z, w1, k_B=self.k_B, params=params, grad_e=ge_n
            )
            leak_1 = jnp.abs(jnp.dot(ge_n, noise_1))
        else:
            w2 = jnp.zeros((0,), dtype=jnp.float64)
            noise_1 = jnp.zeros_like(z)
            leak_1 = jnp.asarray(0.0, dtype=jnp.float64)

        # Stage 1: half-step predictor z*
        v_det_n, _p0, _phi0 = _det_rhs_and_ports(
            system,
            z,
            params,
            u_start,
            include_reversible=include_reversible,
            include_irreversible=include_irreversible,
            include_ports=include_ports,
        )
        ito_n = self._eval_ito_drift(
            system,
            z,
            params,
            k_rfd1,
            include_div_m=use_div_m and include_irreversible,
            include_div_l=use_div_l and include_reversible,
        )
        z_star = z + dt_half * (v_det_n + ito_n) + noise_1

        # Stage 2: midpoint corrector at z* with independent W2 evaluated at z*
        # (W2 independent of z* -> zero Stratonovich drift, exact O(dt^3) S(k) for constant B,
        #  and improved multiplicative-noise covariance accuracy!)
        if include_irreversible and self.k_B > 0.0:
            ge_star = pots.grad_energy(z_star, params)
            noise_2 = jnp.sqrt(dt_half) * apply_channel_noise(
                system, z_star, w2, k_B=self.k_B, params=params, grad_e=ge_star
            )
            leak_2 = jnp.abs(jnp.dot(ge_star, noise_2))
            noise_full = noise_1 + noise_2
            leak = jnp.maximum(leak_1, leak_2)
        else:
            noise_full = jnp.zeros_like(z)
            leak = jnp.asarray(0.0, dtype=jnp.float64)

        v_det_star, p_ext, phi_s = _det_rhs_and_ports(
            system,
            z_star,
            params,
            u_mid,
            include_reversible=include_reversible,
            include_irreversible=include_irreversible,
            include_ports=include_ports,
        )
        ito_star = self._eval_ito_drift(
            system,
            z_star,
            params,
            k_rfd2,
            include_div_m=use_div_m and include_irreversible,
            include_div_l=use_div_l and include_reversible,
        )
        z_next = z + dt * (v_det_star + ito_star) + noise_full

        zero = jnp.asarray(0.0, dtype=jnp.float64)
        w_step = dt * p_ext
        return assert_float64(z_next, name="z_next"), p_ext, w_step, phi_s, leak, zero, zero, k_next

    def _euler_maruyama_stage(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
        key: Array,
        *,
        include_reversible: bool = True,
        include_irreversible: bool = True,
        include_ports: bool = True,
        include_div_m: bool | None = None,
        include_div_l: bool | None = None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        """Ito Euler--Maruyama step with exact/RFD divergence drift and channel-factored noise."""
        base_sys, _ = _unpack_stochastic_system(system)
        pots = base_sys.potentials
        use_div_m = self.include_div_m if include_div_m is None else include_div_m
        use_div_l = self.include_div_l if include_div_l is None else include_div_l

        k_next, k_noise, k_rfd = jax.random.split(key, 3)
        t_mid = t_start + 0.5 * dt
        u_eval = _resolve_u_ext(t_mid, u_ext, u_ext_fn) if include_ports else None

        ge_n = pots.grad_energy(z, params)
        if include_irreversible and self.k_B > 0.0:
            w_n = _sample_wiener_normal(k_noise, base_sys.onsager.noise_dim)
            noise_inc = jnp.sqrt(dt) * apply_channel_noise(
                system, z, w_n, k_B=self.k_B, params=params, grad_e=ge_n
            )
            leak = jnp.abs(jnp.dot(ge_n, noise_inc))
        else:
            noise_inc = jnp.zeros_like(z)
            leak = jnp.asarray(0.0, dtype=jnp.float64)

        v_det, p_ext, phi_s = _det_rhs_and_ports(
            system,
            z,
            params,
            u_eval,
            include_reversible=include_reversible,
            include_irreversible=include_irreversible,
            include_ports=include_ports,
        )
        ito_drift = self._eval_ito_drift(
            system,
            z,
            params,
            k_rfd,
            include_div_m=use_div_m and include_irreversible,
            include_div_l=use_div_l and include_reversible,
        )
        z_next = z + dt * (v_det + ito_drift) + noise_inc

        zero = jnp.asarray(0.0, dtype=jnp.float64)
        w_step = dt * p_ext
        return assert_float64(z_next, name="z_next"), p_ext, w_step, phi_s, leak, zero, zero, k_next

    def _sris_step_core(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
        key: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        """Shang--Ottinger Strang Stochastic Reversible-Irreversible Splitting (SRIS).

        Composes :math:`\\Phi_{\\text{irr+stoch}}(\\Delta t/2; W_2) \\circ \\Phi_{\\text{rev}}(\\Delta t)
        \\circ \\Phi_{\\text{irr+stoch}}(\\Delta t/2; W_1)`.
        """
        base_sys, port_sys = _unpack_stochastic_system(system)
        k_next, k_irr1, k_rev, k_irr2 = jax.random.split(key, 4)
        dt_half = 0.5 * dt

        def _run_irr_half(
            z_in: Array, t_in: Array, k_in: Array
        ) -> tuple[Array, Array, Array, Array]:
            if self.irreversible_method == "implicit_midpoint":
                z_o, _p, _w, _phi, lk, it, rs, _kn = self._implicit_midpoint_stage(
                    system,
                    z_in,
                    t_in,
                    dt_half,
                    params,
                    None,
                    None,
                    k_in,
                    include_reversible=False,
                    include_irreversible=True,
                    include_ports=False,
                    include_div_m=self.include_div_m,
                    include_div_l=False,
                )
                return z_o, lk, it, rs
            if self.irreversible_method == "explicit_midpoint":
                z_o, _p, _w, _phi, lk, it, rs, _kn = self._explicit_midpoint_stage(
                    system,
                    z_in,
                    t_in,
                    dt_half,
                    params,
                    None,
                    None,
                    k_in,
                    include_reversible=False,
                    include_irreversible=True,
                    include_ports=False,
                    include_div_m=self.include_div_m,
                    include_div_l=False,
                )
                return z_o, lk, it, rs
            z_o, _p, _w, _phi, lk, it, rs, _kn = self._euler_maruyama_stage(
                system,
                z_in,
                t_in,
                dt_half,
                params,
                None,
                None,
                k_in,
                include_reversible=False,
                include_irreversible=True,
                include_ports=False,
                include_div_m=self.include_div_m,
                include_div_l=False,
            )
            return z_o, lk, it, rs

        # Stage 1: first half irreversible + stochastic
        z_a, lk_1, it_1, rs_1 = _run_irr_half(z, t_start, k_irr1)

        # Stage 2: full reversible + port step (skip Newton if purely dissipative & unforced)
        has_ports = port_sys is not None and (u_ext is not None or u_ext_fn is not None)
        if isinstance(base_sys.poisson, ZeroPoissonOperator) and not has_ports:
            z_b = z_a
            p_ext = jnp.asarray(0.0, dtype=jnp.float64)
            w_step = jnp.asarray(0.0, dtype=jnp.float64)
            phi_s = jnp.asarray(0.0, dtype=jnp.float64)
            it_rev = jnp.asarray(0.0, dtype=jnp.float64)
            rs_rev = jnp.asarray(0.0, dtype=jnp.float64)
        else:
            z_b, p_ext, w_step, phi_s, _lk_r, it_rev, rs_rev, _kr = (
                self._implicit_midpoint_stage(
                    system,
                    z_a,
                    t_start,
                    dt,
                    params,
                    u_ext,
                    u_ext_fn,
                    k_rev,
                    include_reversible=True,
                    include_irreversible=False,
                    include_ports=True,
                    include_div_m=False,
                    include_div_l=self.include_div_l,
                    use_dg=(self.reversible_mode == "discrete_gradient"),
                )
            )

        # Stage 3: second half irreversible + stochastic
        z_c, lk_2, it_2, rs_2 = _run_irr_half(z_b, t_start + dt_half, k_irr2)

        total_iters = it_1 + it_rev + it_2
        max_res = jnp.maximum(jnp.maximum(rs_1, rs_rev), rs_2)
        max_leak = jnp.maximum(lk_1, lk_2)
        return z_c, p_ext, w_step, phi_s, max_leak, total_iters, max_res, k_next

    def _step_core(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
        key: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
        if self.method == "implicit_midpoint":
            return self._implicit_midpoint_stage(
                system, z, t_start, dt, params, u_ext, u_ext_fn, key
            )
        if self.method == "explicit_midpoint":
            return self._explicit_midpoint_stage(
                system, z, t_start, dt, params, u_ext, u_ext_fn, key
            )
        if self.method == "euler_maruyama":
            return self._euler_maruyama_stage(
                system, z, t_start, dt, params, u_ext, u_ext_fn, key
            )
        return self._sris_step_core(system, z, t_start, dt, params, u_ext, u_ext_fn, key)

    def step_with_diagnostics(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
        *,
        key: Array | None = None,
        seed: int | None = None,
        t: ArrayLike = 0.0,
        u_ext: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> tuple[Array, StochasticStepDiagnostics]:
        """Advance state ``z`` by one stochastic step ``dt`` and return diagnostics."""
        enable_float64()
        base_sys, _ = _unpack_stochastic_system(system)
        _validate_noise_support(base_sys, self.k_B)
        resolved_key, _ = _resolve_prng_key(self.key, key, seed)

        z_arr = coerce_flat_state(system, z)
        validate_initial_positivity(z_arr, base_sys.state_space.positive_mask)
        dt_arr = validate_dt(dt)
        t_arr = as_f64(t)
        if params is not None:
            assert_float64(params, name="params")
        if u_ext is not None:
            assert_float64(u_ext, name="u_ext")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        pots = base_sys.potentials
        e_curr = pots.energy(z_arr, params)
        s_curr = pots.entropy(z_arr, params)
        cas_ref = pots.casimirs(z_arr, params)

        z_next, p_ext, w_step, phi_s, leak, iters, res, _k_next = _stoch_step_jitted(
            self, system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn, resolved_key
        )
        e_next = pots.energy(z_next, params)
        s_next = pots.entropy(z_next, params)
        c_drift = max_casimir_drift(pots, z_next, cas_ref, params)

        diag = StochasticStepDiagnostics(
            energy=e_next,
            entropy=s_next,
            delta_e=e_next - e_curr,
            delta_s=s_next - s_curr,
            port_power=p_ext,
            port_work=w_step,
            port_entropy_flux=phi_s,
            casimir_drift=c_drift,
            noise_energy_leak=leak,
            newton_iters=iters,
            newton_residual=res,
        )
        return assert_float64(z_next, name="z_next"), diag

    def step(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
        *,
        key: Array | None = None,
        seed: int | None = None,
        t: ArrayLike = 0.0,
        u_ext: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> Array:
        """Advance flat state ``z`` by one stochastic step ``dt``."""
        enable_float64()
        base_sys, _ = _unpack_stochastic_system(system)
        _validate_noise_support(base_sys, self.k_B)
        resolved_key, _ = _resolve_prng_key(self.key, key, seed)

        z_arr = coerce_flat_state(system, z)
        validate_initial_positivity(z_arr, base_sys.state_space.positive_mask)
        dt_arr = validate_dt(dt)
        t_arr = as_f64(t)
        if params is not None:
            assert_float64(params, name="params")
        if u_ext is not None:
            assert_float64(u_ext, name="u_ext")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        z_next, *_rest = _stoch_step_jitted(
            self, system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn, resolved_key
        )
        return assert_float64(z_next, name="z_next")

    def integrate(
        self,
        system: AnySystem,
        z0: PyTree,
        ts: ArrayLike,
        params: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
        *,
        key: Array | None = None,
        seed: int | None = None,
    ) -> StochasticTrajectoryResult:
        """Integrate ``system`` stochastically across timestamps ``ts`` via ``jax.lax.scan``."""
        enable_float64()
        base_sys, _ = _unpack_stochastic_system(system)
        _validate_noise_support(base_sys, self.k_B)
        resolved_key, resolved_seed = _resolve_prng_key(self.key, key, seed)

        z0_flat = coerce_flat_state(system, z0)
        validate_initial_positivity(z0_flat, base_sys.state_space.positive_mask)
        ts_arr = validate_time_grid(ts)
        if params is not None:
            assert_float64(params, name="params")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        return _stoch_integrate_jitted(
            self, system, z0_flat, ts_arr, params, wrapped_u_fn, resolved_key, resolved_seed
        )

    def integrate_ensemble(
        self,
        system: AnySystem,
        z0: PyTree,
        ts: ArrayLike,
        *,
        n_ens: int | None = None,
        key: Array | None = None,
        keys: Array | None = None,
        seed: int | None = None,
        params: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
        return_trajectories: bool = False,
    ) -> StochasticEnsembleResult:
        """Vectorized ``jax.jit`` + ``jax.vmap`` Monte Carlo ensemble rollout.

        ``z0`` may be either a single initial state (broadcast across ``n_ens`` realizations)
        or a 2D batch array of shape ``(n_ens, N)`` (e.g., equilibrium initial ensemble).
        When ``return_trajectories=False``, only final states and pathwise scalar diagnostics
        are stored, keeping memory strictly :math:`O(N_{\\text{ens}} \\cdot N)`.
        """
        enable_float64()
        base_sys, _ = _unpack_stochastic_system(system)
        _validate_noise_support(base_sys, self.k_B)
        ts_arr = validate_time_grid(ts)
        if params is not None:
            assert_float64(params, name="params")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        dim = base_sys.state_space.dim
        z0_is_batch = (
            isinstance(z0, (jax.Array, np.ndarray))
            and z0.ndim == 2
            and z0.shape[1] == dim
        )
        if keys is not None:
            if key is not None or seed is not None:
                raise ValueError("Provide either 'keys' or ('key'/'seed', 'n_ens'), not both.")
            keys_batch = keys
            resolved_n_ens = int(keys_batch.shape[0])
            resolved_seed: int | None = None
            if n_ens is not None and n_ens != resolved_n_ens:
                raise ValueError(f"n_ens={n_ens} does not match keys.shape[0]={resolved_n_ens}.")
        else:
            if n_ens is None:
                if z0_is_batch:
                    resolved_n_ens = int(cast(Any, z0).shape[0])
                else:
                    raise ValueError(
                        "Specify n_ens (or provide batched keys / batched z0) for integrate_ensemble."
                    )
            else:
                if isinstance(n_ens, bool) or not isinstance(n_ens, int) or n_ens < 1:
                    raise ValueError(f"n_ens must be an integer >= 1, got {n_ens!r}.")
                resolved_n_ens = n_ens
            master_key, resolved_seed = _resolve_prng_key(self.key, key, seed)
            keys_batch = jax.random.split(master_key, resolved_n_ens)

        if z0_is_batch:
            assert_float64(z0, name="z0")
            z0_batch = as_f64(cast(ArrayLike, z0))
            if z0_batch.shape != (resolved_n_ens, dim):
                raise ValueError(
                    f"Batched z0 must have shape ({resolved_n_ens}, {dim}), got {z0_batch.shape}."
                )
            if not isinstance(z0_batch, jax.core.Tracer) and not isinstance(
                base_sys.state_space.positive_mask, jax.core.Tracer
            ):
                z0_np = np.asarray(z0_batch, dtype=np.float64)
                if not bool(np.all(np.isfinite(z0_np))):
                    raise ValueError("Batched initial state z0 contains NaN or Inf.")
                mask_np = np.asarray(base_sys.state_space.positive_mask, dtype=bool)
                if bool(np.any(mask_np)):
                    pos_vals = z0_np[:, mask_np]
                    if not bool(np.all(pos_vals > 0.0)):
                        raise ValueError(
                            "Batched initial state z0 violates strict positivity (z_i > 0) "
                            "on positive_mask; "
                            f"min positive component = {float(np.min(pos_vals)):.6e}."
                        )
        else:
            z0_flat = coerce_flat_state(system, z0)
            validate_initial_positivity(z0_flat, base_sys.state_space.positive_mask)
            z0_batch = jnp.broadcast_to(z0_flat[None, :], (resolved_n_ens, dim))

        if return_trajectories:
            (
                z_fin,
                zs_all,
                tot_w,
                e_fin,
                s_fin,
                max_ed,
                max_cd,
                max_lk,
                max_rs,
                k_fin,
            ) = _stoch_ensemble_full_jitted(
                self, system, z0_batch, ts_arr, params, wrapped_u_fn, keys_batch
            )
            return StochasticEnsembleResult(
                ts=ts_arr,
                z_final=z_fin,
                zs=zs_all,
                total_work=tot_w,
                final_energy=e_fin,
                final_entropy=s_fin,
                max_energy_drift=max_ed,
                max_casimir_drift=max_cd,
                max_noise_energy_leak=max_lk,
                max_newton_residual=max_rs,
                prng_keys=keys_batch,
                final_keys=k_fin,
                n_ens=resolved_n_ens,
                seed=resolved_seed,
                k_B=self.k_B,
                drift_mode=self.drift_mode,
            )

        (
            z_fin,
            tot_w,
            e_fin,
            s_fin,
            max_ed,
            max_cd,
            max_lk,
            max_rs,
            k_fin,
        ) = _stoch_ensemble_final_jitted(
            self, system, z0_batch, ts_arr, params, wrapped_u_fn, keys_batch
        )
        return StochasticEnsembleResult(
            ts=ts_arr,
            z_final=z_fin,
            zs=None,
            total_work=tot_w,
            final_energy=e_fin,
            final_entropy=s_fin,
            max_energy_drift=max_ed,
            max_casimir_drift=max_cd,
            max_noise_energy_leak=max_lk,
            max_newton_residual=max_rs,
            prng_keys=keys_batch,
            final_keys=k_fin,
            n_ens=resolved_n_ens,
            seed=resolved_seed,
            k_B=self.k_B,
            drift_mode=self.drift_mode,
        )


class DelongDonevImplicitMidpoint(StochasticGENERICIntegrator):
    """Delong--Donev Implicit Midpoint (Crank--Nicolson) stochastic GENERIC integrator.

    Achieves exact discrete fluctuation-dissipation balance (DFDB) for linearized equilibrium
    and non-equilibrium Gaussian systems across ALL wavevectors :math:`\\mathbf{k}` and ALL
    time steps :math:`\\Delta t > 0` (including diffusive :math:`\\text{CFL} > 1`), with
    exact/RFD Ito drift :math:`k_B \\nabla \\cdot M + k_B \\nabla \\cdot L` and pathwise
    conservation via channel-factored noise.
    """

    method: StochasticMethod = eqx.field(default="implicit_midpoint", static=True)


class DelongDonevExplicitMidpoint(StochasticGENERICIntegrator):
    """Delong--Donev two-noise Explicit Midpoint predictor-corrector integrator.

    Uses two independent half-step Gaussian increments :math:`W_1, W_2` to achieve
    :math:`O(\\Delta t^3)` static structure factor accuracy on linear fluctuating systems
    strictly matrix-free without nonlinear solves, paired with exact or centered 2nd-order
    RFD Ito divergence drift.
    """

    method: StochasticMethod = eqx.field(default="explicit_midpoint", static=True)


class StochasticRIS(StochasticGENERICIntegrator):
    """Shang--Ottinger Stochastic Reversible-Irreversible Strang Splitting (SRIS) integrator.

    Splits reversible dynamics (:math:`L\\nabla E + k_B \\nabla \\cdot L + G_{\\text{port}}`)
    from dissipative thermal fluctuations (:math:`M\\nabla S + k_B \\nabla \\cdot M + \\sqrt{2 k_B} B\\,\\mathrm{d}W`)
    via symmetric Strang composition :math:`\\Phi_{\\text{irr}}(\\Delta t/2) \\circ \\Phi_{\\text{rev}}(\\Delta t) \\circ \\Phi_{\\text{irr}}(\\Delta t/2)`.
    When ``irreversible_method="implicit_midpoint"`` and ``reversible_mode="implicit_midpoint"``,
    preserves exact discrete FDT covariance for all wavevectors and all :math:`\\Delta t > 0`.
    """

    method: StochasticMethod = eqx.field(default="sris", static=True)
    irreversible_method: IrreversibleStochasticMethod = eqx.field(
        default="implicit_midpoint", static=True
    )
    reversible_mode: StochasticReversibleMode = eqx.field(
        default="implicit_midpoint", static=True
    )
