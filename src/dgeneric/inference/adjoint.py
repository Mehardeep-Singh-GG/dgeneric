"""Implicit Function Theorem (IFT) custom_vjp root adjoints and checkpointed scan rollouts."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, TypeAlias, TypeVar, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from jaxtyping import Array

from dgeneric.precision import assert_float64, enable_float64

PyTree: TypeAlias = Any
CarryT = TypeVar("CarryT")
InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")

LinearSolverMode: TypeAlias = Literal["auto", "dense", "gmres"]


def validate_solver_settings(
    *,
    newton_tol: float,
    max_newton_iters: int,
    linear_solver: str,
    max_substeps: int = 1,
    cls_name: str = "Integrator",
) -> None:
    """Validate nonlinear Newton and linear solver configuration parameters."""
    if (
        isinstance(newton_tol, bool)
        or not isinstance(newton_tol, (int, float))
        or not math.isfinite(newton_tol)
        or newton_tol <= 0.0
    ):
        raise ValueError(f"{cls_name}.newton_tol must be a finite positive float, got {newton_tol!r}.")
    if (
        isinstance(max_newton_iters, bool)
        or not isinstance(max_newton_iters, int)
        or max_newton_iters < 1
    ):
        raise ValueError(
            f"{cls_name}.max_newton_iters must be an integer >= 1, got {max_newton_iters!r}."
        )
    if linear_solver not in ("auto", "dense", "gmres"):
        raise ValueError(
            f"{cls_name}.linear_solver must be 'auto', 'dense', or 'gmres', got {linear_solver!r}."
        )
    if isinstance(max_substeps, bool) or not isinstance(max_substeps, int) or max_substeps < 1:
        raise ValueError(f"{cls_name}.max_substeps must be an integer >= 1, got {max_substeps!r}.")


def use_dense_solver(dim: int, linear_solver: LinearSolverMode, dense_cutoff: int = 256) -> bool:
    """Return True if dense exact LU factorization should be used for state dimension ``dim``."""
    if linear_solver == "dense":
        return True
    if linear_solver == "gmres":
        return False
    return dim <= dense_cutoff


def solve_linear_operator(
    matvec: Callable[[Array], Array],
    rhs: Array,
    *,
    dense_matrix_fn: Callable[[], Array] | None = None,
    linear_solver: LinearSolverMode = "auto",
    dense_cutoff: int = 256,
    gmres_tol: float = 1e-14,
    gmres_max_steps: int = 128,
    regularize_singular: bool = False,
) -> Array:
    """Solve linear system $A x = b$ via exact dense LU ($N \\le 256$) or matrix-free GMRES ($N > 256$).

    When ``linear_solver='gmres'`` or (``linear_solver='auto'`` and ``N > dense_cutoff``),
    never materializes an $(N, N)$ matrix, keeping memory strictly $O(N)$.
    """
    assert_float64(rhs, name="rhs")
    dim = int(rhs.shape[0])

    if use_dense_solver(dim, linear_solver, dense_cutoff=dense_cutoff):
        if dense_matrix_fn is not None:
            mat = dense_matrix_fn()
        else:
            basis = jnp.eye(dim, dtype=jnp.float64)
            mat = jax.vmap(matvec, out_axes=1)(basis)
        assert_float64(mat, name="linear_system_matrix")
        sol = jnp.linalg.solve(mat, rhs)
        if regularize_singular:
            finite_ok = jnp.all(jnp.isfinite(sol))
            reg_mat = mat + 1e-12 * jnp.eye(dim, dtype=jnp.float64)
            sol_reg = jnp.linalg.solve(reg_mat, rhs)
            sol = jnp.where(finite_ok, sol, sol_reg)
        sol_arr: Array = jnp.asarray(sol, dtype=jnp.float64)
        return assert_float64(sol_arr, name="linear_solution")

    # Matrix-free Krylov path via lineax GMRES (strictly O(N) memory, compact while_loop IR)
    rhs_norm = jnp.linalg.norm(rhs)
    non_trivial = rhs_norm > 0.0
    safe_rhs = jnp.where(non_trivial, rhs, jnp.zeros_like(rhs))

    in_struct = jax.ShapeDtypeStruct((dim,), jnp.float64)  # type: ignore[no-untyped-call]
    lin_op = lx.FunctionLinearOperator(matvec, in_struct)
    restart = min(dim, 64)
    max_steps = max(dim, restart, gmres_max_steps)
    gmres_solver = lx.GMRES(rtol=gmres_tol, atol=gmres_tol, restart=restart, max_steps=max_steps)
    lx_out = lx.linear_solve(lin_op, safe_rhs, gmres_solver, throw=False)
    sol_lx = jnp.asarray(lx_out.value, dtype=jnp.float64)
    sol_final = jnp.where(non_trivial, sol_lx, jnp.zeros_like(rhs))
    return assert_float64(sol_final, name="gmres_solution")


def damped_newton_solve(
    residual_fn: Callable[[Array], Array],
    z_init: Array,
    *,
    newton_tol: float = 1e-13,
    max_newton_iters: int = 25,
    linear_solver: LinearSolverMode = "auto",
    dense_cutoff: int = 256,
    positive_mask: Array | None = None,
    max_step_inf: float | None = None,
) -> tuple[Array, Array, Array]:
    """Solve $F(z') = 0$ via damped Newton inside ``jax.lax.while_loop`` ($O(1)$ memory).

    Enforces strict positivity on ``positive_mask`` (if supplied) and Armijo residual decrease
    during backtracking line search.

    Returns:
        Tuple ``(z_star, newton_iters_f64, max_abs_residual_f64)``.
    """
    enable_float64()
    assert_float64(z_init, name="z_init")

    r0 = residual_fn(z_init)
    assert_float64(r0, name="initial_residual")
    res0_inf = jnp.max(jnp.abs(r0))

    def _domain_valid(z_cand: Array) -> Array:
        finite_z = jnp.all(jnp.isfinite(z_cand))
        if positive_mask is None:
            pos_ok = jnp.asarray(True)
        else:
            pos_ok = jnp.all(jnp.where(positive_mask, z_cand > 0.0, True))
        if max_step_inf is None:
            bound_ok = jnp.asarray(True)
        else:
            bound_ok = jnp.max(jnp.abs(z_cand - z_init)) <= max_step_inf
        return finite_z & pos_ok & bound_ok

    init_state = (
        z_init,
        r0,
        res0_inf,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(False),
    )

    def _cond(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        z_c, _r_c, res_c, it_c, stalled_c = state
        polish_tol = jnp.minimum(
            newton_tol,
            1e-15 * (1.0 + jnp.max(jnp.abs(z_c))),
        )
        not_converged = (~jnp.isfinite(res_c)) | (res_c > polish_tol)
        under_max = it_c < max_newton_iters
        return not_converged & under_max & (~stalled_c)

    def _body(
        state: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        z_c, r_c, res_c, it_c, _stalled_c = state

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
            gmres_tol=min(1e-12, 0.01 * newton_tol),
            regularize_singular=True,
        )
        delta_finite = jnp.all(jnp.isfinite(delta))
        safe_delta = jnp.where(delta_finite, delta, jnp.zeros_like(z_c))

        ls_init = (
            jnp.asarray(1.0, dtype=jnp.float64),
            z_c,
            r_c,
            res_c,
            jnp.asarray(False),
            jnp.asarray(0, dtype=jnp.int32),
        )

        def _ls_cond(
            ls_state: tuple[Array, Array, Array, Array, Array, Array],
        ) -> Array:
            _alpha, _z_best, _r_best, _res_best, accepted, ls_it = ls_state
            return (~accepted) & (ls_it < 15) & delta_finite

        def _ls_body(
            ls_state: tuple[Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array]:
            alpha, z_best, r_best, res_best, _accepted, ls_it = ls_state
            z_cand = z_c - alpha * safe_delta
            dom_ok = _domain_valid(z_cand)

            def _eval_cand(_: None) -> tuple[Array, Array]:
                r_try = residual_fn(z_cand)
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

            armijo_ok = dom_ok & (
                (res_cand <= (1.0 - 1e-4 * alpha) * res_c) | (res_cand <= newton_tol)
            )
            improved = dom_ok & (res_cand < res_best)

            next_z_best = jnp.where(armijo_ok | improved, z_cand, z_best)
            next_r_best = jnp.where(armijo_ok | improved, r_cand, r_best)
            next_res_best = jnp.where(armijo_ok | improved, res_cand, res_best)

            return (
                0.5 * alpha,
                next_z_best,
                next_r_best,
                next_res_best,
                armijo_ok,
                ls_it + 1,
            )

        _f_alpha, z_next, r_next, res_next, accepted_ls, _ls_iters = jax.lax.while_loop(
            _ls_cond,
            _ls_body,
            ls_init,
        )
        made_progress = accepted_ls | (res_next < res_c)
        step_tiny = jnp.max(jnp.abs(safe_delta)) <= 1e-15 * (1.0 + jnp.max(jnp.abs(z_c)))
        stalled_next = (~delta_finite) | ((~made_progress) & (~step_tiny))

        z_full = z_c - safe_delta
        polish_ok = (~made_progress) & step_tiny & _domain_valid(z_full)

        def _polish(_: None) -> tuple[Array, Array, Array]:
            r_pol = residual_fn(z_full)
            res_pol = jnp.max(jnp.abs(r_pol))
            better = jnp.all(jnp.isfinite(r_pol)) & (res_pol <= res_c)
            return (
                jnp.where(better, z_full, z_c),
                jnp.where(better, r_pol, r_c),
                jnp.where(better, res_pol, res_c),
            )

        z_out, r_out, res_out = jax.lax.cond(
            polish_ok,
            _polish,
            lambda _: (z_next, r_next, res_next),
            operand=None,
        )
        stalled_final = stalled_next | (polish_ok & (res_out >= res_c))
        return z_out, r_out, res_out, it_c + 1, stalled_final

    z_star, _r_star, res_star, iters_i32, _stalled = jax.lax.while_loop(
        _cond,
        _body,
        init_state,
    )
    iters_f64 = jnp.asarray(iters_i32, dtype=jnp.float64)
    res_f64 = jnp.asarray(res_star, dtype=jnp.float64)
    return (
        assert_float64(z_star, name="z_star"),
        assert_float64(iters_f64, name="newton_iters"),
        assert_float64(res_f64, name="newton_residual"),
    )


def _zero_float0_like_non_inexact(tree: PyTree) -> PyTree:
    """Create symbolic zero float0 cotangents for integer/boolean JAX array leaves."""
    return jax.tree_util.tree_map(
        lambda a: np.zeros(a.shape, dtype=jax.dtypes.float0),
        tree,
    )


def solve_implicit_step_ift(
    residual_fn: Callable[[Array, Array, PyTree], Array],
    z: Array,
    theta_tree: PyTree,
    *,
    z_init_fn: Callable[[Array, PyTree], Array] | None = None,
    newton_tol: float = 1e-13,
    max_newton_iters: int = 25,
    linear_solver: LinearSolverMode = "auto",
    dense_cutoff: int = 256,
    positive_mask: Array | None = None,
    max_step_inf: float | None = None,
) -> tuple[Array, Array, Array]:
    """Solve $F(z', z, \\theta) = 0$ with exact ``jax.custom_vjp`` Implicit Function Theorem adjoint."""
    enable_float64()
    assert_float64(z, name="z")
    assert_float64(theta_tree, name="theta_tree")

    full_bundle = (theta_tree, positive_mask)
    dyn_theta, rest_bundle = eqx.partition(full_bundle, eqx.is_inexact_array)
    non_inexact_arrs, static_bundle = eqx.partition(rest_bundle, eqx.is_array)

    def _unpack(dyn_th: PyTree, ni_arrs: PyTree) -> tuple[PyTree, Array | None]:
        recombined: tuple[PyTree, Array | None] = eqx.combine(
            dyn_th, ni_arrs, static_bundle
        )
        return recombined

    def _eval_F(z_prime: Array, z_prev: Array, dyn_th: PyTree, ni_arrs: PyTree) -> Array:
        th, _pm = _unpack(dyn_th, ni_arrs)
        return residual_fn(z_prime, z_prev, th)

    def _primal_solve(
        z_prev: Array, dyn_th: PyTree, ni_arrs: PyTree
    ) -> tuple[Array, Array, Array]:
        th, pm = _unpack(dyn_th, ni_arrs)
        z_guess = z_prev if z_init_fn is None else z_init_fn(z_prev, th)
        return damped_newton_solve(
            lambda zp: residual_fn(zp, z_prev, th),
            z_guess,
            newton_tol=newton_tol,
            max_newton_iters=max_newton_iters,
            linear_solver=linear_solver,
            dense_cutoff=dense_cutoff,
            positive_mask=pm,
            max_step_inf=max_step_inf,
        )

    @jax.custom_vjp
    def _ift_op(
        z_prev: Array, dyn_th: PyTree, ni_arrs: PyTree
    ) -> tuple[Array, Array, Array]:
        return _primal_solve(z_prev, dyn_th, ni_arrs)

    def _ift_fwd(
        z_prev: Array,
        dyn_th: PyTree,
        ni_arrs: PyTree,
    ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, PyTree, PyTree]]:
        z_star, iters, res = _primal_solve(z_prev, dyn_th, ni_arrs)
        return (z_star, iters, res), (z_star, z_prev, dyn_th, ni_arrs)

    def _ift_bwd(
        saved: tuple[Array, Array, PyTree, PyTree],
        cotangents: tuple[Array, Array, Array],
    ) -> tuple[Array, PyTree, PyTree]:
        z_star, z_prev, dyn_th, ni_arrs = saved
        v_z_star, _v_iters, _v_res = cotangents
        v_z_star = jnp.asarray(v_z_star, dtype=jnp.float64)

        _, vjp_zp = jax.vjp(lambda zp: _eval_F(zp, z_prev, dyn_th, ni_arrs), z_star)

        def _jt_mv(u: Array) -> Array:
            (jtu,) = vjp_zp(u)
            return jnp.asarray(jtu, dtype=jnp.float64)

        def _dense_jt() -> Array:
            jac_zp: Array = jax.jacfwd(lambda zp: _eval_F(zp, z_prev, dyn_th, ni_arrs))(
                z_star
            )
            return jnp.asarray(jac_zp, dtype=jnp.float64).T

        lam = solve_linear_operator(
            _jt_mv,
            v_z_star,
            dense_matrix_fn=_dense_jt,
            linear_solver=linear_solver,
            dense_cutoff=dense_cutoff,
            gmres_tol=1e-14,
            regularize_singular=False,
        )

        _, vjp_inputs = jax.vjp(
            lambda zz, dd: _eval_F(z_star, zz, dd, ni_arrs), z_prev, dyn_th
        )
        df_dz_T_lam, df_dth_T_lam = vjp_inputs(lam)

        grad_z = assert_float64(-df_dz_T_lam, name="ift_grad_z")
        grad_dyn_th = jax.tree_util.tree_map(
            lambda g: assert_float64(-g, name="ift_grad_theta"),
            df_dth_T_lam,
        )
        grad_ni = _zero_float0_like_non_inexact(ni_arrs)
        return grad_z, grad_dyn_th, grad_ni

    _ift_op.defvjp(_ift_fwd, _ift_bwd)
    return _ift_op(z, dyn_theta, non_inexact_arrs)


def solve_adaptive_macro_step_ift(
    substep_residual_fn: Callable[[Array, Array, Array, Array, PyTree], Array],
    substep_rates_fn: Callable[[Array, Array, Array, Array, PyTree], tuple[Array, Array, Array]],
    z: Array,
    t_start: Array,
    dt: Array,
    theta_tree: PyTree,
    *,
    root_init_fn: Callable[[Array], Array] | None = None,
    apply_root_fn: Callable[[Array, Array, PyTree], Array] | None = None,
    newton_tol: float = 1e-13,
    max_newton_iters: int = 25,
    linear_solver: LinearSolverMode = "auto",
    dense_cutoff: int = 256,
    max_substeps: int = 8,
    positive_mask: Array | None = None,
    max_step_inf: float | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    """Solve one macro-step $[t, t + \\Delta t]$ with single-graph adaptive sub-stepping and IFT VJP.

    Compiles a **single** Newton/Jacobian loop in forward HLO and a **single** IFT linear-solve
    loop in backward HLO regardless of ``max_substeps``, while keeping saved residuals strictly
    $O(1)$ with respect to ``max_newton_iters``.

    Returns:
        Tuple ``(z_next, newton_iters, newton_residual, sigma_int, port_power, port_entropy_flux, substeps)``.
    """
    enable_float64()
    assert_float64(z, name="z")
    assert_float64(t_start, name="t_start")
    assert_float64(dt, name="dt")
    assert_float64(theta_tree, name="theta_tree")

    dim = int(z.shape[0])
    full_bundle = (theta_tree, positive_mask)
    dyn_theta, rest_bundle = eqx.partition(full_bundle, eqx.is_inexact_array)
    non_inexact_arrs, static_bundle = eqx.partition(rest_bundle, eqx.is_array)

    def _unpack(dyn_th: PyTree, ni_arrs: PyTree) -> tuple[PyTree, Array | None]:
        recombined: tuple[PyTree, Array | None] = eqx.combine(
            dyn_th, ni_arrs, static_bundle
        )
        return recombined

    def _init_w(z_k: Array) -> Array:
        return z_k if root_init_fn is None else root_init_fn(z_k)

    def _next_z(z_k: Array, w_k: Array, th: PyTree) -> Array:
        return w_k if apply_root_fn is None else apply_root_fn(z_k, w_k, th)

    def _eval_F(
        w_k: Array,
        z_k: Array,
        t_mid_k: Array,
        dt_sub: Array,
        dyn_th: PyTree,
        ni_arrs: PyTree,
    ) -> Array:
        th, _pm = _unpack(dyn_th, ni_arrs)
        return substep_residual_fn(w_k, z_k, t_mid_k, dt_sub, th)

    def _primal_macro(
        z_in: Array,
        t0_in: Array,
        dt_in: Array,
        dyn_th: PyTree,
        ni_arrs: PyTree,
    ) -> tuple[
        tuple[Array, Array, Array, Array, Array, Array, Array],
        tuple[Array, Array, Array],
    ]:
        th, pm = _unpack(dyn_th, ni_arrs)

        def _run_m(
            m_i32: Array,
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
            m_f64 = jnp.asarray(m_i32, dtype=jnp.float64)
            dt_sub = dt_in / m_f64
            zero = jnp.asarray(0.0, dtype=jnp.float64)
            w_buf0 = jnp.zeros((max_substeps, dim), dtype=jnp.float64)
            z_buf0 = jnp.zeros((max_substeps, dim), dtype=jnp.float64)

            def _sub_body(
                k: int,
                carry: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                z_k, it_acc, res_max, sig_acc, pwr_acc, phi_acc, w_buf, z_buf = carry
                k_f64 = jnp.asarray(k, dtype=jnp.float64)
                t_mid_k = t0_in + (k_f64 + 0.5) * dt_sub

                w_k, it_k, res_k = damped_newton_solve(
                    lambda w: substep_residual_fn(w, z_k, t_mid_k, dt_sub, th),
                    _init_w(z_k),
                    newton_tol=newton_tol,
                    max_newton_iters=max_newton_iters,
                    linear_solver=linear_solver,
                    dense_cutoff=dense_cutoff,
                    positive_mask=pm,
                    max_step_inf=max_step_inf,
                )
                z_kp1 = _next_z(z_k, w_k, th)
                sig_k, pwr_k, phi_k = substep_rates_fn(w_k, z_k, t_mid_k, dt_sub, th)
                w_buf_next = w_buf.at[k].set(w_k)
                z_buf_next = z_buf.at[k].set(z_k)
                return (
                    z_kp1,
                    it_acc + it_k,
                    jnp.maximum(res_max, res_k),
                    sig_acc + sig_k,
                    pwr_acc + pwr_k,
                    phi_acc + phi_k,
                    w_buf_next,
                    z_buf_next,
                )

            z_end, it_s, res_m, sig_s, pwr_s, phi_s, w_b, z_b = jax.lax.fori_loop(
                0,
                m_i32,
                _sub_body,
                (z_in, zero, zero, zero, zero, zero, w_buf0, z_buf0),
            )
            return (
                z_end,
                it_s,
                res_m,
                sig_s / m_f64,
                pwr_s / m_f64,
                phi_s / m_f64,
                w_b,
                z_b,
            )

        m0 = jnp.asarray(1, dtype=jnp.int32)
        first = _run_m(m0)

        if max_substeps == 1:
            z_e, it_e, res_e, sig_e, pwr_e, phi_e, w_e, z_b_e = first
            return (
                (
                    z_e,
                    it_e,
                    res_e,
                    sig_e,
                    pwr_e,
                    phi_e,
                    jnp.asarray(1.0, dtype=jnp.float64),
                ),
                (w_e, z_b_e, m0),
            )

        max_m_i32 = jnp.asarray(max_substeps, dtype=jnp.int32)
        init_loop = (m0, *first)

        def _m_cond(
            st: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
        ) -> Array:
            m_curr = st[0]
            res_curr = st[3]
            conv = jnp.isfinite(res_curr) & (res_curr <= newton_tol)
            return (~conv) & (m_curr < max_m_i32)

        def _m_body(
            st: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
            m_curr = st[0]
            m_next = jnp.minimum(m_curr * 2, max_m_i32)
            nxt = _run_m(m_next)
            return (m_next, *nxt)

        m_fin, z_f, it_f, res_f, sig_f, pwr_f, phi_f, w_f, zb_f = jax.lax.while_loop(
            _m_cond,
            _m_body,
            init_loop,
        )
        m_fin_f64 = jnp.asarray(m_fin, dtype=jnp.float64)
        return (
            (z_f, it_f, res_f, sig_f, pwr_f, phi_f, m_fin_f64),
            (w_f, zb_f, m_fin),
        )

    @jax.custom_vjp
    def _macro_op(
        z_in: Array,
        t0_in: Array,
        dt_in: Array,
        dyn_th: PyTree,
        ni_arrs: PyTree,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        outs, _aux = _primal_macro(z_in, t0_in, dt_in, dyn_th, ni_arrs)
        return outs

    def _macro_fwd(
        z_in: Array,
        t0_in: Array,
        dt_in: Array,
        dyn_th: PyTree,
        ni_arrs: PyTree,
    ) -> tuple[
        tuple[Array, Array, Array, Array, Array, Array, Array],
        tuple[Array, Array, Array, Array, Array, PyTree, PyTree],
    ]:
        outs, (w_b, z_b, m_fin) = _primal_macro(z_in, t0_in, dt_in, dyn_th, ni_arrs)
        return outs, (w_b, z_b, m_fin, t0_in, dt_in, dyn_th, ni_arrs)

    def _macro_bwd(
        saved: tuple[Array, Array, Array, Array, Array, PyTree, PyTree],
        cotangents: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, PyTree, PyTree]:
        w_buf, z_buf, m_fin, t0_in, dt_in, dyn_th, ni_arrs = saved
        v_z_end = jnp.asarray(cotangents[0], dtype=jnp.float64)
        v_sig_mean = jnp.asarray(cotangents[3], dtype=jnp.float64)
        v_pwr_mean = jnp.asarray(cotangents[4], dtype=jnp.float64)
        v_phi_mean = jnp.asarray(cotangents[5], dtype=jnp.float64)
        m_f64 = jnp.asarray(m_fin, dtype=jnp.float64)
        dt_sub = dt_in / m_f64
        v_rates_sub = (
            v_sig_mean / m_f64,
            v_pwr_mean / m_f64,
            v_phi_mean / m_f64,
        )

        zero_t = jnp.asarray(0.0, dtype=jnp.float64)
        zero_dyn = jax.tree_util.tree_map(jnp.zeros_like, dyn_th)

        def _eval_rates(
            w_k: Array,
            z_k: Array,
            t_mid_k: Array,
            dts: Array,
            dth: PyTree,
        ) -> tuple[Array, Array, Array]:
            th, _pm = _unpack(dth, ni_arrs)
            return substep_rates_fn(w_k, z_k, t_mid_k, dts, th)

        def _rev_body(
            r_idx: int,
            bwd_carry: tuple[Array, Array, Array, PyTree],
        ) -> tuple[Array, Array, Array, PyTree]:
            k = m_fin - 1 - r_idx

            def _active_substep(
                carry_in: tuple[Array, Array, Array, PyTree],
            ) -> tuple[Array, Array, Array, PyTree]:
                v_z_kp1, g_t0_acc, g_dt_acc, g_th_acc = carry_in
                z_k = z_buf[k]
                w_k = w_buf[k]
                k_f64 = jnp.asarray(k, dtype=jnp.float64)
                t_mid_k = t0_in + (k_f64 + 0.5) * dt_sub

                _, vjp_apply = jax.vjp(
                    lambda zk, wk, dth: _next_z(zk, wk, _unpack(dth, ni_arrs)[0]),
                    z_k,
                    w_k,
                    dyn_th,
                )
                gz_direct, gw_apply, gth_direct = vjp_apply(v_z_kp1)

                _, vjp_rates = jax.vjp(
                    _eval_rates,
                    w_k,
                    z_k,
                    t_mid_k,
                    dt_sub,
                    dyn_th,
                )
                gw_rates, gz_rates, gtm_rates, gdts_rates, gth_rates = vjp_rates(
                    v_rates_sub
                )

                gw_k = jnp.asarray(gw_apply + gw_rates, dtype=jnp.float64)

                _, vjp_w = jax.vjp(
                    lambda ww: _eval_F(ww, z_k, t_mid_k, dt_sub, dyn_th, ni_arrs),
                    w_k,
                )

                def _jt_mv(u: Array) -> Array:
                    (jtu,) = vjp_w(u)
                    return jnp.asarray(jtu, dtype=jnp.float64)

                def _dense_jt() -> Array:
                    jac_w: Array = jax.jacfwd(
                        lambda ww: _eval_F(ww, z_k, t_mid_k, dt_sub, dyn_th, ni_arrs)
                    )(w_k)
                    return jnp.asarray(jac_w, dtype=jnp.float64).T

                lam = solve_linear_operator(
                    _jt_mv,
                    gw_k,
                    dense_matrix_fn=_dense_jt,
                    linear_solver=linear_solver,
                    dense_cutoff=dense_cutoff,
                    gmres_tol=1e-14,
                    regularize_singular=False,
                )

                _, vjp_inputs = jax.vjp(
                    lambda zk, tm, dts, dth: _eval_F(
                        w_k, zk, tm, dts, dth, ni_arrs
                    ),
                    z_k,
                    t_mid_k,
                    dt_sub,
                    dyn_th,
                )
                df_dzk, df_dtm, df_ddts, df_ddth = vjp_inputs(lam)

                g_tm_tot = gtm_rates - df_dtm
                g_dts_tot = gdts_rates - df_ddts

                v_z_k = jnp.asarray(gz_direct + gz_rates - df_dzk, dtype=jnp.float64)
                g_t0_next = g_t0_acc + g_tm_tot
                g_dt_next = g_dt_acc + ((k_f64 + 0.5) * g_tm_tot + g_dts_tot) / m_f64
                g_th_next = jax.tree_util.tree_map(
                    lambda acc, gd, gr, d: acc + gd + gr - d,
                    g_th_acc,
                    gth_direct,
                    gth_rates,
                    df_ddth,
                )
                return v_z_k, g_t0_next, g_dt_next, g_th_next

            res_carry: tuple[Array, Array, Array, PyTree] = jax.lax.cond(
                k >= 0,
                _active_substep,
                lambda c: c,
                bwd_carry,
            )
            return res_carry

        v_z0, g_t0, g_dt, g_th = jax.lax.fori_loop(
            0,
            max_substeps,
            _rev_body,
            (v_z_end, zero_t, zero_t, zero_dyn),
        )
        grad_ni = _zero_float0_like_non_inexact(ni_arrs)
        return (
            assert_float64(v_z0, name="ift_macro_grad_z"),
            assert_float64(g_t0, name="ift_macro_grad_t0"),
            assert_float64(g_dt, name="ift_macro_grad_dt"),
            jax.tree_util.tree_map(
                lambda g: assert_float64(g, name="ift_macro_grad_theta"),
                g_th,
            ),
            grad_ni,
        )

    _macro_op.defvjp(_macro_fwd, _macro_bwd)
    return _macro_op(z, t_start, dt, dyn_theta, non_inexact_arrs)


def checkpointed_scan(
    step_fn: Callable[[CarryT, InputT], tuple[CarryT, OutputT]],
    init_carry: CarryT,
    xs: InputT,
    *,
    length: int | None = None,
) -> tuple[CarryT, OutputT]:
    """Execute ``jax.lax.scan`` with per-step ``jax.checkpoint`` rematerialization."""
    remat_step = cast(
        Callable[[CarryT, InputT], tuple[CarryT, OutputT]],
        jax.checkpoint(step_fn),
    )
    return jax.lax.scan(remat_step, init_carry, xs, length=length)


def trajectory_value_and_grad(
    rollout_loss_fn: Callable[[Array, PyTree], Array],
    z0: Array,
    params: PyTree = None,
) -> tuple[Array, tuple[Array, PyTree]]:
    """Evaluate scalar trajectory loss and exact float64 gradients wrt ``(z0, params)``."""
    enable_float64()
    assert_float64(z0, name="z0")
    if params is not None:
        assert_float64(params, name="params")

    if params is None:
        val, gz0 = jax.value_and_grad(lambda zz: rollout_loss_fn(zz, None))(z0)
        return (
            assert_float64(val, name="loss"),
            (assert_float64(gz0, name="grad_z0"), None),
        )

    val, (gz0, gparams) = jax.value_and_grad(rollout_loss_fn, argnums=(0, 1))(z0, params)
    return (
        assert_float64(val, name="loss"),
        (
            assert_float64(gz0, name="grad_z0"),
            assert_float64(gparams, name="grad_params"),
        ),
    )
