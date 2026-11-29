"""Positivity-preserving log-coordinate pullback GENERIC integrator ($y_i = \\ln z_i$)."""

from __future__ import annotations

import math
from typing import Any, TypeAlias, overload

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.core.discrete_grad import DiscreteGradient, GonzalezDiscreteGradient
from dgeneric.core.operators import (
    OnsagerOperator,
    PoissonOperator,
    orthonormalize_columns,
    project_orthogonal,
)
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials, wrap_pytree_callable
from dgeneric.core.state import StateSpace
from dgeneric.core.system import GeneralizedGenericSystem, GenericSystem, PortGenericSystem
from dgeneric.inference.adjoint import (
    LinearSolverMode,
    checkpointed_scan,
    solve_adaptive_macro_step_ift,
    validate_solver_settings,
)
from dgeneric.integrators.base import (
    AnySystem,
    EnergyEntropyLedger,
    PortInputFn,
    StepDiagnostics,
    TrajectoryResult,
    coerce_flat_state,
    get_potentials,
    get_state_space,
    max_casimir_drift,
    unpack_system,
    validate_dt,
    validate_time_grid,
)
from dgeneric.integrators.discrete_gradient import validate_initial_positivity
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree: TypeAlias = Any


_EXPREL_INV_FACT: tuple[float, ...] = tuple(1.0 / math.factorial(k + 1) for k in range(17))


def _exprel(x: Array) -> Array:
    """Smooth $C^\\infty$-accurate evaluation of $(\\exp(x) - 1) / x$ in IEEE-754 float64.

    Uses a 16th-order Horner polynomial $\\sum_{k=0}^{16} x^k / (k+1)!$ for $|x| < 0.25$
    (truncation $< 10^{-26}$ on value and $< 10^{-22}$ on 1st/2nd derivatives), smoothly
    transitioning to ``expm1(x) / x`` where $|x|^3 \\ge 0.015625$ eliminates subtractive
    cancellation in higher-order AD derivatives (``d1 < 1e-15``, ``d2 < 2e-15`` everywhere).
    """
    ax = jnp.abs(x)
    small = ax < 0.25
    safe_x = jnp.where(small, 1.0, x)
    poly = jnp.asarray(_EXPREL_INV_FACT[16], dtype=jnp.float64)
    for k in range(15, -1, -1):
        poly = poly * x + _EXPREL_INV_FACT[k]
    return jnp.asarray(jnp.where(small, poly, jnp.expm1(safe_x) / safe_x), dtype=jnp.float64)


def z_to_log_coords(z: Array, positive_mask: Array) -> Array:
    """Map primal state $z$ to log-coordinates $y_i = \\ln(z_i)$ on ``positive_mask``."""
    assert_float64(z, name="z")
    validate_initial_positivity(z, positive_mask)
    safe_z = jnp.where(positive_mask, z, 1.0)
    y = jnp.where(positive_mask, jnp.log(safe_z), z)
    return assert_float64(y, name="y_log")


def log_coords_to_z(y: Array, positive_mask: Array) -> Array:
    """Map log-coordinates $y$ back to strictly positive primal state $z_i = \\exp(y_i)$ on ``positive_mask``."""
    assert_float64(y, name="y")
    safe_y = jnp.where(positive_mask, y, 0.0)
    z = jnp.where(positive_mask, jnp.exp(safe_y), y)
    return assert_float64(z, name="z_from_log")


def _jacobian_diag_from_z(z: Array, positive_mask: Array) -> Array:
    """Diagonal of $D\\phi(y)$: $z_i > 0$ on ``positive_mask``, $1.0$ elsewhere."""
    return jnp.where(positive_mask, z, 1.0)


class _LogPullbackPotentialFn(eqx.Module):
    """Pulled-back scalar potential $\\hat{F}(y, \\theta) = F(\\phi(y), \\theta)$."""

    fn: PotentialFn = eqx.field(converter=wrap_pytree_callable)
    positive_mask: Array

    def __call__(self, y: Array, params: PyTree) -> Array:
        z = log_coords_to_z(y, self.positive_mask)
        return self.fn(z, params)


class LogPullbackPoissonOperator(eqx.Module):
    """Contravariant Poisson tensor pullback $\\hat{L}(y) = D\\phi(y)^{-1} L(\\phi(y)) D\\phi(y)^{-1}$."""

    base_poisson: PoissonOperator
    positive_mask: Array

    @property
    def is_canonical_jacobi(self) -> bool:
        return self.base_poisson.is_canonical_jacobi

    def mv(
        self,
        y: Array,
        v: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(y, name="y")
        assert_float64(v, name="v")
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        gs_z = None if grad_s is None else inv_d * as_f64(assert_float64(grad_s, name="grad_s"))
        l_z = self.base_poisson.mv(z, inv_d * v, params=params, grad_s=gs_z)
        return assert_float64(inv_d * l_z, name="log_pullback_poisson_mv")

    def dense(
        self,
        y: Array,
        params: PyTree = None,
        grad_s: Array | None = None,
    ) -> Array:
        assert_float64(y, name="y")
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        gs_z = None if grad_s is None else inv_d * as_f64(assert_float64(grad_s, name="grad_s"))
        l_mat = self.base_poisson.dense(z, params=params, grad_s=gs_z)
        pulled = (inv_d[:, None] * l_mat) * inv_d[None, :]
        pulled = 0.5 * (pulled - pulled.T)
        return assert_float64(pulled, name="log_pullback_poisson_dense")


class LogPullbackOnsagerOperator(eqx.Module):
    """Contravariant Onsager metric pullback $\\hat{M}(y) = D\\phi(y)^{-1} M(\\phi(y)) D\\phi(y)^{-1}$."""

    base_onsager: OnsagerOperator
    positive_mask: Array

    @property
    def noise_dim(self) -> int:
        return self.base_onsager.noise_dim

    def mv(
        self,
        y: Array,
        v: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(y, name="y")
        assert_float64(v, name="v")
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        ge_z = None if grad_e is None else inv_d * as_f64(assert_float64(grad_e, name="grad_e"))
        m_z = self.base_onsager.mv(z, inv_d * v, params=params, grad_e=ge_z)
        return assert_float64(inv_d * m_z, name="log_pullback_onsager_mv")

    def dense(
        self,
        y: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(y, name="y")
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        ge_z = None if grad_e is None else inv_d * as_f64(assert_float64(grad_e, name="grad_e"))
        m_mat = self.base_onsager.dense(z, params=params, grad_e=ge_z)
        pulled = (inv_d[:, None] * m_mat) * inv_d[None, :]
        pulled = 0.5 * (pulled + pulled.T)
        return assert_float64(pulled, name="log_pullback_onsager_dense")

    def noise_mv(
        self,
        y: Array,
        dW: Array,
        params: PyTree = None,
        grad_e: Array | None = None,
    ) -> Array:
        assert_float64(y, name="y")
        assert_float64(dW, name="dW")
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        ge_z = None if grad_e is None else inv_d * as_f64(assert_float64(grad_e, name="grad_e"))
        b_z = self.base_onsager.noise_mv(z, dW, params=params, grad_e=ge_z)
        return assert_float64(inv_d * b_z, name="log_pullback_onsager_noise_mv")


class _LogPullbackDissipationFn(eqx.Module):
    base_sys: GeneralizedGenericSystem
    positive_mask: Array

    def __call__(self, y: Array, xi_y: Array, params: PyTree) -> Array:
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        return self.base_sys.dissipation_potential(z, inv_d * xi_y, params)


class _LogPullbackPortOpFn(eqx.Module):
    port_sys: PortGenericSystem
    positive_mask: Array

    def __call__(
        self,
        y: Array,
        u_ext: PyTree,
        params: PyTree,
        grad_e_y: Array,
        grad_s_y: Array,
    ) -> Array:
        z = log_coords_to_z(y, self.positive_mask)
        inv_d = 1.0 / _jacobian_diag_from_z(z, self.positive_mask)
        v_z = self.port_sys.port_rhs(
            z,
            u_ext=u_ext,
            params=params,
            grad_e=inv_d * grad_e_y,
            grad_s=inv_d * grad_s_y,
        )
        return inv_d * v_z


class _LogPullbackPortScalarFn(eqx.Module):
    scalar_fn: Any = eqx.field(converter=wrap_pytree_callable)
    positive_mask: Array

    def __call__(self, y: Array, u_ext: PyTree, params: PyTree) -> Array:
        z = log_coords_to_z(y, self.positive_mask)
        res: Array = self.scalar_fn(z, u_ext, params)
        return res


@overload
def pullback_system_to_log_coords(system: GenericSystem) -> GenericSystem: ...


@overload
def pullback_system_to_log_coords(
    system: GeneralizedGenericSystem,
) -> GeneralizedGenericSystem: ...


@overload
def pullback_system_to_log_coords(system: PortGenericSystem) -> PortGenericSystem: ...


def pullback_system_to_log_coords(system: AnySystem) -> AnySystem:
    """Pull back a GENERIC system onto unconstrained log-coordinates $y_i = \\ln(z_i)$ on ``positive_mask``."""
    enable_float64()
    base_sys, port_sys = unpack_system(system)
    sp = base_sys.state_space
    mask = sp.positive_mask

    y_space = StateSpace(
        example_tree=sp.example_tree,
        dim=sp.dim,
        positive_mask=jnp.zeros((sp.dim,), dtype=jnp.bool_),
        slices=sp.slices,
    )
    pots = base_sys.potentials
    y_pots = ThermodynamicPotentials(
        energy_fn=_LogPullbackPotentialFn(pots.energy_fn, mask),
        entropy_fn=_LogPullbackPotentialFn(pots.entropy_fn, mask),
        casimir_fns=tuple(_LogPullbackPotentialFn(c_fn, mask) for c_fn in pots.casimir_fns),
    )
    y_poisson = LogPullbackPoissonOperator(base_sys.poisson, mask)

    y_base: GenericSystem | GeneralizedGenericSystem
    if isinstance(base_sys, GenericSystem):
        y_onsager = LogPullbackOnsagerOperator(base_sys.onsager, mask)
        y_base = GenericSystem(
            potentials=y_pots,
            poisson=y_poisson,
            onsager=y_onsager,
            state_space=y_space,
        )
    else:
        y_base = GeneralizedGenericSystem(
            potentials=y_pots,
            poisson=y_poisson,
            dissipation_potential_fn=_LogPullbackDissipationFn(base_sys, mask),
            state_space=y_space,
        )

    if port_sys is None:
        return y_base

    return PortGenericSystem(
        base=y_base,
        port_operator_fn=_LogPullbackPortOpFn(port_sys, mask),
        port_power_fn=_LogPullbackPortScalarFn(port_sys.port_power_fn, mask),
        port_entropy_flux_fn=_LogPullbackPortScalarFn(port_sys.port_entropy_flux_fn, mask),
    )


def _increment_chart_flux_and_rates(
    dg: DiscreteGradient,
    system: AnySystem,
    z_base: Array,
    dy: Array,
    params: PyTree,
    u_ext: PyTree,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate exact discrete-gradient log-pullback flux using discrete log-mean Jacobian $\\bar{d}_i = \\Lambda(z_i, z'_i)$.

    Since $z'_i - z_i = z_i \\frac{e^{\\Delta y_i} - 1}{\\Delta y_i}\\,\\Delta y_i = \\bar{d}_i\\,\\Delta y_i$,
    setting $\\bar{g}_{F,\\eta} = \\bar{d} \\odot \\bar{\\nabla}_z F(z, z')$ satisfies the exact discrete chain rule
    $\\bar{g}_{F,\\eta}^\\top \\Delta y = \\bar{\\nabla}_z F(z, z')^\\top (z' - z) = F(z') - F(z)$ identically!
    """
    base_sys, port_sys = unpack_system(system)
    pots = base_sys.potentials
    mask = base_sys.state_space.positive_mask

    safe_dy = jnp.where(mask, dy, 0.0)
    z_next = jnp.where(mask, z_base * jnp.exp(safe_dy), z_base + dy)
    bar_d = jnp.where(mask, z_base * _exprel(safe_dy), 1.0)
    inv_bar_d = 1.0 / bar_d
    z_geom = jnp.where(mask, z_base * jnp.exp(0.5 * safe_dy), z_base + 0.5 * dy)

    bar_ge_z = dg(pots.energy_fn, z_base, z_next, params)
    bar_gs_z = dg(pots.entropy_fn, z_base, z_next, params)
    bar_gcs_z = [dg(c_fn, z_base, z_next, params) for c_fn in pots.casimir_fns]

    bar_ge_eta = bar_d * bar_ge_z
    bar_gs_eta = bar_d * bar_gs_z
    bar_gcs_eta = [bar_d * gc for gc in bar_gcs_z]

    # Reversible pulled-back operator
    basis_sc = orthonormalize_columns([bar_gs_eta, *bar_gcs_eta])
    ge_eta_perp = project_orthogonal(project_orthogonal(bar_ge_eta, basis_sc), basis_sc)
    l_z = base_sys.poisson.mv(z_geom, inv_bar_d * ge_eta_perp, params=params, grad_s=bar_gs_z)
    v_rev_eta = project_orthogonal(project_orthogonal(inv_bar_d * l_z, basis_sc), basis_sc)

    # Irreversible pulled-back operator
    basis_ec = orthonormalize_columns([bar_ge_eta, *bar_gcs_eta])
    gs_eta_perp = project_orthogonal(project_orthogonal(bar_gs_eta, basis_ec), basis_ec)
    if isinstance(base_sys, GenericSystem):
        m_z = base_sys.onsager.mv(
            z_geom, inv_bar_d * gs_eta_perp, params=params, grad_e=bar_ge_z
        )
    else:
        m_z = base_sys.grad_xi_dissipation(z_geom, inv_bar_d * gs_eta_perp, params=params)
    v_irr_eta = project_orthogonal(project_orthogonal(inv_bar_d * m_z, basis_ec), basis_ec)
    sigma_int = jnp.dot(bar_gs_eta, v_irr_eta)

    # External boundary ports in pulled-back chart
    if port_sys is not None and u_ext is not None:
        v_port_z = port_sys.port_rhs(
            z_geom, u_ext=u_ext, params=params, grad_e=bar_ge_z, grad_s=bar_gs_z
        )
        v_port_eta = inv_bar_d * v_port_z
        p_ext = jnp.dot(bar_ge_eta, v_port_eta)
        phi_s = jnp.dot(bar_gs_eta, v_port_eta)
    else:
        v_port_eta = jnp.zeros_like(z_base)
        p_ext = jnp.asarray(0.0, dtype=jnp.float64)
        phi_s = jnp.asarray(0.0, dtype=jnp.float64)

    v_tot_eta = assert_float64(v_rev_eta + v_irr_eta + v_port_eta, name="log_chart_v_tot")
    return (
        v_tot_eta,
        assert_float64(sigma_int, name="log_sigma_int"),
        assert_float64(p_ext, name="log_port_power"),
        assert_float64(phi_s, name="log_port_entropy_flux"),
    )


@eqx.filter_jit
def _pos_macro_step_jitted(
    integrator: PositivityLogIntegrator,
    system: AnySystem,
    z_arr: Array,
    t_arr: Array,
    dt_arr: Array,
    params: PyTree,
    u_ext: PyTree,
    wrapped_u_fn: PortInputFn | None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    return integrator._macro_step_core(
        system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn
    )


@eqx.filter_jit
def _pos_integrate_jitted(
    integrator: PositivityLogIntegrator,
    system: AnySystem,
    z0_flat: Array,
    ts_arr: Array,
    params: PyTree,
    wrapped_u_fn: PortInputFn | None,
) -> TrajectoryResult:
    space = get_state_space(system)
    pots = get_potentials(system)
    cas0 = pots.casimirs(z0_flat, params)
    t_starts = ts_arr[:-1]
    dts = jnp.diff(ts_arr)

    def _scan_step(
        z_c: Array,
        step_inputs: tuple[Array, Array],
    ) -> tuple[Array, tuple[Array, Array, Array, Array, Array, Array, Array, Array]]:
        t_c, dt_c = step_inputs
        z_n, iters, res, sig_int, p_ext, phi_s, n_sub = integrator._macro_step_core(
            system, z_c, t_c, dt_c, params, None, wrapped_u_fn
        )
        c_drift = max_casimir_drift(pots, z_n, cas0, params)
        return z_n, (z_n, sig_int, p_ext, phi_s, c_drift, iters, res, n_sub)

    z_final, (zs_tail, sig_arr, pwr_arr, phi_arr, cdr_arr, it_arr, res_arr, sub_arr) = (
        checkpointed_scan(_scan_step, z0_flat, (t_starts, dts))
    )
    zs = jnp.concatenate([z0_flat[None, :], zs_tail], axis=0)
    energies_all = jax.vmap(lambda zz: pots.energy(zz, params))(zs)
    entropies_all = jax.vmap(lambda zz: pots.entropy(zz, params))(zs)
    ledger = EnergyEntropyLedger(
        energy=energies_all[1:],
        entropy=entropies_all[1:],
        delta_e=jnp.diff(energies_all),
        delta_s=jnp.diff(entropies_all),
        sigma_int=sig_arr,
        port_power=pwr_arr,
        port_entropy_flux=phi_arr,
        casimir_drift=cdr_arr,
        newton_iters=it_arr,
        newton_residual=res_arr,
        substeps=sub_arr,
    )
    return TrajectoryResult(
        ts=ts_arr,
        zs=zs,
        ledger=ledger,
        final_state_tree=space.unflatten(z_final),
    )


class PositivityLogIntegrator(eqx.Module):
    """Unconditionally positivity-preserving Discrete-Gradient GENERIC integrator."""

    dg: DiscreteGradient = eqx.field(default_factory=GonzalezDiscreteGradient)
    newton_tol: float = eqx.field(default=1e-13, static=True)
    max_newton_iters: int = eqx.field(default=30, static=True)
    linear_solver: LinearSolverMode = eqx.field(default="auto", static=True)
    max_substeps: int = eqx.field(default=8, static=True)
    dense_cutoff: int = eqx.field(default=256, static=True)
    max_log_step: float = eqx.field(default=500.0, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if not callable(self.dg):
            raise TypeError(f"dg must be a callable DiscreteGradient, got {type(self.dg)!r}.")
        validate_solver_settings(
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            max_substeps=self.max_substeps,
            cls_name="PositivityLogIntegrator",
        )
        if (
            isinstance(self.dense_cutoff, bool)
            or not isinstance(self.dense_cutoff, int)
            or self.dense_cutoff < 1
        ):
            raise ValueError(f"dense_cutoff must be an integer >= 1, got {self.dense_cutoff!r}.")
        if (
            isinstance(self.max_log_step, bool)
            or not isinstance(self.max_log_step, (int, float))
            or not math.isfinite(self.max_log_step)
            or self.max_log_step <= 0.0
        ):
            raise ValueError(
                f"max_log_step must be a finite positive float, got {self.max_log_step!r}."
            )

    @staticmethod
    def pullback_system(system: AnySystem) -> AnySystem:
        """Construct the global $y = \\ln(z)$ pulled-back GENERIC system for algebraic inspection."""
        return pullback_system_to_log_coords(system)

    def _macro_step_core(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        theta_bundle = (self.dg, system, params, u_ext, u_ext_fn)

        def _resolve_u(t_mid: Array, u_const: PyTree, u_fn_b: PortInputFn | None) -> PyTree:
            u_val = u_fn_b(t_mid) if u_fn_b is not None else u_const
            if u_val is not None:
                assert_float64(u_val, name="u_ext")
            return u_val

        def _apply_dy(z_prev: Array, dy: Array, bundle: PyTree) -> Array:
            mask_b = get_state_space(bundle[1]).positive_mask
            safe_dy = jnp.where(mask_b, dy, 0.0)
            z_out: Array = jnp.asarray(
                jnp.where(mask_b, z_prev * jnp.exp(safe_dy), z_prev + dy),
                dtype=jnp.float64,
            )
            return assert_float64(z_out, name="z_next_pos")

        def _sub_res(
            dy: Array,
            z_prev: Array,
            t_mid: Array,
            dt_sub: Array,
            bundle: PyTree,
        ) -> Array:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            v_eta, _sig, _pwr, _phi = _increment_chart_flux_and_rates(
                dg_op, sys_b, z_prev, dy, p_b, u_sub
            )
            r_dy: Array = jnp.asarray(dy - dt_sub * v_eta, dtype=jnp.float64)
            return assert_float64(r_dy, name="positivity_dy_residual")

        def _sub_rates(
            dy: Array,
            z_prev: Array,
            t_mid: Array,
            _dt_sub: Array,
            bundle: PyTree,
        ) -> tuple[Array, Array, Array]:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            _v_eta, sig, pwr, phi = _increment_chart_flux_and_rates(
                dg_op, sys_b, z_prev, dy, p_b, u_sub
            )
            return sig, pwr, phi

        return solve_adaptive_macro_step_ift(
            _sub_res,
            _sub_rates,
            z,
            t_start,
            dt,
            theta_bundle,
            root_init_fn=jnp.zeros_like,
            apply_root_fn=_apply_dy,
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            dense_cutoff=self.dense_cutoff,
            max_substeps=self.max_substeps,
            positive_mask=None,
            max_step_inf=self.max_log_step,
        )

    def step_with_diagnostics(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
        *,
        t: ArrayLike = 0.0,
        u_ext: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> tuple[Array, StepDiagnostics]:
        """Advance state ``z`` by ``dt`` in log-coordinates and return ``(z_next, StepDiagnostics)``."""
        enable_float64()
        space = get_state_space(system)
        pots = get_potentials(system)
        z_arr = coerce_flat_state(system, z)
        validate_initial_positivity(z_arr, space.positive_mask)
        dt_arr = validate_dt(dt)
        t_arr = as_f64(t)
        if params is not None:
            assert_float64(params, name="params")
        if u_ext is not None:
            assert_float64(u_ext, name="u_ext")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        e_curr = pots.energy(z_arr, params)
        s_curr = pots.entropy(z_arr, params)
        cas_ref = pots.casimirs(z_arr, params)

        z_next, iters, res, sig_int, p_ext, phi_s, n_sub = _pos_macro_step_jitted(
            self, system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn
        )
        e_next = pots.energy(z_next, params)
        s_next = pots.entropy(z_next, params)
        c_drift = max_casimir_drift(pots, z_next, cas_ref, params)

        diag = StepDiagnostics(
            energy=e_next,
            entropy=s_next,
            delta_e=e_next - e_curr,
            delta_s=s_next - s_curr,
            sigma_int=sig_int,
            port_power=p_ext,
            port_entropy_flux=phi_s,
            casimir_drift=c_drift,
            newton_iters=iters,
            newton_residual=res,
            substeps=n_sub,
        )
        return assert_float64(z_next, name="z_next"), diag

    def step(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
        *,
        t: ArrayLike = 0.0,
        u_ext: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> Array:
        """Advance flat state ``z`` by one log-pullback macro-step ``dt``."""
        enable_float64()
        space = get_state_space(system)
        z_arr = coerce_flat_state(system, z)
        validate_initial_positivity(z_arr, space.positive_mask)
        dt_arr = validate_dt(dt)
        t_arr = as_f64(t)
        if params is not None:
            assert_float64(params, name="params")
        if u_ext is not None:
            assert_float64(u_ext, name="u_ext")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None

        z_next, *_rest = _pos_macro_step_jitted(
            self, system, z_arr, t_arr, dt_arr, params, u_ext, wrapped_u_fn
        )
        return assert_float64(z_next, name="z_next")

    def integrate(
        self,
        system: AnySystem,
        z0: PyTree,
        ts: ArrayLike,
        params: PyTree = None,
        u_ext_fn: PortInputFn | None = None,
    ) -> TrajectoryResult:
        """Integrate ``system`` across ``ts`` with unconditional positivity and IFT adjoints."""
        enable_float64()
        space = get_state_space(system)
        z0_flat = coerce_flat_state(system, z0)
        validate_initial_positivity(z0_flat, space.positive_mask)
        ts_arr = validate_time_grid(ts)
        if params is not None:
            assert_float64(params, name="params")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None
        return _pos_integrate_jitted(self, system, z0_flat, ts_arr, params, wrapped_u_fn)
