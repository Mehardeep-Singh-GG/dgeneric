"""Structure-preserving Discrete-Gradient GENERIC integrator with adaptive sub-stepping and IFT AD."""

from __future__ import annotations

from typing import Any, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike

from dgeneric.core.discrete_grad import DiscreteGradient, GonzalezDiscreteGradient
from dgeneric.core.operators import orthonormalize_columns, project_orthogonal
from dgeneric.core.potentials import wrap_pytree_callable
from dgeneric.core.system import GeneralizedGenericSystem, GenericSystem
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
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree: TypeAlias = Any


def discrete_generic_flux_and_rates(
    dg: DiscreteGradient,
    system: AnySystem,
    z: Array,
    z_next: Array,
    params: PyTree = None,
    u_ext: PyTree = None,
    *,
    include_reversible: bool = True,
    include_irreversible: bool = True,
    include_ports: bool = True,
) -> tuple[Array, Array, Array, Array]:
    """Evaluate certified discrete-gradient GENERIC vector field and exact thermodynamic rates."""
    base_sys, port_sys = unpack_system(system)
    pots = base_sys.potentials
    z_mid = 0.5 * (z + z_next)

    bar_ge = dg(pots.energy_fn, z, z_next, params)
    bar_gs = dg(pots.entropy_fn, z, z_next, params)
    bar_gcs = [dg(c_fn, z, z_next, params) for c_fn in pots.casimir_fns]

    if include_reversible:
        basis_sc = orthonormalize_columns([bar_gs, *bar_gcs])
        ge_perp = project_orthogonal(project_orthogonal(bar_ge, basis_sc), basis_sc)
        l_raw = base_sys.poisson.mv(z_mid, ge_perp, params=params, grad_s=bar_gs)
        v_rev = project_orthogonal(project_orthogonal(l_raw, basis_sc), basis_sc)
    else:
        v_rev = jnp.zeros_like(z)

    if include_irreversible:
        basis_ec = orthonormalize_columns([bar_ge, *bar_gcs])
        gs_perp = project_orthogonal(project_orthogonal(bar_gs, basis_ec), basis_ec)
        if isinstance(base_sys, GenericSystem):
            m_raw = base_sys.onsager.mv(z_mid, gs_perp, params=params, grad_e=bar_ge)
        elif isinstance(base_sys, GeneralizedGenericSystem):
            m_raw = base_sys.grad_xi_dissipation(z_mid, gs_perp, params=params)
        else:
            raise TypeError(f"Unsupported base system {type(base_sys)!r}.")
        v_irr = project_orthogonal(project_orthogonal(m_raw, basis_ec), basis_ec)
        sigma_int = jnp.dot(bar_gs, v_irr)
    else:
        v_irr = jnp.zeros_like(z)
        sigma_int = jnp.asarray(0.0, dtype=jnp.float64)

    if include_ports and port_sys is not None and u_ext is not None:
        v_port = port_sys.port_rhs(
            z_mid,
            u_ext=u_ext,
            params=params,
            grad_e=bar_ge,
            grad_s=bar_gs,
        )
        p_ext = jnp.dot(bar_ge, v_port)
        phi_s = jnp.dot(bar_gs, v_port)
    else:
        v_port = jnp.zeros_like(z)
        p_ext = jnp.asarray(0.0, dtype=jnp.float64)
        phi_s = jnp.asarray(0.0, dtype=jnp.float64)

    v_tot = assert_float64(v_rev + v_irr + v_port, name="dg_v_tot")
    return (
        v_tot,
        assert_float64(sigma_int, name="sigma_int"),
        assert_float64(p_ext, name="port_power"),
        assert_float64(phi_s, name="port_entropy_flux"),
    )


def validate_initial_positivity(z: Array, positive_mask: Array) -> None:
    """Validate concrete initial state positivity on ``StateSpace.positive_mask``."""
    if isinstance(z, jax.core.Tracer) or isinstance(positive_mask, jax.core.Tracer):
        return
    try:
        z_np = np.asarray(z, dtype=np.float64)
        mask_np = np.asarray(positive_mask, dtype=bool)
    except Exception:
        return
    if bool(np.any(mask_np)):
        pos_vals = z_np[mask_np]
        if not bool(np.all(pos_vals > 0.0)):
            raise ValueError(
                "Initial state violates strict positivity (z_i > 0) on positive_mask; "
                f"min positive component = {float(np.min(pos_vals)):.6e}."
            )


@eqx.filter_jit
def _dg_macro_step_jitted(
    integrator: DiscreteGradientIntegrator,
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
def _dg_integrate_jitted(
    integrator: DiscreteGradientIntegrator,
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


class DiscreteGradientIntegrator(eqx.Module):
    """Implicit Discrete-Gradient GENERIC integrator with adaptive sub-stepping and IFT adjoints."""

    dg: DiscreteGradient = eqx.field(default_factory=GonzalezDiscreteGradient)
    newton_tol: float = eqx.field(default=1e-13, static=True)
    max_newton_iters: int = eqx.field(default=25, static=True)
    linear_solver: LinearSolverMode = eqx.field(default="auto", static=True)
    max_substeps: int = eqx.field(default=8, static=True)
    dense_cutoff: int = eqx.field(default=256, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if not callable(self.dg):
            raise TypeError(f"dg must be a callable DiscreteGradient, got {type(self.dg)!r}.")
        validate_solver_settings(
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            max_substeps=self.max_substeps,
            cls_name="DiscreteGradientIntegrator",
        )
        if (
            isinstance(self.dense_cutoff, bool)
            or not isinstance(self.dense_cutoff, int)
            or self.dense_cutoff < 1
        ):
            raise ValueError(f"dense_cutoff must be an integer >= 1, got {self.dense_cutoff!r}.")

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
        pos_mask = get_state_space(system).positive_mask
        theta_bundle = (self.dg, system, params, u_ext, u_ext_fn)

        def _resolve_u(t_mid: Array, u_const: PyTree, u_fn_b: PortInputFn | None) -> PyTree:
            u_val = u_fn_b(t_mid) if u_fn_b is not None else u_const
            if u_val is not None:
                assert_float64(u_val, name="u_ext")
            return u_val

        def _sub_res(
            z_prime: Array,
            z_prev: Array,
            t_mid: Array,
            dt_sub: Array,
            bundle: PyTree,
        ) -> Array:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            v_tot, _sig, _pwr, _phi = discrete_generic_flux_and_rates(
                dg_op, sys_b, z_prev, z_prime, params=p_b, u_ext=u_sub
            )
            r_out: Array = jnp.asarray(z_prime - z_prev - dt_sub * v_tot, dtype=jnp.float64)
            return assert_float64(r_out, name="dg_residual")

        def _sub_rates(
            z_prime: Array,
            z_prev: Array,
            t_mid: Array,
            _dt_sub: Array,
            bundle: PyTree,
        ) -> tuple[Array, Array, Array]:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            _v_tot, sig, pwr, phi = discrete_generic_flux_and_rates(
                dg_op, sys_b, z_prev, z_prime, params=p_b, u_ext=u_sub
            )
            return sig, pwr, phi

        return solve_adaptive_macro_step_ift(
            _sub_res,
            _sub_rates,
            z,
            t_start,
            dt,
            theta_bundle,
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            dense_cutoff=self.dense_cutoff,
            max_substeps=self.max_substeps,
            positive_mask=pos_mask,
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
        """Advance state ``z`` by ``dt`` and return ``(z_next, StepDiagnostics)``."""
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

        z_next, iters, res, sig_int, p_ext, phi_s, n_sub = _dg_macro_step_jitted(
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
        """Advance flat state ``z`` by one macro-step ``dt`` with exact IFT adjoint."""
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

        z_next, *_rest = _dg_macro_step_jitted(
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
        """Integrate ``system`` across ``ts`` with checkpointed scan and exact IFT ``custom_vjp``."""
        enable_float64()
        space = get_state_space(system)
        z0_flat = coerce_flat_state(system, z0)
        validate_initial_positivity(z0_flat, space.positive_mask)
        ts_arr = validate_time_grid(ts)
        if params is not None:
            assert_float64(params, name="params")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None
        return _dg_integrate_jitted(self, system, z0_flat, ts_arr, params, wrapped_u_fn)
