"""Shang--Ottinger Strang Reversible-Irreversible Splitting (RIS) integrator for GENERIC systems."""

from __future__ import annotations

from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike

from dgeneric.core.discrete_grad import (
    AVFDiscreteGradient,
    DiscreteGradient,
    GonzalezDiscreteGradient,
)
from dgeneric.core.operators import orthonormalize_columns, project_orthogonal
from dgeneric.core.potentials import PotentialFn, ThermodynamicPotentials, wrap_pytree_callable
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
from dgeneric.integrators.discrete_gradient import (
    discrete_generic_flux_and_rates,
    validate_initial_positivity,
)
from dgeneric.precision import as_f64, assert_float64, enable_float64

PyTree: TypeAlias = Any
ReversibleMode: TypeAlias = Literal["discrete_gradient", "symplectic_midpoint", "implicit_midpoint"]


class _ModifiedEnergyFn(eqx.Module):
    """Matrix-free 2nd-order shadow Hamiltonian $\\tilde{E}_h(z) = E(z) - \\tfrac{h^2}{24} f_{\\text{rev}}^\\top \\nabla^2 E\\,f_{\\text{rev}}$."""

    base_sys: GenericSystem | GeneralizedGenericSystem
    dt_rev: Array

    def __call__(self, z: Array, params: PyTree) -> Array:
        pots = self.base_sys.potentials
        e_val = pots.energy(z, params)
        ge = pots.grad_energy(z, params)
        gs = pots.grad_entropy(z, params)
        f_rev = self.base_sys.poisson.mv(z, ge, params=params, grad_s=gs)
        hvp = pots.hessian_energy_vp(z, f_rev, params=params)
        corr = (self.dt_rev * self.dt_rev / 24.0) * jnp.dot(f_rev, hvp)
        return assert_float64(e_val - corr, name="modified_energy")


def _irreversible_flux(
    dg_energy: DiscreteGradient,
    dg_entropy: DiscreteGradient,
    base_sys: GenericSystem | GeneralizedGenericSystem,
    energy_fn: PotentialFn,
    z: Array,
    z_next: Array,
    params: PyTree,
) -> tuple[Array, Array]:
    """Evaluate discrete-gradient irreversible flux conserving ``energy_fn`` and Casimirs."""
    pots = base_sys.potentials
    z_mid = 0.5 * (z + z_next)
    bar_ge = dg_energy(energy_fn, z, z_next, params)
    bar_gs = dg_entropy(pots.entropy_fn, z, z_next, params)
    bar_gcs = [dg_entropy(c_fn, z, z_next, params) for c_fn in pots.casimir_fns]

    basis_ec = orthonormalize_columns([bar_ge, *bar_gcs])
    gs_perp = project_orthogonal(project_orthogonal(bar_gs, basis_ec), basis_ec)
    if isinstance(base_sys, GenericSystem):
        m_raw = base_sys.onsager.mv(z_mid, gs_perp, params=params, grad_e=bar_ge)
    else:
        m_raw = base_sys.grad_xi_dissipation(z_mid, gs_perp, params=params)
    v_irr = project_orthogonal(project_orthogonal(m_raw, basis_ec), basis_ec)
    sigma_int = jnp.dot(bar_gs, v_irr)
    return (
        assert_float64(v_irr, name="ris_v_irr"),
        assert_float64(sigma_int, name="ris_sigma_int"),
    )


def _symplectic_midpoint_reversible_flux(
    dg: DiscreteGradient,
    system: AnySystem,
    z: Array,
    z_next: Array,
    params: PyTree,
    u_ext: PyTree,
) -> tuple[Array, Array, Array]:
    """Evaluate implicit symplectic-midpoint reversible vector field with exact $S$ & $C_k$ degeneracy."""
    base_sys, port_sys = unpack_system(system)
    pots: ThermodynamicPotentials = base_sys.potentials
    z_mid = 0.5 * (z + z_next)

    ge_mid = pots.grad_energy(z_mid, params)
    bar_gs = dg(pots.entropy_fn, z, z_next, params)
    bar_gcs = [dg(c_fn, z, z_next, params) for c_fn in pots.casimir_fns]

    basis_sc = orthonormalize_columns([bar_gs, *bar_gcs])
    ge_perp = project_orthogonal(project_orthogonal(ge_mid, basis_sc), basis_sc)
    l_raw = base_sys.poisson.mv(z_mid, ge_perp, params=params, grad_s=bar_gs)
    v_rev = project_orthogonal(project_orthogonal(l_raw, basis_sc), basis_sc)

    if port_sys is not None and u_ext is not None:
        bar_ge = dg(pots.energy_fn, z, z_next, params)
        v_port = port_sys.port_rhs(
            z_mid, u_ext=u_ext, params=params, grad_e=bar_ge, grad_s=bar_gs
        )
        p_ext = jnp.dot(bar_ge, v_port)
        phi_s = jnp.dot(bar_gs, v_port)
    else:
        v_port = jnp.zeros_like(z)
        p_ext = jnp.asarray(0.0, dtype=jnp.float64)
        phi_s = jnp.asarray(0.0, dtype=jnp.float64)

    return (
        assert_float64(v_rev + v_port, name="symplectic_v_rev"),
        assert_float64(p_ext, name="symplectic_port_power"),
        assert_float64(phi_s, name="symplectic_port_entropy_flux"),
    )


@eqx.filter_jit
def _ris_irr_stage_jitted(
    integrator: ReversibleIrreversibleSplitting,
    system: AnySystem,
    z: Array,
    t_start: Array,
    dt_half: Array,
    dt_rev: Array,
    params: PyTree,
) -> tuple[Array, Array, Array, Array, Array]:
    return integrator._irr_half_step_core(system, z, t_start, dt_half, dt_rev, params)


@eqx.filter_jit
def _ris_macro_step_jitted(
    integrator: ReversibleIrreversibleSplitting,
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
def _ris_integrate_jitted(
    integrator: ReversibleIrreversibleSplitting,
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


class ReversibleIrreversibleSplitting(eqx.Module):
    """Shang--Ottinger Strang Reversible-Irreversible Splitting (RIS) integrator."""

    dg: DiscreteGradient = eqx.field(default_factory=GonzalezDiscreteGradient)
    reversible_mode: ReversibleMode = eqx.field(default="discrete_gradient", static=True)
    modified_energy_correction: bool = eqx.field(default=False, static=True)
    newton_tol: float = eqx.field(default=1e-13, static=True)
    max_newton_iters: int = eqx.field(default=25, static=True)
    linear_solver: LinearSolverMode = eqx.field(default="auto", static=True)
    max_substeps: int = eqx.field(default=8, static=True)
    dense_cutoff: int = eqx.field(default=256, static=True)

    def __check_init__(self) -> None:
        enable_float64()
        if not callable(self.dg):
            raise TypeError(f"dg must be a callable DiscreteGradient, got {type(self.dg)!r}.")
        if self.reversible_mode not in (
            "discrete_gradient",
            "symplectic_midpoint",
            "implicit_midpoint",
        ):
            raise ValueError(
                "reversible_mode must be 'discrete_gradient', 'symplectic_midpoint', or "
                f"'implicit_midpoint', got {self.reversible_mode!r}."
            )
        if not isinstance(self.modified_energy_correction, bool):
            raise TypeError("modified_energy_correction must be a bool.")
        validate_solver_settings(
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            max_substeps=self.max_substeps,
            cls_name="ReversibleIrreversibleSplitting",
        )
        if (
            isinstance(self.dense_cutoff, bool)
            or not isinstance(self.dense_cutoff, int)
            or self.dense_cutoff < 1
        ):
            raise ValueError(f"dense_cutoff must be an integer >= 1, got {self.dense_cutoff!r}.")

    def modified_energy(
        self,
        system: AnySystem,
        z: Array,
        dt: ArrayLike,
        params: PyTree = None,
    ) -> Array:
        """Evaluate 2nd-order shadow Hamiltonian $\\tilde{E}_{\\Delta t}(z, \\theta)$."""
        enable_float64()
        base_sys, _ = unpack_system(system)
        z_arr = coerce_flat_state(system, z)
        dt_arr = validate_dt(dt)
        if params is not None:
            assert_float64(params, name="params")
        mod_fn = _ModifiedEnergyFn(base_sys=base_sys, dt_rev=dt_arr)
        return mod_fn(z_arr, params)

    def _irr_half_step_core(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt_half: Array,
        dt_rev: Array,
        params: PyTree,
    ) -> tuple[Array, Array, Array, Array, Array]:
        base_sys, _ = unpack_system(system)
        pos_mask = base_sys.state_space.positive_mask
        use_mod_e = self.modified_energy_correction and (
            self.reversible_mode in ("symplectic_midpoint", "implicit_midpoint")
        )
        energy_fn: PotentialFn = (
            _ModifiedEnergyFn(base_sys=base_sys, dt_rev=dt_rev)
            if use_mod_e
            else base_sys.potentials.energy_fn
        )
        # Use 4-pt Gauss-Legendre AVF discrete gradient on higher-order shadow Hamiltonian
        # to avoid 9th-order nested AD while maintaining exact 8th-order polynomial conservation;
        # when Gonzalez is needed for exact non-polynomial E_mod, Gonzalez remains exact on E(z).
        dg_energy: DiscreteGradient = (
            AVFDiscreteGradient(num_quad=5) if use_mod_e else self.dg
        )
        theta_bundle = (dg_energy, self.dg, base_sys, energy_fn, params)

        def _sub_res(
            z_prime: Array,
            z_prev: Array,
            _t_mid: Array,
            dt_sub: Array,
            bundle: PyTree,
        ) -> Array:
            dge, dgs, b_sys, e_fn, p_b = bundle
            v_irr, _sig = _irreversible_flux(dge, dgs, b_sys, e_fn, z_prev, z_prime, p_b)
            r_out: Array = jnp.asarray(z_prime - z_prev - dt_sub * v_irr, dtype=jnp.float64)
            return assert_float64(r_out, name="ris_irr_residual")

        def _sub_rates(
            z_prime: Array,
            z_prev: Array,
            _t_mid: Array,
            _dt_sub: Array,
            bundle: PyTree,
        ) -> tuple[Array, Array, Array]:
            dge, dgs, b_sys, e_fn, p_b = bundle
            _v_irr, sig = _irreversible_flux(dge, dgs, b_sys, e_fn, z_prev, z_prime, p_b)
            zero = jnp.asarray(0.0, dtype=jnp.float64)
            return sig, zero, zero

        z_next, iters, res, sig_int, _pwr, _phi, n_sub = solve_adaptive_macro_step_ift(
            _sub_res,
            _sub_rates,
            z,
            t_start,
            dt_half,
            theta_bundle,
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            dense_cutoff=self.dense_cutoff,
            max_substeps=self.max_substeps,
            positive_mask=pos_mask,
        )
        return z_next, iters, res, sig_int, n_sub

    def _irr_half_step(
        self,
        system: AnySystem,
        z: Array,
        dt_half: Array,
        dt_rev: Array,
        params: PyTree,
        t_start: Array | None = None,
    ) -> tuple[Array, Array, Array, Array]:
        t0 = jnp.asarray(0.0, dtype=jnp.float64) if t_start is None else t_start
        z_next, iters, res, sig_int, _nsub = _ris_irr_stage_jitted(
            self, system, z, t0, dt_half, dt_rev, params
        )
        return z_next, iters, res, sig_int

    def _rev_full_step_core(
        self,
        system: AnySystem,
        z: Array,
        t_start: Array,
        dt_rev: Array,
        params: PyTree,
        u_ext: PyTree,
        u_ext_fn: PortInputFn | None,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        pos_mask = get_state_space(system).positive_mask
        theta_bundle = (self.dg, system, params, u_ext, u_ext_fn)

        def _resolve_u(t_mid: Array, u_const: PyTree, u_fn_b: PortInputFn | None) -> PyTree:
            u_val = u_fn_b(t_mid) if u_fn_b is not None else u_const
            if u_val is not None:
                assert_float64(u_val, name="u_ext")
            return u_val

        if self.reversible_mode == "discrete_gradient":

            def _sub_res_dg(
                z_prime: Array,
                z_prev: Array,
                t_mid: Array,
                dt_sub: Array,
                bundle: PyTree,
            ) -> Array:
                dg_op, sys_b, p_b, u_c, u_fn_b = bundle
                u_sub = _resolve_u(t_mid, u_c, u_fn_b)
                v_rp, _sig, _pwr, _phi = discrete_generic_flux_and_rates(
                    dg_op,
                    sys_b,
                    z_prev,
                    z_prime,
                    params=p_b,
                    u_ext=u_sub,
                    include_reversible=True,
                    include_irreversible=False,
                    include_ports=True,
                )
                r_dg: Array = jnp.asarray(z_prime - z_prev - dt_sub * v_rp, dtype=jnp.float64)
                return assert_float64(r_dg, name="ris_rev_dg_residual")

            def _sub_rates_dg(
                z_prime: Array,
                z_prev: Array,
                t_mid: Array,
                _dt_sub: Array,
                bundle: PyTree,
            ) -> tuple[Array, Array, Array]:
                dg_op, sys_b, p_b, u_c, u_fn_b = bundle
                u_sub = _resolve_u(t_mid, u_c, u_fn_b)
                _v_rp, sig, pwr, phi = discrete_generic_flux_and_rates(
                    dg_op,
                    sys_b,
                    z_prev,
                    z_prime,
                    params=p_b,
                    u_ext=u_sub,
                    include_reversible=True,
                    include_irreversible=False,
                    include_ports=True,
                )
                return sig, pwr, phi

            z_n, it_r, res_r, _sig_r, pwr_r, phi_r, sub_r = solve_adaptive_macro_step_ift(
                _sub_res_dg,
                _sub_rates_dg,
                z,
                t_start,
                dt_rev,
                theta_bundle,
                newton_tol=self.newton_tol,
                max_newton_iters=self.max_newton_iters,
                linear_solver=self.linear_solver,
                dense_cutoff=self.dense_cutoff,
                max_substeps=self.max_substeps,
                positive_mask=pos_mask,
            )
            return z_n, it_r, res_r, pwr_r, phi_r, sub_r

        def _sub_res_symp(
            z_prime: Array,
            z_prev: Array,
            t_mid: Array,
            dt_sub: Array,
            bundle: PyTree,
        ) -> Array:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            v_rp, _pwr, _phi = _symplectic_midpoint_reversible_flux(
                dg_op, sys_b, z_prev, z_prime, p_b, u_sub
            )
            r_symp: Array = jnp.asarray(z_prime - z_prev - dt_sub * v_rp, dtype=jnp.float64)
            return assert_float64(r_symp, name="ris_rev_symp_residual")

        def _sub_rates_symp(
            z_prime: Array,
            z_prev: Array,
            t_mid: Array,
            _dt_sub: Array,
            bundle: PyTree,
        ) -> tuple[Array, Array, Array]:
            dg_op, sys_b, p_b, u_c, u_fn_b = bundle
            u_sub = _resolve_u(t_mid, u_c, u_fn_b)
            _v_rp, pwr, phi = _symplectic_midpoint_reversible_flux(
                dg_op, sys_b, z_prev, z_prime, p_b, u_sub
            )
            return jnp.asarray(0.0, dtype=jnp.float64), pwr, phi

        z_n, it_r, res_r, _sig_r, pwr_r, phi_r, sub_r = solve_adaptive_macro_step_ift(
            _sub_res_symp,
            _sub_rates_symp,
            z,
            t_start,
            dt_rev,
            theta_bundle,
            newton_tol=self.newton_tol,
            max_newton_iters=self.max_newton_iters,
            linear_solver=self.linear_solver,
            dense_cutoff=self.dense_cutoff,
            max_substeps=self.max_substeps,
            positive_mask=pos_mask,
        )
        return z_n, it_r, res_r, pwr_r, phi_r, sub_r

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
        dt_half = 0.5 * dt
        z_a, it_1, res_1, sig_1, sub_1 = _ris_irr_stage_jitted(
            self, system, z, t_start, dt_half, dt, params
        )
        z_b, it_rev, res_rev, p_ext, phi_s, sub_rev = self._rev_full_step_core(
            system, z_a, t_start, dt, params, u_ext, u_ext_fn
        )
        z_c, it_2, res_2, sig_2, sub_2 = _ris_irr_stage_jitted(
            self, system, z_b, t_start + dt_half, dt_half, dt, params
        )

        total_iters = it_1 + it_rev + it_2
        max_res = jnp.maximum(jnp.maximum(res_1, res_rev), res_2)
        sigma_avg = 0.5 * (sig_1 + sig_2)
        n_sub = jnp.maximum(jnp.maximum(sub_1, sub_rev), sub_2)
        return z_c, total_iters, max_res, sigma_avg, p_ext, phi_s, n_sub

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
        """Advance state ``z`` by one Strang RIS macro-step and return diagnostics."""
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

        z_next, iters, res, sig_int, p_ext, phi_s, n_sub = _ris_macro_step_jitted(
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
        """Advance flat state ``z`` by one Strang RIS macro-step ``dt``."""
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

        z_next, *_rest = _ris_macro_step_jitted(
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
        """Integrate ``system`` across ``ts`` via Strang RIS with checkpointed IFT adjoints."""
        enable_float64()
        space = get_state_space(system)
        z0_flat = coerce_flat_state(system, z0)
        validate_initial_positivity(z0_flat, space.positive_mask)
        ts_arr = validate_time_grid(ts)
        if params is not None:
            assert_float64(params, name="params")
        wrapped_u_fn = wrap_pytree_callable(u_ext_fn) if u_ext_fn is not None else None
        return _ris_integrate_jitted(self, system, z0_flat, ts_arr, params, wrapped_u_fn)
