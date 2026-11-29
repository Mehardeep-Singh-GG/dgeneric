"""Deterministic, seeded verification benchmark suite covering all 15 MATH_SPEC benchmarks.

Executes all 15 certified benchmarks strictly in IEEE-754 ``float64``, verifies every
exit tolerance from ``docs/context/MATH_SPEC.md``, and writes tamper-evident signed
JSON certificates (``dgeneric.verify.certificates.save_certificate``) into
``benchmarks/results/``.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxtyping import Array
from scipy import integrate as sp_int
from scipy.integrate import solve_ivp

from dgeneric.chemistry import (
    ButlerVolmerElectrode,
    IdealMixtureThermo,
    ReactionNetwork,
    RegularSolutionThermo,
)
from dgeneric.core import (
    AVFDiscreteGradient,
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    GenericSystem,
    GonzalezDiscreteGradient,
    ItohAbeDiscreteGradient,
    LiePoissonOperator,
    OnsagerChannel,
    PortGenericSystem,
    SkewProjectionPoissonOperator,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.dec import (
    CompressibleNavierStokes,
    PNPElectrolyteCell,
    PoiseuilleChannelFlow,
    ResistiveMHD2D,
    StaggeredDECComplex,
)
from dgeneric.inference import (
    TrajectoryObservation,
    fisher_information_svd,
    fit_generic_model,
    trajectory_fisher_information_svd,
    trajectory_value_and_grad,
)
from dgeneric.integrators import (
    DelongDonevExplicitMidpoint,
    DelongDonevImplicitMidpoint,
    DiscreteGradientIntegrator,
    PositivityLogIntegrator,
    ReversibleIrreversibleSplitting,
    StochasticGENERICIntegrator,
    StochasticRIS,
)
from dgeneric.precision import as_f64, enable_float64
from dgeneric.verify.auditor import audit_system, audit_trajectory
from dgeneric.verify.certificates import (
    Certificate,
    collect_environment_provenance,
    save_certificate,
)
from dgeneric.verify.stochastic_audit import (
    audit_jarzynski_crooks,
    audit_ks_equilibrium,
    fit_power_law_ci,
    static_structure_factor,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_certificate(
    name: str,
    *,
    passed: bool,
    raw_residuals: dict[str, float],
    tolerances: dict[str, float],
    checks: dict[str, bool],
    seeds: tuple[int, ...] = (),
    metadata: dict[str, Any] | None = None,
) -> Certificate:
    prov = collect_environment_provenance(repo_path=REPO_ROOT)
    return Certificate(
        name=name,
        passed=passed,
        raw_residuals=raw_residuals,
        tolerances=tolerances,
        checks=checks,
        seeds=seeds,
        git_sha=str(prov["git_sha"]),
        git_dirty=bool(prov["git_dirty"]),
        dgeneric_version=str(prov["dgeneric_version"]),
        python_version=str(prov["python_version"]),
        jax_version=str(prov["jax_version"]),
        jax_x64_enabled=bool(prov["jax_x64_enabled"]),
        hardware=dict(prov["hardware"]),
        metadata=metadata or {},
    )


def _rk4_step_loop(
    rhs_fn: Callable[[np.ndarray[Any, np.dtype[np.float64]]], np.ndarray[Any, np.dtype[np.float64]]],
    z0: np.ndarray[Any, np.dtype[np.float64]],
    ts: np.ndarray[Any, np.dtype[np.float64]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    zs = np.empty((ts.shape[0], z0.shape[0]), dtype=np.float64)
    zs[0] = z0
    for i in range(ts.shape[0] - 1):
        dt = float(ts[i + 1] - ts[i])
        z = zs[i]
        k1 = rhs_fn(z)
        k2 = rhs_fn(z + 0.5 * dt * k1)
        k3 = rhs_fn(z + 0.5 * dt * k2)
        k4 = rhs_fn(z + dt * k3)
        zs[i + 1] = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not np.all(np.isfinite(zs[i + 1])):
            zs[i + 1 :] = np.nan
            break
    return zs


def _fourth_order_fd(fn: Callable[[Array], Array], x: Array, eps: float = 5e-4) -> Array:
    grads: list[Array] = []
    for i in range(int(x.shape[0])):
        ei = jnp.zeros_like(x).at[i].set(1.0)
        d = (
            -fn(x + 2.0 * eps * ei)
            + 8.0 * fn(x + eps * ei)
            - 8.0 * fn(x - eps * ei)
            + fn(x - 2.0 * eps * ei)
        ) / (12.0 * eps)
        grads.append(d)
    return jnp.stack(grads)


# ---------------------------------------------------------------------------
# Benchmark 01: Discrete Gradients
# ---------------------------------------------------------------------------


def bench_01_discrete_gradients() -> Certificate:
    def log_thermo_s(z: Array, _p: Any) -> Array:
        return -jnp.sum(z * jnp.log(z)) + jnp.log(z[0] + z[1])

    def steep_f(z: Array, _p: Any) -> Array:
        return jnp.sin(15.0 * z[0]) + jnp.exp(8.0 * z[1])

    def poly8_f(z: Array, _p: Any) -> Array:
        return (z[0] - 0.3 * z[1]) ** 8 + 0.5 * (z[0] ** 5) * (z[1] ** 3) + jnp.dot(z, z)

    dgs = {
        "gonzalez": (GonzalezDiscreteGradient(), (log_thermo_s, steep_f)),
        "avf": (AVFDiscreteGradient(num_quad=16), (poly8_f, log_thermo_s)),
        "itoh_abe": (ItohAbeDiscreteGradient(), (log_thermo_s, steep_f)),
    }
    eps_scales = [0.0, 1e-16, 1e-12, 1e-8, 1e-4, 1e-2, 0.5, 1.0]
    z_base = as_f64([0.2, 0.35])
    direction = as_f64([0.4, -0.25])

    max_errs: dict[str, float] = {}
    max_jac_zero_err = 0.0
    for name, (dg, pots_to_test) in dgs.items():
        worst = 0.0
        for pot in pots_to_test:
            dg_jit = jax.jit(lambda a, b, _dg=dg, _fn=pot: _dg(_fn, a, b))
            for eps in eps_scales:
                z1 = z_base + eps * direction
                dz = z1 - z_base
                df = float(pot(z1, None) - pot(z_base, None))
                g_bar = dg_jit(z_base, z1)
                err = abs(float(jnp.dot(g_bar, dz)) - df) / max(1.0, abs(df))
                worst = max(worst, err)
            jac0 = jax.jit(jax.jacfwd(lambda zp, _dg=dg, _fn=pot: _dg(_fn, z_base, zp)))(z_base)
            h_ex = jax.hessian(lambda zz, _fn=pot: _fn(zz, None))(z_base)
            if name != "itoh_abe":
                j_err = float(jnp.max(jnp.abs(jac0 - 0.5 * h_ex)) / jnp.max(jnp.abs(h_ex)))
                max_jac_zero_err = max(max_jac_zero_err, j_err)
        max_errs[name] = worst

    max_all = max(max_errs.values())
    checks = {
        "gonzalez_chain_rule": max_errs["gonzalez"] < 1e-14,
        "avf_chain_rule": max_errs["avf"] < 1e-14,
        "itoh_abe_chain_rule": max_errs["itoh_abe"] < 1e-14,
        "zero_dz_jacobian_smooth": max_jac_zero_err < 1e-13,
    }
    return _make_certificate(
        "bench_01_discrete_gradients",
        passed=all(checks.values()),
        raw_residuals={
            "gonzalez_max_rel_err": max_errs["gonzalez"],
            "avf_max_rel_err": max_errs["avf"],
            "itoh_abe_max_rel_err": max_errs["itoh_abe"],
            "overall_max_rel_err": max_all,
            "zero_dz_jacobian_rel_err": max_jac_zero_err,
        },
        tolerances={"chain_rule": 1e-14, "zero_dz_jacobian": 1e-13},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 02: Degeneracy & Jacobi
# ---------------------------------------------------------------------------


def bench_02_degeneracy_and_jacobi() -> Certificate:
    inv_i = as_f64([1.0, 0.5, 0.25])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * z * z),
        entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
    )
    sys_4b = GenericSystem(
        potentials=pots,
        poisson=LiePoissonOperator.so3(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: as_f64([[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]]),
            noise_dim=2,
        ),
        state_space=StateSpace.vector(3),
    )
    z_probes = as_f64([[1.2, -0.7, 0.9], [-0.5, 1.4, -0.3]])
    rep_4b = audit_system(sys_4b, z_probes)

    # Also audit SkewProjectionPoissonOperator (Quasi-Poisson honest labeling per ADR-003)
    sys_qp = GenericSystem(
        potentials=pots,
        poisson=SkewProjectionPoissonOperator(
            raw_skew_fn=lambda z, _p: as_f64(
                [[0.0, 1.0 + z[0] ** 2, -z[1]], [-1.0 - z[0] ** 2, 0.0, z[2]], [z[1], -z[2], 0.0]]
            ),
            is_canonical_jacobi=False,
        ),
        onsager=sys_4b.onsager,
        state_space=StateSpace.vector(3),
    )
    rep_qp = audit_system(sys_qp, z_probes, require_jacobi=False)

    passed = rep_4b.passed and rep_qp.passed
    checks = {
        **{f"so3_4b_{k}": v for k, v in rep_4b.checks.items()},
        "quasi_poisson_label_honest": rep_qp.checks["jacobi_label_honest"],
        "quasi_poisson_degeneracy": rep_qp.checks["poisson_degeneracy"],
    }
    return _make_certificate(
        "bench_02_degeneracy_and_jacobi",
        passed=passed,
        raw_residuals={
            "onsager_degeneracy_inf": float(rep_4b.metrics["onsager_degeneracy_inf"]),
            "onsager_min_eigenvalue": float(rep_4b.metrics["onsager_min_eigenvalue"]),
            "jacobi_max_abs": float(rep_4b.metrics["jacobi_max_abs"]),
            "poisson_degeneracy_inf": float(rep_4b.metrics["poisson_degeneracy_inf"]),
            "noise_fdt_rel": float(rep_4b.metrics["noise_fdt_rel"]),
            "quasi_poisson_jacobi_abs": float(rep_qp.metrics["jacobi_max_abs"]),
        },
        tolerances=dict(rep_4b.tolerances),
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 03: Closed DG Rollout vs RK4 & SciPy RK45
# ---------------------------------------------------------------------------


def bench_03_closed_dg_rollout() -> Certificate:
    inv_i = as_f64([1.0, 0.5, 0.25])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inv_i * z * z),
        entropy_fn=lambda z, _p: 0.5 * jnp.dot(z, z),
    )
    sys_rb = GenericSystem(
        potentials=pots,
        poisson=LiePoissonOperator.so3(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, _p: as_f64([[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]]),
            noise_dim=2,
        ),
        state_space=StateSpace.vector(3),
    )
    z0 = as_f64([1.6, -0.9, 1.1])
    dg = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient())

    ts_small = jnp.arange(0, 51, dtype=jnp.float64) * 1e-3
    tr_small = dg.integrate(sys_rb, z0, ts_small)
    rep_small = audit_trajectory(sys_rb, tr_small)

    ts_large = jnp.arange(0, 41, dtype=jnp.float64) * 1.0
    tr_large = dg.integrate(sys_rb, z0, ts_large)
    rep_large = audit_trajectory(sys_rb, tr_large)

    # Contrast at dt = 0.5 against explicit RK4 and SciPy RK45
    ts_cmp = jnp.arange(0, 41, dtype=jnp.float64) * 0.5
    tr_dg_cmp = dg.integrate(sys_rb, z0, ts_cmp)
    rep_cmp = audit_trajectory(sys_rb, tr_dg_cmp)
    e0 = float(pots.energy(z0, None))
    rhs_jit = jax.jit(lambda z: sys_rb.rhs(z, None))

    def rhs_np(z_arr: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.asarray(rhs_jit(jnp.asarray(z_arr, dtype=jnp.float64)), dtype=np.float64)

    ts_cmp_np = np.asarray(ts_cmp, dtype=np.float64)
    z0_np = np.asarray(z0, dtype=np.float64)
    zs_rk4 = _rk4_step_loop(rhs_np, z0_np, ts_cmp_np)
    e_rk4 = 0.5 * np.sum(np.asarray(inv_i) * zs_rk4 * zs_rk4, axis=-1)
    rk4_e_rel = float(np.max(np.abs(e_rk4 - e0)) / abs(e0))

    sol_rk45 = solve_ivp(
        lambda _t, y: rhs_np(y),
        (float(ts_cmp_np[0]), float(ts_cmp_np[-1])),
        z0_np,
        method="RK45",
        t_eval=ts_cmp_np,
        rtol=1e-2,
        atol=1e-4,
    )
    e_rk45 = 0.5 * np.sum(np.asarray(inv_i) * sol_rk45.y.T * sol_rk45.y.T, axis=-1)
    rk45_e_rel = float(np.max(np.abs(e_rk45 - e0)) / abs(e0))

    e_dg_cmp = np.asarray(jax.vmap(lambda z: pots.energy(z, None))(tr_dg_cmp.zs), dtype=np.float64)
    s_dg_cmp = np.asarray(jax.vmap(lambda z: pots.entropy(z, None))(tr_dg_cmp.zs), dtype=np.float64)
    s_rk4 = 0.5 * np.sum(zs_rk4 * zs_rk4, axis=-1)

    checks = {
        "dt1e3_passed": rep_small.passed,
        "dt1_passed": rep_large.passed,
        "dt05_passed": rep_cmp.passed,
        "beats_explicit_baselines": float(rep_cmp.metrics["energy_drift_max_rel"])
        < 1e-9 * min(rk4_e_rel, rk45_e_rel),
    }
    return _make_certificate(
        "bench_03_closed_dg_rollout",
        passed=all(checks.values()),
        raw_residuals={
            "dg_dt1e3_energy_rel": float(rep_small.metrics["energy_drift_max_rel"]),
            "dg_dt1e3_delta_s_min": float(rep_small.metrics["delta_s_min"]),
            "dg_dt1_energy_rel": float(rep_large.metrics["energy_drift_max_rel"]),
            "dg_dt1_delta_s_min": float(rep_large.metrics["delta_s_min"]),
            "dg_dt05_energy_rel": float(rep_cmp.metrics["energy_drift_max_rel"]),
            "rk4_dt05_energy_rel": rk4_e_rel,
            "rk45_energy_rel": rk45_e_rel,
        },
        tolerances={"energy_balance": 1e-13, "entropy_production": 1e-15},
        checks=checks,
        seeds=(0,),
        metadata={
            "ts": ts_cmp_np.tolist(),
            "dg_energy_drift_curve": (np.abs(e_dg_cmp - e0) / abs(e0)).tolist(),
            "rk4_energy_drift_curve": (np.abs(e_rk4 - e0) / abs(e0)).tolist(),
            "rk45_energy_drift_curve": (np.abs(e_rk45 - e0) / abs(e0)).tolist(),
            "dg_entropy": s_dg_cmp.tolist(),
            "rk4_entropy": s_rk4.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 04: Open Port-GENERIC
# ---------------------------------------------------------------------------


def bench_04_open_port_generic() -> Certificate:
    def e_fn(z: Array, _p: Any) -> Array:
        return 0.5 * z[1] ** 2 + 0.75 * z[0] ** 2 + 0.25 * z[0] ** 4 + jnp.exp(z[2])

    base = GenericSystem(
        potentials=ThermodynamicPotentials(e_fn, lambda z, _p: z[2]),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda z, v, _p, _ge: jnp.asarray(
                        [v[1] - (z[1] / jnp.exp(z[2])) * v[2]], dtype=jnp.float64
                    ),
                    apply_c_adj_fn=lambda z, q, _p, _ge: jnp.asarray(
                        [0.0, q[0], -(z[1] / jnp.exp(z[2])) * q[0]], dtype=jnp.float64
                    ),
                    apply_gamma_fn=lambda _z, q, _p: 0.4 * q,
                ),
            )
        ),
        state_space=StateSpace.vector(3),
    )
    port_sys = PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.asarray(
            [0.0, u["F"], u["Q"]], dtype=jnp.float64
        ),
        port_power_fn=lambda z, u, _p: z[1] * u["F"] + jnp.exp(z[2]) * u["Q"],
        port_entropy_flux_fn=lambda _z, u, _p: u["Q"],
    )

    def u_fn(t: Array) -> dict[str, Array]:
        return {"F": 0.4 * jnp.cos(t), "Q": 0.05 * (1.0 + 0.5 * jnp.sin(t))}

    z0 = as_f64([0.8, -0.5, 0.2])
    dg = DiscreteGradientIntegrator()
    rep_small = audit_trajectory(
        port_sys, dg.integrate(port_sys, z0, jnp.arange(0, 41, dtype=jnp.float64) * 1e-3, u_ext_fn=u_fn)
    )
    rep_large = audit_trajectory(
        port_sys, dg.integrate(port_sys, z0, jnp.arange(0, 21, dtype=jnp.float64) * 1.0, u_ext_fn=u_fn)
    )
    checks = {"dt1e3_passed": rep_small.passed, "dt1_passed": rep_large.passed}
    return _make_certificate(
        "bench_04_open_port_generic",
        passed=all(checks.values()),
        raw_residuals={
            "port_balance_dt1e3_rel": float(rep_small.metrics["port_energy_balance_max_rel"]),
            "sigma_int_min_dt1e3": float(rep_small.metrics["sigma_int_rate_min"]),
            "port_balance_dt1_rel": float(rep_large.metrics["port_energy_balance_max_rel"]),
            "sigma_int_min_dt1": float(rep_large.metrics["sigma_int_rate_min"]),
        },
        tolerances={"port_balance": 1e-13, "entropy_production": 1e-15},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 05: Custom IFT jax.grad + GMRES + O(1) Memory
# ---------------------------------------------------------------------------


def bench_05_ift_adjoints() -> Certificate:
    space = StateSpace.vector(3)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, p: 0.5 * z[1] ** 2 + 0.5 * p[0] * z[0] ** 2 + 0.25 * z[0] ** 4 + jnp.exp(z[2]),
        entropy_fn=lambda z, _p: z[2],
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda _z, p: jnp.sqrt(p[1]) * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            noise_dim=2,
        ),
        state_space=space,
    )
    z0 = as_f64([0.9, -0.5, 0.25])
    params = as_f64([1.6, 0.45])
    ts = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64)

    errs: dict[str, float] = {}
    for name, integ in (
        ("dg", DiscreteGradientIntegrator()),
        ("ris", ReversibleIrreversibleSplitting(reversible_mode="symplectic_midpoint", modified_energy_correction=True)),
        ("pos", PositivityLogIntegrator()),
    ):

        def _loss(zz: Array, pp: Array, _in: Any = integ) -> Array:
            tr = _in.integrate(sys, zz, ts, params=pp)
            return 0.5 * jnp.sum(tr.zs[-1] ** 2) + 0.2 * jnp.sum(tr.ledger.sigma_int)

        _, (_gz, gp_ad) = jax.jit(lambda zz, pp, fn=_loss: trajectory_value_and_grad(fn, zz, pp))(z0, params)
        gp_fd = _fourth_order_fd(lambda pp, fn=_loss: fn(z0, pp), params)
        errs[name] = float(jnp.linalg.norm(gp_ad - gp_fd) / jnp.linalg.norm(gp_fd))

    # Matrix-free GMRES parity vs dense LU on N = 260 (> dense_cutoff=256)
    dim_big = 260
    sys_big = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, p: 0.5 * p[0] * jnp.sum(z[:130] ** 2) + 0.5 * jnp.sum(z[130:259] ** 2) + jnp.exp(z[259]),
            entropy_fn=lambda z, _p: z[259],
        ),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: (
                jnp.zeros((dim_big, dim_big), dtype=jnp.float64)
                .at[:129, 130:259]
                .set(jnp.eye(129, dtype=jnp.float64))
                .at[130:259, :129]
                .set(-jnp.eye(129, dtype=jnp.float64))
            )
        ),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda z, v, _p, ge: v[130:259] - (ge[130:259] / ge[259])[:, None][:, 0] * v[259],
                    apply_c_adj_fn=lambda z, q, _p, ge: (
                        jnp.zeros((dim_big,), dtype=jnp.float64)
                        .at[130:259]
                        .set(q)
                        .at[259]
                        .set(-jnp.dot(ge[130:259] / ge[259], q))
                    ),
                    apply_gamma_fn=lambda _z, q, p: p[1] * q,
                ),
            )
        ),
        state_space=StateSpace.vector(dim_big),
    )
    z0_big = jnp.concatenate([jnp.linspace(-0.2, 0.2, 259, dtype=jnp.float64), as_f64([0.3])])
    ts_big = jnp.linspace(0.0, 0.4, 4, dtype=jnp.float64)
    g_gmres = jax.jit(
        jax.grad(
            lambda pp: jnp.sum(
                DiscreteGradientIntegrator(linear_solver="gmres", dense_cutoff=256)
                .integrate(sys_big, z0_big, ts_big, params=pp)
                .zs[-1]
                ** 2
            )
        )
    )(params)
    g_dense = jax.jit(
        jax.grad(
            lambda pp: jnp.sum(
                DiscreteGradientIntegrator(linear_solver="dense", dense_cutoff=512)
                .integrate(sys_big, z0_big, ts_big, params=pp)
                .zs[-1]
                ** 2
            )
        )
    )(params)
    gmres_rel_err = float(jnp.linalg.norm(g_gmres - g_dense) / jnp.linalg.norm(g_dense))

    # O(1) memory invariance wrt max_newton_iters (10 vs 500)
    it_10 = DiscreteGradientIntegrator(max_newton_iters=10, max_substeps=1)
    it_500 = DiscreteGradientIntegrator(max_newton_iters=500, max_substeps=1)
    _, vjp_10 = jax.vjp(lambda zz, pp: it_10.step(sys, zz, 0.2, pp), z0, params)
    _, vjp_500 = jax.vjp(lambda zz, pp: it_500.step(sys, zz, 0.2, pp), z0, params)
    bytes_10 = sum(x.nbytes for x in jax.tree_util.tree_leaves(vjp_10) if hasattr(x, "nbytes"))
    bytes_500 = sum(x.nbytes for x in jax.tree_util.tree_leaves(vjp_500) if hasattr(x, "nbytes"))
    o1_ratio = float(bytes_500 / max(1, bytes_10))

    checks = {
        "dg_grad_lt_1e10": errs["dg"] < 1e-10,
        "ris_grad_lt_1e10": errs["ris"] < 1e-10,
        "pos_grad_lt_1e10": errs["pos"] < 1e-10,
        "gmres_n260_parity": gmres_rel_err < 1e-10,
        "o1_memory_invariance": o1_ratio == 1.0,
    }
    return _make_certificate(
        "bench_05_ift_adjoints",
        passed=all(checks.values()),
        raw_residuals={
            "dg_grad_rel_err": errs["dg"],
            "ris_grad_rel_err": errs["ris"],
            "pos_grad_rel_err": errs["pos"],
            "gmres_n260_rel_err": gmres_rel_err,
            "o1_memory_byte_ratio": o1_ratio,
        },
        tolerances={"ift_grad_rel": 1e-10, "o1_byte_ratio": 1.0},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 06: Adiabatic & Stiff Mass-Action Chemistry
# ---------------------------------------------------------------------------


def bench_06_adiabatic_stiff_chemistry() -> Certificate:
    th = RegularSolutionThermo(
        u0=[12000.0, -5000.0, 3000.0, -8000.0],
        s0=[110.0, 140.0, 125.0, 160.0],
        cv=[22.0, 28.0, 31.0, 26.0],
        omega=[
            [0.0, 1500.0, -600.0, 400.0],
            [1500.0, 0.0, 900.0, -300.0],
            [-600.0, 900.0, 0.0, 700.0],
            [400.0, -300.0, 700.0, 0.0],
        ],
        omega_s=[
            [0.0, 1.2, -0.4, 0.3],
            [1.2, 0.0, 0.5, -0.2],
            [-0.4, 0.5, 0.0, 0.4],
            [0.3, -0.2, 0.4, 0.0],
        ],
        c_ref=[1.0, 1.5, 0.8, 2.0],
        interaction_type="mole_fraction",
    )
    net = ReactionNetwork.from_equations(
        ["2 A <-> B", "B + C <-> D", "2 A + C <-> D"],
        species=["A", "B", "C", "D"],
        thermo=th,
        arrhenius_forward=([1e3, 5e2, 2e2], [0.5, -0.2, 0.0], [15000.0, 12000.0, 18000.0]),
    )
    c_wide = as_f64([1.0, 1e-10, 0.3, 1e-6])
    t_test = as_f64(380.0)
    u_test = th.internal_energy(c_wide, t_test)
    dc_exact = net.mass_action_rhs(c_wide, t_test)

    sys_gen = net.compile_generic(state_var="u")
    sys_mielke = net.compile_generalized(state_var="u")
    z_wide = sys_gen.state_space.flatten({"c": c_wide, "u": u_test})
    rhs_gen = sys_gen.rhs(z_wide)[sys_gen.state_space.slices["c"]]
    rhs_mielke = sys_mielke.rhs(z_wide)[sys_mielke.state_space.slices["c"]]
    rhs_err_gen = float(jnp.max(jnp.abs(rhs_gen - dc_exact)) / jnp.max(jnp.abs(dc_exact)))
    rhs_err_mielke = float(jnp.max(jnp.abs(rhs_mielke - dc_exact)) / jnp.max(jnp.abs(dc_exact)))

    # Dynamic adiabatic exothermic RegularSolutionThermo rollout
    th_exo = RegularSolutionThermo(
        u0=[15000.0, 12000.0, -1000.0],
        s0=[120.0, 130.0, 210.0],
        cv=[28.0, 30.0, 48.0],
        omega=[[0.0, 800.0, 400.0], [800.0, 0.0, 600.0], [400.0, 600.0, 0.0]],
        interaction_type="mole_fraction",
    )
    net_exo = ReactionNetwork.from_equations(
        ["A + B <-> C"],
        species=["A", "B", "C"],
        thermo=th_exo,
        arrhenius_forward=([50.0], [4500.0]),
    )
    sys_exo = net_exo.compile_generic(state_var="u")
    pos_int = PositivityLogIntegrator(dg=GonzalezDiscreteGradient(), max_substeps=16)
    c0 = as_f64([1.2, 0.9, 0.02])
    z0 = sys_exo.state_space.flatten({"c": c0, "u": th_exo.internal_energy(c0, as_f64(320.0))})
    traj_ad = pos_int.integrate(sys_exo, z0, jnp.linspace(0.0, 1.5, 21, dtype=jnp.float64))
    rep_ad = audit_trajectory(sys_exo, traj_ad)

    # Equilibrium K_eq(T) check on 3-species network
    th_id = IdealMixtureThermo(u0=[6000.0, 1000.0, -3000.0], s0=[100.0, 115.0, 130.0], cv=[25.0, 25.0, 25.0])
    net_eq = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C"],
        species=["A", "B", "C"],
        thermo=th_id,
        arrhenius_forward=([4.0, 2.5], [0.0, 0.0], [3000.0, 2000.0]),
    )
    sys_eq = net_eq.compile_generic(state_var="u")
    c0_eq = as_f64([1.5, 0.2, 0.1])
    z0_eq = sys_eq.state_space.flatten({"c": c0_eq, "u": th_id.internal_energy(c0_eq, as_f64(350.0))})
    tr_eq = pos_int.integrate(sys_eq, z0_eq, jnp.linspace(0.0, 20.0, 31, dtype=jnp.float64))
    c_fin = tr_eq.zs[-1, :3]
    t_fin = th_id.temperature(c_fin, tr_eq.zs[-1, 3])
    keq_exact = th_id.equilibrium_constant(net_eq.net_stoich, t_fin)
    keq_num = jnp.asarray([c_fin[1] / c_fin[0], c_fin[2] / c_fin[1]], dtype=jnp.float64)
    keq_err = float(jnp.max(jnp.abs(keq_num - keq_exact) / keq_exact))

    # Stiff 12-decade depletion vs explicit RK4 failure
    keq_stiff = as_f64(1e-12)
    sys_stiff = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda c, _p: c[0] + c[1],
            entropy_fn=lambda c, _p: -(c[0] * (jnp.log(c[0] / keq_stiff) - 1.0) + c[1] * (jnp.log(c[1]) - 1.0)),
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda _z, v, _p, _ge: jnp.asarray([v[1] - v[0]], dtype=jnp.float64),
                    apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.asarray([-q[0], q[0]], dtype=jnp.float64),
                    apply_gamma_fn=lambda z, q, _p: (
                        2.0 * keq_stiff * ((z[0] / keq_stiff - z[1]) / jnp.log((z[0] / keq_stiff) / z[1]))
                    )
                    * q,
                ),
            )
        ),
        state_space=StateSpace.vector(2, positive_mask=[True, True]),
    )
    ts_stiff = jnp.linspace(0.0, 30.0, 21, dtype=jnp.float64)
    tr_stiff = pos_int.integrate(sys_stiff, as_f64([1.0, 1.0]), ts_stiff)
    min_c_stiff = float(jnp.min(tr_stiff.zs))
    zs_rk4_stiff = _rk4_step_loop(
        lambda z: np.asarray([-2.0 * z[0] + 2.0e-12 * z[1], 2.0 * z[0] - 2.0e-12 * z[1]], dtype=np.float64),
        np.array([1.0, 1.0], dtype=np.float64),
        np.asarray(ts_stiff, dtype=np.float64),
    )
    rk4_neg_or_nan = bool(not np.all(np.isfinite(zs_rk4_stiff)) or np.min(zs_rk4_stiff) <= 0.0)

    checks = {
        "rhs_10dec_generic": rhs_err_gen < 1e-14,
        "rhs_10dec_mielke": rhs_err_mielke < 1e-14,
        "adiabatic_audit_passed": rep_ad.passed,
        "keq_equilibrium_match": keq_err < 1e-12,
        "stiff_positivity_preserved": min_c_stiff > 0.0,
        "rk4_violates_positivity": rk4_neg_or_nan,
    }
    return _make_certificate(
        "bench_06_adiabatic_stiff_chemistry",
        passed=all(checks.values()),
        raw_residuals={
            "rhs_rel_err_10dec_generic": rhs_err_gen,
            "rhs_rel_err_10dec_mielke": rhs_err_mielke,
            "adiabatic_energy_rel": float(rep_ad.metrics["energy_drift_max_rel"]),
            "adiabatic_min_c": float(rep_ad.metrics["min_positive_component"]),
            "keq_consistency_err": keq_err,
            "stiff_min_c": min_c_stiff,
        },
        tolerances={"rhs_match": 1e-14, "keq": 1e-12, "energy_balance": 1e-13},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 07: Butler-Volmer + 2D PNP Electrolyte Cell
# ---------------------------------------------------------------------------


def bench_07_butler_volmer_pnp_cell() -> Certificate:
    th = IdealMixtureThermo(
        u0=[0.0, 0.0, 0.0],
        s0=[1.0, 1.0, 1.0],
        cv=[3.0, 3.0, 3.0],
        R=1.0,
        T_ref=1.0,
        cv_background=5.0,
    )
    dec = StaggeredDECComplex((5, 3), (0.25, 0.25), bc="reflective")
    el = ButlerVolmerElectrode(
        thermo=th,
        stoich=[-1.0, 1.0, 0.0],
        exchange_current_density=0.4,
        area=1.0,
        n_electrons=1.0,
        alpha=0.5,
        faraday=2.0,
    )
    pnp = PNPElectrolyteCell(
        dec,
        th,
        valences=[2.0, 1.0, -1.0],
        diffusivities=[0.2, 0.25, 0.18],
        permittivity=0.5,
        kappa_th=0.05,
        faraday=2.0,
        left_electrode=el,
        right_electrode=el,
        c_dl_left=1.5,
        c_dl_right=1.5,
    )
    sys_pnp = pnp.compile_port_system(stochastic=True, include_casimirs=True)
    x0, y0 = dec.coords0()
    lx, ly = dec.domain_lengths
    xx, yy = jnp.meshgrid(x0, y0, indexing="ij")
    pert = 0.06 * jnp.cos(math.pi * xx / lx) * jnp.cos(math.pi * yy / ly)
    c_ox = 0.6 + pert
    c_red = 0.6 - pert
    c_an = 2.0 * c_ox + c_red
    c0 = jnp.stack([c_ox, c_red, c_an], axis=-1)
    z0 = pnp.initial_state(c0, jnp.ones((5, 3), dtype=jnp.float64), q_left=0.45, q_right=-0.45)
    rep_sys = audit_system(
        sys_pnp, z0[None, :], u_ext={"I_ext": 0.15, "Q_ext": 0.04}, exact_max_dim=32, num_probes=8
    )
    ts = jnp.linspace(0.0, 0.3, 7, dtype=jnp.float64)
    traj = DiscreteGradientIntegrator(newton_tol=1e-13).integrate(
        sys_pnp, z0, ts, u_ext_fn=lambda _t: {"I_ext": as_f64(0.15), "Q_ext": as_f64(0.04)}
    )
    rep_traj = audit_trajectory(sys_pnp, traj, is_open=True)
    gauss_res = float(jnp.max(jnp.abs(jax.vmap(pnp.gauss_law_residual)(traj.zs))))

    checks = {
        "system_audit": rep_sys.passed,
        "trajectory_audit": rep_traj.passed,
        "gauss_law_lt_1e13": gauss_res < 1e-13,
    }
    return _make_certificate(
        "bench_07_butler_volmer_pnp_cell",
        passed=all(checks.values()),
        raw_residuals={
            "gauss_law_residual": gauss_res,
            "port_energy_balance_rel": float(rep_traj.metrics["port_energy_balance_max_rel"]),
            "internal_entropy_prod_min": float(rep_traj.metrics["sigma_int_rate_min"]),
            "noise_fdt_rel": float(rep_sys.metrics["noise_fdt_rel"]),
        },
        tolerances={"gauss_law": 1e-13, "port_balance": 1e-13},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 08: 1D/2D/3D Staggered DEC Complex
# ---------------------------------------------------------------------------


def bench_08_staggered_dec_complex() -> Certificate:
    max_d1_d0 = 0.0
    max_d2_d1 = 0.0
    max_adj_err = 0.0

    for bc in ("periodic", "reflective", "open"):
        dec3 = StaggeredDECComplex((5, 6, 7), (1.0 / 11.0, 1.0 / 13.0, 1.0 / 17.0), bc=bc)
        key = jax.random.PRNGKey(800)
        k1, k2, k3 = jax.random.split(key, 3)
        phi = jax.random.normal(k1, dec3.shape, dtype=jnp.float64)
        a_shapes = dec3.form_shapes(1)
        a_form = tuple(jax.random.normal(jax.random.fold_in(k2, idx), shp, dtype=jnp.float64) for idx, shp in enumerate(a_shapes))
        f_shapes = dec3.form_shapes(2)
        f_form = tuple(jax.random.normal(jax.random.fold_in(k3, idx), shp, dtype=jnp.float64) for idx, shp in enumerate(f_shapes))

        d1_d0 = dec3.d1(dec3.d0(phi))
        assert isinstance(d1_d0, tuple)
        max_d1_d0 = max(max_d1_d0, max(float(jnp.max(jnp.abs(c))) for c in d1_d0))
        d2_d1 = dec3.d2(dec3.d1(a_form))
        assert isinstance(d2_d1, jax.Array)
        max_d2_d1 = max(max_d2_d1, float(jnp.max(jnp.abs(d2_d1))))

        # Exact metric-weighted adjoints <d0 phi, a>_{star1} == <phi, d0_adj a>_{star0}
        lhs0 = float(dec3.inner(1, dec3.d0(phi), a_form))
        rhs0 = float(dec3.inner(0, phi, dec3.d0_adj(a_form)))
        adj0 = abs(lhs0 - rhs0) / max(1.0, abs(lhs0), abs(rhs0))
        lhs1 = float(dec3.inner(2, dec3.d1(a_form), f_form))
        rhs1 = float(dec3.inner(1, a_form, dec3.d1_adj(f_form)))
        adj1 = abs(lhs1 - rhs1) / max(1.0, abs(lhs1), abs(rhs1))
        max_adj_err = max(max_adj_err, adj0, adj1)

    checks = {
        "d1_d0_exact": max_d1_d0 < 1e-14,
        "d2_d1_exact": max_d2_d1 < 1e-14,
        "adjoint_lt_1e14": max_adj_err < 1e-14,
    }
    return _make_certificate(
        "bench_08_staggered_dec_complex",
        passed=all(checks.values()),
        raw_residuals={
            "max_d1_d0": max_d1_d0,
            "max_d2_d1": max_d2_d1,
            "max_adjoint_rel_err": max_adj_err,
        },
        tolerances={"coboundary": 1e-14, "adjoint": 1e-14},
        checks=checks,
        seeds=(800,),
    )


# ---------------------------------------------------------------------------
# Benchmark 09: Compressible Thermo-NS & Poiseuille
# ---------------------------------------------------------------------------


def bench_09_compressible_ns_and_poiseuille() -> Certificate:
    # 2D Euler O(h^2) spatial convergence
    euler_errs: list[float] = []
    euler_hs: list[float] = []
    for n in (8, 16, 32):
        h = 2.0 * np.pi / n
        euler_hs.append(h)
        d2 = StaggeredDECComplex((n, n), (h, h), bc="periodic")
        ns2 = CompressibleNavierStokes(d2, gamma=1.4, cv=2.5, mu=0.0, zeta=0.0, kappa=0.0)
        s2 = ns2.compile_generic(stochastic=False)
        x0, y0 = d2.coords0()
        xx0, yy0 = jnp.meshgrid(x0, y0, indexing="ij")
        xfx, yfx = jnp.meshgrid(x0 + 0.5 * h, y0, indexing="ij")
        xfy, yfy = jnp.meshgrid(x0, y0 + 0.5 * h, indexing="ij")
        rho = 1.0 + 0.15 * jnp.sin(xx0) * jnp.cos(yy0)
        temp = 1.0 + 0.1 * jnp.cos(xx0 + yy0)
        ux = 0.4 * jnp.sin(xfx) * jnp.cos(yfx) + 0.2 * jnp.cos(yfx)
        uy = -0.3 * jnp.cos(xfy) * jnp.sin(yfy) + 0.15 * jnp.sin(xfy)
        z2 = ns2.initial_state(rho, (ux, uy), temp)
        rhs2 = ns2.state_space().unflatten(s2.rhs(z2, None))

        def _flux(xx: Array, yy: Array) -> tuple[Array, Array]:
            r = 1.0 + 0.15 * jnp.sin(xx) * jnp.cos(yy)
            t = 1.0 + 0.1 * jnp.cos(xx + yy)
            u = 0.4 * jnp.sin(xx) * jnp.cos(yy) + 0.2 * jnp.cos(yy)
            v = -0.3 * jnp.cos(xx) * jnp.sin(yy) + 0.15 * jnp.sin(xx)
            return r * u * u + r * t, r * u * v

        dfx = jax.vmap(jax.vmap(lambda xx, yy: jax.grad(lambda a: _flux(a, yy)[0])(xx)))(xfx, yfx)
        dfy = jax.vmap(jax.vmap(lambda xx, yy: jax.grad(lambda b: _flux(xx, b)[1])(yy)))(xfx, yfx)
        euler_errs.append(float(jnp.max(jnp.abs(rhs2["m"][0] + dfx + dfy))))
    euler_order = math.log2(euler_errs[1] / euler_errs[2])

    # Poiseuille O(dy^2) viscous heating power convergence
    pois_errs: list[float] = []
    pois_dys: list[float] = []
    for ny in (15, 31, 63):
        dy = 1.0 / (ny + 1)
        pois_dys.append(dy)
        dec_p = StaggeredDECComplex((ny,), (dy,), bc="open")
        pois = PoiseuilleChannelFlow(dec_p, rho=2.5, mu=0.3, cv=2.0, kappa=0.05)
        sys_p = pois.compile_port_system(stochastic=False)
        z_p = pois.initial_state(pois.analytical_velocity(1.7), jnp.full((ny,), 2.0))
        rhs_p = pois.state_space().unflatten(sys_p.rhs(z_p, u_ext={"body_force": 1.7}))
        p_num = float(jnp.sum(dec_p.volume_weights(0) * rhs_p["e_th"]))
        p_ex = float(pois.analytical_viscous_heating_power(1.7))
        pois_errs.append(abs(p_num - p_ex) / p_ex)
    pois_order = math.log2(pois_errs[1] / pois_errs[2])

    # Large-dt 1D NS rollout DG vs explicit RK4
    dec_ns = StaggeredDECComplex((12,), (2.0 * np.pi / 12.0,), bc="periodic")
    ns1 = CompressibleNavierStokes(dec_ns, gamma=1.4, cv=2.5, mu=0.05, zeta=0.01, kappa=0.04)
    sys_ns = ns1.compile_generic(stochastic=False)
    (x_ns,) = dec_ns.coords0()
    z0_ns = ns1.initial_state(1.0 + 0.2 * jnp.sin(x_ns), 0.3 * jnp.cos(x_ns), 1.0 + 0.15 * jnp.cos(x_ns))
    ts_ns = jnp.arange(0, 11, dtype=jnp.float64) * 0.25
    traj_dg = DiscreteGradientIntegrator().integrate(sys_ns, z0_ns, ts_ns)
    rep_ns = audit_trajectory(sys_ns, traj_dg)

    rhs_jit = jax.jit(lambda z: sys_ns.rhs(z, None))
    e_jit = jax.jit(lambda z: sys_ns.potentials.energy(z, None))
    e0_ns = float(e_jit(z0_ns))
    zs_rk4 = _rk4_step_loop(
        lambda z: np.asarray(rhs_jit(jnp.asarray(z, dtype=jnp.float64)), dtype=np.float64),
        np.asarray(z0_ns, dtype=np.float64),
        np.asarray(ts_ns, dtype=np.float64),
    )
    rk4_ns_rel = max(
        abs(float(e_jit(jnp.asarray(zs_rk4[i], dtype=jnp.float64))) - e0_ns) / abs(e0_ns)
        for i in range(zs_rk4.shape[0])
    )

    checks = {
        "euler_h2_order": euler_order > 1.9,
        "poiseuille_h2_order": pois_order > 1.98,
        "ns_dg_audit": rep_ns.passed,
        "ns_dg_beats_rk4": float(rep_ns.metrics["energy_drift_max_rel"]) < 1e-8 * rk4_ns_rel,
    }
    return _make_certificate(
        "bench_09_compressible_ns_and_poiseuille",
        passed=all(checks.values()),
        raw_residuals={
            "euler_convergence_order": euler_order,
            "poiseuille_convergence_order": pois_order,
            "ns_dg_energy_rel": float(rep_ns.metrics["energy_drift_max_rel"]),
            "ns_delta_s_min_rel": float(rep_ns.metrics["delta_s_min_rel"]),
            "ns_rk4_energy_rel": rk4_ns_rel,
        },
        tolerances={"spatial_order_min": 1.9, "energy_balance": 1e-13},
        checks=checks,
        seeds=(0,),
        metadata={
            "euler_hs": euler_hs,
            "euler_errs": euler_errs,
            "poiseuille_dys": pois_dys,
            "poiseuille_errs": pois_errs,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 10: 2D Resistive MHD
# ---------------------------------------------------------------------------


def bench_10_resistive_mhd_2d() -> Certificate:
    dec = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    mhd = ResistiveMHD2D(dec, gamma=5.0 / 3.0, cv=1.5, mu0=1.0, eta=0.15, mu=0.05, kappa=0.02)
    sys_mhd = mhd.compile_generic(stochastic=False)
    x, y = dec.coords0()
    xx, yy = jnp.meshgrid(x, y, indexing="ij")
    z0 = mhd.initial_state(
        1.0 + 0.1 * jnp.cos(np.pi * xx),
        (0.2 * jnp.sin(np.pi * yy), -0.15 * jnp.cos(np.pi * xx)),
        jnp.ones((4, 4)),
        vector_potential=0.25 * jnp.sin(np.pi * xx) * jnp.cos(np.pi * yy),
    )
    ts = jnp.arange(0, 9, dtype=jnp.float64) * 0.2
    traj_dg = DiscreteGradientIntegrator().integrate(sys_mhd, z0, ts)
    rep_mhd = audit_trajectory(sys_mhd, traj_dg)
    div_b_max = float(jnp.max(jnp.abs(jax.vmap(mhd.div_b)(traj_dg.zs))))

    rhs_jit = jax.jit(lambda z: sys_mhd.rhs(z, None))
    e_jit = jax.jit(lambda z: sys_mhd.potentials.energy(z, None))
    e0 = float(e_jit(z0))
    zs_rk4 = _rk4_step_loop(
        lambda z: np.asarray(rhs_jit(jnp.asarray(z, dtype=jnp.float64)), dtype=np.float64),
        np.asarray(z0, dtype=np.float64),
        np.asarray(ts, dtype=np.float64),
    )
    if not np.all(np.isfinite(zs_rk4)):
        rk4_e_rel = float("inf")
    else:
        rk4_e_rel = max(
            abs(float(e_jit(jnp.asarray(zs_rk4[i], dtype=jnp.float64))) - e0) / abs(e0)
            for i in range(zs_rk4.shape[0])
        )

    checks = {
        "mhd_dg_audit": rep_mhd.passed,
        "div_b_lt_1e15": div_b_max < 1e-15,
        "mhd_dg_beats_rk4": float(rep_mhd.metrics["energy_drift_max_rel"]) < 1e-7 * rk4_e_rel,
    }
    return _make_certificate(
        "bench_10_resistive_mhd_2d",
        passed=all(checks.values()),
        raw_residuals={
            "mhd_div_b_inf": div_b_max,
            "mhd_dg_energy_rel": float(rep_mhd.metrics["energy_drift_max_rel"]),
            "mhd_delta_s_min_rel": float(rep_mhd.metrics["delta_s_min_rel"]),
            "mhd_rk4_energy_rel": rk4_e_rel,
        },
        tolerances={"div_b": 1e-15, "energy_balance": 1e-13},
        checks=checks,
        seeds=(0,),
    )


# ---------------------------------------------------------------------------
# Benchmark 11: Multiplicative Stochastic GENERIC (Double-Well + OU FDT)
# ---------------------------------------------------------------------------


def bench_11_multiplicative_stochastic_generic() -> Certificate:
    k_b = 0.5
    sys_dw = GenericSystem(
        potentials=ThermodynamicPotentials(
            lambda _z, _p: as_f64(0.0),
            lambda z, _p: -0.25 * z[0] ** 4 + 0.5 * z[0] ** 2,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda z, _p: jnp.asarray([[1.0 + 0.8 * jnp.sin(z[0]) ** 2]], dtype=jnp.float64),
            noise_factor_fn=lambda z, _p: jnp.asarray(
                [[jnp.sqrt(1.0 + 0.8 * jnp.sin(z[0]) ** 2)]], dtype=jnp.float64
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    z_norm, _ = sp_int.quad(
        lambda x: math.exp((-0.25 * x**4 + 0.5 * x**2) / k_b), -10.0, 10.0, epsabs=1e-13, epsrel=1e-13
    )
    xg = np.linspace(-5.0, 5.0, 20001, dtype=np.float64)
    pg = np.exp((-0.25 * xg**4 + 0.5 * xg**2) / k_b) / z_norm
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (pg[:-1] + pg[1:]) * np.diff(xg))])
    cg = np.clip(cg / cg[-1], 0.0, 1.0)
    cdf_fn = lambda xs: np.interp(xs, xg, cg, left=0.0, right=1.0)  # noqa: E731

    ts_dw = jnp.linspace(0.0, 4.0, 401, dtype=jnp.float64)
    z0_dw = as_f64([0.0])
    n_ens_dw = 10000
    ens_imp = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact").integrate_ensemble(
        sys_dw, z0_dw, ts_dw, n_ens=n_ens_dw, seed=12345
    )
    ens_exp_ex = DelongDonevExplicitMidpoint(k_B=k_b, drift_mode="exact").integrate_ensemble(
        sys_dw, z0_dw, ts_dw, n_ens=n_ens_dw, seed=12345
    )
    ens_exp_rfd = DelongDonevExplicitMidpoint(k_B=k_b, drift_mode="rfd", rfd_eps=1e-5).integrate_ensemble(
        sys_dw, z0_dw, ts_dw, n_ens=n_ens_dw, seed=12345
    )
    ens_no_divm = DelongDonevImplicitMidpoint(
        k_B=k_b, drift_mode="exact", include_div_m=False
    ).integrate_ensemble(sys_dw, z0_dw, ts_dw, n_ens=n_ens_dw, seed=12345)

    ks_imp = audit_ks_equilibrium(ens_imp.z_final[:, 0], cdf_fn)
    ks_exp_ex = audit_ks_equilibrium(ens_exp_ex.z_final[:, 0], cdf_fn)
    ks_exp_rfd = audit_ks_equilibrium(ens_exp_rfd.z_final[:, 0], cdf_fn)
    ks_bad = audit_ks_equilibrium(ens_no_divm.z_final[:, 0], cdf_fn)

    # Large-dt OU FDT baseline (dt = 0.5, N_ens = 20,000)
    sys_ou = GenericSystem(
        potentials=ThermodynamicPotentials(lambda _z, _p: as_f64(0.0), lambda z, _p: -0.5 * z[0] ** 2),
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda _z, _p: as_f64([[1.0]]),
            noise_factor_fn=lambda _z, _p: as_f64([[1.0]]),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(1),
    )
    ts_ou = jnp.arange(0, 61, dtype=jnp.float64) * 0.5
    n_ens_ou = 20000
    var_imp = float(
        np.var(
            np.asarray(
                DelongDonevImplicitMidpoint(k_B=1.0)
                .integrate_ensemble(sys_ou, z0_dw, ts_ou, n_ens=n_ens_ou, seed=77)
                .z_final[:, 0]
            ),
            ddof=1,
        )
    )
    var_em = float(
        np.var(
            np.asarray(
                StochasticGENERICIntegrator(method="euler_maruyama", k_B=1.0)
                .integrate_ensemble(sys_ou, z0_dw, ts_ou, n_ens=n_ens_ou, seed=77)
                .z_final[:, 0]
            ),
            ddof=1,
        )
    )

    hist_bins = np.linspace(-3.0, 3.0, 49, dtype=np.float64)
    hist_imp, _ = np.histogram(np.asarray(ens_imp.z_final[:, 0]), bins=hist_bins, density=True)
    hist_bad, _ = np.histogram(np.asarray(ens_no_divm.z_final[:, 0]), bins=hist_bins, density=True)
    hist_centers = 0.5 * (hist_bins[:-1] + hist_bins[1:])
    pdf_exact_centers = np.exp((-0.25 * hist_centers**4 + 0.5 * hist_centers**2) / k_b) / z_norm

    checks = {
        "imp_ks_p_gt_005": ks_imp.p_value > 0.05,
        "exp_exact_ks_p_gt_005": ks_exp_ex.p_value > 0.05,
        "exp_rfd_ks_p_gt_005": ks_exp_rfd.p_value > 0.05,
        "no_divm_rejected_lt_1e10": ks_bad.p_value < 1e-10,
        "ou_imp_exact_3sigma": abs(var_imp - 1.0) / math.sqrt(2.0 / n_ens_ou) < 3.0,
        "ou_em_violates_fdt": abs(var_em - 1.0) / math.sqrt(2.0 / n_ens_ou) > 20.0,
    }
    return _make_certificate(
        "bench_11_multiplicative_stochastic_generic",
        passed=all(checks.values()),
        raw_residuals={
            "imp_ks_stat": ks_imp.ks_stat,
            "imp_ks_p": ks_imp.p_value,
            "exp_exact_ks_p": ks_exp_ex.p_value,
            "exp_rfd_ks_p": ks_exp_rfd.p_value,
            "no_divm_ks_p": ks_bad.p_value,
            "ou_imp_var": var_imp,
            "ou_em_var": var_em,
        },
        tolerances={"ks_alpha": 0.05, "no_divm_max_p": 1e-10},
        checks=checks,
        seeds=(12345, 77),
        metadata={
            "bin_centers": hist_centers.tolist(),
            "hist_imp": hist_imp.tolist(),
            "hist_no_divm": hist_bad.tolist(),
            "pdf_exact": pdf_exact_centers.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 12: Equilibrium S(k) at CFL > 1
# ---------------------------------------------------------------------------


def bench_12_equilibrium_sk_high_cfl() -> Certificate:
    nx = 16
    dx = 0.25
    diff_d = 1.0
    dt = 0.25  # CFL = D*dt/dx^2 = 4.0
    k_b = 0.5
    dec = StaggeredDECComplex((nx,), (dx,), bc="periodic")
    ch = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.d0(v) / (dx**1.5),
        apply_gamma_fn=lambda _z, q, _p: diff_d * q,
        apply_gamma_sqrt_fn=lambda _z, w, _p: math.sqrt(diff_d) * w,
    )
    sys_diff = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: jnp.sum(z) * dx,
            entropy_fn=lambda z, _p: -0.5 * jnp.sum(z * z) * dx,
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=StateSpace.vector(nx),
    )
    ts = jnp.arange(0, 61, dtype=jnp.float64) * dt
    z0 = jnp.zeros((nx,), dtype=jnp.float64)
    ens_imp = DelongDonevImplicitMidpoint(k_B=k_b).integrate_ensemble(
        sys_diff, z0, ts, n_ens=3000, seed=555
    )
    sf = static_structure_factor(
        ens_imp.z_final,
        spacing=dx,
        s_exact=np.full((nx,), k_b, dtype=np.float64),
        exclude_zero_mode=True,
        z_threshold=3.0,
    )
    tr_em = StochasticGENERICIntegrator(method="euler_maruyama", k_B=k_b).integrate(
        sys_diff, z0, ts, seed=555
    )
    em_exploded = bool(
        not bool(jnp.all(jnp.isfinite(tr_em.zs))) or float(jnp.max(jnp.abs(tr_em.zs))) > 1e6
    )

    max_de = float(jnp.max(ens_imp.max_energy_drift))
    max_leak = float(jnp.max(ens_imp.max_noise_energy_leak))
    checks = {
        "sf_within_3sigma": sf.passed,
        "pathwise_energy_lt_1e13": max_de < 1e-13,
        "pathwise_noise_leak_lt_1e14": max_leak < 1e-14,
        "euler_maruyama_exploded": em_exploded,
    }
    return _make_certificate(
        "bench_12_equilibrium_sk_high_cfl",
        passed=all(checks.values()),
        raw_residuals={
            "max_abs_z": float(sf.max_abs_z or 0.0),
            "chi2_pvalue": float(sf.chi2_pvalue or 0.0),
            "max_energy_drift": max_de,
            "max_noise_leak": max_leak,
            "cfl": float(diff_d * dt / (dx * dx)),
        },
        tolerances={"z_threshold": 3.0, "pathwise_conservation": 1e-14},
        checks=checks,
        seeds=(555,),
        metadata={
            "k_eff": sf.k_eff_norm[1 : nx // 2 + 1].tolist(),
            "s_mean": sf.s_mean[1 : nx // 2 + 1].tolist(),
            "s_se": sf.s_se[1 : nx // 2 + 1].tolist(),
            "k_b": k_b,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 13: Non-Equilibrium Giant Fluctuations S_neq(k) ~ k^-4
# ---------------------------------------------------------------------------


def bench_13_giant_noneq_fluctuations() -> Certificate:
    nx = 32
    length = 2.0 * math.pi
    dx = length / float(nx)
    nu, diffusivity, rho, temp, chi, k_b, g_grad = 1.0, 0.25, 1.0, 1.0, 1e-4, 1.0, 2.0
    dec = StaggeredDECComplex((nx,), (dx,), bc="periodic")
    space = StateSpace.vector(dim=2 * nx, slices={"v": slice(0, nx), "c": slice(nx, 2 * nx)})
    mass_fn = lambda z, _p: dx * jnp.sum(z[nx:])  # noqa: E731
    mom_fn = lambda z, _p: dx * rho * jnp.sum(z[:nx])  # noqa: E731
    pots = ThermodynamicPotentials(
        energy_fn=mass_fn,
        entropy_fn=lambda z, _p: -0.5 * dx * ((rho / temp) * jnp.sum(z[:nx] ** 2) + (1.0 / chi) * jnp.sum(z[nx:] ** 2)),
        casimir_fns=(mass_fn, mom_fn),
    )
    gv_scale = nu * temp / (rho * dx)
    gc_scale = diffusivity * chi / dx
    ch_v = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.grad(v[:nx]),
        apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.concatenate([-dec.div_dual(q), jnp.zeros((nx,), dtype=jnp.float64)]),
        apply_gamma_fn=lambda _z, q, _p: gv_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(gv_scale) * dw,
    )
    ch_c = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.grad(v[nx:]),
        apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.concatenate([jnp.zeros((nx,), dtype=jnp.float64), -dec.div_dual(q)]),
        apply_gamma_fn=lambda _z, q, _p: gc_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(gc_scale) * dw,
    )
    port_sys = PortGenericSystem(
        base=GenericSystem(pots, ZeroPoissonOperator(), ChannelSumOnsager((ch_v, ch_c)), space),
        port_operator_fn=lambda z, u, _p, _ge, _gs: jnp.concatenate(
            [jnp.zeros((nx,), dtype=jnp.float64), -as_f64(u) * (z[:nx] - jnp.mean(z[:nx]))]
        ),
    )

    prefactor_exact = (k_b * temp * (g_grad**2)) / (rho * diffusivity * (nu + diffusivity))
    s_eq_bg = k_b * chi
    ts = jnp.arange(121, dtype=jnp.float64) * 0.25
    ens = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact").integrate_ensemble(
        port_sys,
        jnp.zeros((2 * nx,), dtype=jnp.float64),
        ts,
        n_ens=3000,
        seed=50501,
        u_ext_fn=lambda _t: as_f64(g_grad),
        return_trajectories=False,
    )
    c_final = ens.z_final[:, nx:]

    def s_total_exact(k_eff: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        safe_k = np.where(k_eff > 0.0, k_eff, 1.0)
        return np.where(k_eff > 0.0, s_eq_bg + prefactor_exact / (safe_k**4), 0.0)

    sf = static_structure_factor(c_final, spacing=dx, s_exact_fn=s_total_exact, z_threshold=3.0)
    mode_idx = np.arange(1, 13)
    fit = fit_power_law_ci(
        sf.k_eff_norm[mode_idx],
        sf.s_mean[mode_idx] - s_eq_bg,
        sf.s_se[mode_idx],
        expected_exponent=-4.0,
        expected_prefactor=prefactor_exact,
        confidence_level=0.95,
    )
    checks = {
        "sf_band_passed": sf.passed,
        "power_law_95ci_passed": fit.passed,
        "r_squared_gt_0995": fit.r_squared > 0.995,
    }
    return _make_certificate(
        "bench_13_giant_noneq_fluctuations",
        passed=all(checks.values()),
        raw_residuals={
            "power_law_slope": fit.exponent,
            "slope_ci_low": fit.exponent_ci[0],
            "slope_ci_high": fit.exponent_ci[1],
            "prefactor_ratio": fit.prefactor / prefactor_exact,
            "r_squared": fit.r_squared,
            "max_abs_z": float(sf.max_abs_z or 0.0),
        },
        tolerances={"confidence_level": 0.95, "z_threshold": 3.0},
        checks=checks,
        seeds=(50501,),
        metadata={
            "k_eff": sf.k_eff_norm[mode_idx].tolist(),
            "s_neq_mean": (sf.s_mean[mode_idx] - s_eq_bg).tolist(),
            "s_neq_se": sf.s_se[mode_idx].tolist(),
            "s_neq_exact": (prefactor_exact / (sf.k_eff_norm[mode_idx] ** 4)).tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 14: Driven Port-GENERIC Jarzynski & Crooks Theorems
# ---------------------------------------------------------------------------


def bench_14_jarzynski_crooks() -> Certificate:
    k_stiff, c_quartic, gamma, t0, k_b = 1.0, 0.5, 1.0, 1.0, 1.0
    beta = 1.0 / (k_b * t0)
    lam_0, lam_1, tau = 0.0, 1.2, 2.0

    z_0, _ = sp_int.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q * q + 0.25 * c_quartic * (q**4) - lam_0 * q)),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    z_1, _ = sp_int.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q * q + 0.25 * c_quartic * (q**4) - lam_1 * q)),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    delta_f_exact = -(1.0 / beta) * math.log(z_1 / z_0)

    space = StateSpace.vector(3)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * z[1] ** 2 + 0.5 * k_stiff * z[0] ** 2 + 0.25 * c_quartic * z[0] ** 4 + t0 * z[2],
        entropy_fn=lambda z, _p: z[2],
    )
    ch = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda z, v, _p, _ge: jnp.asarray([v[1] - (z[1] / t0) * v[2]], dtype=jnp.float64),
        apply_c_adj_fn=lambda z, q, _p, _ge: jnp.stack([as_f64(0.0), q[0], -(z[1] / t0) * q[0]]),
        apply_gamma_fn=lambda _z, q, _p: gamma * t0 * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(gamma * t0) * dw,
    )
    port_sys = PortGenericSystem(
        base=GenericSystem(
            pots,
            ExplicitPoissonOperator(lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])),
            ChannelSumOnsager((ch,)),
            space,
        ),
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.stack([as_f64(0.0), as_f64(u), as_f64(0.0)]),
        port_power_fn=lambda z, u, _p: z[1] * as_f64(u),
        port_entropy_flux_fn=lambda _z, _u, _p: as_f64(0.0),
    )

    def _sample_eq(n: int, lam: float, seed: int) -> Array:
        rng = np.random.default_rng(seed)
        acc: list[np.ndarray[Any, np.dtype[np.float64]]] = []
        tot = 0
        while tot < n:
            qp = rng.normal(lam / k_stiff, 1.0 / math.sqrt(beta * k_stiff), size=max(n * 2, 1024))
            keep = qp[rng.uniform(0.0, 1.0, size=qp.shape[0]) <= np.exp(-0.25 * beta * c_quartic * qp**4)]
            acc.append(keep)
            tot += int(keep.size)
        qs = np.concatenate(acc)[:n]
        ps = rng.normal(0.0, 1.0 / math.sqrt(beta), size=n)
        return as_f64(np.stack([qs, ps, np.zeros(n, dtype=np.float64)], axis=1))

    n_ens = 8000
    ts = jnp.linspace(0.0, tau, 81, dtype=jnp.float64)
    z0_f = _sample_eq(n_ens, lam_0, seed=60601)
    z0_r = _sample_eq(n_ens, lam_1, seed=60602)
    integ = StochasticRIS(k_B=k_b, drift_mode="exact", irreversible_method="implicit_midpoint", reversible_mode="implicit_midpoint")
    ens_f = integ.integrate_ensemble(
        port_sys, z0_f, ts, n_ens=n_ens, seed=60603, u_ext_fn=lambda t: lam_0 + (lam_1 - lam_0) * (t / tau), return_trajectories=False
    )
    ens_r = integ.integrate_ensemble(
        port_sys, z0_r, ts, n_ens=n_ens, seed=60604, u_ext_fn=lambda t: lam_1 + (lam_0 - lam_1) * (t / tau), return_trajectories=False
    )
    w_f = np.asarray(ens_f.total_work - (lam_1 * ens_f.z_final[:, 0] - lam_0 * z0_f[:, 0]), dtype=np.float64)
    w_r = np.asarray(ens_r.total_work - (lam_0 * ens_r.z_final[:, 0] - lam_1 * z0_r[:, 0]), dtype=np.float64)

    jc = audit_jarzynski_crooks(
        w_f,
        beta=beta,
        work_reverse=w_r,
        delta_f_exact=delta_f_exact,
        confidence_level=0.95,
        n_bootstrap=2000,
        seed=42,
        n_bins=25,
    )
    bins = np.linspace(min(float(np.min(w_f)), float(np.min(-w_r))), max(float(np.max(w_f)), float(np.max(-w_r))), 41)
    pf_hist, _ = np.histogram(w_f, bins=bins, density=True)
    pr_hist, _ = np.histogram(-w_r, bins=bins, density=True)
    return _make_certificate(
        "bench_14_jarzynski_crooks",
        passed=jc.passed,
        raw_residuals={
            "delta_f_exact": delta_f_exact,
            "jf_est": jc.jarzynski_forward.estimate,
            "jf_ci_low": jc.jarzynski_forward.ci_low,
            "jf_ci_high": jc.jarzynski_forward.ci_high,
            "jr_est": float(jc.jarzynski_reverse.estimate if jc.jarzynski_reverse else 0.0),
            "bar_est": float(jc.bar_delta_f.estimate if jc.bar_delta_f else 0.0),
            "crooks_crossing": float(jc.crooks_crossing or 0.0),
            "crooks_slope": float(jc.crooks_slope or 0.0),
        },
        tolerances={"confidence_level": 0.95},
        checks=dict(jc.checks),
        seeds=(60601, 60602, 60603, 60604, 42),
        metadata={
            "work_centers": (0.5 * (bins[:-1] + bins[1:])).tolist(),
            "pdf_forward": pf_hist.tolist(),
            "pdf_reverse_neg": pr_hist.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 15: Differentiable Mori-Zwanzig OOD + FIM Identifiability
# ---------------------------------------------------------------------------


def _build_coupled_thermo_chem_fluid() -> Any:
    """Build 7D coupled reacting-viscous-conducting system builder (self-contained)."""
    thermo = IdealMixtureThermo(
        u0=[3.0, 1.2, 0.2],
        s0=[1.0, 1.4, 1.9],
        cv=[1.5, 1.5, 1.5],
        R=1.0,
        T_ref=1.0,
        c_ref=1.0,
    )
    net = ReactionNetwork.from_equations(
        ["A <-> B", "B <-> C"],
        species=["A", "B", "C"],
        thermo=thermo,
        arrhenius_forward=([3.5, 2.2], [0.0, 0.0], [1.0, 1.0]),
    )
    base_chem = net.compile_generic(state_var="u", stochastic=False, include_casimirs=True)
    rho, k_spring, cv_wall, u_wall_ref = 1.0, 1.8, 2.0, 1.0
    space = StateSpace.vector(dim=7, positive_mask=[True, True, True, True, False, False, True])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: z[3] + 0.5 * k_spring * (z[4] ** 2) + 0.5 * rho * (z[5] ** 2) + z[6],
        entropy_fn=lambda z, _p: thermo.entropy(z[:3], z[3]) + cv_wall * jnp.log(z[6] / u_wall_ref),
        casimir_fns=(lambda z, _p: z[0] + z[1] + z[2],),
    )
    l_mat = np.zeros((7, 7), dtype=np.float64)
    l_mat[4, 5] = 1.0 / rho
    l_mat[5, 4] = -1.0 / rho
    poisson = ExplicitPoissonOperator(lambda _z, _p: as_f64(l_mat), is_canonical_jacobi=True)
    chem_ch0 = base_chem.onsager.channels[0]
    chem_ch1 = base_chem.onsager.channels[1]

    class _ChemCh(OnsagerChannel):
        idx: int = eqx.field(static=True)
        ea_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def _base_ch(self) -> Any:
            return eqx.tree_at(lambda ch: ch.ea_f, chem_ch0 if self.idx == 0 else chem_ch1, self.ea_val)

        def apply_c(self, z: Array, v: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            return self._base_ch().apply_c(z[:4], v[:4], params, None if grad_e is None else grad_e[:4])

        def apply_c_adj(self, z: Array, q: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            out4 = self._base_ch().apply_c_adj(z[:4], q, params, None if grad_e is None else grad_e[:4])
            return jnp.concatenate([out4, jnp.zeros((3,), dtype=jnp.float64)], axis=0)

        def apply_gamma(self, z: Array, q: Array, params: Any = None) -> Array:
            return self._base_ch().apply_gamma(z[:4], q, params)

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: Any = None) -> Array:
            return self._base_ch().apply_gamma_sqrt(z[:4], dw_alpha, params)

    class _ViscCh(OnsagerChannel):
        mu_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def apply_c(self, z: Array, v: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            del params
            ge_uf = as_f64(1.0) if grad_e is None else grad_e[3]
            ge_vs = (rho * z[5]) if grad_e is None else grad_e[5]
            return jnp.asarray([v[5] - (ge_vs / ge_uf) * v[3]], dtype=jnp.float64)

        def apply_c_adj(self, z: Array, q: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            del params
            ge_uf = as_f64(1.0) if grad_e is None else grad_e[3]
            ge_vs = (rho * z[5]) if grad_e is None else grad_e[5]
            return jnp.asarray([0.0, 0.0, 0.0, -(ge_vs / ge_uf) * q[0], 0.0, q[0], 0.0], dtype=jnp.float64)

        def apply_gamma(self, z: Array, q: Array, params: Any = None) -> Array:
            del params
            return (self.mu_val * thermo.temperature(z[:3], z[3])) * q

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: Any = None) -> Array:
            del params, z
            return jnp.zeros_like(dw_alpha)

    class _HeatCh(OnsagerChannel):
        kappa_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def apply_c(self, _z: Array, v: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            del params
            ge_uf = as_f64(1.0) if grad_e is None else grad_e[3]
            ge_uw = as_f64(1.0) if grad_e is None else grad_e[6]
            return jnp.asarray([v[6] / ge_uw - v[3] / ge_uf], dtype=jnp.float64)

        def apply_c_adj(self, _z: Array, q: Array, params: Any = None, grad_e: Array | None = None) -> Array:
            del params
            ge_uf = as_f64(1.0) if grad_e is None else grad_e[3]
            ge_uw = as_f64(1.0) if grad_e is None else grad_e[6]
            return jnp.asarray([0.0, 0.0, 0.0, -q[0] / ge_uf, 0.0, 0.0, q[0] / ge_uw], dtype=jnp.float64)

        def apply_gamma(self, z: Array, q: Array, params: Any = None) -> Array:
            del params
            return (self.kappa_val * thermo.temperature(z[:3], z[3]) * (z[6] / cv_wall)) * q

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: Any = None) -> Array:
            del params, z
            return jnp.zeros_like(dw_alpha)

    def build_system(params: dict[str, Array]) -> GenericSystem:
        return GenericSystem(
            potentials=pots,
            poisson=poisson,
            onsager=ChannelSumOnsager(
                channels=(
                    _ChemCh(idx=0, ea_val=jnp.exp(params["log_ea1"])),
                    _ChemCh(idx=1, ea_val=jnp.exp(params["log_ea2"])),
                    _ViscCh(mu_val=jnp.exp(params["log_mu"])),
                    _HeatCh(kappa_val=jnp.exp(params["log_kappa"])),
                )
            ),
            state_space=space,
        )

    return build_system


class _NeuralODEBaseline(eqx.Module):
    """Unconstrained smooth MLP Neural ODE baseline trained with RK4."""

    w1: Array
    b1: Array
    w2: Array
    b2: Array
    w3: Array
    b3: Array

    @classmethod
    def create(cls, dim: int, width: int = 32, *, key: Array) -> _NeuralODEBaseline:
        k1, k2, k3 = jax.random.split(key, 3)
        return cls(
            w1=0.1 * jax.random.normal(k1, (width, dim), dtype=jnp.float64),
            b1=jnp.zeros((width,), dtype=jnp.float64),
            w2=0.1 * jax.random.normal(k2, (width, width), dtype=jnp.float64),
            b2=jnp.zeros((width,), dtype=jnp.float64),
            w3=0.05 * jax.random.normal(k3, (dim, width), dtype=jnp.float64),
            b3=jnp.zeros((dim,), dtype=jnp.float64),
        )

    def rhs(self, z: Array) -> Array:
        h = jnp.tanh(self.w1 @ z + self.b1)
        h = jnp.tanh(self.w2 @ h + self.b2)
        return self.w3 @ h + self.b3

    def integrate_rk4(self, z0: Array, ts: Array) -> Array:
        def _step(z: Array, dt: Array) -> tuple[Array, Array]:
            k1 = self.rhs(z)
            k2 = self.rhs(z + 0.5 * dt * k1)
            k3 = self.rhs(z + 0.5 * dt * k2)
            k4 = self.rhs(z + dt * k3)
            zn = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return zn, zn

        _, tail = jax.lax.scan(_step, z0, jnp.diff(ts))
        return jnp.concatenate([z0[None, :], tail], axis=0)


def bench_15_mori_zwanzig_ood_and_fim() -> Certificate:
    build_system = _build_coupled_thermo_chem_fluid()
    true_params = {
        "log_ea1": as_f64(math.log(2.2)),
        "log_ea2": as_f64(math.log(3.1)),
        "log_mu": as_f64(math.log(0.65)),
        "log_kappa": as_f64(math.log(0.45)),
    }
    true_sys = build_system(true_params)
    integ = DiscreteGradientIntegrator(max_substeps=1)
    ts_train = jnp.linspace(0.0, 2.5, 9, dtype=jnp.float64)
    z0_list = [
        as_f64([1.4, 0.2, 0.1, 4.2, 0.8, -0.6, 1.5]),
        as_f64([0.4, 1.2, 0.2, 6.2, -0.5, 0.9, 4.0]),
        as_f64([1.0, 0.6, 0.3, 3.0, 0.3, 0.7, 3.5]),
    ]
    rng = np.random.default_rng(2026)
    noise_std = 2.5e-3
    observations: list[TrajectoryObservation] = []
    for z0 in z0_list:
        tr = integ.integrate(true_sys, z0, ts_train)
        noisy = np.asarray(tr.zs, dtype=np.float64) + rng.normal(0.0, noise_std, size=tr.zs.shape)
        noisy[0] = np.asarray(z0, dtype=np.float64)
        noisy[:, [0, 1, 2, 3, 6]] = np.maximum(noisy[:, [0, 1, 2, 3, 6]], 1e-6)
        observations.append(TrajectoryObservation(ts=ts_train, zs_obs=as_f64(noisy), z0=z0))

    init_params = {
        "log_ea1": as_f64(math.log(1.3)),
        "log_ea2": as_f64(math.log(4.5)),
        "log_mu": as_f64(math.log(0.25)),
        "log_kappa": as_f64(math.log(0.90)),
    }
    fit_res = fit_generic_model(
        build_system,
        observations,
        integrator=integ,
        params=init_params,
        num_steps=160,
        optimizer=optax.adam(optax.cosine_decay_schedule(7e-2, 160, alpha=0.02)),
    )
    est_params = fit_res.params
    fim_res = trajectory_fisher_information_svd(
        build_system,
        observations,
        params=est_params,
        integrator=integ,
        sigma=noise_std,
    )

    crb = fim_res.cramer_rao_dict()
    max_rel_param_err = 0.0
    max_z_crb = 0.0
    for name in ("log_ea1", "log_ea2", "log_mu", "log_kappa"):
        est_v = float(est_params[name])
        tru_v = float(true_params[name])
        max_rel_param_err = max(max_rel_param_err, abs(math.exp(est_v) - math.exp(tru_v)) / math.exp(tru_v))
        max_z_crb = max(max_z_crb, abs(est_v - tru_v) / crb[name])

    # 10x OOD rollout
    z0_ood = as_f64([1.3, 0.35, 0.15, 5.0, -0.6, 0.85, 2.2])
    ts_ood = jnp.linspace(0.0, 25.0, 101, dtype=jnp.float64)
    traj_ood = integ.integrate(fit_res.system, z0_ood, ts_ood)
    rep_ood = audit_trajectory(fit_res.system, traj_ood)
    e0 = float(fit_res.system.potentials.energy(z0_ood, None))
    e_dg_ood = np.asarray(jax.vmap(lambda z: fit_res.system.potentials.energy(z, None))(traj_ood.zs), dtype=np.float64)
    s_dg_ood = np.asarray(jax.vmap(lambda z: fit_res.system.potentials.entropy(z, None))(traj_ood.zs), dtype=np.float64)

    # Neural ODE baseline trained identically
    node = _NeuralODEBaseline.create(dim=7, width=32, key=jax.random.PRNGKey(99))
    tx_n = optax.adam(1e-2)
    st_n = tx_n.init(eqx.filter(node, eqx.is_inexact_array))

    def _node_loss(m: _NeuralODEBaseline) -> Array:
        return jnp.mean(jnp.stack([jnp.mean((m.integrate_rk4(ob.zs_obs[0], ob.ts) - ob.zs_obs) ** 2) for ob in observations]))

    @eqx.filter_jit
    def _node_step(m: _NeuralODEBaseline, st: optax.OptState) -> tuple[_NeuralODEBaseline, optax.OptState, Array]:
        l_v, g_v = eqx.filter_value_and_grad(_node_loss)(m)
        upd, st_new = tx_n.update(g_v, st, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, upd), st_new, l_v

    for _ in range(300):
        node, st_n, _ = _node_step(node, st_n)
    zs_node_ood = node.integrate_rk4(z0_ood, ts_ood)
    e_node_ood = np.asarray(jax.vmap(lambda z: fit_res.system.potentials.energy(z, None))(zs_node_ood), dtype=np.float64)
    node_e_rel = float(np.max(np.abs(e_node_ood - e0)) / abs(e0))

    # Collinear FIM detection
    ts_col = jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64)
    fim_col = fisher_information_svd(
        lambda th: jnp.stack([jnp.exp(-(th["mu_a"] * th["mu_b"]) * ts_col), jnp.cos(th["omega"] * ts_col) + 0.0 * th["unused"]], axis=-1),
        {"mu_a": as_f64(0.5), "mu_b": as_f64(0.8), "omega": as_f64(1.4), "unused": as_f64(0.3)},
        sigma=0.01,
    )

    checks = {
        "within_crb_4sigma": max_z_crb <= 4.0,
        "param_rel_err_lt_3pct": max_rel_param_err < 0.03,
        "ood_10x_audit_passed": rep_ood.passed,
        "node_violates_ood_energy": node_e_rel > 1e-3 or not bool(np.all(np.isfinite(e_node_ood))),
        "collinear_flagged_unidentifiable": fim_col.flagged_unidentifiable and fim_col.effective_rank == 2,
    }
    return _make_certificate(
        "bench_15_mori_zwanzig_ood_and_fim",
        passed=all(checks.values()),
        raw_residuals={
            "max_param_rel_err": max_rel_param_err,
            "max_z_score_crb": max_z_crb,
            "ood_dg_energy_rel": float(rep_ood.metrics["energy_drift_max_rel"]),
            "ood_dg_delta_s_min": float(rep_ood.metrics["delta_s_min"]),
            "ood_node_energy_rel": node_e_rel,
            "fim_effective_rank": float(fim_res.effective_rank),
            "fim_condition_number": fim_res.fim_condition_number,
            "collinear_effective_rank": float(fim_col.effective_rank),
        },
        tolerances={"energy_balance": 1e-13, "entropy_production": 1e-15, "crb_z": 4.0},
        checks=checks,
        seeds=(2026, 99),
        metadata={
            "ts_ood": np.asarray(ts_ood, dtype=np.float64).tolist(),
            "dg_ood_energy_rel_curve": (np.abs(e_dg_ood - e0) / abs(e0)).tolist(),
            "node_ood_energy_rel_curve": (np.abs(e_node_ood - e0) / abs(e0)).tolist(),
            "dg_ood_entropy": s_dg_ood.tolist(),
            "fim_singular_values": fim_res.jacobian_singular_values.tolist(),
            "collinear_singular_values": fim_col.jacobian_singular_values.tolist(),
            "recovered_params": {k: math.exp(float(est_params[k])) for k in true_params},
            "true_params": {k: math.exp(float(true_params[k])) for k in true_params},
            "crb_bounds": crb,
        },
    )


ALL_BENCHMARKS: tuple[tuple[str, Callable[[], Certificate]], ...] = (
    ("01_discrete_gradients", bench_01_discrete_gradients),
    ("02_degeneracy_and_jacobi", bench_02_degeneracy_and_jacobi),
    ("03_closed_dg_rollout", bench_03_closed_dg_rollout),
    ("04_open_port_generic", bench_04_open_port_generic),
    ("05_ift_adjoints", bench_05_ift_adjoints),
    ("06_adiabatic_stiff_chemistry", bench_06_adiabatic_stiff_chemistry),
    ("07_butler_volmer_pnp_cell", bench_07_butler_volmer_pnp_cell),
    ("08_staggered_dec_complex", bench_08_staggered_dec_complex),
    ("09_compressible_ns_and_poiseuille", bench_09_compressible_ns_and_poiseuille),
    ("10_resistive_mhd_2d", bench_10_resistive_mhd_2d),
    ("11_multiplicative_stochastic_generic", bench_11_multiplicative_stochastic_generic),
    ("12_equilibrium_sk_high_cfl", bench_12_equilibrium_sk_high_cfl),
    ("13_giant_noneq_fluctuations", bench_13_giant_noneq_fluctuations),
    ("14_jarzynski_crooks", bench_14_jarzynski_crooks),
    ("15_mori_zwanzig_ood_and_fim", bench_15_mori_zwanzig_ood_and_fim),
)


def run_all_benchmarks(results_dir: Path = RESULTS_DIR, *, only: set[str] | None = None) -> list[Certificate]:
    """Run all 15 certified verification benchmarks and write signed JSON certificates."""
    enable_float64()
    results_dir.mkdir(parents=True, exist_ok=True)
    certs: list[Certificate] = []
    t_total_start = time.perf_counter()

    for key, fn in ALL_BENCHMARKS:
        if only is not None and key not in only and key[:2] not in only:
            continue
        t0 = time.perf_counter()
        cert = fn()
        dt = time.perf_counter() - t0
        out_path = results_dir / f"{cert.name}.json"
        save_certificate(cert, out_path)
        certs.append(cert)
        status = "PASS" if cert.passed else "FAIL"
        print(f"[{status}] {cert.name} ({dt:.2f}s) -> {out_path.name}")
        if not cert.passed:
            raise RuntimeError(f"Benchmark {cert.name} FAILED: checks={cert.checks}, residuals={cert.raw_residuals}")

    total_elapsed = time.perf_counter() - t_total_start
    print(f"\nCompleted {len(certs)} certified benchmarks in {total_elapsed:.2f}s.")
    return certs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 15 dGENERIC certified benchmarks.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Directory for signed JSON verification certificates.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of benchmark keys or 2-digit prefixes (e.g., 01 03 15).",
    )
    args = parser.parse_args()
    only_set = set(args.only) if args.only else None
    run_all_benchmarks(results_dir=args.results_dir, only=only_set)


if __name__ == "__main__":
    main()
