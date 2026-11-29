"""Example 06: Fluctuating hydrodynamics and Mori-Zwanzig + FIM identifiability.

Demonstrates:
  1. Non-equilibrium giant thermal fluctuations S_neq(k) ~ k^-4 under an imposed
     concentration gradient Port-GENERIC forcing on a 1D periodic DEC complex.
  2. Differentiable thermodynamic system identification via `fit_generic_model`
     and `StructuredGenericModel`, followed by `fisher_information_svd` uncertainty
     and identifiability diagnostics.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from dgeneric.core import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    GenericSystem,
    OnsagerChannel,
    PortGenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.dec import StaggeredDECComplex
from dgeneric.inference import (
    StructuredGenericModel,
    TrajectoryObservation,
    fisher_information_svd,
    fit_generic_model,
)
from dgeneric.integrators import DelongDonevImplicitMidpoint, DiscreteGradientIntegrator
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_trajectory
from dgeneric.verify.stochastic_audit import fit_power_law_ci, static_structure_factor


def main() -> None:
    # Part A: Giant thermal fluctuations S_neq(k) ~ k^-4 on 1D DEC
    nx = 32
    dx = 2.0 * math.pi / nx
    nu, diff_d, chi, g_grad = 1.0, 0.25, 1e-4, 2.0
    dec = StaggeredDECComplex((nx,), (dx,), bc="periodic")
    space = StateSpace.vector(dim=2 * nx, slices={"v": slice(0, nx), "c": slice(nx, 2 * nx)})
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: dx * jnp.sum(z[nx:]),
        entropy_fn=lambda z, _p: -0.5 * dx * (jnp.sum(z[:nx] ** 2) + (1.0 / chi) * jnp.sum(z[nx:] ** 2)),
        casimir_fns=(lambda z, _p: dx * jnp.sum(z[nx:]), lambda z, _p: dx * jnp.sum(z[:nx])),
    )
    ch_v = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.grad(v[:nx]),
        apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.concatenate([-dec.div_dual(q), jnp.zeros((nx,))]),
        apply_gamma_fn=lambda _z, q, _p: (nu / dx) * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(nu / dx) * dw,
    )
    ch_c = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=lambda _z, v, _p, _ge: dec.grad(v[nx:]),
        apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.concatenate([jnp.zeros((nx,)), -dec.div_dual(q)]),
        apply_gamma_fn=lambda _z, q, _p: (diff_d * chi / dx) * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(diff_d * chi / dx) * dw,
    )
    port_sys = PortGenericSystem(
        base=GenericSystem(pots, ZeroPoissonOperator(), ChannelSumOnsager((ch_v, ch_c)), space),
        port_operator_fn=lambda z, u, _p, _ge, _gs: jnp.concatenate(
            [jnp.zeros((nx,)), -as_f64(u) * (z[:nx] - jnp.mean(z[:nx]))]
        ),
    )
    ts_fluc = jnp.arange(121, dtype=jnp.float64) * 0.25
    ens = DelongDonevImplicitMidpoint(k_B=1.0).integrate_ensemble(
        port_sys, jnp.zeros((2 * nx,), dtype=jnp.float64), ts_fluc, n_ens=1200, seed=505, u_ext_fn=lambda _t: as_f64(g_grad)
    )
    pref_ex = (g_grad**2) / (diff_d * (nu + diff_d))
    sf = static_structure_factor(ens.z_final[:, nx:], spacing=dx)
    idx = np.arange(1, 10)
    fit = fit_power_law_ci(
        sf.k_eff_norm[idx],
        sf.s_mean[idx] - chi,
        sf.s_se[idx],
        expected_exponent=-4.0,
        expected_prefactor=pref_ex,
    )
    print(f"Giant fluctuations S_neq(k) ~ k^{fit.exponent:.3f} (R^2={fit.r_squared:.5f})")

    # Part B: StructuredGenericModel Mori-Zwanzig fit + 10x OOD audit + FIM SVD
    sp_mz = StateSpace.vector(3)
    true_sys = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: 0.5 * (z[0] ** 2 + z[1] ** 2) + jnp.exp(0.5 * z[2]),
            entropy_fn=lambda z, _p: z[2] - 0.05 * (z[0] ** 2 + z[1] ** 2),
        ),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda z, v, _p, _ge: jnp.asarray(
                        [v[1] - (z[1] / (0.5 * jnp.exp(0.5 * z[2]))) * v[2]], dtype=jnp.float64
                    ),
                    apply_c_adj_fn=lambda z, q, _p, _ge: jnp.asarray(
                        [0.0, q[0], -(z[1] / (0.5 * jnp.exp(0.5 * z[2]))) * q[0]], dtype=jnp.float64
                    ),
                    apply_gamma_fn=lambda _z, q, _p: 0.3 * q,
                ),
            )
        ),
        state_space=sp_mz,
    )
    integ = DiscreteGradientIntegrator()
    ts_tr = jnp.linspace(0.0, 1.5, 9, dtype=jnp.float64)
    obs = [
        TrajectoryObservation(ts=ts_tr, zs_obs=integ.integrate(true_sys, as_f64([0.8, -0.3, 0.1]), ts_tr).zs),
    ]
    mz_model = StructuredGenericModel.create(
        sp_mz,
        key=jax.random.PRNGKey(3),
        hidden_width=8,
        hidden_depth=1,
        use_energy_mlp=False,
        use_operator_mlp=False,
    )
    fit_res = fit_generic_model(mz_model, obs, integrator=integ, num_steps=40, learning_rate=3e-2)
    traj_ood = integ.integrate(fit_res.system, as_f64([1.0, 0.4, 0.1]), jnp.linspace(0.0, 15.0, 61, dtype=jnp.float64))
    rep_ood = audit_trajectory(fit_res.system, traj_ood)
    rep_ood.raise_if_failed()
    print(f"Mori-Zwanzig 10x OOD energy drift = {rep_ood.metrics['energy_drift_max_rel']:.3e}")

    # FIM identifiability diagnostic example
    ts_fim = jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64)
    fim = fisher_information_svd(
        lambda p: jnp.exp(-p["gamma"] * ts_fim) * jnp.cos(p["omega"] * ts_fim),
        {"gamma": as_f64(0.4), "omega": as_f64(1.5)},
        sigma=0.01,
    )
    print("\n" + fim.summary())


if __name__ == "__main__":
    main()
