"""Independent baseline test: Phase 6 Mori-Zwanzig identification & 10x OOD rollout vs Neural ODE."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jaxtyping import Array

from dgeneric.core import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    GenericSystem,
    OnsagerChannel,
    StateSpace,
    ThermodynamicPotentials,
)
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.precision import as_f64, enable_float64
from dgeneric.verify.auditor import audit_system, audit_trajectory

mz = pytest.importorskip("dgeneric.inference.mori_zwanzig")
ident = pytest.importorskip("dgeneric.inference.identifiability")

TrajectoryObservation = mz.TrajectoryObservation
fit_generic_model = mz.fit_generic_model
trajectory_fisher_information_svd = ident.trajectory_fisher_information_svd


def _build_independent_thermo_duffing() -> GenericSystem:
    """Independent 4D anharmonic oscillator coupled to two thermal reservoirs (q, p, s_sys, s_bath)."""
    c_quartic = as_f64(0.35)

    def energy_fn(z: Array, p: dict[str, Array]) -> Array:
        k_lin = jnp.exp(p["log_k"])
        q, p_mom, s_sys, s_bath = z[0], z[1], z[2], z[3]
        return 0.5 * (p_mom**2) + 0.5 * k_lin * (q**2) + 0.25 * c_quartic * (q**4) + jnp.exp(s_sys) + jnp.exp(s_bath)

    def entropy_fn(z: Array, _p: object) -> Array:
        return z[2] + z[3]

    l_mat = as_f64(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    ch_visc = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda z, v, _p, ge: jnp.asarray(
            [v[1] - ((z[1] if ge is None else ge[1]) / (jnp.exp(z[2]) if ge is None else ge[2])) * v[2]],
            dtype=jnp.float64,
        ),
        apply_c_adj_fn=lambda z, q, _p, ge: jnp.asarray(
            [0.0, q[0], -((z[1] if ge is None else ge[1]) / (jnp.exp(z[2]) if ge is None else ge[2])) * q[0], 0.0],
            dtype=jnp.float64,
        ),
        apply_gamma_fn=lambda z, q, p: (jnp.exp(p["log_gamma"]) * jnp.exp(z[2])) * q,
    )
    ch_heat = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda z, v, _p, ge: jnp.asarray(
            [
                v[3] / (jnp.exp(z[3]) if ge is None else ge[3])
                - v[2] / (jnp.exp(z[2]) if ge is None else ge[2])
            ],
            dtype=jnp.float64,
        ),
        apply_c_adj_fn=lambda z, q, _p, ge: jnp.asarray(
            [
                0.0,
                0.0,
                -q[0] / (jnp.exp(z[2]) if ge is None else ge[2]),
                q[0] / (jnp.exp(z[3]) if ge is None else ge[3]),
            ],
            dtype=jnp.float64,
        ),
        apply_gamma_fn=lambda z, q, p: (jnp.exp(p["log_kappa"]) * jnp.exp(z[2]) * jnp.exp(z[3])) * q,
    )
    return GenericSystem(
        potentials=ThermodynamicPotentials(energy_fn=energy_fn, entropy_fn=entropy_fn),
        poisson=ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
        onsager=ChannelSumOnsager((ch_visc, ch_heat)),
        state_space=StateSpace.vector(4),
    )


class _UnconstrainedMLPBaseline(eqx.Module):
    w1: Array
    b1: Array
    w2: Array
    b2: Array

    @classmethod
    def create(cls, dim: int, width: int, key: Array) -> _UnconstrainedMLPBaseline:
        k1, k2 = jax.random.split(key)
        return cls(
            w1=0.15 * jax.random.normal(k1, (width, dim), dtype=jnp.float64),
            b1=jnp.zeros((width,), dtype=jnp.float64),
            w2=0.05 * jax.random.normal(k2, (dim, width), dtype=jnp.float64),
            b2=jnp.zeros((dim,), dtype=jnp.float64),
        )

    def rhs(self, z: Array) -> Array:
        return self.w2 @ jnp.tanh(self.w1 @ z + self.b1) + self.b2

    def rollout_rk4(self, z0: Array, ts: Array) -> Array:
        def _step(z: Array, dt: Array) -> tuple[Array, Array]:
            k1 = self.rhs(z)
            k2 = self.rhs(z + 0.5 * dt * k1)
            k3 = self.rhs(z + 0.5 * dt * k2)
            k4 = self.rhs(z + dt * k3)
            zn = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return zn, zn

        _, tail = jax.lax.scan(_step, z0, jnp.diff(ts))
        return jnp.concatenate([z0[None, :], tail], axis=0)


def test_independent_thermo_duffing_identification_and_10x_ood_vs_neural_ode() -> None:
    """Recover (k, gamma, kappa) within CRB and preserve exact 10x OOD thermodynamics vs Neural ODE."""
    enable_float64()
    true_params = {
        "log_k": as_f64(math.log(2.1)),
        "log_gamma": as_f64(math.log(0.45)),
        "log_kappa": as_f64(math.log(0.30)),
    }
    sys = _build_independent_thermo_duffing()
    z0_list = [
        as_f64([1.1, -0.6, 0.25, -0.15]),
        as_f64([-0.8, 1.0, -0.20, 0.45]),
    ]
    assert audit_system(sys, jnp.stack(z0_list, axis=0), params=true_params).passed

    integ = DiscreteGradientIntegrator(max_substeps=1)
    ts_train = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    rng = np.random.default_rng(31415)
    sigma = 2e-3
    observations = []
    for z0 in z0_list:
        tr = integ.integrate(sys, z0, ts_train, params=true_params)
        noisy = np.asarray(tr.zs, dtype=np.float64) + rng.normal(0.0, sigma, size=tr.zs.shape)
        noisy[0] = np.asarray(z0, dtype=np.float64)
        observations.append(TrajectoryObservation(ts=ts_train, zs_obs=as_f64(noisy), z0=z0))

    init_params = {
        "log_k": as_f64(math.log(1.2)),
        "log_gamma": as_f64(math.log(0.18)),
        "log_kappa": as_f64(math.log(0.70)),
    }
    fit_res = fit_generic_model(
        sys,
        observations,
        integrator=integ,
        params=init_params,
        num_steps=120,
        optimizer=optax.adam(optax.cosine_decay_schedule(6e-2, 120, alpha=0.05)),
    )
    fim = trajectory_fisher_information_svd(
        sys,
        observations,
        params=fit_res.params,
        integrator=integ,
        sigma=sigma,
    )
    assert fim.effective_rank == 3
    assert not fim.flagged_unidentifiable

    crb = fim.cramer_rao_dict()
    for name in ("log_k", "log_gamma", "log_kappa"):
        est_v = float(fit_res.params[name])
        tru_v = float(true_params[name])
        rel_err = abs(math.exp(est_v) - math.exp(tru_v)) / math.exp(tru_v)
        assert rel_err < 0.03, f"{name} rel_err={rel_err}"
        assert abs(est_v - tru_v) <= 4.5 * crb[name], f"{name} exceeds 4.5*CRB"

    # 10x OOD rollout from unseen initial condition over t in [0, 20.0]
    z0_ood = as_f64([1.3, 0.75, 0.55, -0.35])
    ts_ood = jnp.linspace(0.0, 20.0, 81, dtype=jnp.float64)
    tr_ood = integ.integrate(fit_res.system, z0_ood, ts_ood, params=fit_res.params)
    rep_ood = audit_trajectory(fit_res.system, tr_ood, params=fit_res.params)
    assert rep_ood.passed, rep_ood.summary()
    assert rep_ood.metrics["energy_drift_max_rel"] < 1e-13
    assert rep_ood.metrics["delta_s_min"] >= -1e-15

    # Unconstrained MLP Neural ODE trained on identical data drifts OOD
    mlp = _UnconstrainedMLPBaseline.create(4, 24, jax.random.PRNGKey(55))
    tx = optax.adam(1.5e-2)
    st = tx.init(eqx.filter(mlp, eqx.is_inexact_array))

    def _node_loss(m: _UnconstrainedMLPBaseline) -> Array:
        return jnp.mean(
            jnp.stack([jnp.mean((m.rollout_rk4(ob.zs_obs[0], ob.ts) - ob.zs_obs) ** 2) for ob in observations])
        )

    @eqx.filter_jit
    def _node_step(m: _UnconstrainedMLPBaseline, s: optax.OptState) -> tuple[_UnconstrainedMLPBaseline, optax.OptState]:
        _, g = eqx.filter_value_and_grad(_node_loss)(m)
        upd, s_new = tx.update(g, s, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, upd), s_new

    for _ in range(250):
        mlp, st = _node_step(mlp, st)

    zs_node = mlp.rollout_rk4(z0_ood, ts_ood)
    e0 = float(fit_res.system.potentials.energy(z0_ood, fit_res.params))
    e_node = np.asarray(jax.vmap(lambda z: fit_res.system.potentials.energy(z, fit_res.params))(zs_node), dtype=np.float64)
    node_drift = float(np.max(np.abs(e_node - e0)) / abs(e0)) if np.all(np.isfinite(e_node)) else float("inf")
    assert node_drift > 1e-2, f"Expected unconstrained Neural ODE to drift OOD, got {node_drift}"
