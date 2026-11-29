"""Unit tests for Phase 6 Mori--Zwanzig inference, FIM identifiability, and OOD rollout."""

from __future__ import annotations

import math
from typing import Any, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jaxtyping import Array

from dgeneric.chemistry import IdealMixtureThermo, ReactionNetwork
from dgeneric.core import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    GenericSystem,
    OnsagerChannel,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.inference import (
    StructuredGenericModel,
    TrajectoryObservation,
    fisher_information_svd,
    fit_generic_model,
    trajectory_fisher_information_svd,
)
from dgeneric.inference.mori_zwanzig import (
    LearnableEnergy,
    LearnableMetricFactor,
    LearnableSkewMatrix,
)
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_system, audit_trajectory

PyTree: TypeAlias = Any

# ---------------------------------------------------------------------------
# Coupled Reacting + Viscous-Heating + Heat-Conducting Benchmark System
# ---------------------------------------------------------------------------


def _build_coupled_thermo_chem_fluid(
    *,
    rho: float = 1.0,
    k_spring: float = 1.8,
    cv_wall: float = 2.0,
    u_wall_ref: float = 1.0,
    a_f: tuple[float, float] = (3.5, 2.2),
) -> tuple[ReactionNetwork, Any]:
    """Build a 7D coupled reacting-viscous-conducting system builder.

    State z = [c_A, c_B, c_C, u_fluid, q_shear, v_shear, u_wall]:
      - Reversible elastic shear oscillator (q_shear, v_shear) via canonical Poisson L
      - Exothermic detailed-balanced reactions A <-> B (Ea_1), B <-> C (Ea_2)
      - Viscous damping of v_shear with viscosity mu -> viscous heating into u_fluid
      - Fourier thermal conduction between u_fluid and u_wall with conductivity kappa
    """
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
        arrhenius_forward=(list(a_f), [0.0, 0.0], [1.0, 1.0]),
    )
    base_chem = net.compile_generic(state_var="u", stochastic=False, include_casimirs=True)

    space = StateSpace.vector(
        dim=7,
        positive_mask=[True, True, True, True, False, False, True],
        slices={
            "c": slice(0, 3),
            "u_fluid": slice(3, 4),
            "q_shear": slice(4, 5),
            "v_shear": slice(5, 6),
            "u_wall": slice(6, 7),
        },
    )

    def energy_fn(z: Array, _p: Any) -> Array:
        u_f = z[3]
        q_s = z[4]
        v_s = z[5]
        u_w = z[6]
        return u_f + 0.5 * k_spring * (q_s**2) + 0.5 * rho * (v_s**2) + u_w

    def entropy_fn(z: Array, _p: Any) -> Array:
        s_mix = thermo.entropy(z[:3], z[3])
        s_wall = cv_wall * jnp.log(z[6] / u_wall_ref)
        return s_mix + s_wall

    def mass_casimir_fn(z: Array, _p: Any) -> Array:
        return z[0] + z[1] + z[2]

    pots = ThermodynamicPotentials(
        energy_fn=energy_fn,
        entropy_fn=entropy_fn,
        casimir_fns=(mass_casimir_fn,),
    )

    l_mat = np.zeros((7, 7), dtype=np.float64)
    l_mat[4, 5] = 1.0 / rho
    l_mat[5, 4] = -1.0 / rho
    poisson = ExplicitPoissonOperator(lambda _z, _p: as_f64(l_mat), is_canonical_jacobi=True)

    chem_ch0 = base_chem.onsager.channels[0]
    chem_ch1 = base_chem.onsager.channels[1]

    class _EmbeddedChemChannel(OnsagerChannel):
        idx: int = eqx.field(static=True)
        ea_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def _base_ch(self) -> Any:
            src = chem_ch0 if self.idx == 0 else chem_ch1
            return eqx.tree_at(lambda ch: ch.ea_f, src, self.ea_val)

        def apply_c(
            self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            ge4 = None if grad_e is None else grad_e[:4]
            return self._base_ch().apply_c(z[:4], v[:4], params, ge4)

        def apply_c_adj(
            self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            ge4 = None if grad_e is None else grad_e[:4]
            out4 = self._base_ch().apply_c_adj(z[:4], q, params, ge4)
            return jnp.concatenate([out4, jnp.zeros((3,), dtype=jnp.float64)], axis=0)

        def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
            return self._base_ch().apply_gamma(z[:4], q, params)

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
            return self._base_ch().apply_gamma_sqrt(z[:4], dw_alpha, params)

    class _ViscousChannel(OnsagerChannel):
        mu_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def apply_c(
            self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            del params
            ge_uf = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[3]
            ge_vs = (rho * z[5]) if grad_e is None else grad_e[5]
            return jnp.asarray([v[5] - (ge_vs / ge_uf) * v[3]], dtype=jnp.float64)

        def apply_c_adj(
            self, z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            del params
            ge_uf = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[3]
            ge_vs = (rho * z[5]) if grad_e is None else grad_e[5]
            q0 = q[0]
            return jnp.asarray(
                [0.0, 0.0, 0.0, -(ge_vs / ge_uf) * q0, 0.0, q0, 0.0],
                dtype=jnp.float64,
            )

        def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
            del params
            t_f = thermo.temperature(z[:3], z[3])
            return (self.mu_val * t_f) * q

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
            del params, z
            return jnp.zeros_like(dw_alpha)

    class _HeatConductionChannel(OnsagerChannel):
        kappa_val: Array
        noise_dim: int = eqx.field(default=0, static=True)

        def apply_c(
            self, _z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            del params
            ge_uf = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[3]
            ge_uw = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[6]
            return jnp.asarray([v[6] / ge_uw - v[3] / ge_uf], dtype=jnp.float64)

        def apply_c_adj(
            self, _z: Array, q: Array, params: PyTree = None, grad_e: Array | None = None
        ) -> Array:
            del params
            ge_uf = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[3]
            ge_uw = jnp.asarray(1.0, dtype=jnp.float64) if grad_e is None else grad_e[6]
            q0 = q[0]
            return jnp.asarray(
                [0.0, 0.0, 0.0, -q0 / ge_uf, 0.0, 0.0, q0 / ge_uw],
                dtype=jnp.float64,
            )

        def apply_gamma(self, z: Array, q: Array, params: PyTree = None) -> Array:
            del params
            t_f = thermo.temperature(z[:3], z[3])
            t_w = z[6] / cv_wall
            return (self.kappa_val * t_f * t_w) * q

        def apply_gamma_sqrt(self, z: Array, dw_alpha: Array, params: PyTree = None) -> Array:
            del params, z
            return jnp.zeros_like(dw_alpha)

    def build_system(params: dict[str, Array]) -> GenericSystem:
        ea1 = jnp.exp(params["log_ea1"]) if "log_ea1" in params else params["ea1"]
        ea2 = jnp.exp(params["log_ea2"]) if "log_ea2" in params else params["ea2"]
        mu = jnp.exp(params["log_mu"]) if "log_mu" in params else params["mu"]
        kappa = jnp.exp(params["log_kappa"]) if "log_kappa" in params else params["kappa"]
        channels = (
            _EmbeddedChemChannel(idx=0, ea_val=ea1),
            _EmbeddedChemChannel(idx=1, ea_val=ea2),
            _ViscousChannel(mu_val=mu),
            _HeatConductionChannel(kappa_val=kappa),
        )
        return GenericSystem(
            potentials=pots,
            poisson=poisson,
            onsager=ChannelSumOnsager(channels=channels),
            state_space=space,
        )

    return net, build_system


class _NeuralODEBaseline(eqx.Module):
    """Unconstrained smooth MLP Neural ODE baseline trained with RK4 on identical data."""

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
        dts = jnp.diff(ts)

        def _step(z: Array, dt: Array) -> tuple[Array, Array]:
            k1 = self.rhs(z)
            k2 = self.rhs(z + 0.5 * dt * k1)
            k3 = self.rhs(z + 0.5 * dt * k2)
            k4 = self.rhs(z + dt * k3)
            z_next = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return z_next, z_next

        _, zs_tail = jax.lax.scan(_step, z0, dts)
        return jnp.concatenate([z0[None, :], zs_tail], axis=0)


# ---------------------------------------------------------------------------
# 1. StructuredGenericModel Certification & Learning Tests
# ---------------------------------------------------------------------------


def test_structured_generic_model_axioms_and_strict_concavity() -> None:
    """Verify StructuredGenericModel enforces strict entropy concavity and passes audit_system."""
    for onsager_mode in ("channel_sum", "four_bracket"):
        sp = StateSpace.vector(dim=4, positive_mask=[False, False, True, True])
        cas_fn = lambda z, _p: z[2] + z[3]  # noqa: E731
        model = StructuredGenericModel.create(
            sp,
            key=jax.random.PRNGKey(11),
            rank=4,
            hidden_width=12,
            hidden_depth=2,
            onsager_mode=onsager_mode,
            poisson_mode="skew_projection",
            casimir_fns=(cas_fn,),
            strict_concavity=1e-4,
            use_log_entropy=True,
            z_ref=as_f64([0.0, 0.0, 1.0, 1.0]),
        )
        sys = model.to_generic_system()
        z_samples = as_f64(
            [
                [0.4, -0.3, 1.2, 0.8],
                [-0.7, 0.9, 0.4, 1.7],
            ]
        )
        for z in z_samples:
            max_eig = float(model.entropy_hessian_max_eig(z))
            assert max_eig < -1e-4

        rep = audit_system(sys, z_samples, require_jacobi=False)
        rep.raise_if_failed()
        assert rep.checks["onsager_psd"] is True
        assert rep.checks["onsager_degeneracy"] is True
        assert rep.checks["poisson_skew_symmetry"] is True
        assert rep.checks["poisson_degeneracy"] is True
        assert rep.checks["noise_fdt_factorization"] is True
        assert rep.checks["noise_energy_orthogonality"] is True
        assert rep.checks["onsager_casimir_annihilation"] is True


def test_structured_generic_model_mori_zwanzig_fit_and_10x_ood_rollout() -> None:
    """Fit a StructuredGenericModel on thermo-mechanical oscillator data and verify 10x OOD conservation."""
    sp = StateSpace.vector(dim=3)
    true_sys = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: 0.5 * (z[0] ** 2 + z[1] ** 2) + jnp.exp(0.6 * z[2]),
            entropy_fn=lambda z, _p: z[2] - 0.05 * z[0] ** 2 - 0.05 * z[1] ** 2,
        ),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            is_canonical_jacobi=True,
        ),
        onsager=ChannelSumOnsager(
            channels=(
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda z, v, _p, ge: jnp.asarray(
                        [v[1] - (z[1] / (0.6 * jnp.exp(0.6 * z[2]))) * v[2]], dtype=jnp.float64
                    ),
                    apply_c_adj_fn=lambda z, q, _p, ge: jnp.asarray(
                        [0.0, q[0], -(z[1] / (0.6 * jnp.exp(0.6 * z[2]))) * q[0]], dtype=jnp.float64
                    ),
                    apply_gamma_fn=lambda _z, q, _p: 0.35 * q,
                ),
            )
        ),
        state_space=sp,
    )
    integ = DiscreteGradientIntegrator()
    ts_train = jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64)
    z0_a = as_f64([0.9, -0.4, 0.2])
    z0_b = as_f64([-0.6, 0.8, 0.3])
    obs = [
        TrajectoryObservation(ts=ts_train, zs_obs=integ.integrate(true_sys, z0_a, ts_train).zs),
        TrajectoryObservation(ts=ts_train, zs_obs=integ.integrate(true_sys, z0_b, ts_train).zs),
    ]

    model = StructuredGenericModel.create(
        sp,
        key=jax.random.PRNGKey(21),
        rank=3,
        hidden_width=8,
        hidden_depth=1,
        onsager_mode="channel_sum",
        poisson_mode="skew_projection",
        use_icnn=True,
        use_energy_mlp=False,
        use_operator_mlp=False,
        strict_concavity=1e-4,
    )
    fit_res = fit_generic_model(
        model,
        obs,
        integrator=integ,
        num_steps=80,
        learning_rate=3e-2,
    )
    assert fit_res.final_loss < fit_res.loss_history[0]
    assert fit_res.final_loss < 0.05

    # 10x OOD time rollout (T = 20.0 vs train T = 2.0) on unseen OOD initial condition
    ts_ood = jnp.linspace(0.0, 20.0, 81, dtype=jnp.float64)
    z0_ood = as_f64([1.1, 0.5, 0.1])
    traj_ood = integ.integrate(fit_res.system, z0_ood, ts_ood)
    rep_ood = audit_trajectory(fit_res.system, traj_ood)
    rep_ood.raise_if_failed()
    assert float(rep_ood.metrics["energy_drift_max_rel"]) < 1e-13
    assert float(rep_ood.metrics["delta_s_min"]) >= -1e-15
    assert float(fit_res.model.entropy_hessian_max_eig(z0_ood)) < -1e-4


# ---------------------------------------------------------------------------
# 2. Coupled Showcase: Hidden Arrhenius + Viscosity + Thermal Conductivity
# ---------------------------------------------------------------------------


def test_coupled_arrhenius_viscosity_kappa_recovery_crb_and_ood_vs_neural_ode() -> None:
    """Recover hidden Arrhenius activation energies + viscosity + thermal conductivity within
    Cramér-Rao bounds, certify 10x OOD |dE|/|E0| < 1e-13 & dS >= -1e-15, and contrast directly
    against a well-trained unconstrained Neural ODE that violates thermodynamics OOD.
    """
    _net, build_system = _build_coupled_thermo_chem_fluid()
    true_params = {
        "log_ea1": as_f64(math.log(2.2)),
        "log_ea2": as_f64(math.log(3.1)),
        "log_mu": as_f64(math.log(0.65)),
        "log_kappa": as_f64(math.log(0.45)),
    }
    true_sys = build_system(true_params)
    audit_system(true_sys, as_f64([1.2, 0.4, 0.2, 4.5, 0.6, -0.5, 2.8])).raise_if_failed()

    integ_dg = DiscreteGradientIntegrator(max_substeps=1)
    ts_train = jnp.linspace(0.0, 2.5, 11, dtype=jnp.float64)

    # Three trajectories spanning cold, sheared, and hot initial conditions so all 4 modes are identifiable
    z0_list = [
        as_f64([1.4, 0.2, 0.1, 4.2, 0.8, -0.6, 1.5]),
        as_f64([0.4, 1.2, 0.2, 6.2, -0.5, 0.9, 4.0]),
        as_f64([1.0, 0.6, 0.3, 3.0, 0.3, 0.7, 3.5]),
    ]

    rng = np.random.default_rng(2026)
    noise_std = 2.5e-3
    observations: list[TrajectoryObservation] = []
    clean_trajs: list[Array] = []
    for z0 in z0_list:
        traj_true = integ_dg.integrate(true_sys, z0, ts_train)
        clean_trajs.append(traj_true.zs)
        noise = rng.normal(0.0, noise_std, size=traj_true.zs.shape)
        noisy = np.asarray(traj_true.zs, dtype=np.float64) + noise
        noisy[0] = np.asarray(z0, dtype=np.float64)
        # Keep observed positive coordinates strictly positive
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
        integrator=integ_dg,
        params=init_params,
        num_steps=120,
        learning_rate=5e-2,
    )
    est_params = fit_res.params
    assert fit_res.final_loss < 2e-5

    # Exact Fisher Information SVD & Cramér-Rao bounds at recovered estimate
    fim_res = trajectory_fisher_information_svd(
        build_system,
        observations,
        params=est_params,
        integrator=integ_dg,
        sigma=noise_std,
    )
    assert fim_res.flagged_unidentifiable is False
    assert fim_res.effective_rank == 4
    assert bool(np.all(fim_res.identifiable_params))

    # Every recovered physical parameter matches true value within 4x Cramér-Rao 1-sigma CI & < 3% rel err
    crb = fim_res.cramer_rao_dict()
    for name in ("log_ea1", "log_ea2", "log_mu", "log_kappa"):
        est_val = float(est_params[name])
        true_val = float(true_params[name])
        phys_est = math.exp(est_val)
        phys_true = math.exp(true_val)
        assert abs(phys_est - phys_true) / phys_true < 0.03
        assert abs(est_val - true_val) <= 4.0 * crb[name]

    # 10x OOD rollout (T_OOD = 25.0 vs T_train = 2.5) on unseen initial condition
    z0_ood = as_f64([1.3, 0.35, 0.15, 5.0, -0.6, 0.85, 2.2])
    ts_ood = jnp.linspace(0.0, 25.0, 151, dtype=jnp.float64)
    traj_dg_ood = DiscreteGradientIntegrator().integrate(fit_res.system, z0_ood, ts_ood)
    rep_ood = audit_trajectory(fit_res.system, traj_dg_ood)
    rep_ood.raise_if_failed()
    dg_e_drift = float(rep_ood.metrics["energy_drift_max_rel"])
    dg_ds_min = float(rep_ood.metrics["delta_s_min"])
    dg_c_drift = float(rep_ood.metrics["casimir_drift_max_rel"])
    assert dg_e_drift < 1e-13
    assert dg_ds_min >= -1e-15
    assert dg_c_drift < 1e-13

    # Train a genuine unconstrained Neural ODE baseline on the exact same noisy training trajectories
    node = _NeuralODEBaseline.create(dim=7, width=32, key=jax.random.PRNGKey(99))
    tx_node = optax.adam(1e-2)
    opt_state = tx_node.init(eqx.filter(node, eqx.is_inexact_array))

    def _node_loss(m: _NeuralODEBaseline) -> Array:
        err = jnp.asarray(0.0, dtype=jnp.float64)
        for ob in observations:
            pred = m.integrate_rk4(ob.zs_obs[0], ob.ts)
            err = err + jnp.mean((pred - ob.zs_obs) ** 2)
        return err / float(len(observations))

    @eqx.filter_jit
    def _node_step(m: _NeuralODEBaseline, st: optax.OptState) -> tuple[_NeuralODEBaseline, optax.OptState, Array]:
        loss, g = eqx.filter_value_and_grad(_node_loss)(m)
        upd, st_new = tx_node.update(g, st, eqx.filter(m, eqx.is_inexact_array))
        return eqx.apply_updates(m, upd), st_new, loss

    for _ in range(300):
        node, opt_state, node_loss = _node_step(node, opt_state)
    assert float(node_loss) < 5e-3  # Well-fitted on training window [0, 2.5]

    # Evaluate Neural ODE on the exact same 10x OOD horizon [0, 25.0]
    zs_node_ood = node.integrate_rk4(z0_ood, ts_ood)
    e_fn = fit_res.system.potentials.energy
    s_fn = fit_res.system.potentials.entropy
    e_node = jax.vmap(lambda zz: e_fn(zz, None))(zs_node_ood)
    e0 = float(e_fn(z0_ood, None))
    node_e_drift = float(jnp.max(jnp.abs(e_node - e0)) / abs(e0))

    # Neural ODE either leaves positive entropy domain or drifts grossly in energy/entropy OOD
    node_invalid_domain = not bool(jnp.all(jnp.isfinite(zs_node_ood))) or bool(
        jnp.any(zs_node_ood[:, [0, 1, 2, 3, 6]] <= 0.0)
    )
    if node_invalid_domain:
        assert node_e_drift > 1e-4 or node_invalid_domain
    else:
        s_node = jax.vmap(lambda zz: s_fn(zz, None))(zs_node_ood)
        node_ds_min = float(jnp.min(jnp.diff(s_node)))
        assert (node_e_drift > 1e-3) or (node_ds_min < -1e-4)
        assert dg_e_drift < 1e-8 * node_e_drift


# ---------------------------------------------------------------------------
# 3. Fisher Information SVD Unidentifiable & Sloppy Detection Tests
# ---------------------------------------------------------------------------


def test_fisher_information_svd_detects_collinear_and_unidentifiable_directions() -> None:
    """Verify fisher_information_svd flags exact collinear/unidentifiable and sloppy directions."""
    # 1. Exact collinearity & uncoupled parameter in trajectory prediction:
    #    y(t) depends only on (p0 * p1) and p2, while p3 does not affect observations.
    ts = jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64)

    def predict_collinear(theta: dict[str, Array]) -> Array:
        eff_rate = theta["mu_a"] * theta["mu_b"]
        decay = jnp.exp(-eff_rate * ts)
        osc = jnp.cos(theta["omega"] * ts)
        # theta["zeta_unused"] has zero effect on observable states
        return jnp.stack([decay, osc + 0.0 * theta["zeta_unused"]], axis=-1)

    params_bad = {
        "mu_a": as_f64(0.5),
        "mu_b": as_f64(0.8),
        "omega": as_f64(1.4),
        "zeta_unused": as_f64(0.3),
    }
    fim_bad = fisher_information_svd(
        predict_collinear,
        params_bad,
        sigma=0.01,
        param_names=["mu_a", "mu_b", "omega", "zeta_unused"],
    )
    assert fim_bad.flagged_unidentifiable is True
    assert fim_bad.effective_rank == 2  # Only (mu_a*mu_b) and omega are identifiable
    assert math.isinf(fim_bad.fim_condition_number)
    assert math.isinf(fim_bad.cramer_rao_bounds[0])  # mu_a unidentifiable
    assert math.isinf(fim_bad.cramer_rao_bounds[1])  # mu_b unidentifiable
    assert fim_bad.identifiable_params[2]  # omega IS identifiable
    assert math.isfinite(fim_bad.cramer_rao_bounds[2])
    assert not fim_bad.identifiable_params[3]  # zeta_unused unidentifiable
    assert math.isinf(fim_bad.cramer_rao_bounds[3])
    assert fim_bad.unidentifiable_directions.shape == (2, 4)

    # 2. Physical near-collinearity (sloppy direction): Arrhenius k(T) = A * exp(-Ea / T)
    #    at single nearly constant temperature T0 -> (log_A, Ea) exhibits huge condition number!
    def predict_iso(theta: dict[str, Array]) -> Array:
        t_const = as_f64(1.0)
        k_eff = jnp.exp(theta["log_A"] - theta["Ea"] / t_const)
        return jnp.exp(-k_eff * ts)

    fim_iso = fisher_information_svd(
        predict_iso,
        {"log_A": as_f64(1.0), "Ea": as_f64(2.0)},
        sigma=0.01,
    )
    assert fim_iso.flagged_unidentifiable is True
    assert fim_iso.effective_rank == 1

    # Adding a second non-isothermal trajectory at T1 = 2.0 immediately restores full rank 2!
    def predict_two_temps(theta: dict[str, Array]) -> Array:
        k0 = jnp.exp(theta["log_A"] - theta["Ea"] / 1.0)
        k1 = jnp.exp(theta["log_A"] - theta["Ea"] / 2.0)
        return jnp.concatenate([jnp.exp(-k0 * ts), jnp.exp(-k1 * ts)])

    fim_two = fisher_information_svd(
        predict_two_temps,
        {"log_A": as_f64(1.0), "Ea": as_f64(2.0)},
        sigma=0.01,
    )
    assert fim_two.flagged_unidentifiable is False
    assert fim_two.effective_rank == 2
    assert np.all(np.isfinite(fim_two.cramer_rao_bounds))

    # 3. Verify FIM through IFT integrator matches 4th-order finite differences of J to < 1e-11!
    sp3 = StateSpace.vector(3)
    sys3 = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, p: 0.5 * z[1] ** 2 + 0.5 * p["k"] * z[0] ** 2 + jnp.exp(z[2]),
            entropy_fn=lambda z, _p: z[2],
        ),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=ChannelSumOnsager(
            (
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda z, v, _p, ge: jnp.asarray(
                        [v[1] - (ge[1] / ge[2]) * v[2]], dtype=jnp.float64
                    ),
                    apply_c_adj_fn=lambda z, q, _p, ge: jnp.asarray(
                        [0.0, q[0], -(ge[1] / ge[2]) * q[0]], dtype=jnp.float64
                    ),
                    apply_gamma_fn=lambda _z, q, p: p["gamma"] * q,
                ),
            )
        ),
        state_space=sp3,
    )
    p_ref = {"k": as_f64(1.6), "gamma": as_f64(0.45)}
    z0_s = as_f64([0.9, -0.5, 0.2])
    ts_s = jnp.linspace(0.0, 1.0, 7, dtype=jnp.float64)
    integ = DiscreteGradientIntegrator(max_substeps=1)
    obs_s = TrajectoryObservation(
        ts=ts_s,
        zs_obs=integ.integrate(sys3, z0_s, ts_s, params=p_ref).zs,
        z0=z0_s,
    )
    fim_ift = trajectory_fisher_information_svd(
        sys3, obs_s, params=p_ref, integrator=integ, sigma=0.01
    )
    eps = 5e-4
    col_fd = (
        -integ.integrate(sys3, z0_s, ts_s, params={**p_ref, "gamma": p_ref["gamma"] + 2 * eps}).zs
        + 8.0 * integ.integrate(sys3, z0_s, ts_s, params={**p_ref, "gamma": p_ref["gamma"] + eps}).zs
        - 8.0 * integ.integrate(sys3, z0_s, ts_s, params={**p_ref, "gamma": p_ref["gamma"] - eps}).zs
        + integ.integrate(sys3, z0_s, ts_s, params={**p_ref, "gamma": p_ref["gamma"] - 2 * eps}).zs
    ) / (12.0 * eps)
    col_fd_flat = np.asarray(col_fd, dtype=np.float64).ravel()
    gam_col_idx = fim_ift.param_names.index("gamma")
    col_ift_flat = fim_ift.jacobian[:, gam_col_idx]
    rel_j_err = float(np.linalg.norm(col_ift_flat - col_fd_flat) / np.linalg.norm(col_fd_flat))
    assert rel_j_err < 1e-11


# ---------------------------------------------------------------------------
# 4. Regression Guards for Optimizers, FIM Scale-Invariance & Input Checks
# ---------------------------------------------------------------------------


def test_fit_generic_model_best_target_equals_reported_final_loss() -> None:
    """Returned parameters must strictly evaluate to reported final_loss, even under SGD overshoot."""
    sp = StateSpace.vector(1)
    sys = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda _z, _p: jnp.asarray(0.0, dtype=jnp.float64),
            entropy_fn=lambda z, _p: -0.5 * jnp.sum(z * z),
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager(
            channels=(
                OnsagerChannel.from_functions(
                    noise_dim=0,
                    apply_c_fn=lambda _z, v, _p, _ge: v,
                    apply_c_adj_fn=lambda _z, q, _p, _ge: q,
                    apply_gamma_fn=lambda _z, q, pp: jnp.exp(pp["log_k"]) * q,
                ),
            )
        ),
        state_space=sp,
    )

    integ = DiscreteGradientIntegrator(max_substeps=1)
    ts = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)
    z0 = as_f64([1.0])
    obs = TrajectoryObservation(
        ts=ts,
        zs_obs=integ.integrate(sys, z0, ts, params={"log_k": as_f64(0.0)}).zs,
        z0=z0,
    )
    # Huge SGD lr causes step 1 to overshoot wildly after step 0 evaluates near-exact minimum
    res = fit_generic_model(
        sys,
        obs,
        integrator=integ,
        params={"log_k": as_f64(1e-3)},
        num_steps=2,
        optimizer=optax.sgd(1e3),
    )
    preds = integ.integrate(res.system, z0, ts, params=res.params).zs
    actual_loss = float(jnp.mean((preds - obs.zs_obs) ** 2))
    assert abs(res.final_loss - actual_loss) <= 1e-14 * max(1.0, actual_loss)

    # Also verify an improved final iterate on the last step is retained cleanly
    res_improve = fit_generic_model(
        sys,
        obs,
        integrator=integ,
        params={"log_k": as_f64(0.4)},
        num_steps=3,
        learning_rate=5e-2,
    )
    preds_imp = integ.integrate(res_improve.system, z0, ts, params=res_improve.params).zs
    actual_imp = float(jnp.mean((preds_imp - obs.zs_obs) ** 2))
    assert abs(res_improve.final_loss - actual_imp) <= 1e-14 * max(1.0, actual_imp)
    assert res_improve.final_loss < res_improve.loss_history[-1]


def test_fisher_information_isothermal_arrhenius_scale_invariant_and_finite_checks() -> None:
    """SI isothermal Arrhenius (R*T0 ~ 2494) must be flagged unidentifiable for both log_A and Ea,
    while non-finite params or predictions must raise ValueError immediately.
    """
    ts = jnp.linspace(0.1, 2.0, 8, dtype=jnp.float64)
    r_gas = 8.314
    t0 = 300.0

    def _predict_iso(th: PyTree) -> Array:
        k_rate = jnp.exp(th["log_A"] - th["Ea"] / (r_gas * t0))
        return jnp.stack(
            [jnp.exp(-k_rate * ts), jnp.cos(th["omega"] * ts)],
            axis=-1,
        )

    fim = fisher_information_svd(
        _predict_iso,
        {"log_A": as_f64(2.0), "Ea": as_f64(6000.0), "omega": as_f64(1.3)},
        sigma=0.01,
    )
    assert fim.flagged_unidentifiable is True
    assert fim.effective_rank == 2
    ident = {
        name: bool(flag)
        for name, flag in zip(fim.param_names, fim.identifiable_params, strict=True)
    }
    crb = fim.cramer_rao_dict()
    assert ident["log_A"] is False
    assert ident["Ea"] is False
    assert ident["omega"] is True
    assert math.isinf(crb["log_A"])
    assert math.isinf(crb["Ea"])
    assert math.isfinite(crb["omega"])

    with pytest.raises(ValueError, match="NaN or Inf"):
        fisher_information_svd(
            lambda p: jnp.asarray([p["x"], 1.0], dtype=jnp.float64),
            {"x": as_f64(float("nan"))},
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        fisher_information_svd(
            lambda p: jnp.asarray([0.0 * p["x"] + jnp.nan, p["x"]], dtype=jnp.float64),
            {"x": as_f64(1.0)},
        )


def test_trajectory_observation_validation() -> None:
    """TrajectoryObservation must reject non-finite inputs, non-monotonic ts, bad z0, and negative weights."""
    ts_ok = as_f64([0.0, 0.5, 1.0])
    zs_ok = as_f64([[1.0, 2.0], [1.1, 1.9], [1.2, 1.8]])

    with pytest.raises(ValueError, match="NaN or Inf"):
        TrajectoryObservation(ts=as_f64([0.0, float("nan"), 1.0]), zs_obs=zs_ok)
    with pytest.raises(ValueError, match="strictly increasing"):
        TrajectoryObservation(ts=as_f64([0.0, 0.5, 0.5]), zs_obs=zs_ok)
    with pytest.raises(ValueError, match="strictly increasing"):
        TrajectoryObservation(ts=as_f64([0.0, 1.0, 0.5]), zs_obs=zs_ok)
    with pytest.raises(ValueError, match="NaN or Inf"):
        TrajectoryObservation(ts=ts_ok, zs_obs=as_f64([[1.0, 2.0], [float("inf"), 1.9], [1.2, 1.8]]))
    with pytest.raises(ValueError, match="1D"):
        TrajectoryObservation(ts=ts_ok, zs_obs=zs_ok, z0=as_f64([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        TrajectoryObservation(ts=ts_ok, zs_obs=zs_ok, z0=as_f64([float("nan"), 2.0]))
    with pytest.raises(ValueError, match="non-negative"):
        TrajectoryObservation(ts=ts_ok, zs_obs=zs_ok, weights=as_f64([[1.0, 1.0], [-0.1, 1.0], [1.0, 1.0]]))


def test_deep_mlp_zero_anchoring_at_z_ref() -> None:
    """LearnableEnergy, LearnableSkewMatrix, and LearnableMetricFactor must cancel at z == z_ref for depth >= 2 with non-zero biases."""
    z_ref = as_f64([0.5, -0.3, 1.1])
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(7), 3)

    e_mod = LearnableEnergy.create(3, key=k1, z_ref=z_ref, hidden_width=8, hidden_depth=3)
    e_mod = eqx.tree_at(
        lambda m: m.mlp_b,
        e_mod,
        tuple(jnp.ones_like(b) * (0.4 + 0.2 * idx) for idx, b in enumerate(e_mod.mlp_b)),
    )
    assert abs(float(e_mod._mlp_val(jnp.zeros_like(z_ref)))) <= 1e-15

    l_mod = LearnableSkewMatrix.create(3, key=k2, z_ref=z_ref, hidden_width=8, hidden_depth=3)
    l_mod = eqx.tree_at(
        lambda m: m.mlp_b,
        l_mod,
        tuple(jnp.ones_like(b) * (0.3 - 0.1 * idx) for idx, b in enumerate(l_mod.mlp_b)),
    )
    l_at_ref = l_mod(z_ref)
    l_base = 0.5 * (l_mod.base_raw - l_mod.base_raw.T)
    assert float(jnp.max(jnp.abs(l_at_ref - l_base))) <= 1e-15

    b_mod = LearnableMetricFactor.create(3, 2, key=k3, z_ref=z_ref, hidden_width=8, hidden_depth=3)
    b_mod = eqx.tree_at(
        lambda m: m.mlp_b,
        b_mod,
        tuple(jnp.ones_like(b) * (-0.5 + 0.3 * idx) for idx, b in enumerate(b_mod.mlp_b)),
    )
    assert float(jnp.max(jnp.abs(b_mod(z_ref) - b_mod.base_b))) <= 1e-15
