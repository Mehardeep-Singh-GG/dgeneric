"""Unit tests for GenericSystem, GeneralizedGenericSystem, PortGenericSystem, and compose_systems."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from dgeneric.core.compose import PortCoupling, compose_systems
from dgeneric.core.discrete_grad import GonzalezDiscreteGradient
from dgeneric.core.operators import (
    ExplicitPoissonOperator,
    FourBracketOnsager,
    LiePoissonOperator,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.precision import as_f64


def _make_damped_oscillator_thermo(
    mass: float = 1.0,
    k_spring: float = 2.0,
    gamma: float = 0.4,
    c_v: float = 1.5,
) -> GenericSystem:
    """Thermo-mechanical damped oscillator z = (q, p, S_th) with exact energy conservation."""
    space = StateSpace.vector(
        dim=3,
        positive_mask=[False, False, False],
        slices={"q": slice(0, 1), "p": slice(1, 2), "s": slice(2, 3)},
    )
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * (z[1] ** 2) / mass + 0.5 * k_spring * (z[0] ** 2) + jnp.exp(z[2] / c_v),
        entropy_fn=lambda z, _p: z[2],
    )
    poisson = ExplicitPoissonOperator(
        matrix_fn=lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    )
    # 4-bracket on (p, s) subspace gives exact viscous heating with dE/dt == 0 and dS/dt >= 0!
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: jnp.sqrt(as_f64(gamma))
        * as_f64([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
        noise_dim=2,
    )
    return GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)


def test_closed_generic_system_first_and_second_laws_and_dg_step() -> None:
    # Damped rigid body on so(3)* x S_th: z = (m1, m2, m3, s), Casimir C(z) = 0.5 * ||m||^2!
    space = StateSpace.vector(dim=4)
    inertia_inv = as_f64([1.0, 0.5, 0.25])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * jnp.sum(inertia_inv * (z[:3] ** 2)) + jnp.exp(z[3]),
        entropy_fn=lambda z, _p: z[3],
        casimir_fns=(lambda z, _p: 0.5 * jnp.sum(z[:3] ** 2),),
    )

    def l_rigid(z: jax.Array, _p: object) -> jax.Array:
        l3 = LiePoissonOperator.so3().dense(z[:3])
        out = jnp.zeros((4, 4), dtype=jnp.float64)
        return out.at[:3, :3].set(l3)

    poisson = ExplicitPoissonOperator(matrix_fn=l_rigid, is_canonical_jacobi=True)
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _z, _p: jnp.eye(4, dtype=jnp.float64),
        casimir_grad_fns=(lambda z, _p: jnp.concatenate([z[:3], as_f64([0.0])]),),
        noise_dim=4,
    )
    sys = GenericSystem(potentials=pots, poisson=poisson, onsager=onsager, state_space=space)

    z = as_f64([1.2, -0.9, 0.7, 0.3])
    dz_dt = jax.jit(lambda s, x: s.rhs(x))(sys, z)
    ge = pots.grad_energy(z)
    gs = pots.grad_entropy(z)
    (gc,) = pots.grad_casimirs(z)

    # Continuous 1st Law, 2nd Law, and Casimir invariance
    assert float(jnp.abs(jnp.dot(ge, dz_dt))) < 1e-14
    sigma = float(sys.entropy_production_rate(z))
    assert sigma > 0.0
    assert float(jnp.abs(jnp.dot(gs, dz_dt) - sigma)) < 1e-15
    assert float(jnp.abs(jnp.dot(gc, dz_dt))) < 1e-14

    # Verify discrete-gradient algebraic conservation theorem on an arbitrary step (z -> z_next)
    dg = GonzalezDiscreteGradient()
    z_next = as_f64([1.0, -1.1, 0.8, 0.45])
    z_mid = 0.5 * (z + z_next)
    bar_ge = dg(pots.energy_fn, z, z_next)
    bar_gs = dg(pots.entropy_fn, z, z_next)
    # Discrete GENERIC RHS evaluated with discrete gradients annihilates bar_ge and produces >= 0 entropy
    dg_rhs = poisson.mv(z_mid, bar_ge, grad_s=bar_gs) + onsager.mv(z_mid, bar_gs, grad_e=bar_ge)
    assert float(jnp.abs(jnp.dot(bar_ge, dg_rhs))) < 1e-14
    assert float(jnp.dot(bar_gs, dg_rhs)) >= -1e-15


def test_generalized_generic_mielke_cosh_system() -> None:
    # Isothermal reversible isomerization A <-> B with concentrations z = (c_A, c_B) > 0
    # Conserved mass E(z) = c_A + c_B, Entropy S(z) = -(c_A (ln c_A - 1) + c_B (ln c_B - 1))
    space = StateSpace.vector(dim=2, positive_mask=[True, True])
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: z[0] + z[1],
        entropy_fn=lambda z, _p: -jnp.sum(z * (jnp.log(z) - 1.0)),
    )
    stoich = as_f64([-1.0, 1.0])

    def psi_star(z: jax.Array, xi: jax.Array, params: jax.Array) -> jax.Array:
        k_rate = params[0]
        affinity = jnp.dot(stoich, xi)
        # d/d(xi) [4 sqrt(R+ R-) (cosh(A/2) - 1)] = 2 sqrt(R+ R-) sinh(A/2) N = (R+ - R-) N
        weight = 4.0 * k_rate * jnp.sqrt(z[0] * z[1])
        return weight * (jnp.cosh(0.5 * affinity) - 1.0)

    gen_sys = GeneralizedGenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=psi_star,
        state_space=space,
    )

    z = as_f64([2.5, 0.4])
    params = as_f64([1.5])
    rhs = jax.jit(lambda s, x, p: s.rhs(x, p))(gen_sys, z, params)

    # Exact mass action law: dc_A/dt = -k (c_A - c_B), dc_B/dt = +k (c_A - c_B)
    expected_rhs = as_f64([-1.5 * (2.5 - 0.4), 1.5 * (2.5 - 0.4)])
    assert jnp.allclose(rhs, expected_rhs, atol=1e-14)
    assert float(jnp.abs(jnp.dot(pots.grad_energy(z), rhs))) < 1e-15
    assert float(gen_sys.entropy_production_rate(z, params)) > 0.0

    # At chemical equilibrium c_A == c_B, rhs == 0 and entropy production == 0
    z_eq = as_f64([1.45, 1.45])
    assert float(jnp.max(jnp.abs(gen_sys.rhs(z_eq, params)))) < 1e-15
    assert float(jnp.abs(gen_sys.entropy_production_rate(z_eq, params))) < 1e-15


def test_open_port_generic_power_and_entropy_balance() -> None:
    base = _make_damped_oscillator_thermo()

    # External mechanical force u_ext = [F_ext, Q_dot_ext]
    # p_dot += F_ext -> power = (p / m) * F_ext = ge[1] * F_ext
    # s_dot += Q_dot / T = Q_dot / ge[2] -> thermal power = Q_dot, entropy flux = Q_dot / T = gs[2] * Q_dot / ge[2]
    def port_op(_z: jax.Array, u_ext: jax.Array, _p: object, ge: jax.Array, _gs: jax.Array) -> jax.Array:
        f_ext, q_dot = u_ext[0], u_ext[1]
        return jnp.stack([as_f64(0.0), f_ext, q_dot / ge[2]])

    def port_power(z: jax.Array, u_ext: jax.Array, _p: object) -> jax.Array:
        ge = base.potentials.grad_energy(z)
        return ge[1] * u_ext[0] + u_ext[1]

    def port_s_flux(z: jax.Array, u_ext: jax.Array, _p: object) -> jax.Array:
        ge = base.potentials.grad_energy(z)
        gs = base.potentials.grad_entropy(z)
        return gs[2] * (u_ext[1] / ge[2])

    open_sys = PortGenericSystem(
        base=base,
        port_operator_fn=port_op,
        port_power_fn=port_power,
        port_entropy_flux_fn=port_s_flux,
    )

    z = as_f64([0.5, -1.2, 0.4])
    # Closed limit when u_ext is None
    assert jnp.allclose(open_sys.rhs(z, u_ext=None), base.rhs(z), atol=1e-15)
    assert float(open_sys.port_power(z, u_ext=None)) == 0.0

    # Driven open balance
    u = as_f64([2.5, 0.8])
    rhs_open = jax.jit(lambda x, u_in: open_sys.rhs(x, u_ext=u_in))(z, u)
    ge = open_sys.potentials.grad_energy(z)
    gs = open_sys.potentials.grad_entropy(z)

    de_dt = jnp.dot(ge, rhs_open)
    ds_dt = jnp.dot(gs, rhs_open)
    p_ext = open_sys.port_power(z, u_ext=u)
    phi_s = open_sys.port_entropy_flux(z, u_ext=u)
    sigma_int = open_sys.entropy_production_rate(z)

    assert float(jnp.abs(de_dt - p_ext)) < 1e-14
    assert float(jnp.abs(ds_dt - (sigma_int + phi_s))) < 1e-14
    assert float(sigma_int) >= 0.0


def test_compose_systems_reversible_and_thermal_exchange_laws() -> None:
    sys0 = _make_damped_oscillator_thermo(mass=1.0, k_spring=2.0, gamma=0.3, c_v=1.5)
    sys1 = _make_damped_oscillator_thermo(mass=2.0, k_spring=1.5, gamma=0.5, c_v=2.0)

    # Couple via BOTH a skew mechanical coupling AND a Fourier thermal exchange channel
    mech_coupling = PortCoupling(
        sys_a_idx=0,
        sys_b_idx=1,
        coupling_L_fn=lambda _za, _zb, _p: as_f64(
            [[0.0, 0.25, 0.0], [-0.25, 0.0, 0.0], [0.0, 0.0, 0.0]]
        ),
        is_canonical_jacobi=True,
    )
    heat_coupling = PortCoupling.thermal_exchange(
        sys_a_idx=0,
        sys_b_idx=1,
        conductance=1.2,
        dir_a=as_f64([0.0, 0.0, 1.0]),
        dir_b=as_f64([0.0, 0.0, 1.0]),
        stochastic=True,
    )

    composed = compose_systems([sys0, sys1], [mech_coupling, heat_coupling])
    assert composed.state_space.dim == 6
    assert composed.state_space.slices["sys_0"] == slice(0, 3)
    assert composed.state_space.slices["sys_1.s"] == slice(5, 6)
    assert composed.poisson.is_canonical_jacobi is True
    assert composed.onsager.noise_dim == 2 + 2 + 1  # 5 total Wiener channels

    z = as_f64([0.6, -0.8, 0.9, -0.3, 1.1, -0.2])
    rhs = jax.jit(lambda s, x: s.rhs(x))(composed, z)
    ge = composed.potentials.grad_energy(z)
    gs = composed.potentials.grad_entropy(z)

    # 1st Law: total energy conserved to machine precision across BOTH couplings!
    assert float(jnp.abs(jnp.dot(ge, rhs))) < 1e-14
    # 2nd Law: internal entropy production strictly positive
    sigma = float(composed.entropy_production_rate(z))
    assert sigma > 0.0
    assert float(jnp.abs(jnp.dot(gs, rhs) - sigma)) < 1e-14

    # Composite Poisson skew & entropy degeneracy
    l_comp = composed.poisson.dense(z, grad_s=gs)
    assert float(jnp.max(jnp.abs(l_comp + l_comp.T))) < 1e-15
    assert float(jnp.max(jnp.abs(composed.poisson.mv(z, gs, grad_s=gs)))) < 1e-15

    # Composite Onsager symmetry, PSD, energy degeneracy, and exact FDT noise factorization B B^T == M!
    m_comp = composed.onsager.dense(z, grad_e=ge)
    assert float(jnp.max(jnp.abs(m_comp - m_comp.T))) < 1e-15
    assert float(jnp.min(jnp.linalg.eigvalsh(m_comp))) >= -1e-14
    assert float(jnp.max(jnp.abs(composed.onsager.mv(z, ge, grad_e=ge)))) < 1e-14

    b_comp = jax.vmap(
        lambda e_r: composed.onsager.noise_mv(z, e_r, grad_e=ge),
        out_axes=1,
    )(jnp.eye(5, dtype=jnp.float64))
    assert float(jnp.max(jnp.abs(b_comp @ b_comp.T - m_comp))) < 1e-14

    dw = as_f64([0.7, -1.3, 0.4, 1.9, -0.8])
    noise_step = composed.onsager.noise_mv(z, dw, grad_e=ge)
    assert float(jnp.abs(jnp.dot(ge, noise_step))) < 1e-14

    # End-to-end differentiability wrt initial state z
    grad_e_rate = jax.jit(jax.grad(lambda x: jnp.sum(composed.rhs(x) ** 2)))(z)
    assert grad_e_rate.dtype == jnp.float64
    assert not bool(jnp.any(jnp.isnan(grad_e_rate)))


class _LearnableSpringEnergy(eqx.Module):
    stiffness: jax.Array

    def __call__(self, z: jax.Array, _params: object) -> jax.Array:
        return 0.5 * (z[1] ** 2) + 0.5 * self.stiffness * (z[0] ** 2) + jnp.exp(z[2])


class _LearnableCasimir(eqx.Module):
    weight: jax.Array

    def __call__(self, z: jax.Array, _params: object) -> jax.Array:
        return self.weight * z[0]


class _LearnableCouplingL(eqx.Module):
    alpha: jax.Array

    def __call__(self, _za: jax.Array, _zb: jax.Array, _params: object) -> jax.Array:
        return self.alpha * as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


class _LearnablePortOp(eqx.Module):
    gain: jax.Array

    def __call__(
        self,
        _z: jax.Array,
        u_ext: jax.Array,
        _p: object,
        _ge: jax.Array,
        _gs: jax.Array,
    ) -> jax.Array:
        return jnp.stack([as_f64(0.0), self.gain * u_ext[0], as_f64(0.0)])


class _LearnablePortPower(eqx.Module):
    gain: jax.Array

    def __call__(self, z: jax.Array, u_ext: jax.Array, _p: object) -> jax.Array:
        return z[1] * self.gain * u_ext[0]


def test_compose_systems_eqx_filter_grad_transparency() -> None:
    def _build_composed(
        k0: jax.Array,
        k1: jax.Array,
        alpha: jax.Array,
        kappa: jax.Array,
        gain0: jax.Array,
    ) -> PortGenericSystem:
        sp = StateSpace.vector(dim=3)
        p_mat = as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b_mat = as_f64([[0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])

        base0 = GenericSystem(
            potentials=ThermodynamicPotentials(
                energy_fn=_LearnableSpringEnergy(k0),
                entropy_fn=lambda z, _p: z[2],
                casimir_fns=(_LearnableCasimir(k0),),
            ),
            poisson=ExplicitPoissonOperator(lambda _z, _p: p_mat),
            onsager=FourBracketOnsager(lambda _z, _p: b_mat, noise_dim=2),
            state_space=sp,
        )
        port0 = PortGenericSystem(
            base=base0,
            port_operator_fn=_LearnablePortOp(gain0),
            port_power_fn=_LearnablePortPower(gain0),
        )
        sys1 = GenericSystem(
            potentials=ThermodynamicPotentials(
                energy_fn=_LearnableSpringEnergy(k1),
                entropy_fn=lambda z, _p: z[2],
            ),
            poisson=ExplicitPoissonOperator(lambda _z, _p: p_mat),
            onsager=FourBracketOnsager(lambda _z, _p: b_mat, noise_dim=2),
            state_space=sp,
        )
        c_skew = PortCoupling(0, 1, coupling_L_fn=_LearnableCouplingL(alpha))
        c_heat = PortCoupling.thermal_exchange(
            0,
            1,
            conductance=1.0,
            dir_a=as_f64([0.0, 0.0, 1.0]),
            dir_b=as_f64([0.0, 0.0, 1.0]),
        )
        c_heat = eqx.tree_at(lambda c: c.exchange_channel.conductance, c_heat, kappa)  # type: ignore[union-attr]
        return compose_systems([port0, sys1], [c_skew, c_heat], preserve_casimirs=True)

    k0 = as_f64(2.0)
    k1 = as_f64(3.0)
    alpha = as_f64(0.4)
    kappa = as_f64(1.3)
    gain0 = as_f64(1.7)
    comp = _build_composed(k0, k1, alpha, kappa, gain0)

    z = as_f64([0.8, -1.1, 0.6, -0.5, 0.9, -0.2])
    u = {0: as_f64([1.5])}

    def loss_on_module(model: PortGenericSystem) -> jax.Array:
        rhs = model.rhs(z, u_ext=u)
        pwr = model.port_power(z, u_ext=u)
        cas = model.potentials.casimirs(z)[0]
        return jnp.sum(rhs**2) + pwr**2 + 0.3 * (cas**2)

    grad_model = eqx.filter_jit(eqx.filter_grad(loss_on_module))(comp)

    # Extract module gradients and verify exact match against scalar parameter jax.grad!
    g_alpha_mod = grad_model.base.poisson.couplings[0].coupling_L_fn.alpha  # type: ignore[union-attr]
    g_kappa_mod = grad_model.base.onsager.couplings[1].exchange_channel.conductance  # type: ignore[union-attr]
    g_k0_mod = (
        grad_model.base.potentials.energy_fn.sub_potentials[0].energy_fn.stiffness  # type: ignore[attr-defined]
        + grad_model.base.potentials.casimir_fns[0].casimir_fn.weight  # type: ignore[attr-defined]
    )
    g_k1_mod = grad_model.base.potentials.energy_fn.sub_potentials[1].energy_fn.stiffness  # type: ignore[attr-defined]
    g_gain_mod = (
        grad_model.port_operator_fn.ports[0].port_operator_fn.gain  # type: ignore[attr-defined]
        + grad_model.port_power_fn.ports[0].port_power_fn.gain  # type: ignore[attr-defined]
    )

    g_k0_ref, g_k1_ref, g_alpha_ref, g_kappa_ref, g_gain_ref = jax.grad(
        lambda a, b, c, d, e: loss_on_module(_build_composed(a, b, c, d, e)),
        argnums=(0, 1, 2, 3, 4),
    )(k0, k1, alpha, kappa, gain0)

    assert float(jnp.abs(g_alpha_mod)) > 1e-2
    assert float(jnp.abs(g_kappa_mod)) > 1e-2
    assert float(jnp.abs(g_k0_mod)) > 1e-2
    assert float(jnp.abs(g_k1_mod)) > 1e-2
    assert float(jnp.abs(g_gain_mod)) > 1e-2

    assert jnp.isclose(g_k0_mod, g_k0_ref, atol=1e-13)
    assert jnp.isclose(g_alpha_mod, g_alpha_ref, atol=1e-13)
    assert jnp.isclose(g_kappa_mod, g_kappa_ref, atol=1e-13)
    assert jnp.isclose(g_k1_mod, g_k1_ref, atol=1e-13)
    assert jnp.isclose(g_gain_mod, g_gain_ref, atol=1e-13)
