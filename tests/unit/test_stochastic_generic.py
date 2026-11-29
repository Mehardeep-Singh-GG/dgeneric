"""Comprehensive unit & statistical physics tests for Phase 5 Stochastic GENERIC & FDT.

Covers:
1. Exact vs centered 2nd-order O(N) Delong-Donev RFD divergence (k_B div(M) + k_B div(L))
   and exact stationary Fokker-Planck PDE residual audits (including non-zero div(L)).
2. Benchmark #11: Multiplicative-noise nonlinear stochastic GENERIC passing KS test
   (p > 0.05, N_ens = 20,000) in both exact and RFD drift modes vs exact Gibbs-Boltzmann
   CDF, AND proving dropping k_B div(M) fails catastrophically (p < 1e-10).
3. Benchmark #12: Equilibrium fluctuating Cahn-Hilliard (1D) and fluctuating diffusion (2D)
   on StaggeredDECComplex reproducing analytical discrete S(k) within 3-sigma MC band
   across ALL wavevectors k at diffusive CFL > 1, with pathwise mass/energy conservation
   < 1e-14 (tested on DelongDonevImplicitMidpoint, StochasticRIS, and ExplicitMidpoint).
4. Benchmark #13: Non-equilibrium giant thermal fluctuations under an imposed Port-GENERIC
   macroscopic gradient matching S_neq(k) ~ k^-4 scaling (both slope=-4 and analytical
   prefactor inside 95% CI).
5. Benchmark #14: Driven nonlinear anharmonic Port-GENERIC Jarzynski equality
   (<exp(-beta W)> = exp(-beta dF)) and Crooks fluctuation theorem crossing/BAR within
   95% bootstrap CI.
6. API contracts, deterministic k_B=0 limit, PRNG seed reproducibility, matrix-free GMRES,
   PyTree roundtrip, and strict IEEE-754 float64 precision guards.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate

from dgeneric.core.operators import (
    ChannelSumOnsager,
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    FourBracketOnsager,
    OnsagerChannel,
    ZeroPoissonOperator,
)
from dgeneric.core.potentials import ThermodynamicPotentials
from dgeneric.core.state import StateSpace
from dgeneric.core.system import (
    GeneralizedGenericSystem,
    GenericSystem,
    PortGenericSystem,
)
from dgeneric.dec.complex import StaggeredDECComplex
from dgeneric.integrators import (
    DelongDonevExplicitMidpoint,
    DelongDonevImplicitMidpoint,
    StochasticGENERICIntegrator,
    StochasticRIS,
    apply_channel_noise,
    compute_ito_drift,
    compute_onsager_divergence_exact,
    compute_onsager_divergence_rfd,
    compute_poisson_divergence_exact,
    compute_poisson_divergence_rfd,
)
from dgeneric.precision import PrecisionError, as_f64
from dgeneric.verify import (
    audit_fokker_planck_residual,
    audit_jarzynski_crooks,
    audit_ks_equilibrium,
    bootstrap_ci,
    fit_power_law_ci,
    static_structure_factor,
)

# ---------------------------------------------------------------------------
# Helper model builders
# ---------------------------------------------------------------------------


def _make_multiplicative_generic_1d_with_bath(
    t0: float = 1.0,
) -> tuple[GenericSystem, GenericSystem]:
    """Build both (a) full 2D closed GENERIC (x, s_bath) and (b) reduced 1D isothermal system.

    Potential: V(x) = 0.5 x^2 + 0.25 x^4 (anharmonic confining potential).
    Mobility:  m(x) = 1.0 + 0.8 tanh(1.5 x) (strictly positive, strongly asymmetric).
    Exact equilibrium marginal: rho_eq(x) = Z^{-1} exp(-V(x) / (k_B T_0)).
    """

    def v_pot(x: jax.Array) -> jax.Array:
        return 0.5 * (x ** 2) + 0.25 * (x ** 4)

    def v_prime(x: jax.Array) -> jax.Array:
        return x + (x ** 3)

    def mobility(x: jax.Array) -> jax.Array:
        return 1.0 + 0.8 * jnp.tanh(1.5 * x)

    # Full 2D closed GENERIC: z = (x, s_bath), E = V(x) + T_0 s, S = s, M grad(E) == 0
    space_2d = StateSpace.vector(dim=2, slices={"x": slice(0, 1), "s": slice(1, 2)})
    pots_2d = ThermodynamicPotentials(
        energy_fn=lambda z, _p: v_pot(z[0]) + t0 * z[1],
        entropy_fn=lambda z, _p: z[1],
    )

    def _c_apply(z: jax.Array, v: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        vp = v_prime(z[0])
        return jnp.asarray([v[0] - (vp / t0) * v[1]], dtype=jnp.float64)

    def _c_adj(z: jax.Array, q: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        vp = v_prime(z[0])
        return jnp.stack([q[0], -(vp / t0) * q[0]])

    def _gamma(z: jax.Array, q: jax.Array, _p: Any) -> jax.Array:
        return (mobility(z[0]) * t0) * q

    def _gamma_sqrt(z: jax.Array, dw: jax.Array, _p: Any) -> jax.Array:
        return jnp.sqrt(mobility(z[0]) * t0) * dw

    ch_2d = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=_c_apply,
        apply_c_adj_fn=_c_adj,
        apply_gamma_fn=_gamma,
        apply_gamma_sqrt_fn=_gamma_sqrt,
    )
    sys_2d = GenericSystem(
        potentials=pots_2d,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_2d,)),
        state_space=space_2d,
    )

    # Reduced 1D isothermal system with identical x-SDE for exact 1D Fokker-Planck PDE audit
    space_1d = StateSpace.vector(dim=1, slices={"x": slice(0, 1)})
    pots_1d = ThermodynamicPotentials(
        energy_fn=lambda z, _p: jnp.asarray(0.0, dtype=jnp.float64),
        entropy_fn=lambda z, _p: -v_pot(z[0]) / t0,
    )
    ch_1d = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda _z, v, _p, _ge: v,
        apply_c_adj_fn=lambda _z, q, _p, _ge: q,
        apply_gamma_fn=lambda z, q, _p: (mobility(z[0]) * t0) * q,
        apply_gamma_sqrt_fn=lambda z, dw, _p: jnp.sqrt(mobility(z[0]) * t0) * dw,
    )
    sys_1d = GenericSystem(
        potentials=pots_1d,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_1d,)),
        state_space=space_1d,
    )
    return sys_2d, sys_1d


def _exact_anharmonic_cdf_fn(k_b_t0: float = 1.0) -> Any:
    """Exact 15-digit vectorized CDF of rho_eq(x) ~ exp(-(0.5 x^2 + 0.25 x^4) / (k_B T_0))."""

    def unnorm(u: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return np.exp(-(0.5 * (u ** 2) + 0.25 * (u ** 4)) / k_b_t0)

    z_norm, _ = integrate.quad(
        lambda u: math.exp(-(0.5 * u * u + 0.25 * (u ** 4)) / k_b_t0),
        -np.inf,
        np.inf,
        epsabs=1e-13,
        epsrel=1e-13,
    )
    bound = 8.0 * math.sqrt(max(1.0, k_b_t0))
    grid = np.linspace(-bound, bound, 1025, dtype=np.float64)
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    a = grid[:-1, None]
    b = grid[1:, None]
    seg = (
        np.sum(unnorm(0.5 * (a + b) + 0.5 * (b - a) * gl_x[None, :]) * gl_w[None, :], axis=1)
        * (0.5 * (b - a)[:, 0])
    )
    cum = np.concatenate([np.asarray([0.0], dtype=np.float64), np.cumsum(seg)])

    def cdf(xs: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        x = np.asarray(xs, dtype=np.float64)
        idx = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
        x0 = grid[idx]
        xc = np.clip(x, -bound, bound)
        mid = 0.5 * (x0 + xc)[:, None]
        half = 0.5 * (xc - x0)
        sub = np.sum(unnorm(mid + half[:, None] * gl_x[None, :]) * gl_w[None, :], axis=1) * half
        val = np.clip((cum[idx] + sub) / z_norm, 0.0, 1.0)
        return np.where(x <= -bound, 0.0, np.where(x >= bound, 1.0, val))

    return cdf


def _make_dec_fluctuating_cahn_hilliard_1d(
    nx: int = 32,
    length: float = 2.0 * math.pi,
    mobility: float = 1.0,
    a_coeff: float = 1.0,
    chi: float = 1.0,
    kappa: float = 0.25,
) -> tuple[GenericSystem, StaggeredDECComplex]:
    """1D periodic fluctuating linearized Cahn-Hilliard system on StaggeredDECComplex.

    Entropy: S(c) = -0.5 * dx * sum( (a/chi) c^2 + kappa |grad_h c|^2 )
    Energy / Casimir: total mass M(c) = dx * sum(c) (exact pathwise conservation!)
    Discrete S_eq(k) = k_B / (a/chi + kappa * k_hat^2) for all k != 0.
    """
    dx = length / float(nx)
    dec = StaggeredDECComplex(shape=(nx,), spacing=(dx,), bc="periodic")
    space = StateSpace.vector(dim=nx, slices={"c": slice(0, nx)})
    a_over_chi = a_coeff / chi

    def energy_fn(z: jax.Array, _p: Any) -> jax.Array:
        return dx * jnp.sum(z)

    def entropy_fn(z: jax.Array, _p: Any) -> jax.Array:
        gc = dec.grad(z)
        assert isinstance(gc, jax.Array)
        return -0.5 * dx * (a_over_chi * jnp.sum(z ** 2) + kappa * jnp.sum(gc ** 2))

    pots = ThermodynamicPotentials(
        energy_fn=energy_fn,
        entropy_fn=entropy_fn,
        casimir_fns=(energy_fn,),
    )

    # Pure topological DEC coboundary C = d0 (entries in {-1, 0, +1}), exact transpose C^T = d0^T
    # All metric factors reside in Gamma = mobility / dx^3 so C(1) == 0 and sum(C^T q) == 0 cleanly.
    def _c_apply(_z: jax.Array, v: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        out = dec.d0(v)
        assert isinstance(out, jax.Array)
        return out

    def _c_adj(_z: jax.Array, q: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        return jnp.roll(q, 1) - q

    gamma_scale = mobility / (dx ** 3)
    gamma_sqrt_scale = math.sqrt(gamma_scale)

    ch = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=_c_apply,
        apply_c_adj_fn=_c_adj,
        apply_gamma_fn=lambda _z, q, _p: gamma_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: gamma_sqrt_scale * dw,
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )
    return sys, dec


def _make_dec_fluctuating_diffusion_2d(
    nx: int = 8,
    ny: int = 8,
    dx: float = 0.5,
    dy: float = 0.5,
    diffusivity: float = 1.2,
    chi: float = 0.75,
) -> tuple[GenericSystem, StaggeredDECComplex]:
    """2D periodic fluctuating diffusion on StaggeredDECComplex with exact mass conservation."""
    dec = StaggeredDECComplex(shape=(nx, ny), spacing=(dx, dy), bc="periodic")
    n_cells = nx * ny
    dv = dx * dy
    space = StateSpace.vector(dim=n_cells, slices={"c": slice(0, n_cells)})

    def energy_fn(z: jax.Array, _p: Any) -> jax.Array:
        return dv * jnp.sum(z)

    def entropy_fn(z: jax.Array, _p: Any) -> jax.Array:
        return -0.5 * (dv / chi) * jnp.sum(z ** 2)

    pots = ThermodynamicPotentials(
        energy_fn=energy_fn,
        entropy_fn=entropy_fn,
        casimir_fns=(energy_fn,),
    )

    def _c_apply(_z: jax.Array, v: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        gx, gy = dec.grad(v.reshape((nx, ny)))
        return jnp.concatenate([gx.ravel(), gy.ravel()], axis=0)

    def _c_adj(_z: jax.Array, q: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        qx = q[:n_cells].reshape((nx, ny))
        qy = q[n_cells:].reshape((nx, ny))
        return (-dec.div_dual((qx, qy))).ravel()

    gamma_scale = diffusivity * chi / dv
    gamma_sqrt_scale = math.sqrt(gamma_scale)
    ch = OnsagerChannel.from_functions(
        noise_dim=2 * n_cells,
        apply_c_fn=_c_apply,
        apply_c_adj_fn=_c_adj,
        apply_gamma_fn=lambda _z, q, _p: gamma_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: gamma_sqrt_scale * dw,
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )
    return sys, dec


def _make_giant_fluctuations_port_generic(
    nx: int = 32,
    length: float = 2.0 * math.pi,
    nu: float = 1.0,
    diffusivity: float = 0.25,
    rho: float = 1.0,
    temp: float = 1.0,
    chi: float = 1e-4,
) -> tuple[PortGenericSystem, StaggeredDECComplex]:
    """Coupled transverse-velocity + concentration Port-GENERIC system under imposed gradient g.

    Base equilibrium GENERIC on 1D periodic StaggeredDECComplex:
      dv/dt = nu * Laplacian(v) + sqrt(2 k_B T nu / (rho dx)) * div(Z_v)
      dc/dt = D  * Laplacian(c) + sqrt(2 k_B D chi / dx)      * div(Z_c)
    Port forcing u_ext = g (macroscopic concentration gradient):
      adds (0, -g * v) to (dv/dt, dc/dt).
    Exact analytical non-equilibrium discrete spectrum:
      S_cc(k) = k_B * chi + (k_B * T * g^2) / (rho * D * (nu + D) * k_hat^4).
    """
    dx = length / float(nx)
    dec = StaggeredDECComplex(shape=(nx,), spacing=(dx,), bc="periodic")
    space = StateSpace.vector(dim=2 * nx, slices={"v": slice(0, nx), "c": slice(nx, 2 * nx)})

    def mass_fn(z: jax.Array, _p: Any) -> jax.Array:
        return dx * jnp.sum(z[nx:])

    def mom_fn(z: jax.Array, _p: Any) -> jax.Array:
        return dx * rho * jnp.sum(z[:nx])

    def entropy_fn(z: jax.Array, _p: Any) -> jax.Array:
        v_fld = z[:nx]
        c_fld = z[nx:]
        return -0.5 * dx * ((rho / temp) * jnp.sum(v_fld ** 2) + (1.0 / chi) * jnp.sum(c_fld ** 2))

    pots = ThermodynamicPotentials(
        energy_fn=mass_fn,
        entropy_fn=entropy_fn,
        casimir_fns=(mass_fn, mom_fn),
    )

    # Viscous momentum flux channel
    gv_scale = nu * temp / (rho * dx)
    gv_sqrt = math.sqrt(gv_scale)

    def _cv_apply(_z: jax.Array, vec: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        out = dec.grad(vec[:nx])
        assert isinstance(out, jax.Array)
        return out

    def _cv_adj(_z: jax.Array, q: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        return jnp.concatenate([-dec.div_dual(q), jnp.zeros((nx,), dtype=jnp.float64)], axis=0)

    ch_v = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=_cv_apply,
        apply_c_adj_fn=_cv_adj,
        apply_gamma_fn=lambda _z, q, _p: gv_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: gv_sqrt * dw,
    )

    # Fickian diffusive concentration flux channel
    gc_scale = diffusivity * chi / dx
    gc_sqrt = math.sqrt(gc_scale)

    def _cc_apply(_z: jax.Array, vec: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        out = dec.grad(vec[nx:])
        assert isinstance(out, jax.Array)
        return out

    def _cc_adj(_z: jax.Array, q: jax.Array, _p: Any, _ge: jax.Array | None) -> jax.Array:
        return jnp.concatenate([jnp.zeros((nx,), dtype=jnp.float64), -dec.div_dual(q)], axis=0)

    ch_c = OnsagerChannel.from_functions(
        noise_dim=nx,
        apply_c_fn=_cc_apply,
        apply_c_adj_fn=_cc_adj,
        apply_gamma_fn=lambda _z, q, _p: gc_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: gc_sqrt * dw,
    )

    base = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_v, ch_c)),
        state_space=space,
    )

    def port_op(
        z: jax.Array, u_ext: Any, _p: Any, _ge: jax.Array, _gs: jax.Array
    ) -> jax.Array:
        # Galilean-invariant center-of-mass fluctuation advection -g * (v - mean(v))
        # (Donev, Fai, Vanden-Eijnden 2014): preserves total mass identically on periodic box.
        g_grad = as_f64(u_ext)
        v_fluct = z[:nx] - jnp.mean(z[:nx])
        return jnp.concatenate([jnp.zeros((nx,), dtype=jnp.float64), -g_grad * v_fluct], axis=0)

    port_sys = PortGenericSystem(base=base, port_operator_fn=port_op)
    return port_sys, dec


def _make_driven_anharmonic_port_generic(
    k_stiff: float = 1.0,
    c_quartic: float = 0.5,
    gamma: float = 1.0,
    t0: float = 1.0,
) -> PortGenericSystem:
    """Closed-bath + external-force driven nonlinear anharmonic Port-GENERIC oscillator.

    State: z = (q, p, s_bath)
    E_0(z) = 0.5 p^2 + 0.5 k q^2 + 0.25 c q^4 + T_0 s_bath
    S_0(z) = s_bath
    Friction channel c(z) = (0, 1, -p / T_0), Gamma = gamma * T_0 -> exact M grad(E) == 0,
    exact B^T grad(E) == 0, and (q, p) obeys exact underdamped Langevin at temperature T_0.
    Port forcing u_ext(t) = lambda(t): applies external force (0, lambda(t), 0) with P_ext = p * lambda(t).
    """
    space = StateSpace.vector(dim=3, slices={"q": slice(0, 1), "p": slice(1, 2), "s": slice(2, 3)})
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: (
            0.5 * (z[1] ** 2)
            + 0.5 * k_stiff * (z[0] ** 2)
            + 0.25 * c_quartic * (z[0] ** 4)
            + t0 * z[2]
        ),
        entropy_fn=lambda z, _p: z[2],
    )
    l_mat = as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    poisson = ExplicitPoissonOperator(matrix_fn=lambda _z, _p: l_mat, is_canonical_jacobi=True)

    g_scale = gamma * t0
    g_sqrt = math.sqrt(g_scale)
    ch = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda z, v, _p, _ge: jnp.asarray([v[1] - (z[1] / t0) * v[2]], dtype=jnp.float64),
        apply_c_adj_fn=lambda z, q, _p, _ge: jnp.stack(
            [jnp.asarray(0.0, dtype=jnp.float64), q[0], -(z[1] / t0) * q[0]]
        ),
        apply_gamma_fn=lambda _z, q, _p: g_scale * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: g_sqrt * dw,
    )
    base = GenericSystem(
        potentials=pots,
        poisson=poisson,
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )
    return PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.stack(
            [
                jnp.asarray(0.0, dtype=jnp.float64),
                as_f64(u),
                jnp.asarray(0.0, dtype=jnp.float64),
            ]
        ),
        port_power_fn=lambda z, u, _p: z[1] * as_f64(u),
        port_entropy_flux_fn=lambda _z, _u, _p: jnp.asarray(0.0, dtype=jnp.float64),
    )


def _sample_anharmonic_equilibrium(
    n_samples: int,
    lam: float,
    *,
    k_stiff: float = 1.0,
    c_quartic: float = 0.5,
    beta: float = 1.0,
    seed: int = 0,
) -> jax.Array:
    """Exact i.i.d. rejection sampling from exp(-beta*(0.5 p^2 + 0.5 k q^2 + 0.25 c q^4 - lam q))."""
    rng = np.random.default_rng(seed)
    mean_q = lam / k_stiff
    std_q = 1.0 / math.sqrt(beta * k_stiff)

    q_acc: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    collected = 0
    while collected < n_samples:
        batch = max(n_samples * 2, 1024)
        q_prop = rng.normal(loc=mean_q, scale=std_q, size=batch)
        u_unif = rng.uniform(0.0, 1.0, size=batch)
        accept_prob = np.exp(-0.25 * beta * c_quartic * (q_prop ** 4))
        kept = q_prop[u_unif <= accept_prob]
        q_acc.append(kept)
        collected += int(kept.size)

    qs = np.concatenate(q_acc)[:n_samples]
    ps = rng.normal(loc=0.0, scale=1.0 / math.sqrt(beta), size=n_samples)
    ss = np.zeros((n_samples,), dtype=np.float64)
    return as_f64(np.stack([qs, ps, ss], axis=1))


# ---------------------------------------------------------------------------
# 1. Exact vs Centered RFD Divergence & Fokker-Planck PDE Audits
# ---------------------------------------------------------------------------


def test_exact_and_rfd_divergences_and_fokker_planck_residual() -> None:
    """Verify exact div(M), exact div(L) with non-zero curl/div, centered O(N) RFD, and FP PDE."""
    # Part A: 2D canonical system with BOTH state-dependent M(z) AND non-divergence-free L(z)!
    # H(x, y) = 0.5 (x^2 + y^2) + 0.25 x^4; S(x, y) = -H(x, y); rho_eq proportional to exp(-H / k_B).
    # L(x, y) = [[0, g(x, y)], [-g(x, y), 0]] with g(x, y) = 1.0 + 0.6 x^2 + 0.4 sin(y)
    #   => div_col(L) = (-dg/dy, +dg/dx) = (-0.4 cos(y), +1.2 x).
    # M(x, y) = diag(m1(x, y), m2(x, y)) with m1 = 1 + 0.5 cos(x) + 0.3 y^2, m2 = 1 + 0.4 sin(y) + 0.2 x^2
    #   => div(M) = (dm1/dx, dm2/dy) = (-0.5 sin(x), 0.4 cos(y)).
    space = StateSpace.vector(dim=2)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * (z[0] ** 2 + z[1] ** 2) + 0.25 * (z[0] ** 4),
        entropy_fn=lambda z, _p: -(0.5 * (z[0] ** 2 + z[1] ** 2) + 0.25 * (z[0] ** 4)),
    )

    def l_fn(z: jax.Array, _p: Any) -> jax.Array:
        g = 1.0 + 0.6 * (z[0] ** 2) + 0.4 * jnp.sin(z[1])
        return jnp.asarray([[0.0, g], [-g, 0.0]], dtype=jnp.float64)

    def m_fn(z: jax.Array, _p: Any) -> jax.Array:
        m1 = 1.0 + 0.5 * jnp.cos(z[0]) + 0.3 * (z[1] ** 2)
        m2 = 1.0 + 0.4 * jnp.sin(z[1]) + 0.2 * (z[0] ** 2)
        return jnp.asarray([[m1, 0.0], [0.0, m2]], dtype=jnp.float64)

    def b_fn(z: jax.Array, _p: Any) -> jax.Array:
        m1 = 1.0 + 0.5 * jnp.cos(z[0]) + 0.3 * (z[1] ** 2)
        m2 = 1.0 + 0.4 * jnp.sin(z[1]) + 0.2 * (z[0] ** 2)
        return jnp.asarray([[jnp.sqrt(m1), 0.0], [0.0, jnp.sqrt(m2)]], dtype=jnp.float64)

    sys = GenericSystem(
        potentials=pots,
        poisson=ExplicitPoissonOperator(l_fn, is_canonical_jacobi=True),
        onsager=ExplicitOnsagerOperator(m_fn, noise_factor_fn=b_fn, noise_dim=2),
        state_space=space,
    )

    z_probe = as_f64([0.7, -1.1])
    div_m_exact = compute_onsager_divergence_exact(sys, z_probe)
    div_l_exact = compute_poisson_divergence_exact(sys, z_probe)
    div_m_true = as_f64([-0.5 * math.sin(0.7), 0.4 * math.cos(-1.1)])
    div_l_true = as_f64([-0.4 * math.cos(-1.1), 1.2 * 0.7])

    assert float(jnp.max(jnp.abs(div_m_exact - div_m_true))) < 1e-15
    assert float(jnp.max(jnp.abs(div_l_exact - div_l_true))) < 1e-15

    # Exact Fokker-Planck residual at rho_eq proportional to exp(S(z) / k_B) = exp(-H(z) / k_B)
    probes = as_f64([[0.7, -1.1], [-0.4, 0.9], [1.3, 0.2], [-1.2, -0.8]])
    fp_ok = audit_fokker_planck_residual(
        sys, probes, k_B=0.75, include_div_m=True, include_div_l=True, tol=1e-13
    )
    fp_ok.raise_if_failed()
    assert fp_ok.max_abs_residual < 1e-14

    # Dropping div(M) OR dropping div(L) must break Fokker-Planck stationarity!
    fp_no_m = audit_fokker_planck_residual(
        sys, probes, k_B=0.75, include_div_m=False, include_div_l=True, tol=1e-12
    )
    assert fp_no_m.passed is False
    assert fp_no_m.max_abs_residual > 0.1

    fp_no_l = audit_fokker_planck_residual(
        sys, probes, k_B=0.75, include_div_m=True, include_div_l=False, tol=1e-12
    )
    assert fp_no_l.passed is False
    assert fp_no_l.max_abs_residual > 0.1

    # Centered 2nd-order RFD verification (both Rademacher and Gaussian probes)
    # 1) On separable diagonal M(x, y) = diag(m1(x), m2(y)), single-sample Rademacher RFD
    #    has zero variance and O(eps^2) bias!
    sys_sep = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            lambda z, _p: jnp.asarray(
                [[1.0 + 0.5 * jnp.cos(z[0]), 0.0], [0.0, 1.0 + 0.4 * jnp.sin(z[1])]],
                dtype=jnp.float64,
            ),
            noise_factor_fn=lambda z, _p: jnp.asarray(
                [
                    [jnp.sqrt(1.0 + 0.5 * jnp.cos(z[0])), 0.0],
                    [0.0, jnp.sqrt(1.0 + 0.4 * jnp.sin(z[1]))],
                ],
                dtype=jnp.float64,
            ),
            noise_dim=2,
        ),
        state_space=space,
    )
    rfd_sep = compute_onsager_divergence_rfd(
        sys_sep, z_probe, jax.random.PRNGKey(7), rfd_eps=1e-5, distribution="rademacher"
    )
    assert float(jnp.max(jnp.abs(rfd_sep - div_m_true))) < 1e-9

    # 2) On coupled M(x, y) and off-diagonal L(x, y), Rademacher and Gaussian RFD converge
    #    in expectation to exact div(M) and div(L) within MC standard error
    keys = jax.random.split(jax.random.PRNGKey(123), 4000)
    rfd_m_rad_samples = jax.jit(
        jax.vmap(
            lambda k: compute_onsager_divergence_rfd(
                sys, z_probe, k, rfd_eps=1e-6, distribution="rademacher"
            )
        )
    )(keys)
    rfd_l_samples = jax.jit(
        jax.vmap(
            lambda k: compute_poisson_divergence_rfd(
                sys, z_probe, k, rfd_eps=1e-6, distribution="rademacher"
            )
        )
    )(keys)
    rfd_m_norm_samples = jax.jit(
        jax.vmap(
            lambda k: compute_onsager_divergence_rfd(
                sys, z_probe, k, rfd_eps=1e-6, distribution="normal"
            )
        )
    )(keys)
    rfd_m_rad_mean = jnp.mean(rfd_m_rad_samples, axis=0)
    rfd_m_rad_se = jnp.std(rfd_m_rad_samples, axis=0, ddof=1) / math.sqrt(4000.0)
    assert float(jnp.max(jnp.abs(rfd_m_rad_mean - div_m_true) / rfd_m_rad_se)) < 3.5

    rfd_l_mean = jnp.mean(rfd_l_samples, axis=0)
    rfd_l_se = jnp.std(rfd_l_samples, axis=0, ddof=1) / math.sqrt(4000.0)
    assert float(jnp.max(jnp.abs(rfd_l_mean - div_l_true) / rfd_l_se)) < 3.5

    rfd_m_mean = jnp.mean(rfd_m_norm_samples, axis=0)
    rfd_m_se = jnp.std(rfd_m_norm_samples, axis=0, ddof=1) / math.sqrt(4000.0)
    assert float(jnp.max(jnp.abs(rfd_m_mean - div_m_true) / rfd_m_se)) < 3.5

    # Part B: Verify FourBracketOnsager total divergence satisfies div(M) . grad(E) + tr(M Hess(E)) == 0
    # (exact continuous-time Ito energy conservation identity!)
    sp_fb = StateSpace.vector(dim=3)
    pots_fb = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * (z[0] ** 2 + 2.0 * z[1] ** 2) + 0.3 * (z[0] ** 4) + jnp.exp(z[2]),
        entropy_fn=lambda z, _p: z[2],
    )
    sys_fb = GenericSystem(
        potentials=pots_fb,
        poisson=ZeroPoissonOperator(),
        onsager=FourBracketOnsager(
            metric_factor_fn=lambda z, _p: (1.0 + 0.2 * z[0] ** 2) * jnp.eye(3, dtype=jnp.float64),
            noise_dim=3,
        ),
        state_space=sp_fb,
    )
    z_fb = as_f64([0.6, -0.5, 0.3])
    div_m_fb = compute_onsager_divergence_exact(sys_fb, z_fb)
    ge_fb = pots_fb.grad_energy(z_fb)
    hess_e_fb = jax.hessian(lambda zz: pots_fb.energy(zz))(z_fb)
    m_fb = sys_fb.onsager.dense(z_fb, grad_e=ge_fb)
    ito_energy_rate = float(jnp.dot(ge_fb, div_m_fb) + jnp.sum(m_fb * hess_e_fb))
    assert abs(ito_energy_rate) < 1e-13

    # Part C: Verify large-N (> 128) fori_loop exact divergence path
    dim_big = 140
    sp_big = StateSpace.vector(dim=dim_big)
    pots_big = ThermodynamicPotentials(
        energy_fn=lambda z, _p: jnp.asarray(0.0, dtype=jnp.float64),
        entropy_fn=lambda z, _p: -0.5 * jnp.sum(z ** 2),
    )
    ch_big = OnsagerChannel.from_functions(
        noise_dim=dim_big,
        apply_c_fn=lambda _z, v, _p, _ge: v,
        apply_c_adj_fn=lambda _z, q, _p, _ge: q,
        apply_gamma_fn=lambda z, q, _p: (1.0 + 0.3 * jnp.sin(z)) * q,
        apply_gamma_sqrt_fn=lambda z, dw, _p: jnp.sqrt(1.0 + 0.3 * jnp.sin(z)) * dw,
    )
    sys_big = GenericSystem(
        potentials=pots_big,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch_big,)),
        state_space=sp_big,
    )
    z_big = jnp.linspace(-1.0, 1.0, dim_big, dtype=jnp.float64)
    div_big = compute_onsager_divergence_exact(sys_big, z_big)
    assert float(jnp.max(jnp.abs(div_big - 0.3 * jnp.cos(z_big)))) < 1e-14


# ---------------------------------------------------------------------------
# 2. Benchmark #11: Multiplicative-Noise Stochastic GENERIC KS Equilibrium Test
# ---------------------------------------------------------------------------


def test_multiplicative_noise_ks_equilibrium_and_ablation() -> None:
    """Benchmark #11: N_ens=20,000 multiplicative-noise KS test (p > 0.05) + ablation (p < 1e-10)."""
    sys_2d, sys_1d = _make_multiplicative_generic_1d_with_bath(t0=1.0)
    exact_cdf = _exact_anharmonic_cdf_fn(k_b_t0=1.0)

    # First certify exact Fokker-Planck PDE residual on the reduced 1D SDE
    probes_1d = as_f64([[-1.2], [-0.4], [0.0], [0.5], [1.3]])
    fp_exact = audit_fokker_planck_residual(
        sys_1d, probes_1d, k_B=1.0, include_div_m=True, tol=1e-13
    )
    fp_exact.raise_if_failed()
    assert fp_exact.max_abs_residual < 1e-14

    fp_dropped = audit_fokker_planck_residual(
        sys_1d, probes_1d, k_B=1.0, include_div_m=False, tol=1e-12
    )
    assert fp_dropped.passed is False
    assert fp_dropped.max_abs_residual > 0.5

    # Run N_ens = 20,000 on the full 2D closed GENERIC system (x, s_bath)
    n_ens = 20_000
    dt = 0.002
    n_steps = 4000  # T = 8.0 (~8 relaxation times)
    ts = jnp.arange(n_steps + 1, dtype=jnp.float64) * dt
    z0 = as_f64([0.0, 0.0])

    # 1) Exact k_B div(M)
    integ_exact = DelongDonevExplicitMidpoint(
        k_B=1.0, drift_mode="exact", include_div_m=True
    )
    ens_exact = integ_exact.integrate_ensemble(
        sys_2d, z0, ts, n_ens=n_ens, seed=202601, return_trajectories=False
    )
    ks_exact = audit_ks_equilibrium(ens_exact.z_final[:, 0], exact_cdf, alpha=0.05)
    ks_exact.raise_if_failed()
    assert ks_exact.p_value > 0.05
    # Verify pathwise energy-orthogonality of channel noise B(z)^T grad(E) == 0 across all 20,000 runs
    assert float(jnp.max(ens_exact.max_noise_energy_leak)) < 1e-14

    # 2) Centered 2nd-order O(N) Delong-Donev RFD k_B div(M) (rfd_samples=1):
    #    (a) Reduced 1D multiplicative-noise SDE (exact O(rfd_eps^2) Rademacher RFD)
    integ_rfd = DelongDonevExplicitMidpoint(
        k_B=1.0,
        drift_mode="rfd",
        rfd_eps=1e-6,
        rfd_distribution="rademacher",
        rfd_samples=1,
        include_div_m=True,
    )
    ens_rfd_1d = integ_rfd.integrate_ensemble(
        sys_1d, as_f64([0.0]), ts, n_ens=n_ens, seed=202602, return_trajectories=False
    )
    ks_rfd_1d = audit_ks_equilibrium(ens_rfd_1d.z_final[:, 0], exact_cdf, alpha=0.05)
    ks_rfd_1d.raise_if_failed()
    assert ks_rfd_1d.p_value > 0.05

    #    (b) Full 2D coupled GENERIC (x, s_bath) with off-diagonal M_xs(x) at dt=0.0015
    ts_rfd_2d = jnp.arange(5001, dtype=jnp.float64) * 0.0015  # T = 7.5 (~7.5 tau_relax)
    ens_rfd_2d = integ_rfd.integrate_ensemble(
        sys_2d, z0, ts_rfd_2d, n_ens=n_ens, seed=202604, return_trajectories=False
    )
    ks_rfd_2d = audit_ks_equilibrium(ens_rfd_2d.z_final[:, 0], exact_cdf, alpha=0.05)
    ks_rfd_2d.raise_if_failed()
    assert ks_rfd_2d.p_value > 0.05
    assert float(jnp.max(ens_rfd_2d.max_noise_energy_leak)) < 1e-14

    # 3) Ablation: dropping k_B div(M) MUST fail catastrophically (p < 1e-10)!
    integ_no_div = DelongDonevExplicitMidpoint(
        k_B=1.0, drift_mode="exact", include_div_m=False
    )
    ens_no_div = integ_no_div.integrate_ensemble(
        sys_2d, z0, ts, n_ens=n_ens, seed=202603, return_trajectories=False
    )
    ks_no_div = audit_ks_equilibrium(ens_no_div.z_final[:, 0], exact_cdf, alpha=0.05)
    assert ks_no_div.passed is False
    assert ks_no_div.p_value < 1e-10
    # Mean shifts strongly negative toward the low-mobility region (x < 0)
    assert ks_no_div.sample_mean < -0.25


# ---------------------------------------------------------------------------
# 3. Benchmark #12: Equilibrium S(k) at CFL > 1 + Pathwise Conservation < 1e-14
# ---------------------------------------------------------------------------


def test_equilibrium_cahn_hilliard_1d_structure_factor_cfl_gt_1() -> None:
    """Benchmark #12 (1D Cahn-Hilliard): ALL k within 3-sigma at CFL=5.0, conservation < 1e-14."""
    nx = 32
    length = 2.0 * math.pi
    dx = length / float(nx)
    mobility = 1.0
    a_coeff = 1.0
    chi = 1.0
    kappa = 0.25
    k_b = 1.0

    sys, _dec = _make_dec_fluctuating_cahn_hilliard_1d(
        nx=nx, length=length, mobility=mobility, a_coeff=a_coeff, chi=chi, kappa=kappa
    )

    # Compute exact maximum discrete eigenvalue and choose dt giving diffusive CFL > 1!
    k_hat_max_sq = 4.0 / (dx * dx)
    lambda_max = mobility * k_hat_max_sq * (a_coeff / chi + kappa * k_hat_max_sq)
    # Diffusive stability limit for forward Euler is dt_max = 2 / lambda_max -> CFL = 0.5 * lambda_max * dt
    target_cfl = 5.0
    dt = 2.0 * target_cfl / lambda_max
    cfl_actual = 0.5 * lambda_max * dt
    assert cfl_actual > 1.0

    # Slowest mode decay rate is lambda_1 = mobility * k_hat_1^2 * (a/chi + kappa * k_hat_1^2) ~ 1.25
    # With dt ~ 0.00147, let's check a larger dt (higher CFL!) so equilibration takes ~200 steps!
    # Choose dt = 0.05 -> CFL = 0.5 * lambda_max * 0.05 >> 1 (CFL ~ 170!) and 200 steps => T = 10.0 (> 12 tau_1)!
    dt_large = 0.05
    cfl_large = 0.5 * lambda_max * dt_large
    assert cfl_large > 10.0

    n_steps = 200  # T = 10.0 > 12 * tau_slowest
    ts = jnp.arange(n_steps + 1, dtype=jnp.float64) * dt_large
    z0 = jnp.full((nx,), 1.0, dtype=jnp.float64)  # conserved total mass E0 = 2*pi
    e0_scale = float(length * 1.0)
    n_ens = 4000

    def s_exact_fn(k_eff: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[Any, np.dtype[np.float64]]:
        return k_b / ((a_coeff / chi) + kappa * (k_eff ** 2))

    # Test 1: DelongDonevImplicitMidpoint at CFL >> 1
    integ_imp = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact")
    ens_imp = integ_imp.integrate_ensemble(
        sys, z0, ts, n_ens=n_ens, seed=30301, return_trajectories=False
    )
    sf_imp = static_structure_factor(
        ens_imp.z_final, spacing=dx, s_exact_fn=s_exact_fn, z_threshold=3.0
    )
    sf_imp.raise_if_failed()
    assert sf_imp.all_within_band is True
    assert sf_imp.max_abs_z is not None and sf_imp.max_abs_z < 3.0
    assert sf_imp.chi2_dof == nx // 2  # 16 independent non-zero modes for Nx=32
    assert sf_imp.chi2_pvalue is not None and sf_imp.chi2_pvalue > 0.01
    # Pathwise relative mass/energy & noise orthogonality conservation < 1e-14 across ALL 4000 runs!
    assert float(jnp.max(ens_imp.max_energy_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens_imp.max_casimir_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens_imp.max_noise_energy_leak)) / e0_scale < 1e-14
    assert float(jnp.max(ens_imp.max_newton_residual)) < 1e-12

    # Test 2: StochasticRIS (implicit_midpoint irreversible stages) at the SAME CFL >> 1!
    integ_sris = StochasticRIS(
        k_B=k_b, drift_mode="exact", irreversible_method="implicit_midpoint"
    )
    ens_sris = integ_sris.integrate_ensemble(
        sys, z0, ts, n_ens=n_ens, seed=30302, return_trajectories=False
    )
    sf_sris = static_structure_factor(
        ens_sris.z_final, spacing=dx, s_exact_fn=s_exact_fn, z_threshold=3.0
    )
    sf_sris.raise_if_failed()
    assert sf_sris.max_abs_z is not None and sf_sris.max_abs_z < 3.0
    assert float(jnp.max(ens_sris.max_energy_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens_sris.max_casimir_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens_sris.max_noise_energy_leak)) / e0_scale < 1e-14


def test_equilibrium_diffusion_2d_structure_factor_cfl_gt_1_and_explicit_midpoint() -> None:
    """Benchmark #12 (2D Fluctuating Diffusion): ALL 33 2D modes within 3-sigma at CFL > 1."""
    nx, ny = 8, 8
    dx, dy = 0.5, 0.5
    diffusivity = 1.2
    chi = 0.75
    k_b = 1.0
    sys_2d, _dec = _make_dec_fluctuating_diffusion_2d(
        nx=nx, ny=ny, dx=dx, dy=dy, diffusivity=diffusivity, chi=chi
    )

    # 2D max discrete Laplacian eigenvalue = 4/dx^2 + 4/dy^2 = 32; lambda_max = D * 32 = 38.4
    lambda_max = diffusivity * (4.0 / (dx * dx) + 4.0 / (dy * dy))
    # Choose dt = 0.2 -> diffusive CFL = 0.5 * lambda_max * dt = 3.84 > 1!
    dt = 0.2
    cfl = 0.5 * lambda_max * dt
    assert cfl > 3.0

    # Slowest 2D mode: k_min = 2*pi/(8*0.5) = pi/2, k_hat_min^2 = 16 sin^2(pi/8) ~ 2.34,
    # lambda_min = D * 2.34 ~ 2.81 => T = 4.0 (20 steps) is > 11 relaxation times!
    ts = jnp.arange(26, dtype=jnp.float64) * dt
    z0 = jnp.full((nx * ny,), 0.5, dtype=jnp.float64)
    e0_scale = float(nx * ny * dx * dy * 0.5)
    n_ens = 3000

    integ_imp = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact")
    ens = integ_imp.integrate_ensemble(
        sys_2d, z0, ts, n_ens=n_ens, seed=40401, return_trajectories=False
    )
    fields_2d = ens.z_final.reshape((n_ens, nx, ny))
    sf_2d = static_structure_factor(
        fields_2d,
        spacing=(dx, dy),
        s_exact_fn=lambda k_eff: np.full_like(k_eff, k_b * chi),
        z_threshold=3.0,
    )
    sf_2d.raise_if_failed()
    assert sf_2d.chi2_dof == 33  # (8*8 - 1) real DOF => 3 self-conjugate + 30 pairs = 33 modes
    assert sf_2d.max_abs_z is not None and sf_2d.max_abs_z < 3.0
    assert sf_2d.chi2_pvalue is not None and sf_2d.chi2_pvalue > 0.01
    assert float(jnp.max(ens.max_energy_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens.max_casimir_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens.max_noise_energy_leak)) / e0_scale < 1e-14

    # Cross-check DelongDonevExplicitMidpoint at stable CFL < 0.25 on 2D fluctuating diffusion
    # (N_ens=4000 so per-mode SE is ~1.6% across all 33 independent 2D modes)
    dt_exp = 0.01  # CFL = 0.192 < 1
    ts_exp = jnp.arange(301, dtype=jnp.float64) * dt_exp  # T = 3.0 (~8.5 tau_slowest)
    integ_exp = DelongDonevExplicitMidpoint(k_B=k_b, drift_mode="exact")
    ens_exp = integ_exp.integrate_ensemble(
        sys_2d, z0, ts_exp, n_ens=4000, seed=40402, return_trajectories=False
    )
    sf_exp = static_structure_factor(
        ens_exp.z_final.reshape((4000, nx, ny)),
        spacing=(dx, dy),
        s_exact_fn=lambda k_eff: np.full_like(k_eff, k_b * chi),
        z_threshold=3.0,
    )
    sf_exp.raise_if_failed()
    assert sf_exp.max_abs_z is not None and sf_exp.max_abs_z < 3.0
    assert sf_exp.chi2_pvalue is not None and sf_exp.chi2_pvalue > 0.01
    assert float(jnp.max(ens_exp.max_energy_drift)) / e0_scale < 1e-14
    assert float(jnp.max(ens_exp.max_noise_energy_leak)) / e0_scale < 1e-14


# ---------------------------------------------------------------------------
# 4. Benchmark #13: Non-Equilibrium Giant Thermal Fluctuations (S_neq ~ k^-4)
# ---------------------------------------------------------------------------


def test_nonequilibrium_giant_thermal_fluctuations_k_minus_4() -> None:
    """Benchmark #13: Imposed Port-GENERIC gradient reproduces S_neq(k) ~ k^-4 within 95% CI."""
    nx = 32
    length = 2.0 * math.pi
    dx = length / float(nx)
    nu = 1.0
    diffusivity = 0.25
    rho = 1.0
    temp = 1.0
    chi = 1e-4
    k_b = 1.0
    g_grad = 2.0

    port_sys, _dec = _make_giant_fluctuations_port_generic(
        nx=nx,
        length=length,
        nu=nu,
        diffusivity=diffusivity,
        rho=rho,
        temp=temp,
        chi=chi,
    )

    prefactor_exact = (k_b * temp * (g_grad ** 2)) / (rho * diffusivity * (nu + diffusivity))
    s_eq_bg = k_b * chi

    # Slowest decay rate is D * k_hat_1^2 ~ 0.25 => tau_1 ~ 4.0.
    # Implicit midpoint preserves the EXACT non-equilibrium Lyapunov covariance for ALL dt > 0!
    # dt = 0.25 gives viscous CFL = 0.5 * nu * (4/dx^2) * 0.25 ~ 13.0 >> 1, and 120 steps => T = 30 (~7.5 tau_1).
    dt = 0.25
    n_steps = 120
    ts = jnp.arange(n_steps + 1, dtype=jnp.float64) * dt
    z0 = jnp.zeros((2 * nx,), dtype=jnp.float64)
    n_ens = 3000

    def u_grad(_t: jax.Array) -> jax.Array:
        return as_f64(g_grad)

    integ = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact")
    ens = integ.integrate_ensemble(
        port_sys, z0, ts, n_ens=n_ens, seed=50501, u_ext_fn=u_grad, return_trajectories=False
    )

    # Extract concentration fluctuation field c (second half of state vector)
    c_final = ens.z_final[:, nx:]

    def s_total_exact_fn(
        k_eff: np.ndarray[Any, np.dtype[np.float64]],
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        safe_k = np.where(k_eff > 0.0, k_eff, 1.0)
        return np.where(k_eff > 0.0, s_eq_bg + prefactor_exact / (safe_k ** 4), 0.0)

    sf = static_structure_factor(
        c_final, spacing=dx, s_exact_fn=s_total_exact_fn, z_threshold=3.0
    )
    sf.raise_if_failed()
    assert sf.max_abs_z is not None and sf.max_abs_z < 3.0
    assert sf.chi2_pvalue is not None and sf.chi2_pvalue > 0.01

    # Power-law regression on non-equilibrium excess S_neq(k) = S(k) - S_eq across modes m = 1..12
    # where S_neq(k) >> S_eq (spanning > 4 decades of power!)
    mode_idx = np.arange(1, 13)
    k_eff_fit = sf.k_eff_norm[mode_idx]
    s_neq_fit = sf.s_mean[mode_idx] - s_eq_bg
    s_neq_se = sf.s_se[mode_idx]

    fit = fit_power_law_ci(
        k_eff_fit,
        s_neq_fit,
        s_neq_se,
        expected_exponent=-4.0,
        expected_prefactor=prefactor_exact,
        confidence_level=0.95,
    )
    fit.raise_if_failed()
    assert fit.r_squared > 0.995
    assert fit.exponent_ci[0] <= -4.0 <= fit.exponent_ci[1]
    assert fit.prefactor_ci[0] <= prefactor_exact <= fit.prefactor_ci[1]

    # Pathwise conservation of total concentration (< 1e-14) and total momentum (relative < 1e-14)
    assert float(jnp.max(ens.max_energy_drift)) < 1e-14
    v_scale = max(1.0, float(jnp.mean(dx * jnp.sum(jnp.abs(ens.z_final[:, :nx]), axis=1))))
    assert float(jnp.max(ens.max_casimir_drift)) / v_scale < 1e-14
    assert float(jnp.max(ens.max_noise_energy_leak)) < 1e-14


# ---------------------------------------------------------------------------
# 5. Benchmark #14: Driven Port-GENERIC Jarzynski & Crooks Theorems
# ---------------------------------------------------------------------------


def test_driven_port_generic_jarzynski_and_crooks() -> None:
    """Benchmark #14: Driven nonlinear Port-GENERIC Jarzynski & Crooks within 95% bootstrap CI."""
    k_stiff = 1.0
    c_quartic = 0.5
    gamma = 1.0
    t0 = 1.0
    k_b = 1.0
    beta = 1.0 / (k_b * t0)
    lam_0 = 0.0
    lam_1 = 1.2
    tau = 2.0

    # Exact Delta F = F(lam_1) - F(lam_0) to 15 digits via Gauss-Kronrod quadrature
    z_0, _ = integrate.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q * q + 0.25 * c_quartic * (q ** 4) - lam_0 * q)),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    z_1, _ = integrate.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q * q + 0.25 * c_quartic * (q ** 4) - lam_1 * q)),
        -np.inf,
        np.inf,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    delta_f_exact = -(1.0 / beta) * math.log(z_1 / z_0)

    port_sys = _make_driven_anharmonic_port_generic(
        k_stiff=k_stiff, c_quartic=c_quartic, gamma=gamma, t0=t0
    )

    n_ens = 10_000
    n_steps = 80  # dt = 0.025
    ts = jnp.linspace(0.0, tau, n_steps + 1, dtype=jnp.float64)

    def lam_fwd(t: jax.Array) -> jax.Array:
        return lam_0 + (lam_1 - lam_0) * (t / tau)

    def lam_rev(t: jax.Array) -> jax.Array:
        return lam_1 + (lam_0 - lam_1) * (t / tau)

    z0_fwd = _sample_anharmonic_equilibrium(
        n_ens, lam_0, k_stiff=k_stiff, c_quartic=c_quartic, beta=beta, seed=60601
    )
    z0_rev = _sample_anharmonic_equilibrium(
        n_ens, lam_1, k_stiff=k_stiff, c_quartic=c_quartic, beta=beta, seed=60602
    )

    # Integrate forward & reverse ensembles with StochasticRIS (time-symmetric Strang splitting)
    integ = StochasticRIS(
        k_B=k_b,
        drift_mode="exact",
        irreversible_method="implicit_midpoint",
        reversible_mode="implicit_midpoint",
    )
    ens_fwd = integ.integrate_ensemble(
        port_sys, z0_fwd, ts, n_ens=n_ens, seed=60603, u_ext_fn=lam_fwd, return_trajectories=False
    )
    ens_rev = integ.integrate_ensemble(
        port_sys, z0_rev, ts, n_ens=n_ens, seed=60604, u_ext_fn=lam_rev, return_trajectories=False
    )

    # Inclusive Jarzynski work from Port-GENERIC accumulated mechanical work via exact integration by parts:
    # W_inc = W_port - (lam(tau) * q(tau) - lam(0) * q(0)) == -sum_n q_{n+1/2} * (lam_{n+1} - lam_n)
    w_fwd = ens_fwd.total_work - (lam_1 * ens_fwd.z_final[:, 0] - lam_0 * z0_fwd[:, 0])
    w_rev = ens_rev.total_work - (lam_0 * ens_rev.z_final[:, 0] - lam_1 * z0_rev[:, 0])

    # Cross-check exact summation-by-parts identity on a single full trajectory
    single_traj = integ.integrate(port_sys, z0_fwd[0], ts, u_ext_fn=lam_fwd, seed=60605)
    lam_grid = jax.vmap(lam_fwd)(ts)
    q_mids = 0.5 * (single_traj.zs[:-1, 0] + single_traj.zs[1:, 0])
    w_inc_direct = -float(jnp.sum(q_mids * jnp.diff(lam_grid)))
    w_inc_from_port = float(
        single_traj.total_work - (lam_1 * single_traj.zs[-1, 0] - lam_0 * single_traj.zs[0, 0])
    )
    assert abs(w_inc_direct - w_inc_from_port) < 1e-13
    assert float(single_traj.max_noise_energy_leak) < 1e-14

    # Audit Jarzynski & Crooks with 2000 bootstrap resamples (95% CI)
    jc = audit_jarzynski_crooks(
        w_fwd,
        beta=beta,
        work_reverse=w_rev,
        delta_f_exact=delta_f_exact,
        confidence_level=0.95,
        n_bootstrap=2000,
        seed=42,
        n_bins=25,
    )
    jc.raise_if_failed()
    assert jc.passed is True
    assert jc.jarzynski_forward.contains(delta_f_exact)
    assert jc.jarzynski_reverse is not None and jc.jarzynski_reverse.contains(delta_f_exact)
    assert jc.bar_delta_f is not None and jc.bar_delta_f.contains(delta_f_exact)
    assert jc.crooks_crossing_ci is not None
    assert jc.crooks_crossing_ci[0] <= delta_f_exact <= jc.crooks_crossing_ci[1]
    assert jc.crooks_slope_ci is not None
    assert jc.crooks_slope_ci[0] <= beta <= jc.crooks_slope_ci[1]
    # Verify genuinely out-of-equilibrium driving (strictly positive mean dissipated work!)
    assert jc.mean_work_forward - delta_f_exact > 0.05
    assert jc.mean_work_reverse is not None and jc.mean_work_reverse + delta_f_exact > 0.05


# ---------------------------------------------------------------------------
# 6. API, Reproducibility, k_B=0 Deterministic Limit, GMRES & Precision Guards
# ---------------------------------------------------------------------------


def test_api_reproducibility_deterministic_limit_gmres_and_precision_guards() -> None:
    """Verify PRNG tracking, k_B=0 limit, GMRES parity, PyTree roundtrip, and float64 guards."""
    # PyTree state space roundtrip + all 4 StochasticGENERICIntegrator methods
    tree0 = {"x": as_f64(0.4), "s": as_f64(0.1)}
    space = StateSpace.from_pytree(tree0)
    pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: 0.5 * (z[0] ** 2) + z[1],
        entropy_fn=lambda z, _p: z[1],
    )
    ch = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda z, v, _p, _ge: jnp.asarray([v[0] - z[0] * v[1]], dtype=jnp.float64),
        apply_c_adj_fn=lambda z, q, _p, _ge: jnp.stack([q[0], -z[0] * q[0]]),
        apply_gamma_fn=lambda _z, q, _p: 0.5 * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(0.5) * dw,
    )
    sys = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )
    ts = jnp.linspace(0.0, 0.5, 11, dtype=jnp.float64)

    for method in ("implicit_midpoint", "explicit_midpoint", "euler_maruyama", "sris"):
        integ = StochasticGENERICIntegrator(k_B=0.25, method=method, key=jax.random.PRNGKey(99))
        res_a = integ.integrate(sys, tree0, ts)
        res_b = integ.integrate(sys, tree0, ts)
        res_c = integ.integrate(sys, tree0, ts, seed=100)
        assert isinstance(res_a.final_state_tree, dict)
        assert res_a.final_state_tree["x"].dtype == jnp.float64
        # Exact PRNG bitwise reproducibility
        assert jnp.array_equal(res_a.zs, res_b.zs)
        assert not jnp.array_equal(res_a.zs, res_c.zs)
        assert float(res_a.max_noise_energy_leak) < 1e-14
        # Ledger view builds cleanly
        led = res_a.ledger
        assert led.energy.shape == (10,)

        # Single step & step_with_diagnostics
        z_flat = space.flatten(tree0)
        z_step = integ.step(sys, z_flat, 0.05, seed=7)
        z_step2, diag = integ.step_with_diagnostics(sys, z_flat, 0.05, seed=7)
        assert jnp.allclose(z_step, z_step2, atol=1e-15)
        assert float(diag.noise_energy_leak) < 1e-14

    # Deterministic k_B = 0.0 limit with use_discrete_gradient=True conserves nonlinear E to < 1e-14
    integ_det = DelongDonevImplicitMidpoint(k_B=0.0, use_discrete_gradient=True)
    res_det = integ_det.integrate(sys, tree0, ts, seed=0)
    assert float(res_det.max_energy_drift) < 1e-14
    assert float(jnp.min(res_det.delta_s)) >= -1e-15

    # Matrix-free GMRES vs Dense LU parity on 1D Cahn-Hilliard
    sys_ch, _ = _make_dec_fluctuating_cahn_hilliard_1d(nx=16)
    z0_ch = jnp.sin(jnp.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=jnp.float64))
    ts_ch = jnp.linspace(0.0, 0.2, 5, dtype=jnp.float64)
    res_dense = DelongDonevImplicitMidpoint(k_B=0.5, linear_solver="dense").integrate(
        sys_ch, z0_ch, ts_ch, seed=11
    )
    res_gmres = DelongDonevImplicitMidpoint(k_B=0.5, linear_solver="gmres").integrate(
        sys_ch, z0_ch, ts_ch, seed=11
    )
    assert float(jnp.max(jnp.abs(res_dense.zs - res_gmres.zs))) < 1e-11

    # Strict float64 precision guards
    bad_z = jnp.array([0.4, 0.1], dtype=jnp.float32)
    integ_guard = DelongDonevImplicitMidpoint(k_B=0.5)
    with pytest.raises(PrecisionError):
        integ_guard.step(sys, bad_z, 0.05, seed=0)
    with pytest.raises(PrecisionError):
        apply_channel_noise(sys, as_f64([0.4, 0.1]), jnp.array([1.0], dtype=jnp.float32), k_B=0.5)
    with pytest.raises(PrecisionError):
        static_structure_factor(np.zeros((10, 8), dtype=np.float32))
    with pytest.raises(PrecisionError):
        audit_jarzynski_crooks(np.zeros((20,), dtype=np.float32), beta=1.0)
    with pytest.raises(PrecisionError):
        bootstrap_ci(np.zeros((20,), dtype=np.float32), lambda a: float(np.mean(a)))

    # Missing key & GeneralizedGenericSystem & zero noise_dim rejection
    with pytest.raises(ValueError, match="PRNG key"):
        DelongDonevExplicitMidpoint(k_B=1.0).step(sys, as_f64([0.4, 0.1]), 0.05)

    gen_sys = GeneralizedGenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        dissipation_potential_fn=lambda _z, xi, _p: 0.5 * jnp.sum(xi ** 2),
        state_space=space,
    )
    with pytest.raises(TypeError, match="GeneralizedGenericSystem"):
        integ_guard.step(gen_sys, as_f64([0.4, 0.1]), 0.05, seed=0)

    sys_no_noise = GenericSystem(
        potentials=pots,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda _z, _p: jnp.eye(2, dtype=jnp.float64), noise_dim=0
        ),
        state_space=space,
    )
    with pytest.raises(ValueError, match="noise_dim"):
        integ_guard.step(sys_no_noise, as_f64([0.4, 0.1]), 0.05, seed=0)

    # Helper compute_ito_drift k_B=0 fast-path
    zero_drift = compute_ito_drift(sys, as_f64([0.4, 0.1]), k_B=0.0)
    assert float(jnp.max(jnp.abs(zero_drift))) == 0.0


def test_adversarial_regressions_broken_fdt_s_exact_and_batched_z0() -> None:
    """Regression tests for broken-FDT FP detection, invalid/zero s_exact, and batched z0 guards."""
    # 1. audit_fokker_planck_residual must reject broken FDT (B B^T != M) and zero-noise M != 0
    space1 = StateSpace.vector(dim=1)
    pots1 = ThermodynamicPotentials(
        energy_fn=lambda _z, _p: jnp.asarray(0.0, dtype=jnp.float64),
        entropy_fn=lambda z, _p: -0.5 * (z[0] ** 2) - 0.25 * (z[0] ** 4),
    )

    def m_1d(z: jax.Array, _p: Any) -> jax.Array:
        return jnp.asarray([[1.0 + 0.6 * jnp.tanh(z[0])]], dtype=jnp.float64)

    def b_true(z: jax.Array, _p: Any) -> jax.Array:
        return jnp.asarray([[jnp.sqrt(1.0 + 0.6 * jnp.tanh(z[0]))]], dtype=jnp.float64)

    def b_hot(z: jax.Array, _p: Any) -> jax.Array:
        return 2.0 * b_true(z, _p)  # B B^T = 4 M != M (4x hotter bath!)

    sys_ok = GenericSystem(
        potentials=pots1,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(m_1d, noise_factor_fn=b_true, noise_dim=1),
        state_space=space1,
    )
    sys_hot = GenericSystem(
        potentials=pots1,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(m_1d, noise_factor_fn=b_hot, noise_dim=1),
        state_space=space1,
    )
    sys_zero_b = GenericSystem(
        potentials=pots1,
        poisson=ZeroPoissonOperator(),
        onsager=ExplicitOnsagerOperator(m_1d, noise_factor_fn=None, noise_dim=0),
        state_space=space1,
    )
    probes = as_f64([[-1.1], [-0.3], [0.4], [1.2]])
    fp_ok = audit_fokker_planck_residual(sys_ok, probes, k_B=1.0, tol=1e-13)
    fp_ok.raise_if_failed()
    assert fp_ok.max_abs_residual < 1e-14

    fp_hot = audit_fokker_planck_residual(sys_hot, probes, k_B=1.0, tol=1e-12)
    assert fp_hot.passed is False
    assert fp_hot.max_abs_residual > 1.0

    fp_zero_b = audit_fokker_planck_residual(sys_zero_b, probes, k_B=1.0, tol=1e-12)
    assert fp_zero_b.passed is False
    assert fp_zero_b.max_abs_residual > 0.5

    # 2. static_structure_factor rejects negative s_exact and detects violated zero modes
    rng = np.random.default_rng(7)
    samples = rng.normal(loc=5.0, scale=1.0, size=(200, 8)).astype(np.float64)
    with pytest.raises(ValueError, match="non-negative"):
        static_structure_factor(samples, s_exact=np.full((8,), -1.0, dtype=np.float64))
    with pytest.raises(ValueError, match="non-negative"):
        static_structure_factor(samples, s_exact_fn=lambda k: np.full_like(k, -0.5))

    s_ex_zero = np.ones((8,), dtype=np.float64)
    s_ex_zero[0] = 0.0
    sf_viol = static_structure_factor(
        samples, s_exact=s_ex_zero, exclude_zero_mode=False, z_threshold=3.0
    )
    assert sf_viol.passed is False
    assert sf_viol.all_within_band is False
    assert sf_viol.z_scores is not None and math.isinf(float(sf_viol.z_scores[0]))
    assert sf_viol.chi2_pvalue == 0.0

    # Zero-mean samples satisfy exact zero mode s_exact[0] = 0.0 cleanly
    samples_zero_mean = samples - np.mean(samples, axis=1, keepdims=True)
    sf_zero_ok = static_structure_factor(
        samples_zero_mean, s_exact=s_ex_zero, exclude_zero_mode=False, z_threshold=4.0
    )
    assert sf_zero_ok.z_scores is not None and float(sf_zero_ok.z_scores[0]) == 0.0

    # 3. integrate_ensemble accepts 2D float64 np.ndarray z0 and enforces positive_mask on batches
    pos_space = StateSpace.vector(dim=2, positive_mask=[True, True])
    pos_pots = ThermodynamicPotentials(
        energy_fn=lambda z, _p: z[0] + z[1],
        entropy_fn=lambda z, _p: -0.5 * jnp.sum((z - 1.0) ** 2),
    )
    pos_ch = OnsagerChannel.from_functions(
        noise_dim=1,
        apply_c_fn=lambda _z, v, _p, _ge: jnp.asarray([v[0] - v[1]], dtype=jnp.float64),
        apply_c_adj_fn=lambda _z, q, _p, _ge: jnp.stack([q[0], -q[0]]),
        apply_gamma_fn=lambda _z, q, _p: 0.1 * q,
        apply_gamma_sqrt_fn=lambda _z, dw, _p: math.sqrt(0.1) * dw,
    )
    pos_sys = GenericSystem(
        potentials=pos_pots,
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager((pos_ch,)),
        state_space=pos_space,
    )
    integ = DelongDonevExplicitMidpoint(k_B=1e-4, drift_mode="exact")
    ts_short = jnp.linspace(0.0, 0.05, 6, dtype=jnp.float64)

    z0_np_ok = np.array([[1.2, 0.8], [0.9, 1.1], [1.5, 0.5], [1.0, 1.0]], dtype=np.float64)
    ens_np = integ.integrate_ensemble(pos_sys, z0_np_ok, ts_short, seed=12)
    assert ens_np.n_ens == 4
    assert ens_np.z_final.shape == (4, 2)
    assert ens_np.z_final.dtype == jnp.float64

    with pytest.raises(PrecisionError):
        integ.integrate_ensemble(pos_sys, z0_np_ok.astype(np.float32), ts_short, seed=12)

    z0_bad_jax = jnp.array([[-1.0, 2.0], [1.0, 1.0]], dtype=jnp.float64)
    with pytest.raises(ValueError, match="positivity"):
        integ.integrate_ensemble(pos_sys, z0_bad_jax, ts_short, seed=12)

    z0_bad_np = np.array([[0.0, 2.0], [1.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="positivity"):
        integ.integrate_ensemble(pos_sys, z0_bad_np, ts_short, seed=12)

