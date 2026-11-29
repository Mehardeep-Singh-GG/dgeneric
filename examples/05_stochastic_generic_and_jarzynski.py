"""Example 05: Multiplicative stochastic GENERIC, exact/RFD Ito drift, and Jarzynski/Crooks.

Demonstrates:
  1. Bimodal double-well S(x) = -x^4/4 + x^2/2 with multiplicative Onsager mobility
     M(x) = 1 + 0.8 sin^2(x), verifying KS test against exact Gibbs-Boltzmann equilibrium.
  2. Non-equilibrium Jarzynski equality and Crooks fluctuation theorem on a driven
     Port-GENERIC nonlinear oscillator with `StochasticRIS` and `audit_jarzynski_crooks`.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from scipy import integrate as sp_int

from dgeneric.core import (
    ExplicitOnsagerOperator,
    ExplicitPoissonOperator,
    GenericSystem,
    PortGenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
)
from dgeneric.integrators import DelongDonevImplicitMidpoint, StochasticRIS
from dgeneric.precision import as_f64
from dgeneric.verify.stochastic_audit import audit_jarzynski_crooks, audit_ks_equilibrium


def _sample_eq_1d(
    n_ens: int, lam: float, k_stiff: float, c_quartic: float, beta: float, seed: int
) -> Array:
    rng = np.random.default_rng(seed)
    xs = np.empty((n_ens,), dtype=np.float64)
    q_grid = np.linspace(-6.0, 6.0, 4001, dtype=np.float64)
    log_w = -beta * (0.5 * k_stiff * q_grid**2 + 0.25 * c_quartic * q_grid**4 - lam * q_grid)
    log_w -= np.max(log_w)
    cdf = np.cumsum(np.exp(log_w))
    cdf = np.concatenate([[0.0], cdf / cdf[-1]])
    u = rng.uniform(0.0, 1.0, size=n_ens)
    xs = np.interp(u, cdf, np.concatenate([[-6.0], q_grid]))
    z = np.zeros((n_ens, 3), dtype=np.float64)
    z[:, 0] = xs
    z[:, 1] = rng.normal(0.0, math.sqrt(1.0 / beta), size=n_ens)
    return as_f64(z)


def main() -> None:
    # 1. Multiplicative double-well KS equilibrium test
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
    ts_dw = jnp.linspace(0.0, 4.0, 201, dtype=jnp.float64)
    ens_dw = DelongDonevImplicitMidpoint(k_B=k_b, drift_mode="exact").integrate_ensemble(
        sys_dw, as_f64([0.0]), ts_dw, n_ens=3000, seed=42
    )

    z_norm, _ = sp_int.quad(
        lambda x: math.exp((-0.25 * x**4 + 0.5 * x**2) / k_b), -10.0, 10.0
    )
    xg = np.linspace(-5.0, 5.0, 8001, dtype=np.float64)
    pg = np.exp((-0.25 * xg**4 + 0.5 * xg**2) / k_b) / z_norm
    cg = np.concatenate([[0.0], np.cumsum(0.5 * (pg[:-1] + pg[1:]) * np.diff(xg))])
    cg /= cg[-1]
    ks = audit_ks_equilibrium(ens_dw.z_final[:, 0], lambda v: np.interp(v, xg, cg, left=0.0, right=1.0))
    ks.raise_if_failed()
    print(f"Double-well KS equilibrium: D={ks.ks_stat:.5f}, p={ks.p_value:.4f}")

    # 2. Driven anharmonic Port-GENERIC Jarzynski & Crooks
    k_stiff, c_quartic, gamma, t0 = 1.0, 0.5, 1.0, 1.0
    beta = 1.0 / (1.0 * t0)
    lam_0, lam_1, tau = 0.0, 1.0, 2.0

    z0_int, _ = sp_int.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q**2 + 0.25 * c_quartic * q**4 - lam_0 * q)),
        -np.inf,
        np.inf,
    )
    z1_int, _ = sp_int.quad(
        lambda q: math.exp(-beta * (0.5 * k_stiff * q**2 + 0.25 * c_quartic * q**4 - lam_1 * q)),
        -np.inf,
        np.inf,
    )
    delta_f_exact = -(1.0 / beta) * math.log(z1_int / z0_int)

    base = GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: (
                0.5 * k_stiff * z[0] ** 2
                + 0.25 * c_quartic * z[0] ** 4
                + 0.5 * z[1] ** 2
                + t0 * z[2]
            ),
            entropy_fn=lambda z, _p: z[2],
        ),
        poisson=ExplicitPoissonOperator(
            lambda _z, _p: as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        ),
        onsager=ExplicitOnsagerOperator(
            matrix_fn=lambda z, _p: jnp.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, gamma * t0, -gamma * z[1]],
                    [0.0, -gamma * z[1], gamma * (z[1] ** 2) / t0],
                ],
                dtype=jnp.float64,
            ),
            noise_factor_fn=lambda z, _p: jnp.asarray(
                [[0.0], [math.sqrt(gamma * t0)], [-math.sqrt(gamma / t0) * z[1]]],
                dtype=jnp.float64,
            ),
            noise_dim=1,
        ),
        state_space=StateSpace.vector(3),
    )
    port_sys = PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.asarray(
            [0.0, as_f64(u), 0.0], dtype=jnp.float64
        ),
        port_power_fn=lambda z, u, _p: as_f64(u) * z[1],
        port_entropy_flux_fn=lambda _z, _u, _p: as_f64(0.0),
    )
    n_ens = 2500
    ts = jnp.linspace(0.0, tau, 61, dtype=jnp.float64)
    z0_f = _sample_eq_1d(n_ens, lam_0, k_stiff, c_quartic, beta, seed=101)
    z0_r = _sample_eq_1d(n_ens, lam_1, k_stiff, c_quartic, beta, seed=102)
    integ = StochasticRIS(k_B=1.0, drift_mode="exact")
    ens_f = integ.integrate_ensemble(
        port_sys, z0_f, ts, n_ens=n_ens, seed=103, u_ext_fn=lambda t: lam_0 + (lam_1 - lam_0) * (t / tau)
    )
    ens_r = integ.integrate_ensemble(
        port_sys, z0_r, ts, n_ens=n_ens, seed=104, u_ext_fn=lambda t: lam_1 + (lam_0 - lam_1) * (t / tau)
    )
    w_f = ens_f.total_work - (lam_1 * ens_f.z_final[:, 0] - lam_0 * z0_f[:, 0])
    w_r = ens_r.total_work - (lam_0 * ens_r.z_final[:, 0] - lam_1 * z0_r[:, 0])
    jc = audit_jarzynski_crooks(w_f, beta=beta, work_reverse=w_r, delta_f_exact=delta_f_exact, seed=7)
    jc.raise_if_failed()
    print(
        f"Jarzynski/Crooks: exact dF={delta_f_exact:.5f}, "
        f"JF={jc.jarzynski_forward.estimate:.5f} CI=[{jc.jarzynski_forward.ci_low:.5f}, {jc.jarzynski_forward.ci_high:.5f}], "
        f"Crooks W*={jc.crooks_crossing:.5f}"
    )


if __name__ == "__main__":
    main()
