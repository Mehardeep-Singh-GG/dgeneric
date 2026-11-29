"""Example 01: Quick start with a certified closed GENERIC rigid-body system.

Demonstrates:
  1. Strict IEEE-754 float64 state space and thermodynamic potentials.
  2. Exact Lie-Poisson SO(3) bracket + Morrison-Updike FourBracketOnsager M_4.
  3. Independent system audit (`audit_system`) including Jacobi identity.
  4. Structure-preserving DiscreteGradientIntegrator rollout and `audit_trajectory`
     confirming machine-precision energy conservation and non-negative entropy production.
"""

from __future__ import annotations

import jax.numpy as jnp

from dgeneric.core import (
    FourBracketOnsager,
    GenericSystem,
    GonzalezDiscreteGradient,
    LiePoissonOperator,
    StateSpace,
    ThermodynamicPotentials,
)
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_system, audit_trajectory


def main() -> None:
    inv_inertia = as_f64([1.0, 0.5, 0.25])
    potentials = ThermodynamicPotentials(
        energy_fn=lambda m, _p: 0.5 * jnp.sum(inv_inertia * m * m),
        entropy_fn=lambda m, _p: 0.5 * jnp.dot(m, m),
    )

    poisson = LiePoissonOperator.so3()
    onsager = FourBracketOnsager(
        metric_factor_fn=lambda _m, _p: as_f64([[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]]),
        noise_dim=2,
    )
    system = GenericSystem(
        potentials=potentials,
        poisson=poisson,
        onsager=onsager,
        state_space=StateSpace.vector(3),
    )

    m0 = as_f64([1.2, -0.7, 0.9])
    sys_report = audit_system(system, m0[None, :])
    sys_report.raise_if_failed()
    print(sys_report.summary())

    integrator = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient())
    ts = jnp.linspace(0.0, 10.0, 41, dtype=jnp.float64)
    traj = integrator.integrate(system, m0, ts)

    traj_report = audit_trajectory(system, traj)
    traj_report.raise_if_failed()
    print("\n" + traj_report.summary())


if __name__ == "__main__":
    main()
