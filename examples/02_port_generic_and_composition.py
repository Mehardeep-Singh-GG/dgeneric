"""Example 02: Open Port-GENERIC thermodynamics and certified system composition.

Demonstrates:
  1. Two dissipative thermal-mechanical subsystems coupled via `PortCoupling` and
     `compose_systems` into an open `PortGenericSystem`.
  2. External mechanical force and heat flux ports with exact discrete First-Law
     power balance (Delta E = dt * P_ext) and Second-Law internal entropy production
     (Sigma_int >= 0).
  3. Verification with `audit_system` and `audit_trajectory`.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jaxtyping import Array

from dgeneric.core import (
    ChannelSumOnsager,
    ExplicitPoissonOperator,
    GenericSystem,
    OnsagerChannel,
    PortCoupling,
    PortGenericSystem,
    StateSpace,
    ThermodynamicPotentials,
    ZeroPoissonOperator,
    compose_systems,
)
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.precision import as_f64
from dgeneric.verify.auditor import audit_system, audit_trajectory


def _make_damped_oscillator(stiffness: float = 1.5, gamma: float = 0.3) -> PortGenericSystem:
    space = StateSpace.vector(3, slices={"q": slice(0, 1), "p": slice(1, 2), "s": slice(2, 3)})

    def e_fn(z: Array, _p: Any) -> Array:
        return 0.5 * z[1] ** 2 + 0.5 * stiffness * z[0] ** 2 + jnp.exp(z[2])

    def s_fn(z: Array, _p: Any) -> Array:
        return z[2]

    l_mat = as_f64([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ch = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda z, v, _p, ge: jnp.asarray(
            [v[1] - (z[1] / jnp.exp(z[2])) * v[2]], dtype=jnp.float64
        ),
        apply_c_adj_fn=lambda z, q, _p, ge: jnp.asarray(
            [0.0, q[0], -(z[1] / jnp.exp(z[2])) * q[0]], dtype=jnp.float64
        ),
        apply_gamma_fn=lambda _z, q, _p: gamma * q,
    )
    base = GenericSystem(
        potentials=ThermodynamicPotentials(e_fn, s_fn),
        poisson=ExplicitPoissonOperator(lambda _z, _p: l_mat, is_canonical_jacobi=True),
        onsager=ChannelSumOnsager((ch,)),
        state_space=space,
    )
    return PortGenericSystem(
        base=base,
        port_operator_fn=lambda _z, u, _p, _ge, _gs: jnp.asarray(
            [0.0, u["force"], u["heat_entropy"]], dtype=jnp.float64
        ),
        port_power_fn=lambda z, u, _p: z[1] * u["force"] + jnp.exp(z[2]) * u["heat_entropy"],
        port_entropy_flux_fn=lambda _z, u, _p: u["heat_entropy"],
    )


def _make_thermal_bath(cv_bath: float = 2.0) -> GenericSystem:
    return GenericSystem(
        potentials=ThermodynamicPotentials(
            energy_fn=lambda z, _p: z[0],
            entropy_fn=lambda z, _p: cv_bath * jnp.log(z[0]),
        ),
        poisson=ZeroPoissonOperator(),
        onsager=ChannelSumOnsager(()),
        state_space=StateSpace.vector(1, positive_mask=[True]),
    )


def main() -> None:
    osc = _make_damped_oscillator()
    bath = _make_thermal_bath()

    # Energy-conserving thermal conduction between oscillator thermal coordinate s and bath u_b
    kappa_ex = 0.4
    ex_ch = OnsagerChannel.from_functions(
        noise_dim=0,
        apply_c_fn=lambda _z, v, _p, ge: jnp.asarray(
            [v[3] / ge[3] - v[2] / ge[2]], dtype=jnp.float64
        ),
        apply_c_adj_fn=lambda _z, q, _p, ge: jnp.asarray(
            [0.0, 0.0, -q[0] / ge[2], q[0] / ge[3]], dtype=jnp.float64
        ),
        apply_gamma_fn=lambda z, q, _p: (kappa_ex * jnp.exp(z[2]) * (z[3] / 2.0)) * q,
    )
    coupled = compose_systems(
        [osc, bath],
        [PortCoupling(sys_a_idx=0, sys_b_idx=1, exchange_channel=ex_ch)],
    )

    z0 = as_f64([0.8, -0.5, 0.2, 2.4])
    u0 = {"sys_0": {"force": as_f64(0.3), "heat_entropy": as_f64(0.05)}}
    audit_system(coupled, z0[None, :], u_ext=u0).raise_if_failed()

    def u_ext_fn(t: Array) -> dict[str, dict[str, Array]]:
        return {"sys_0": {"force": 0.35 * jnp.cos(1.2 * t), "heat_entropy": as_f64(0.05)}}

    ts = jnp.linspace(0.0, 4.0, 21, dtype=jnp.float64)
    traj = DiscreteGradientIntegrator().integrate(coupled, z0, ts, u_ext_fn=u_ext_fn)
    rep = audit_trajectory(coupled, traj)
    rep.raise_if_failed()
    print(rep.summary())


if __name__ == "__main__":
    main()
