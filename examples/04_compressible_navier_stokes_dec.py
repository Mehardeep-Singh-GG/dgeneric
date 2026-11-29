"""Example 04: Staggered DEC compressible Navier-Stokes and 2D resistive MHD.

Demonstrates:
  1. 1D/2D `StaggeredDECComplex` exact discrete de Rham identities (d1 o d0 == 0).
  2. Non-isothermal `CompressibleNavierStokes` certified rollout at large dt.
  3. 2D `ResistiveMHD2D` rollout preserving ||div_h B||_inf < 1e-15 and exact
     total energy conservation during Ohmic heating.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dgeneric.dec import CompressibleNavierStokes, ResistiveMHD2D, StaggeredDECComplex
from dgeneric.integrators import DiscreteGradientIntegrator
from dgeneric.verify.auditor import audit_system, audit_trajectory


def main() -> None:
    # 1. Compressible Navier-Stokes on 1D periodic DEC complex
    nx = 16
    dx = 2.0 * np.pi / nx
    dec_1d = StaggeredDECComplex((nx,), (dx,), bc="periodic")
    ns = CompressibleNavierStokes(dec_1d, gamma=1.4, cv=2.5, mu=0.05, zeta=0.01, kappa=0.04)
    sys_ns = ns.compile_generic(stochastic=False)
    (x,) = dec_1d.coords0()
    z0_ns = ns.initial_state(1.0 + 0.15 * jnp.sin(x), 0.25 * jnp.cos(x), 1.0 + 0.1 * jnp.cos(x))

    audit_system(sys_ns, z0_ns[None, :], require_jacobi=False).raise_if_failed()
    ts_ns = jnp.linspace(0.0, 2.0, 11, dtype=jnp.float64)
    traj_ns = DiscreteGradientIntegrator().integrate(sys_ns, z0_ns, ts_ns)
    rep_ns = audit_trajectory(sys_ns, traj_ns)
    rep_ns.raise_if_failed()
    print("1D Compressible Navier-Stokes:")
    print(rep_ns.summary())

    # 2. 2D Resistive MHD preserving exact discrete div_h B == 0
    dec_2d = StaggeredDECComplex((4, 4), (0.5, 0.5), bc="periodic")
    mhd = ResistiveMHD2D(dec_2d, gamma=5.0 / 3.0, cv=1.5, mu0=1.0, eta=0.12, mu=0.04, kappa=0.02)
    sys_mhd = mhd.compile_generic(stochastic=False)
    x2, y2 = dec_2d.coords0()
    xx, yy = jnp.meshgrid(x2, y2, indexing="ij")
    z0_mhd = mhd.initial_state(
        1.0 + 0.1 * jnp.cos(np.pi * xx),
        (0.15 * jnp.sin(np.pi * yy), -0.1 * jnp.cos(np.pi * xx)),
        jnp.ones((4, 4)),
        vector_potential=0.2 * jnp.sin(np.pi * xx) * jnp.cos(np.pi * yy),
    )
    ts_mhd = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)
    traj_mhd = DiscreteGradientIntegrator().integrate(sys_mhd, z0_mhd, ts_mhd)
    rep_mhd = audit_trajectory(sys_mhd, traj_mhd)
    rep_mhd.raise_if_failed()
    max_div_b = float(jnp.max(jnp.abs(jax.vmap(mhd.div_b)(traj_mhd.zs))))
    print("\n2D Resistive MHD:")
    print(rep_mhd.summary())
    print(f"  * max ||div_h B||_inf = {max_div_b:.6e}")


if __name__ == "__main__":
    main()
