# `dGENERIC` Explicit Scope & Limitations

`dGENERIC` prioritizes **maximum mathematical rigor and scientific honesty** over broad unverified claims. Accordingly, v0.1 / v1.0 explicitly documents what is **not** solved or guaranteed:

1. **Precision Requirement (`float64` Only):** All certified conservation and Fluctuation–Dissipation guarantees require `float64` (`jax_enable_x64=True`). `dgeneric` raises `PrecisionError` if arrays silently downgrade to `float32` (including Apple Metal `jax-metal` backends).
2. **Spatial Geometry (Cartesian Staggered DEC):** The built-in Discrete Exterior Calculus (`dgeneric.dec`) targets 1D, 2D, and 3D uniform staggered Cartesian grids with periodic, reflective, and open-port boundaries. Arbitrary unstructured 3D curved tetrahedral meshes are outside v1.0 scope.
3. **Shock-Capturing Compressible Flows:** Continuum thermo-fluid modules target smooth / moderately viscous compressible and viscoelastic regimes; supersonic discontinuous shock-capturing limiters are outside v1.0 scope.
4. **Quasi-Poisson vs. Exact Poisson Brackets:** Projected skew operators enforcing $L\nabla S \equiv 0$ do not automatically satisfy the Jacobi identity; `ThermodynamicAuditor` explicitly checks and reports Jacobi residuals (`is_canonical_jacobi`).
5. **Closed vs. Chemostatted Chemistry:** Closed `ReactionNetwork` compilation requires Wegscheider–Lewis detailed balance. Driven open reactions must be declared explicitly as external `PortGenericSystem` ports.
6. **Chaotic Adjoints:** Custom Implicit Function Theorem (`jax.custom_vjp`) provides exact step-level sensitivity gradients, but trajectories exhibiting positive Lyapunov exponents over long horizons still exhibit exponential gradient sensitivity.
