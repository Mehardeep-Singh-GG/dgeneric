# Architectural Decision Records (ADRs) & Scope Limitations

## Decisions
- **ADR-001 (Strict `float64` Precision on CPU/CUDA):** `dgeneric` enforces `jax_enable_x64=True` at import time and refuses silent `float32` downcasts via `PrecisionError`. Certified runs on Apple Silicon use `jax[cpu]` in `float64` rather than Apple Metal (`float32`-only).
- **ADR-002 (Staggered Cartesian DEC Complex for v1.0):** v1.0 provides exact matrix-free 1D/2D/3D staggered Cartesian DEC complexes (`d1 d0 == 0`, `d2 d1 == 0`) with periodic, reflective, and open-port boundary conditions rather than duplicating `FEniCSx`/`Firedrake` unstructured 3D meshing.
- **ADR-003 (Honest Jacobi Identity Labeling):** Operators passing `L^T == -L` and `L grad_S == 0` are checked explicitly for the Jacobi identity; brackets that preserve degeneracy via projection without satisfying Jacobi are explicitly typed/flagged `is_canonical_jacobi = False` (`QuasiPoisson`).
- **ADR-004 (MIT License):** Permissive OSI MIT license compatible with JCP, CPC, SciPost Physics Codebases, and JOSS.

## Explicit v1.0 Limitations (Honesty Ledger)
1. **Unstructured Curved/Adaptive 3D Meshes:** Not supported in v1.0 (`dec/` uses uniform staggered Cartesian dual grids).
2. **Supersonic Shocks / Discontinuous Weak Solutions:** Smooth/entropy-stable continuum regimes only; shock-capturing Riemann limiters preserving discrete entropy inequalities on unstructured meshes are out of v1.0 scope.
3. **Long-Horizon Chaotic Trajectory Gradients:** IFT `custom_vjp` and checkpointed scan adjoints yield exact gradients for deterministic/damped horizons, but chaotic Lyapunov divergence still causes gradient norm explosion over arbitrarily long horizons (a mathematical property of chaotic ODEs, not a bug).
4. **Open Chemical Networks:** Networks violating Wegscheider–Lewis detailed balance are rejected as closed `GenericSystem`s and must be explicitly modeled via external chemostat `PortGenericSystem` ports.
