# `dGENERIC`

**Differentiable, Thermodynamically and Geometrically Certified Port-GENERIC, Discrete Exterior Calculus, Chemical Kinetics, and Fluctuating Hydrodynamics in Python / JAX.**

> **Status:** Active Phase 0 Bootstrap — see [CONTEXT.md](CONTEXT.md) and [docs/context/STATUS.md](docs/context/STATUS.md).

## Core Mathematical Principle

Every closed physical or chemical system in `dGENERIC` evolves under the two-generator GENERIC structure:

$$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z) \quad \Big(+ k_B \nabla \cdot M(z) + k_B \nabla \cdot L(z) + \sqrt{2 k_B}\,B(z)\,\dot{W}\Big)$$

with skew-symmetric $L = -L^\top$, symmetric positive-semidefinite Onsager matrix $M = B B^\top \succeq 0$, and **exact algebraic degeneracy** ($L\nabla S \equiv 0$, $M\nabla E \equiv 0$) enforced by construction—not penalty terms—via Morrison–Updike metriplectic 4-brackets and matrix-free local channel-sum operators.

See [LIMITATIONS.md](LIMITATIONS.md) for explicit scope boundaries and [docs/context/MATH_SPEC.md](docs/context/MATH_SPEC.md) for full derivations and verification tolerances.
