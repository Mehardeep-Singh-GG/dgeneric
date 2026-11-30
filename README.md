# `dGENERIC`

**Differentiable, Thermodynamically and Geometrically Certified Port-GENERIC, Discrete Exterior Calculus, Chemical Kinetics, and Fluctuating Hydrodynamics in Python / JAX.**

[![CI](https://github.com/Mehardeep-Singh-GG/dgeneric/actions/workflows/ci.yml/badge.svg)](https://github.com/Mehardeep-Singh-GG/dgeneric/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Precision float64](https://img.shields.io/badge/precision-IEEE--754%20float64-green.svg)](src/dgeneric/precision.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational.svg)](LICENSE)

`dGENERIC` is a strictly IEEE-754 `float64` Equinox/JAX library for forward simulation, $O(1)$-memory implicit adjoint sensitivity, discrete-FDT stochastic sampling, and Mori–Zwanzig parameter identification with Fisher Information identifiability diagnostics. Rather than approximating physics through soft penalty losses, `dGENERIC` enforces thermodynamic, geometric, and topological invariants **by algebraic and geometric construction**.

---

## Core Mathematical Principle

Closed, generalized, open, and fluctuating systems in `dGENERIC` share a single certified operator intermediate representation (IR):

$$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z) + G_{\text{port}}(z, u_{\text{ext}}) \quad \Big(+ k_B \nabla \cdot M(z) + k_B \nabla \cdot L(z) + \sqrt{2 k_B}\,B(z)\,\dot{W}\Big)$$

- **First & Second Laws by Construction:** Skew-symmetric Poisson operators ($L = -L^\top$, $L\nabla S \equiv 0$) and symmetric PSD Onsager operators ($M = B B^\top \succeq 0$, $M\nabla E \equiv 0$) are built via Morrison–Updike Kulkarni–Nomizu 4-brackets (`FourBracketOnsager`) and matrix-free local flux channels (`ChannelSumOnsager`), guaranteeing $\Delta E = 0$ (or exact port balance $\Delta E = \Delta t\,\bar{P}_{\text{ext}}$) and $\Delta S_n \ge 0$ ($\Sigma_{\text{int}} \ge 0$) to machine precision ($< 10^{-13}$).
- **Nonlinear Convex Dissipation (`GeneralizedGenericSystem`):** Supports Mielke $\cosh$ dual dissipation potentials $\Psi^*(z, \xi)$ for finite-affinity mass-action kinetics and Butler–Volmer electrochemistry, with automated Wegscheider–Lewis detailed-balance checks.
- **Matrix-Free Staggered DEC (`dgeneric.dec`):** Separates metric-free topological coboundaries ($d_1 d_0 \equiv 0$, $d_2 d_1 \equiv 0$) from diagonal metric Hodge stars ($\star_k$) and exact summation-by-parts adjoints on 1D/2D/3D periodic, reflective, and open grids.
- **Discrete-FDT Stochastic Integrators (`DelongDonevImplicitMidpoint`, `DelongDonevExplicitMidpoint`, `StochasticRIS`):** Exact AD and $O(\varepsilon^2)$ centered RFD Itô drifts ($k_B \nabla\cdot M + k_B \nabla\cdot L$) paired with pathwise energy-orthogonal noise $B(z)\,\mathrm{d}W_t$.
- **Mori–Zwanzig Inference & FIM Identifiability (`dgeneric.inference`):** `StructuredGenericModel` guarantees strictly concave entropy ($\nabla^2 S_\theta \prec 0$) via Input-Convex Neural Networks + quadratic/log-barrier terms, trained via `optax` through `@jax.custom_vjp` Implicit Function Theorem (IFT) adjoints and audited via exact Gauss–Newton Fisher Information SVD (`fisher_information_svd`).

---

## Installation

### From GitHub (`pip` or `uv`)

```bash
pip install "git+https://github.com/Mehardeep-Singh-GG/dgeneric.git"
```

### Development Setup (Reproducible `uv` Lockfile)

```bash
git clone https://github.com/Mehardeep-Singh-GG/dgeneric.git
cd dgeneric
uv sync --dev
```

> **Precision Note (ADR-001):** Importing `dgeneric` enables `jax_enable_x64=True` and rejects any `float32`/`bfloat16`/`float16` silent downcasts via `PrecisionError`. Certified Apple Silicon runs execute on `jax[cpu]` in `float64` rather than `float32`-only `jax-metal`.

---

## Quick Start

```python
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

inv_inertia = as_f64([1.0, 0.5, 0.25])
pots = ThermodynamicPotentials(
    energy_fn=lambda m, _p: 0.5 * jnp.sum(inv_inertia * m * m),
    entropy_fn=lambda m, _p: 0.5 * jnp.dot(m, m),
)
system = GenericSystem(
    potentials=pots,
    poisson=LiePoissonOperator.so3(),
    onsager=FourBracketOnsager(
        metric_factor_fn=lambda _m, _p: as_f64([[0.3, 0.1], [-0.1, 0.25], [0.15, -0.2]]),
        noise_dim=2,
    ),
    state_space=StateSpace.vector(3),
)

m0 = as_f64([1.2, -0.7, 0.9])
audit_system(system, m0[None, :]).raise_if_failed()

traj = DiscreteGradientIntegrator(dg=GonzalezDiscreteGradient()).integrate(
    system, m0, jnp.linspace(0.0, 10.0, 41, dtype=jnp.float64)
)
audit_trajectory(system, traj).raise_if_failed()
```

---

## Verified Quantitative Highlights

All 15 benchmarks from [`docs/context/MATH_SPEC.md`](docs/context/MATH_SPEC.md) are backed by SHA-256-signed JSON certificates in [`benchmarks/results/`](benchmarks/results/):

| Domain | Headline Verified Result (Strict `float64`) |
| :--- | :--- |
| **Discrete Gradients & $M_4$ Degeneracy** | $\max\|\bar{\nabla}F^\top \Delta z - \Delta F\| = 2.34 \times 10^{-15}$, $\|M g_E\|_\infty = 5.28 \times 10^{-21}$, $SO(3)$ Jacobi $= 0.0$ |
| **Large-$\Delta t$ Conservation vs. Baselines** | Closed $SO(3)$ at $\Delta t = 1.0$: $\|\Delta E\|/\|E_0\| = 8.15 \times 10^{-16}$ (`RK4` at $\Delta t = 0.5$: $2.20 \times 10^{-3}$; `RK45`: $6.55 \times 10^{-2}$) |
| **IFT Adjoints & Matrix-Free GMRES** | `DiscreteGradient` grad err $= 4.62 \times 10^{-12}$, `PositivityLog` $= 4.17 \times 10^{-12}$, `lineax` GMRES ($N=260$) $= 0.0$ |
| **Chemistry & 2D Electrochemistry** | 10-decade `RegularSolutionThermo` RHS $= 5.11 \times 10^{-16}$; 2D PNP + Butler–Volmer Gauss $= 7.99 \times 10^{-15}$ |
| **DEC Fluids & 2D Resistive MHD** | 3D $\|d_1 d_0\|_\infty = 8.88 \times 10^{-16}$; 2D Euler $O(h^{1.964})$, Poiseuille $O(h^{2.000})$; MHD $\|\nabla_h \cdot \mathbf{B}\|_\infty = 2.78 \times 10^{-16}$ |
| **Discrete-FDT & Fluctuation Theorems** | Double-well KS $p = 0.9914$ (no-$\nabla\cdot M$: $1.99 \times 10^{-19}$); giant fluctuations $k^{-4.0030}$; Jarzynski & Crooks within 95% CI |
| **Mori–Zwanzig & $10\times$ OOD Rollout** | Parameter recovery $\le 0.41\%$ ($\le 2.58\,\sigma_{\mathrm{CRB}}$); $10\times$ OOD $\|\Delta E\|/\|E_0\| = 1.01 \times 10^{-15}$ (Neural ODE: $7.63 \times 10^{-1}$) |

<p align="center">
  <img src="benchmarks/figures/fig1_conservation_and_baselines.png" alt="Conservation and DEC spatial convergence" width="90%" />
</p>
<p align="center">
  <img src="benchmarks/figures/fig2_stochastic_fdt_and_fluctuations.png" alt="Stochastic FDT, high-CFL structure factors, giant fluctuations, and Crooks theorem" width="90%" />
</p>
<p align="center">
  <img src="benchmarks/figures/fig3_mori_zwanzig_ood_and_fim.png" alt="10x OOD Mori-Zwanzig conservation and FIM singular value spectrum" width="90%" />
</p>

---

## Package Architecture

| Module | Responsibilities |
| :--- | :--- |
| `dgeneric.precision` | Strict IEEE-754 `float64` runtime guards (`PrecisionError`, `as_f64`, `assert_float64`) |
| `dgeneric.core` | `StateSpace`, `ThermodynamicPotentials`, discrete gradients (`Gonzalez`, `AVF`, `ItohAbe`), `FourBracketOnsager`, `ChannelSumOnsager`, `LiePoissonOperator`, `SkewProjectionPoissonOperator`, `PortGenericSystem`, `compose_systems` |
| `dgeneric.integrators` | `DiscreteGradientIntegrator`, `ReversibleIrreversibleSplitting`, `PositivityLogIntegrator`, `DelongDonevImplicitMidpoint`, `DelongDonevExplicitMidpoint`, `StochasticRIS` |
| `dgeneric.chemistry` | `log_mean`, `IdealMixtureThermo`, `RegularSolutionThermo`, `ReactionNetwork` (Wegscheider–Lewis certified), `ButlerVolmerElectrode` |
| `dgeneric.dec` | `StaggeredDECComplex` (1D/2D/3D), `CompressibleNavierStokes`, `PoiseuilleChannelFlow`, `ViscoelasticFluid`, `CahnHilliardCook`, `ReactiveTransport`, `PNPElectrolyteCell`, `ResistiveMHD2D` |
| `dgeneric.inference` | $O(1)$-memory IFT adjoints (`adjoint.py`), `StructuredGenericModel` & `fit_generic_model` (`mori_zwanzig.py`), `fisher_information_svd` (`identifiability.py`) |
| `dgeneric.verify` | Independent `audit_system`, `audit_trajectory`, `check_jacobi_identity`, `audit_ks_equilibrium`, `static_structure_factor`, `audit_jarzynski_crooks`, SHA-256 `Certificate` persistence |

---

## Runnable Examples

All six curated examples live under [`examples/`](examples/):

- [`examples/01_quick_start.py`](examples/01_quick_start.py) — Certified $SO(3)$ rigid body with `FourBracketOnsager` and `DiscreteGradientIntegrator`.
- [`examples/02_port_generic_and_composition.py`](examples/02_port_generic_and_composition.py) — Open `PortGenericSystem` coupling and exact discrete power/entropy balance.
- [`examples/03_nonlinear_chemistry_and_butler_volmer.py`](examples/03_nonlinear_chemistry_and_butler_volmer.py) — `RegularSolutionThermo`, `ReactionNetwork` + `PositivityLogIntegrator`, and `ButlerVolmerElectrode`.
- [`examples/04_compressible_navier_stokes_dec.py`](examples/04_compressible_navier_stokes_dec.py) — Staggered DEC `CompressibleNavierStokes` and `ResistiveMHD2D` ($\|\nabla_h \cdot \mathbf{B}\|_\infty < 10^{-15}$).
- [`examples/05_stochastic_generic_and_jarzynski.py`](examples/05_stochastic_generic_and_jarzynski.py) — Double-well multiplicative FDT audit and driven Jarzynski/Crooks work theorems.
- [`examples/06_fluctuating_hydrodynamics_and_inference.py`](examples/06_fluctuating_hydrodynamics_and_inference.py) — Non-equilibrium $k^{-4}$ giant fluctuations, Mori–Zwanzig $10\times$ OOD rollout, and FIM identifiability.

---

## Reproducing Paper Artifacts & Running Verification

```bash
# Regenerate figures, tables, and verify all 15 SHA-256 certificates
uv run python benchmarks/reproduce_paper.py --skip-run

# Or re-execute all 15 benchmarks from scratch (e.g., --only 01 03 15 for subsets)
uv run python benchmarks/reproduce_paper.py

# Lint, strict typecheck, and full verification suite
uv run ruff check src tests benchmarks examples
uv run mypy --strict src
uv run pytest
```

See [LIMITATIONS.md](LIMITATIONS.md) for explicit scope boundaries and empirical limits, [docs/context/MATH_SPEC.md](docs/context/MATH_SPEC.md) for mathematical derivations and tolerances, and [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines.

---

## Citation

Machine-readable citation metadata is provided in [CITATION.cff](CITATION.cff). If you use `dGENERIC` in academic work, please cite:

```bibtex
@software{dgeneric2026,
  title   = {{dGENERIC}: Differentiable, Thermodynamically and Geometrically Certified Multiphysics and Fluctuating Hydrodynamics in JAX},
  author  = {{dGENERIC Contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Mehardeep-Singh-GG/dgeneric}
}
```

## License

MIT License — see [LICENSE](LICENSE).
