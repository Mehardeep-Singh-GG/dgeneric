# `dGENERIC`

**Differentiable, Thermodynamically and Geometrically Certified Port-GENERIC, Discrete Exterior Calculus, Chemical Kinetics, and Fluctuating Hydrodynamics in Python / JAX.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Precision float64](https://img.shields.io/badge/precision-IEEE--754%20float64-green.svg)](src/dgeneric/precision.py)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational.svg)](LICENSE)

`dGENERIC` is a strictly IEEE-754 `float64` Equinox/JAX scientific computing library for forward simulation, $O(1)$-memory implicit adjoint sensitivity, discrete-FDT stochastic sampling, and Mori–Zwanzig parameter identification with Fisher Information identifiability diagnostics. Rather than enforcing physical laws through soft penalty losses, `dGENERIC` enforces thermodynamic, geometric, and topological invariants **by algebraic and geometric construction**.

---

## Core Mathematical Principle

Closed, generalized, open, and fluctuating systems in `dGENERIC` share a single certified operator intermediate representation (IR):

$$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z) + G_{\text{port}}(z, u_{\text{ext}}) \quad \Big(+ k_B \nabla \cdot M(z) + k_B \nabla \cdot L(z) + \sqrt{2 k_B}\,B(z)\,\dot{W}\Big)$$

- **First & Second Laws by Construction:** Skew-symmetric Poisson operators ($L = -L^\top$, $L\nabla S \equiv 0$) and symmetric PSD Onsager operators ($M = B B^\top \succeq 0$, $M\nabla E \equiv 0$) are built via Morrison–Updike Kulkarni–Nomizu 4-brackets (`FourBracketOnsager`) and matrix-free local flux channels (`ChannelSumOnsager`), guaranteeing $\Delta E = 0$ (or exact port balance $\Delta E = \Delta t \bar{P}_{\text{ext}}$) and $\Delta S_n \ge 0$ ($\Sigma_{\text{int}} \ge 0$) to machine precision ($< 10^{-13}$).
- **Nonlinear Convex Dissipation (`GeneralizedGenericSystem`):** Supports Mielke $\cosh$ dual dissipation potentials $\Psi^*(z, \xi)$ for finite-affinity mass-action kinetics and Butler–Volmer electrochemistry.
- **Matrix-Free Staggered DEC (`dgeneric.dec`):** Separates metric-free topological coboundaries ($d_1 d_0 \equiv 0$, $d_2 d_1 \equiv 0$) from diagonal metric Hodge stars ($\star_k$) and exact summation-by-parts adjoints on 1D/2D/3D periodic, reflective, and open grids.
- **Discrete-FDT Stochastic Integrators (`DelongDonevImplicitMidpoint`, `DelongDonevExplicitMidpoint`, `StochasticRIS`):** Exact AD and $O(\varepsilon^2)$ centered RFD Itô drifts ($k_B \nabla\cdot M + k_B \nabla\cdot L$) paired with pathwise energy-orthogonal noise $B(z)\,\mathrm{d}W_t$.
- **Mori–Zwanzig Inference & FIM Identifiability (`dgeneric.inference`):** `StructuredGenericModel` guarantees strictly concave entropy ($\nabla^2 S_\theta \prec 0$) via Input-Convex Neural Networks + quadratic/log-barrier terms, trained via `optax` through `@jax.custom_vjp` Implicit Function Theorem (IFT) adjoints and audited via exact Gauss–Newton Fisher Information SVD (`fisher_information_svd`).

---

## Installation

`dGENERIC` uses [`uv`](https://docs.astral.sh/uv/) for deterministic Python $\ge 3.11$ + `float64` JAX environments:

```bash
uv sync --dev
```

Or install into a clean virtual environment:

```bash
uv venv /tmp/dgeneric-env
uv pip install --python /tmp/dgeneric-env/bin/python -e ".[dev]"
```

> **Precision Note (ADR-001):** Importing `dgeneric` automatically enables `jax_enable_x64=True` and rejects any `float32`/`bfloat16`/`float16` silent downcasts via `PrecisionError`. Certified Apple Silicon runs use `jax[cpu]` rather than `float32`-only `jax-metal`.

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

## Package Architecture

| Module | Responsibilities |
| :--- | :--- |
| `dgeneric.precision` | Strict IEEE-754 `float64` runtime guards (`PrecisionError`, `as_f64`, `assert_float64`) |
| `dgeneric.core` | `StateSpace`, `ThermodynamicPotentials`, discrete gradients (Gonzalez, AVF, Itoh–Abe), `FourBracketOnsager`, `ChannelSumOnsager`, `LiePoissonOperator`, `SkewProjectionPoissonOperator`, `PortGenericSystem`, `compose_systems` |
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

Run any example via:

```bash
uv run python examples/01_quick_start.py
```

---

## Reproducible Benchmarks & Paper Artifacts

All 15 quantitative verification benchmarks from [`docs/context/MATH_SPEC.md`](docs/context/MATH_SPEC.md) execute deterministically, emit SHA-256-signed JSON certificates into `benchmarks/results/`, regenerate publication figures in `benchmarks/figures/`, and auto-generate [`paper/generated_tables.tex`](paper/generated_tables.tex) for [`paper/manuscript.tex`](paper/manuscript.tex):

```bash
uv run python benchmarks/reproduce_paper.py
```

To run individual benchmarks (e.g., `01`, `03`, `15`):

```bash
uv run python benchmarks/run_all.py --only 01 03 15
```

---

## Quality & Verification Gates

```bash
uv run ruff check src tests benchmarks examples
uv run mypy --strict src
uv run pytest
```

See [LIMITATIONS.md](LIMITATIONS.md) for explicit scope boundaries and empirical limits, and [docs/context/MATH_SPEC.md](docs/context/MATH_SPEC.md) for mathematical derivations and exit tolerances.

## License

MIT License — see [LICENSE](LICENSE).
