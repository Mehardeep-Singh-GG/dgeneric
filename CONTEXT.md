# dGENERIC Context Anchor (Compaction-Proof Entry Point)

**One-liner:** Differentiable, thermodynamically & geometrically certified Port-GENERIC, Discrete Exterior Calculus (DEC), nonlinear chemical kinetics, and discrete-FDT fluctuating hydrodynamics in Python/JAX (`float64` strictly enforced).

## Active State
- **Current Phase:** `dGENERIC v0.1.0` Complete (Phases 0–7 `verified & merged` on `main`; 359/359 pytest, 15/15 SHA-256 benchmark certificates, clean-room referee install, & JCP manuscript ready)
- **Live Tracker:** Always read [docs/context/STATUS.md](docs/context/STATUS.md) after any context compaction.

## The Five Non-Negotiable Laws
1. **Maximum Rigor:** 1st Law ($\Delta E = 0$ / port balance), 2nd Law ($\Delta S_n \ge 0$), Casimirs, Onsager symmetry/PSD, Jacobi identity, positivity ($c_i,\rho > 0$), and discrete FDT hold **by algebraic construction**—never penalty losses or clipping.
2. **Maximum Integrity:** `redteam-verifier` independently derives ground truth & adversarial tests without copying solver internals.
3. **Maximum Honesty:** Report exact Newton residuals, tolerances, seeds, $N_{\text{ens}}$, confidence intervals, and scope limits in `LIMITATIONS.md`.
4. **No Hoaxes:** Zero cherry-picked seeds, zero silent `float32`, zero rigged baselines.
5. **Zero AI Slop:** No thin wrappers or unverified claims; clean compositional operator IR.

## Compaction Recovery Checklist
1. Read `CONTEXT.md` + `docs/context/STATUS.md`.
2. Read only the relevant section of `docs/context/ARCHITECTURE.md` or `docs/context/MATH_SPEC.md`.
3. Never guess file paths, APIs, or test results—verify with `git status`, `git log --oneline -n 10`, and `uv run pytest`.

## Exclusive Worker File Ownership
| Worker | Owned Paths (DO NOT collide) |
| :--- | :--- |
| `math-core` | `src/dgeneric/core/*`, `tests/unit/test_core_*.py` |
| `integrators-ad` | `src/dgeneric/integrators/{base,discrete_gradient,splitting,positivity}.py`, `src/dgeneric/inference/adjoint.py`, `tests/unit/test_integrators_*.py` |
| `stochastic-fdt` | `src/dgeneric/integrators/stochastic.py`, `src/dgeneric/verify/stochastic_audit.py`, `tests/unit/test_stochastic_*.py` |
| `dec-physics` | `src/dgeneric/dec/*`, `tests/unit/test_dec_*.py` |
| `chem-kinetics` | `src/dgeneric/chemistry/*`, `tests/unit/test_chemistry_*.py` |
| `infra-infer-docs` | `pyproject.toml`, `precision.py`, `.github/`, `src/dgeneric/inference/{mori_zwanzig,identifiability}.py`, `benchmarks/`, `examples/`, `README.md`, `LIMITATIONS.md`, `paper/` |
| `redteam-verifier` | `src/dgeneric/verify/{auditor,certificates}.py`, `tests/{analytical,adversarial,baselines}/*` (NEVER edits solver `src/`) |
| `liaison` | Read-only Q&A + updates `docs/context/STATUS.md` & phase line here when pinged by `@coordinator`; NEVER `@mentions` active build workers |

## Standard Verification Commands
- `uv run pytest`
- `uv run ruff check src tests`
- `uv run mypy --strict src`
