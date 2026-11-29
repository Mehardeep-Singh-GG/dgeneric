# `dGENERIC` Live Project Status

## Phase Tracker
| Phase | Scope | Owner | Verifier | Status | Main SHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Phase 0 | Git, `uv` Python 3.12, `float64` guard, CI, context files | `coordinator` | `coordinator` | `done` (4/4 pytest, ruff, mypy strict) | `initial-main` |
| Phase 1 | Core IR (`state`, `potentials`, `discrete_grad`, `operators`, `system`, `compose`) + `auditor` | `math-core` | `redteam-verifier` | `in_progress (Wave 1)` | `—` |
| Phase 2 | `DiscreteGradientIntegrator`, `RIS`, `PositivityLog`, IFT `custom_vjp` | `integrators-ad` | `redteam-verifier` | `blocked on Phase 1` | `—` |
| Phase 3 | `logmean`, `thermodynamics`, `kinetics`, `electrochem` | `chem-kinetics` | `redteam-verifier` | `in_progress (Wave 1 Part A)` | `—` |
| Phase 4 | Staggered 1D/2D/3D DEC + `fluids`, `reactive_transport`, `electrolyte`, `mhd` | `dec-physics` | `redteam-verifier` | `in_progress (Wave 1 Part A)` | `—` |
| Phase 5 | Stochastic GENERIC ($k_B \nabla\cdot M$, RFD, Delong–Donev, SRIS) + FDT audits | `stochastic-fdt` | `redteam-verifier` | `blocked on Phase 2` | `—` |
| Phase 6 | Mori–Zwanzig constrained inference + FIM identifiability | `infra-infer-docs` | `redteam-verifier` | `blocked on Phases 3–5` | `—` |
| Phase 7 | Reproducible benchmarks, clean-room referee install, JCP manuscript | `infra-infer-docs` | `redteam-verifier` | `blocked on Phase 6` | `—` |

## Active Swarm Roster
- `coordinator`: `gemini-4-neon-xhigh`
- `liaison`: `gemini-4-hydrogen-xhigh` (user Q&A & status updates; non-disturbing)
- `math-core`: `gemini-4-carbon-high` (`workspace:"share"`)
- `chem-kinetics`: `gemini-4-hydrogen-xhigh` (`workspace:"share"`)
- `dec-physics`: `gemini-4-neon-xhigh` (`workspace:"share"`)
- `redteam-verifier`: `gemini-4-neon-xhigh` (`workspace:"share"`)
- `monitor`: `gemini-4-neon-xhigh`
