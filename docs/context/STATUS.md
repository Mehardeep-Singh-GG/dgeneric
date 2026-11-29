# `dGENERIC` Live Project Status

## Phase Tracker
| Phase | Scope | Owner | Verifier | Status | Main SHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Phase 0 | Git, `uv` Python 3.12, `float64` guard, CI, context files | `coordinator` | `coordinator` | `done` (4/4 pytest, ruff, mypy strict) | `192ff1c`, `5d1b4a2` |
| Phase 1 | Core IR (`state`, `potentials`, `discrete_grad`, `operators`, `system`, `compose`) + `auditor` | `math-core` | `redteam-verifier` | `verified & merged` (`08abd20` + `7d397dd`: Gonzalez/ItohAbe `<1e-15` on steep/log potentials, `eqx.filter_grad` `0.000e+00`, `so3()` Jacobi `0.00e+00`, FourBracket KN `1.47e-16`) | `4518c48` |
| Phase 2 | `DiscreteGradientIntegrator`, `RIS`, `PositivityLog`, IFT `custom_vjp` | `integrators-ad` | `redteam-verifier` | `in_progress (Wave 2)` | `—` |
| Phase 3 | Part A: `logmean`, `thermodynamics` \| Part B: `kinetics`, `electrochem` | `chem-kinetics` | `redteam-verifier` | Part A `verified & merged` (`d10d240` + `034f76e`, mpmath `log_mean` rel_err `<= 1.97e-16` val / `3.33e-14` d2, NIST Argon & Gibbs–Duhem `<1e-14`); Part B `in_progress (Wave 2)` | `b137bd7` (Part A) |
| Phase 4 | Part A: Staggered 1D/2D/3D DEC \| Part B: `fluids`, `reactive_transport`, `electrolyte`, `mhd` | `dec-physics` | `redteam-verifier` | Part A `verified & merged` (`fdc2ec0` + `178fd4a`, exact de Rham Betti, `d1(d0)=0.0`, `d2(d1)=0.0`, 3D viscous `1.3e-16..2.8e-16`, dispersion `2.0e-15..2.7e-15`); Part B `waiting for Wave 3 (blocked on Phase 2)` | `abe46bf` (Part A) |
| Phase 5 | Stochastic GENERIC ($k_B \nabla\cdot M$, RFD, Delong–Donev, SRIS) + FDT audits | `stochastic-fdt` | `redteam-verifier` | `blocked on Phase 2` | `—` |
| Phase 6 | Mori–Zwanzig constrained inference + FIM identifiability | `infra-infer-docs` | `redteam-verifier` | `blocked on Phases 3–5` | `—` |
| Phase 7 | Reproducible benchmarks, clean-room referee install, JCP manuscript | `infra-infer-docs` | `redteam-verifier` | `blocked on Phase 6` | `—` |

## Integrated Main Verification
- **HEAD (`4518c48`):** `ruff` clean, `mypy --strict` 19 files clean, `pytest` `235 passed, 0 skipped, 0 failed`.

## Active Swarm Roster
- `coordinator`: `gemini-4-neon-xhigh`
- `liaison`: `gemini-4-hydrogen-xhigh` (user Q&A & status updates; non-disturbing)
- `math-core`: `gemini-4-carbon-high` (`workspace:"share"`)
- `integrators-ad`: active in Wave 2 (`workspace:"share"`)
- `chem-kinetics`: `gemini-4-hydrogen-xhigh` (`workspace:"share"`)
- `dec-physics`: `gemini-4-neon-xhigh` (`workspace:"share"`, waiting for Wave 3)
- `redteam-verifier`: `gemini-4-neon-xhigh` (`workspace:"share"`)
- `monitor`: `gemini-4-neon-xhigh`
