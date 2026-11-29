# `dGENERIC` Live Project Status

## Phase Tracker
| Phase | Scope | Owner | Verifier | Status | Main SHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Phase 0 | Git, `uv` Python 3.12, `float64` guard, CI, context files | `coordinator` | `coordinator` | `done` (4/4 pytest, ruff, mypy strict) | `192ff1c`, `5d1b4a2` |
| Phase 1 | Core IR (`state`, `potentials`, `discrete_grad`, `operators`, `system`, `compose`) + `auditor` | `math-core` | `redteam-verifier` | `verified & merged` (`08abd20` + `7d397dd`: Gonzalez/ItohAbe `<1e-15` on steep/log potentials, `eqx.filter_grad` `0.000e+00`, `so3()` Jacobi `0.00e+00`, FourBracket KN `1.47e-16`) | `4518c48` |
| Phase 2 | `DiscreteGradientIntegrator`, `RIS`, `PositivityLog`, IFT `custom_vjp` | `integrators-ad` | `redteam-verifier` | `verified & merged` (`8b36808` + `e795461`: rigid body `DG dE_rel=1.631e-15` vs `RK45 6.553e-02`, stiff Robertson `PositivityLog` `dE_rel=0.0`, IFT ledger grads `<=6.07e-11`, 16th-order Horner `_exprel` `<=3.39e-15`) | `9eea72d` |
| Phase 3 | `logmean`, `thermodynamics`, `kinetics`, `electrochem` | `chem-kinetics` | `redteam-verifier` | `verified & merged` (Part A `d10d240`+`034f76e` @ `b137bd7`; Part B `7f65afa`+`e11bb9d` @ `da98f8c`: non-equimolar/Arrhenius `ReactionNetwork` `<=1.2e-16`, 10-decade `RegularSolutionThermo` `<=1.53e-15`, `ButlerVolmerElectrode` `<=4.34e-16`, Wegscheider–Lewis & ADR-004 cycle rejection verified) | `da98f8c` |
| Phase 4 | Part A: Staggered 1D/2D/3D DEC \| Part B: `fluids`, `reactive_transport`, `electrolyte`, `mhd` | `dec-physics` | `redteam-verifier` | Part A `verified & merged` (`fdc2ec0` + `178fd4a`, exact de Rham Betti, `d1(d0)=0.0`, `d2(d1)=0.0`, 3D viscous `1.3e-16..2.8e-16`, dispersion `2.0e-15..2.7e-15`); Part B `in_progress (Wave 3)` | `abe46bf` (Part A) |
| Phase 5 | Stochastic GENERIC ($k_B \nabla\cdot M$, RFD, Delong–Donev, SRIS) + FDT audits | `stochastic-fdt` | `redteam-verifier` | `in_progress (Wave 3)` | `—` |
| Phase 6 | Mori–Zwanzig constrained inference + FIM identifiability | `infra-infer-docs` | `redteam-verifier` | `blocked on Phases 3–5` | `—` |
| Phase 7 | Reproducible benchmarks, clean-room referee install, JCP manuscript | `infra-infer-docs` | `redteam-verifier` | `blocked on Phase 6` | `—` |

## Integrated Main Verification
- **HEAD (`9eea72d`):** `ruff` clean, `mypy --strict` 26 files clean, `pytest` `288 passed, 0 skipped, 0 failed`.

## Active Swarm Roster
- `coordinator`: `gemini-4-neon-xhigh`
- `liaison`: `gemini-4-hydrogen-xhigh` (user Q&A & status updates; non-disturbing)
- `math-core`: `gemini-4-carbon-high` (`workspace:"share"`)
- `integrators-ad`: `retired` (`.worktrees/integrators-ad` removed after Phase 2 merge)
- `chem-kinetics`: `retired` (`.worktrees/chem-kinetics` removed after Phase 3 merge)
- `dec-physics`: `gemini-4-neon-xhigh` (`workspace:"share"`, Phase 4B active in Wave 3)
- `stochastic-fdt`: active in Wave 3 (`workspace:"share"`)
- `redteam-verifier`: `gemini-4-neon-xhigh` (`workspace:"share"`)
- `monitor`: `gemini-4-neon-xhigh`
