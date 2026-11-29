# `dGENERIC` Live Project Status

## Phase Tracker
| Phase | Scope | Owner | Verifier | Status | Main SHA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Phase 0 | Git, `uv` Python 3.12, `float64` guard, CI, context files | `coordinator` | `coordinator` | `verified & merged` (4/4 pytest, ruff, mypy strict) | `192ff1c`, `5d1b4a2` |
| Phase 1 | Core IR (`state`, `potentials`, `discrete_grad`, `operators`, `system`, `compose`) + `auditor` | `math-core` | `redteam-verifier` | `verified & merged` (`08abd20` + `7d397dd`: Gonzalez/ItohAbe `<1e-15` on steep/log potentials, `eqx.filter_grad` `0.000e+00`, `so3()` Jacobi `0.00e+00`, FourBracket KN `1.47e-16`) | `4518c48` |
| Phase 2 | `DiscreteGradientIntegrator`, `RIS`, `PositivityLog`, IFT `custom_vjp` | `integrators-ad` | `redteam-verifier` | `verified & merged` (`8b36808` + `e795461`: rigid body `DG dE_rel=1.631e-15` vs `RK45 6.553e-02`, stiff Robertson `PositivityLog` `dE_rel=0.0`, IFT ledger grads `<=6.07e-11`, 16th-order Horner `_exprel` `<=3.39e-15`) | `9eea72d` |
| Phase 3 | `logmean`, `thermodynamics`, `kinetics`, `electrochem` | `chem-kinetics` | `redteam-verifier` | `verified & merged` (Part A `d10d240`+`034f76e` @ `b137bd7`; Part B `7f65afa`+`e11bb9d` @ `da98f8c`: non-equimolar/Arrhenius `ReactionNetwork` `<=1.2e-16`, 10-decade `RegularSolutionThermo` `<=1.53e-15`, `ButlerVolmerElectrode` `<=4.34e-16`, Wegscheider–Lewis & ADR-004 cycle rejection verified) | `da98f8c` |
| Phase 4 | Staggered 1D/2D/3D DEC + `fluids`, `reactive_transport`, `electrolyte`, `mhd` | `dec-physics` | `redteam-verifier` | `verified & merged` (Part A `fdc2ec0`+`178fd4a` @ `abe46bf`; Part B `863c744`+`f22ddc2` @ `8edc7a4`: NS acoustic `1.12e-11`, Euler `O(h^2)=1.964`, Poiseuille `4.44e-15`, Oldroyd-B `5.55e-17`/FENE-P, CHC `<=1.08e-12`, Stefan–Maxwell `2.93e-10`, PNP Gauss `2.89e-15`, 2D MHD Alfvén `4.87e-16` / stochastic `||div_h B||_inf=1.06e-15`) | `8edc7a4` |
| Phase 5 | Stochastic GENERIC ($k_B \nabla\cdot M$, RFD, Delong–Donev, SRIS) + FDT audits | `stochastic-fdt` | `redteam-verifier` | `verified & merged` (`cfd55d2` + `f620f34`: KS double-well `p=0.9914` vs `1.99e-19` no-divM, 1D Cahn–Hilliard `CFL=170.3` `S(k)` `max|z|=1.365` / `rel_dE=5.80e-15`, giant fluctuations `k^-4` slope `-4.0030` `R^2=0.999969`, Jarzynski/Crooks 95% CIs verified) | `8924776` |
| Phase 6 | Mori–Zwanzig constrained inference + FIM identifiability | `infra-infer-docs` | `redteam-verifier` | `verified & merged` (`fc07c03` + `31a5c79`: `StructuredGenericModel`, `fit_generic_model`, `fisher_information_svd`; max param rel err `0.41%` `<=2.58*CRB`, `10x` OOD `|dE|/|E0|=1.01e-15` vs Neural ODE `0.763`) | `76baab6` |
| Phase 7 | Reproducible benchmarks, clean-room referee install, JCP manuscript | `infra-infer-docs` | `redteam-verifier` | `verified & merged` (`fc07c03` + `31a5c79`: 15/15 SHA-256 JSON certs `bench_01..15.json`, auto-generated `paper/generated_tables.tex` + `paper/manuscript.tex` `tectonic` 0 errors, `examples/01..06`, `README.md`/`LIMITATIONS.md`, clean-room referee install passed) | `76baab6` |

## Integrated Main Verification
- **HEAD (`76baab6`):** `uv run ruff check src tests benchmarks examples` clean; `uv run mypy --strict src` 0 issues across 34 source files; `uv run pytest tests/analytical tests/adversarial tests/baselines` -> **160 passed, 0 skipped, 0 failed**; `uv run pytest tests/unit` -> **199 passed, 0 skipped, 0 failed** (**359 total passed, 0 skipped, 0 failed**).

## Active Swarm Roster
- `coordinator`: `gemini-4-neon-xhigh`
- `liaison`: `gemini-4-hydrogen-xhigh` (parked for user Q&A; non-disturbing)
- `monitor`: `gemini-4-neon-xhigh` (parked)
- **Retired Build & Audit Workers (`.worktrees/` removed cleanly):** `math-core`, `integrators-ad`, `chem-kinetics`, `dec-physics`, `stochastic-fdt`, `infra-infer-docs`, `redteam-verifier`
