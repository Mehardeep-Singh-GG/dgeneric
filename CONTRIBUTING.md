# Contributing to `dGENERIC`

Contributions that preserve strict mathematical, thermodynamic, and numerical rigor are welcome.

## Development Setup

```bash
git clone https://github.com/Mehardeep-Singh-GG/dgeneric.git
cd dgeneric
uv sync --dev
```

## Non-Negotiable Engineering Standards

1. **Strict IEEE-754 `float64` Precision (ADR-001):** Never introduce `float32`, `bfloat16`, or `float16` fallbacks in solver or verification paths. Validate inputs and outputs with `dgeneric.precision.assert_float64` / `as_f64`.
2. **Algebraic Invariants Over Penalties:** Conserved quantities, entropy monotonicity, Onsager positive semi-definiteness, discrete exterior calculus coboundaries ($d_1 d_0 \equiv 0$, $d_2 d_1 \equiv 0$), and detailed balance must hold by construction, not via penalty regularization or clipping.
3. **Honest Bracket & Scope Labeling:** Operators that satisfy skew-symmetry and degeneracy without satisfying the Jacobi identity must declare `is_canonical_jacobi = False` (ADR-003). Document any new scope limits in [LIMITATIONS.md](LIMITATIONS.md).
4. **Independent Verification:** New solvers and operators require analytical, adversarial, and baseline contrast tests under `tests/{unit,analytical,adversarial,baselines}/`.

## Pre-PR Verification Gates

```bash
uv run ruff check src tests benchmarks examples
uv run mypy --strict src
uv run pytest
```

If modifying benchmark scripts or figures, re-generate and verify all SHA-256 certificates and paper tables via:

```bash
uv run python benchmarks/reproduce_paper.py
```
