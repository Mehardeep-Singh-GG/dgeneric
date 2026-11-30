# Interactive `dGENERIC` Notebooks

All five notebooks below are **pre-executed with saved outputs and plots**, so you can preview every chart directly on GitHub or launch them interactively in Google Colab or local JupyterLab.

## Notebook Index

| Notebook | Plain-English Use Case | Launch |
| :--- | :--- | :--- |
| [`01_first_simulation_and_audit.ipynb`](01_first_simulation_and_audit.ipynb) | Build your first energy- and entropy-locked simulation, compare large-step accuracy against `RK4` and `SciPy RK45`, and couple subsystems through open ports. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mehardeep-Singh-GG/dgeneric/blob/main/notebooks/01_first_simulation_and_audit.ipynb) |
| [`02_chemistry_and_battery_cell.ipynb`](02_chemistry_and_battery_cell.ipynb) | Catch invalid thermodynamic cycles automatically, evolve stiff non-ideal chemistry with strictly positive concentrations, and simulate a Butler–Volmer double-layer electrode under external current. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mehardeep-Singh-GG/dgeneric/blob/main/notebooks/02_chemistry_and_battery_cell.ipynb) |
| [`03_fluids_and_magnetic_plasma_2d.ipynb`](03_fluids_and_magnetic_plasma_2d.ipynb) | Simulate 1D compressible Navier–Stokes flow and 2D resistive MHD while keeping discrete $\nabla_h \cdot \mathbf{B} \approx 10^{-16}$ and exact energy accounting during Ohmic heating. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mehardeep-Singh-GG/dgeneric/blob/main/notebooks/03_fluids_and_magnetic_plasma_2d.ipynb) |
| [`04_thermal_noise_and_work_theorems.ipynb`](04_thermal_noise_and_work_theorems.ipynb) | See why naive SDE solvers fail when friction/noise depends on state, and verify exact Gibbs–Boltzmann sampling, Jarzynski free energy, and Crooks work symmetry. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mehardeep-Singh-GG/dgeneric/blob/main/notebooks/04_thermal_noise_and_work_theorems.ipynb) |
| [`05_learning_physics_from_data.ipynb`](05_learning_physics_from_data.ipynb) | Train a physics-locked reduced model from short trajectory data, beat an unconstrained Neural ODE over a $10\times$ future rollout, and detect unidentifiable parameters via Fisher SVD. | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mehardeep-Singh-GG/dgeneric/blob/main/notebooks/05_learning_physics_from_data.ipynb) |

## Running Locally

From the repository root:

```bash
uv run --with jupyter jupyter lab notebooks/
```

Each notebook executes cleanly in `float64` on CPU (including Apple Silicon, where `jax-metal` is `float32`-only and disabled by design; see [`../LIMITATIONS.md`](../LIMITATIONS.md)).
