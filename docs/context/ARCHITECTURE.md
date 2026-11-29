# `dGENERIC` Locked Architecture & Module Contracts

> All swarm workers MUST implement these exact public types, method signatures, and PyTree conventions so parallel `workspace:"share"` branches integrate cleanly.

## 1. Precision Guard (`src/dgeneric/precision.py`)
- `class PrecisionError(RuntimeError)`
- `enable_float64() -> None`: sets `jax.config.update("jax_enable_x64", True)` and verifies `jnp.asarray(1.0).dtype == jnp.float64`; raises `PrecisionError` otherwise.
- `as_f64(x: ArrayLike) -> Array`: converts input to `jnp.float64` (raises `PrecisionError` if complex or non-float64-capable).
- `assert_float64(tree: PyTree, name: str = "state") -> PyTree`: checks every floating array leaf in `tree` is `jnp.float64`; raises `PrecisionError` on `float32`/`bfloat16`/`float16`.

## 2. Core Algebraic IR (`src/dgeneric/core/`)
### `state.py`
- `class StateSpace(eqx.Module)`:
  - `example_tree: PyTree` (static/template `float64` PyTree)
  - `dim: int` (total flattened dimension $N$)
  - `positive_mask: Array` (`bool` 1D array of shape `(N,)`, True where $z_i > 0$ is required)
  - `slices: dict[str, slice]` (named component slices in flattened 1D vector)
  - `flatten(self, tree: PyTree) -> Array` (returns 1D `float64` vector of shape `(N,)`)
  - `unflatten(self, vec: Array) -> PyTree`
  - `@classmethod def vector(cls, dim: int, positive_mask: Array | None = None, slices: dict[str, slice] | None = None) -> StateSpace`
  - `@classmethod def from_pytree(cls, example_tree: PyTree, positive_paths: tuple[str, ...] = ()) -> StateSpace`

### `potentials.py`
- `PotentialFn = Callable[[Array, PyTree], Array]` (takes flat 1D `float64` vector `z` of shape `(N,)` and `params`, returns scalar `float64` array `()`).
- `class ThermodynamicPotentials(eqx.Module)`:
  - `energy_fn: PotentialFn`
  - `entropy_fn: PotentialFn`
  - `casimir_fns: tuple[PotentialFn, ...] = ()`
  - `energy(self, z: Array, params: PyTree = None) -> Array`
  - `entropy(self, z: Array, params: PyTree = None) -> Array`
  - `casimirs(self, z: Array, params: PyTree = None) -> tuple[Array, ...]`
  - `grad_energy(self, z: Array, params: PyTree = None) -> Array`
  - `grad_entropy(self, z: Array, params: PyTree = None) -> Array`
  - `grad_casimirs(self, z: Array, params: PyTree = None) -> tuple[Array, ...]`
  - `hessian_energy_vp(self, z: Array, v: Array, params: PyTree = None) -> Array`
  - `hessian_entropy_vp(self, z: Array, v: Array, params: PyTree = None) -> Array`

### `discrete_grad.py`
- `class DiscreteGradient(Protocol)`:
  - `def __call__(self, fn: PotentialFn, z: Array, z_next: Array, params: PyTree = None) -> Array: ...`
- `class GonzalezDiscreteGradient(eqx.Module)`:
  - `tol: float = 1e-12`
  - Midpoint discrete gradient with smooth Taylor regularization for `||z_next - z|| < tol` (both primal and `jax.grad` smooth).
- `class AVFDiscreteGradient(eqx.Module)`:
  - `num_quad: int = 4` (Gauss–Legendre quadrature nodes on $[0, 1]$).
- `class ItohAbeDiscreteGradient(eqx.Module)`:
  - `tol: float = 1e-12` (coordinate-incremental discrete gradient).

### `operators.py`
- `class PoissonOperator(Protocol)`:
  - `is_canonical_jacobi: bool`
  - `def mv(self, z: Array, v: Array, params: PyTree = None, grad_s: Array | None = None) -> Array: ...`
  - `def dense(self, z: Array, params: PyTree = None, grad_s: Array | None = None) -> Array: ...`
- Concrete Poisson operators (all `eqx.Module`):
  - `ExplicitPoissonOperator(matrix_fn: Callable[[Array, PyTree], Array], is_canonical_jacobi: bool = True)` (auto-skew-symmetrizes `0.5 * (A - A.T)` or asserts skew; `mv` calls `L(z) @ v`).
  - `LiePoissonOperator(structure_fn: Callable[[Array, PyTree], Array], is_canonical_jacobi: bool = True)` (for $SO(3)$ / Lie–Poisson brackets).
  - `SkewProjectionPoissonOperator(raw_skew_fn, is_canonical_jacobi: bool = False)`: projects $L_{\text{raw}}(z)$ onto the orthogonal complement of `grad_s` (and optional `grad_casimirs`) via `P L_raw P` so $L \nabla S \equiv 0$ identically; explicitly sets `is_canonical_jacobi = False` unless constant/proven!
- `class OnsagerOperator(Protocol)`:
  - `noise_dim: int` (total dimension of driving Wiener vector `dW` when stochastic; `0` if deterministic-only)
  - `def mv(self, z: Array, v: Array, params: PyTree = None, grad_e: Array | None = None) -> Array: ...`
  - `def dense(self, z: Array, params: PyTree = None, grad_e: Array | None = None) -> Array: ...`
  - `def noise_mv(self, z: Array, dW: Array, params: PyTree = None, grad_e: Array | None = None) -> Array: ...` (must satisfy `B @ B.T == M` where `B(z) dW = noise_mv(z, dW)`!)
- Concrete Onsager operators (all `eqx.Module`):
  - `FourBracketOnsager(metric_factor_fn, casimir_grad_fns=(), tol=1e-30)`:
    - Given $B(z, \text{params})$ of shape `(N, r)` so $G = B B^\top$, constructs Morrison–Updike Kulkarni–Nomizu $M_4(z; g_E)$ (plus $G$-orthogonal block projection against `g_E` and `casimir_grads`).
    - Exact factored noise: `noise_mv` returns $B (I - \Pi_{\text{null}}) dW$ using an orthogonalized $G$-projection of `g_E` (where $\Pi_{\text{null}} = u u^\top / \|u\|^2$, $u = B^\top g_E$, regularized smoothly when $\|u\| = 0$) so `B_eff @ B_eff.T == M_4 / (g_E^T G g_E)` or exact `||g_E||_G * B (I - P_u) dW` matching `M_4` identically!
  - `ChannelSumOnsager(channels: tuple[OnsagerChannel, ...])`:
    - Each `OnsagerChannel(eqx.Module)` implements: `noise_dim: int`, `apply_c(z, v, params, grad_e) -> Array` (maps state vector `v` of shape `(N,)` to channel flux `(m,)`), `apply_c_adj(z, q, params, grad_e) -> Array` (exact transpose $C_\alpha^\top q$), `apply_gamma(z, q, params) -> Array` ($\Gamma_\alpha q$), `apply_gamma_sqrt(z, dw_alpha, params) -> Array` ($\Gamma_\alpha^{1/2} \mathrm{d}W_\alpha$).
    - `mv` computes $\sum_\alpha C_\alpha^\top \Gamma_\alpha C_\alpha v$ strictly matrix-free; `noise_mv` computes $\sum_\alpha C_\alpha^\top \Gamma_\alpha^{1/2} \mathrm{d}W_\alpha$ strictly matrix-free!

### `system.py` & `compose.py`
- `class GenericSystem(eqx.Module)`: `potentials: ThermodynamicPotentials`, `poisson: PoissonOperator`, `onsager: OnsagerOperator`, `state_space: StateSpace`; `rhs(self, z, params=None) -> Array`, `reversible_rhs`, `irreversible_rhs`.
- `class GeneralizedGenericSystem(eqx.Module)`: `potentials`, `poisson`, `dissipation_potential_fn: Callable[[Array, Array, PyTree], Array]` (convex $\Psi^*(z, \xi)$), `grad_xi_dissipation(z, xi, params) -> Array`, `state_space`.
- `class PortGenericSystem(eqx.Module)`: wraps `base: GenericSystem | GeneralizedGenericSystem`, `port_operator_fn(z, u_ext, params, grad_e, grad_s) -> Array`, `port_power_fn(z, u_ext, params) -> Array`, `port_entropy_flux_fn(z, u_ext, params) -> Array`.
- `class PortCoupling(eqx.Module)`: defines reversible skew coupling `(sys_a_idx, sys_b_idx, coupling_L_fn)` and/or dissipative exchange channel `(sys_a_idx, sys_b_idx, exchange_channel)`.
- `compose_systems(systems: Sequence[GenericSystem | PortGenericSystem], couplings: Sequence[PortCoupling]) -> PortGenericSystem`.

## 3. Integrators & Adjoints (`src/dgeneric/integrators/` & `inference/adjoint.py`)
- `EnergyEntropyLedger(eqx.Module)`: 1D `float64` arrays of length `n_steps`: `energy`, `entropy`, `delta_e`, `delta_s`, `sigma_int`, `port_power`, `port_entropy_flux`, `casimir_drift`, `newton_iters`, `newton_residual`, `substeps`.
- `TrajectoryResult(eqx.Module)`: `ts: Array`, `zs: Array`, `ledger: EnergyEntropyLedger`, `final_state_tree: PyTree | None = None`.
- `DiscreteGradientIntegrator(eqx.Module)`: `dg: DiscreteGradient`, `newton_tol: float = 1e-13`, `max_newton_iters: int = 25`, `linear_solver: Literal["auto", "dense", "gmres"] = "auto"`, `max_substeps: int = 8`. Implements `step(...)` and `integrate(system, z0, ts, params=None, u_ext_fn=None) -> TrajectoryResult` with `jax.custom_vjp` IFT adjoint!
- `ReversibleIrreversibleSplitting(eqx.Module)`: Shang–Öttinger Strang RIS.
- `PositivityLogIntegrator(eqx.Module)`: Log-coordinate pullback for `state_space.positive_mask`.
- `StochasticGENERICIntegrator(eqx.Module)` / `DelongDonevImplicitMidpoint` / `DelongDonevExplicitMidpoint` / `StochasticRIS`: accepts `k_B: float`, `drift_mode: Literal["exact", "rfd"]`, `rfd_eps: float = 1e-6`, `key: PRNGKey`.

## 4. Chemistry (`src/dgeneric/chemistry/`)
- `logmean.py`: `log_mean(a: Array, b: Array) -> Array`
- `thermodynamics.py`: `IdealMixtureThermo`, `RegularSolutionThermo`
- `kinetics.py`: `ReactionNetwork.from_equations(...)` with Wegscheider–Lewis cycle detailed-balance verification (`allow_open_chemostat: bool = False`), compiling to `GenericSystem` (log-mean $M_{\text{chem}}$) or `GeneralizedGenericSystem` (Mielke $\cosh$ $\Psi^*$).
- `electrochem.py`: `ButlerVolmerElectrode`.

## 5. DEC Spatial Complex & Continuum Modules (`src/dgeneric/dec/`)
- `complex.py`: `StaggeredDECComplex(shape: tuple[int, ...], spacing: tuple[float, ...], bc: Literal["periodic", "reflective", "open"] = "periodic")` with `d0`, `d1`, `d2`, `d0_adj`, `d1_adj`, `d2_adj`, `star0..star3`.
- `fluids.py`, `reactive_transport.py`, `electrolyte.py`, `mhd.py`.

## 6. Verification & Inference (`src/dgeneric/verify/` & `src/dgeneric/inference/`)
- `verify/auditor.py`: `AuditReport`, `check_jacobi_identity`, `audit_system`, `audit_trajectory`.
- `verify/stochastic_audit.py`: `static_structure_factor`, `audit_fokker_planck_residual`, `audit_jarzynski_crooks`.
- `verify/certificates.py`: `Certificate`, `save_certificate`, `load_certificate`.
- `inference/mori_zwanzig.py`: `StructuredGenericModel`, `fit_generic_model`.
- `inference/identifiability.py`: `fisher_information_svd`.
