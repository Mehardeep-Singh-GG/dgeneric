# `dGENERIC` Explicit Scope & Empirical Limitations

`dGENERIC` prioritizes **maximum mathematical rigor and scientific honesty** over broad unverified claims. Accordingly, v0.1 / v1.0 explicitly documents what is **not** solved or guaranteed, alongside exact empirical boundaries observed across Phases 1–6:

1. **Strict IEEE-754 `float64` Precision Only (ADR-001):**
   All certified conservation (`|ΔE|/|E_0| < 10^{-13}`), discrete-gradient Taylor regularization, and discrete Fluctuation–Dissipation Theorem (FDT) guarantees require `float64` (`jax_enable_x64=True`). `dgeneric` raises `PrecisionError` immediately if any array or PyTree leaf silently downgrades to `float32`, `bfloat16`, `float16`, or complex types—including Apple Silicon GPU backends (`jax-metal`, which only supports `float32`). Certified Apple Silicon execution runs on `jax[cpu]` in `float64`.

2. **Spatial Geometry — Uniform Staggered Cartesian DEC Only (ADR-002):**
   `dgeneric.dec` (`StaggeredDECComplex`) implements 1D, 2D, and 3D uniform staggered Cartesian dual complexes with `"periodic"`, `"reflective"` (homogeneous Neumann), and `"open"` (homogeneous Dirichlet / open-port) boundary conditions. Arbitrary curved or adaptive unstructured 3D tetrahedral meshes are outside v1.0 scope.

3. **Smooth / Moderate Continuum Regimes (No Shock-Capturing Riemann Limiters):**
   Continuum modules (`CompressibleNavierStokes`, `ViscoelasticFluid`, `CahnHilliardCook`, `ReactiveTransport`, `PNPElectrolyteCell`, `ResistiveMHD2D`) target smooth and moderately viscous/diffusive/resistive regimes. Discontinuous supersonic shock-capturing Riemann limiters preserving discrete entropy inequalities on unstructured meshes are outside v1.0 scope.

4. **Quasi-Poisson vs. Canonical Poisson Brackets (ADR-003):**
   State-dependent projected skew operators (`SkewProjectionPoissonOperator`) and staggered discrete continuum advection brackets (`CompressibleNavierStokes`, `ViscoelasticFluid`, `ResistiveMHD2D` across periodic, reflective, and open boundaries, due to the discrete $O(h^2)$ momentum-advection Jacobi defect) preserve exact skew-symmetry ($L^\top = -L$) and degeneracy ($L\nabla S \equiv 0$, $L\nabla C_k \equiv 0$), but generally do not satisfy the discrete Jacobi identity (non-zero Schouten–Nijenhuis torsion). These operators explicitly declare `is_canonical_jacobi = False` (`QuasiPoisson`) and are checked by `audit_system` (`check_jacobi_identity`), whereas canonical brackets such as `LiePoissonOperator.so3()`, `ZeroPoissonOperator`, and constant `ExplicitPoissonOperator`s retain `is_canonical_jacobi = True`.

5. **Closed Detailed-Balanced vs. Chemostatted Chemistry (ADR-004):**
   Closed `ReactionNetwork` compilation (`compile_generic` / `compile_generalized`) enforces strict Wegscheider–Lewis cycle detailed balance ($\|C \ln(k^+/k^-)\|_\infty \le \text{tol}$). Networks violating detailed balance (e.g., driven irreversible cycles or chemostatted baths) are rejected as closed `GenericSystem`s and must be compiled explicitly via `compile_chemostat_port()` or `compile_cstr_port()`.

6. **Stochastic Divergence & Nonlinear Dissipation Scope:**
   - `StochasticGENERICIntegrator`, `DelongDonevImplicitMidpoint`, `DelongDonevExplicitMidpoint`, and `StochasticRIS` require linear `OnsagerOperator`s implementing factored `noise_mv` ($B B^\top = M$); stochastic extensions of nonlinear convex `GeneralizedGenericSystem`s (e.g., Mielke $\cosh$ chemical Master equations / Poisson jump noise) are outside linear-Gaussian SDE v1.0 scope.
   - Exact AD divergence (`compute_onsager_divergence_exact` / `compute_poisson_divergence_exact`) switches from `vmap` to an $O(N)$ `fori_loop` above $N = 128$, while centered Random Finite Differences (`drift_mode="rfd"`) introduce $O(\varepsilon^2)$ bias (verified $100\times$ per decade of $\varepsilon$) and Rademacher/Gaussian trace variance across finite ensembles.

7. **Quadrature Accuracy vs. Step Size for `AVFDiscreteGradient`:**
   `AVFDiscreteGradient(num_quad=q)` integrates polynomials of degree $\le 2q$ exactly (e.g., $q=4$ for degree $\le 8$), whereas on non-polynomial stiff potentials across large steps $\Delta z$, quadrature truncation scales with $q$: increasing `num_quad` (e.g., `num_quad=16` used in `bench_01`) restores $< 10^{-15}$ exactness on smooth logarithmic entropies, while `GonzalezDiscreteGradient` and `ItohAbeDiscreteGradient` avoid quadrature truncation across step sizes.

8. **Adjoints, Chaotic Horizons, Compilation Latency & Parameter Identifiability:**
   - Custom IFT (`jax.custom_vjp`) inside `jax.lax.while_loop` preserves strictly $O(1)$ tape memory with respect to `max_newton_iters`, and matrix-free `lineax` GMRES scales $O(N)$ above `dense_cutoff=256`. However, trajectories exhibiting positive Lyapunov exponents still experience exponential gradient norm growth over arbitrarily long chaotic horizons.
   - Because `solve_adaptive_macro_step_ift` defines reverse-mode `@jax.custom_vjp` (without forward-mode `custom_jvp`), `fisher_information_svd` evaluates exact trajectory Jacobians via `jax.jacrev`; on coupled 7D reacting-viscous-conducting systems, first-call XLA CPU compilation takes tens of seconds before running at millisecond-per-step speed.
   - Collinear or poorly excited experimental designs (e.g., isothermal Arrhenius trajectories where $(\ln A, E_a)$ only enter via $\ln A - E_a / RT_0$, or product-redundant parameters) yield rank-deficient Fisher Information Matrices; `fisher_information_svd` explicitly flags these directions and assigns infinite Cramér–Rao bounds ($\sigma_{\mathrm{CRB}} = \infty$) rather than masking non-identifiability with ad-hoc Tikhonov damping.
