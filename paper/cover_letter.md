# Cover Letter (Plain Text for Peer X-Press Paste)

**Manuscript Title:** `dGENERIC`: Differentiable, Thermodynamically Certified Multiphysics and Fluctuating Hydrodynamics in JAX  
**Section:** Chemical Physics Software  
**Authors:**
- Mehardeep Singh (`mehardeep.sim@gmail.com`, Sri Chaitanya Educational Institutions, Chandigarh, India; ORCID: 0009-0002-0044-0236)
- Gurarpit Singh (`gurarpit.sml@gmail.com`, Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India)  
**Repository:** https://github.com/Mehardeep-Singh-GG/dgeneric  
**Zenodo Archive (v0.1.0):** https://doi.org/10.5281/zenodo.24672349

---

Dear Editors,

We are pleased to submit the accompanying manuscript, *"dGENERIC: Differentiable, Thermodynamically Certified Multiphysics and Fluctuating Hydrodynamics in JAX,"* for consideration under the **Chemical Physics Software** section of *The Journal of Chemical Physics* (Sherrill et al., *J. Chem. Phys.* **155**, 010401, 2021).

Current differentiable simulation and physics-informed machine-learning tools in JAX or PyTorch rarely bridge non-equilibrium chemical thermodynamics, discrete exterior calculus for continuum transport, fluctuating hydrodynamics, and exact reverse-mode sensitivities within a single framework. Unconstrained neural ODEs or explicit steppers routinely drift in energy, violate the Second Law outside short training windows, fail Wegscheider–Lewis detailed-balance checks, or omit the $k_B \nabla \cdot M$ Itô drift required for equilibrium sampling when mobilities depend on state.

`dGENERIC` resolves these issues by enforcing exact energy conservation (or open port power balance), entropy monotonicity, strict positivity of concentrations and densities, topological coboundary exactness ($d_1 d_0 \equiv 0$), and discrete Fluctuation–Dissipation Theorem balance by algebraic and geometric construction in IEEE-754 `float64`. Key software contributions relevant to chemical physics include: (i) automated Wegscheider–Lewis cycle verification, non-ideal regular-solution mixtures, Mielke $\cosh$ dissipation potentials, and Butler–Volmer electrochemistry; (ii) staggered DEC formulations of compressible Navier–Stokes, viscoelastic fluids, Nernst–Planck–Poisson cells, and divergence-free 2D resistive MHD; (iii) $O(1)$-memory Implicit Function Theorem (`jax.custom_vjp`) adjoints supporting dense LU and matrix-free GMRES; and (iv) coupled Mori–Zwanzig parameter identification paired with Gauss–Newton Fisher Information SVD identifiability diagnostics.

Consistent with the *Chemical Physics Software* guidelines, `dGENERIC` (`v0.1.0`) is released under the permissive MIT license with a 359-test verification suite, five executed Jupyter tutorials, six runnable scripts, and single-command regeneration of all tables and figures from SHA-256-signed JSON certificates, and is permanently archived on Zenodo under DOI https://doi.org/10.5281/zenodo.24672349. This manuscript has not been published previously and is not under consideration elsewhere, and the authors have no conflicts of interest to disclose.

### Optional Suggested Referees (review before entering in Peer X-Press)
- **Prof. Hans Christian Öttinger** (ETH Zürich) — GENERIC formalism and structure-preserving integrators
- **Prof. Aleksandar Donev** (Courant Institute, NYU) — fluctuating hydrodynamics and discrete-FDT integrators
- **Prof. Alexander Mielke** (WIAS Berlin) — generalized GENERIC and chemical reaction kinetics
- **Prof. Philip J. Morrison** (UT Austin) — metriplectic 4-bracket dynamics
- **Dr. Samuel S. Schoenholz** (Google DeepMind) — differentiable physics in JAX

Thank you for your time and consideration.

Sincerely,  

**Mehardeep Singh** — Sri Chaitanya Educational Institutions, Chandigarh, India  
**Gurarpit Singh** — Vivekananda Institute of Professional Studies (VIPS), GGSIPU, Delhi, India
