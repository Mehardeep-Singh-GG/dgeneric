# `dGENERIC` Mathematical Specification & Exit Tolerances

## 1. Two-Generator & Port-GENERIC Equations
Closed system:
$$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z)$$
with $L^\top = -L$, Jacobi identity $\{\{A,B\},C\} + \{\{B,C\},A\} + \{\{C,A\},B\} = 0$, $M = M^\top \succeq 0$, and $L\nabla S \equiv 0$, $M\nabla E \equiv 0$.
Open Port-GENERIC:
$$\dot{z} = L(z)\nabla E(z) + M(z)\nabla S(z) + G_E(z) u_E + G_S(z) u_S, \qquad \dot{E} = P_{\text{ext}}, \quad \dot{S} = \nabla S^\top M \nabla S + \Phi_{S,\text{ext}}$$

## 2. Exact Algebraic Degeneracy Constructors
### Morrison–Updike 4-Bracket / Kulkarni–Nomizu ($M_4$)
Given $G(z) = B(z)B(z)^\top \succeq 0$ and $g_E = \nabla E(z)$ (or $\bar{\nabla} E(z, z')$):
$$M_4(z; g_E) = \big(g_E^\top G g_E\big)\,G - (G g_E)(G g_E)^\top$$
- $M_4 g_E = (g_E^\top G g_E)(G g_E) - (G g_E)(g_E^\top G g_E) \equiv 0$.
- $w^\top M_4 w = \|g_E\|_G^2 \|w\|_G^2 - \langle w, g_E\rangle_G^2 \ge 0$ (Cauchy–Schwarz).
- Multi-Casimir annihilation (for $K$ invariant gradients $Q = [g_E, \nabla C_1, \dots, \nabla C_{K-1}]$): form $U = B^\top Q \in \mathbb{R}^{r \times K}$, compute stabilized projector $\Pi_\perp = I_r - U (U^\top U + \epsilon I)^{-1} U^\top$ (with exact QR / SVD projection when orthogonalizing non-collinear constraints), and set $M = \|Q\|_G^2\, B \Pi_\perp B^\top$ (or scaled block KN product) with exact noise factor $B_{\text{eff}} = \|Q\|_G B \Pi_\perp$.

### Channel-Sum Matrix-Free Constructor
$$M(z; g_E) = \sum_{\alpha=1}^R C_\alpha(z; g_E)^\top\,\Gamma_\alpha(z)\,C_\alpha(z; g_E), \qquad \Gamma_\alpha = \Gamma_\alpha^\top \succeq 0, \qquad C_\alpha g_E \equiv 0$$
Factored stochastic increment:
$$B(z; g_E)\,\mathrm{d}W_t = \sum_{\alpha=1}^R C_\alpha(z; g_E)^\top\,\Gamma_\alpha(z)^{1/2}\,\mathrm{d}W_{\alpha, t}$$
Guarantees $B B^\top = M$ and pathwise $g_E^\top (B\,\mathrm{d}W_t) \equiv 0$ in **every** Monte Carlo realization.

## 3. Discrete Gradients & Taylor Regularization
### Gonzalez Midpoint Discrete Gradient
$$\bar{\nabla} F(z, z') = \nabla F(z_{\text{mid}}) + \frac{F(z') - F(z) - \nabla F(z_{\text{mid}})^\top \Delta z}{\|\Delta z\|^2}\,\Delta z, \qquad z_{\text{mid}} = \tfrac{1}{2}(z + z'), \quad \Delta z = z' - z$$
Since $F(z') - F(z) - \nabla F(z_{\text{mid}})^\top \Delta z = \frac{1}{24} \nabla^3 F(z_{\text{mid}})[\Delta z, \Delta z, \Delta z] + O(\|\Delta z\|^5)$, when $\|\Delta z\| < \text{tol}$ (default $10^{-12}$), replace the ratio smoothly using the directional second-derivative / Taylor correction $\nabla F(z_{\text{mid}}) + \frac{1}{24} (\text{hvp}(\Delta z) \text{ higher term}) \to \nabla F(z_{\text{mid}})$ via `jnp.where(norm2 > tol**2, ...)` with safe denominator `jnp.where(norm2 > tol**2, norm2, 1.0)` so `jax.grad` never evaluates `0/0`!

### Exact Discrete-Gradient Conservation Proof
For step $\frac{z' - z}{\Delta t} = \bar{L}(z_{\text{mid}}; \bar{g}_S)\bar{g}_E + \bar{M}(z_{\text{mid}}; \bar{g}_E)\bar{g}_S$:
- $E(z') - E(z) = \bar{g}_E^\top (z' - z) = \Delta t\,\big(\bar{g}_E^\top \bar{L} \bar{g}_E + \bar{g}_E^\top \bar{M} \bar{g}_S\big) = 0 + 0 = 0$.
- $S(z') - S(z) = \bar{g}_S^\top (z' - z) = \Delta t\,\big(\bar{g}_S^\top \bar{L} \bar{g}_E + \bar{g}_S^\top \bar{M} \bar{g}_S\big) = 0 + \Delta t\,\bar{g}_S^\top \bar{M} \bar{g}_S \ge 0$.

### Implicit Function Theorem (`jax.custom_vjp`)
Given $F(z', z, \theta) = 0$ converged to $\|F\| < 10^{-13}$:
$$\frac{\partial z'}{\partial z} = -\left(\frac{\partial F}{\partial z'}\right)^{-1} \frac{\partial F}{\partial z}, \qquad \frac{\partial z'}{\partial \theta} = -\left(\frac{\partial F}{\partial z'}\right)^{-1} \frac{\partial F}{\partial \theta}$$
Solve $(\partial_{z'} F)^\top \lambda = \bar{z}'$ once, then accumulate $\bar{z} = -(\partial_z F)^\top \lambda$ and $\bar{\theta} = -(\partial_\theta F)^\top \lambda$.

## 4. Nonlinear Chemistry (Log-Mean & Mielke Cosh)
$$\Lambda(a, b) = \frac{a - b}{\ln a - \ln b} = \frac{a+b}{2}\,\frac{\tanh x}{x}, \qquad x = \tfrac{1}{2}\ln\!\left(\frac{b}{a}\right)$$
For $|x| < 10^{-3}$: $\frac{\tanh x}{x} = 1 - \frac{x^2}{3} + \frac{2x^4}{15} - \frac{17x^6}{315}$ (error $< 10^{-25}$).
Dual dissipation potential: $\Psi^*(z, \xi) = \sum_r 2\sqrt{R_r^+ R_r^-}\big(\cosh(\xi_r/2) - 1\big)$.

## 5. Stochastic GENERIC & Centered RFD
$$\mathrm{d}z = \Big(L\nabla E + M\nabla S + k_B \nabla \cdot M + k_B \nabla \cdot L\Big)\mathrm{d}t + \sqrt{2 k_B}\,B(z)\,\mathrm{d}W_t$$
Centered 2nd-order RFD for $k_B \nabla \cdot M(z)$ (Delong et al. 2014):
For independent $\tilde{W} \sim \mathcal{N}(0, I_N)$ (or Rademacher $\pm 1$),
$$\mathbb{E}\!\left[\frac{M(z + \delta \tilde{W})\tilde{W} - M(z - \delta \tilde{W})\tilde{W}}{2\delta}\right] = \nabla \cdot M(z) + O(\delta^2)$$

## 6. Hard Quantitative Exit Tolerances (All 15 Benchmarks)
| # | Test | Hard Pass Criterion |
| :--- | :--- | :--- |
| 1 | Discrete Gradients | $|\bar{\nabla} F^\top \Delta z - \Delta F| < 10^{-14}$ incl. $\|\Delta z\| \to 0$ |
| 2 | Degeneracy & Jacobi | $\|M g_E\|_\infty < 10^{-14}$, $\lambda_{\min}(M) \ge -10^{-15}$, Jacobi $< 10^{-13}$ |
| 3 | Closed DG Rollout ($\Delta t \in \{10^{-3}, 1.0\}$) | $|\Delta E|/|E_0| < 10^{-13}$, $\Delta S_n \ge -10^{-15}$ |
| 4 | Open Port-GENERIC | $|(E_{n+1}-E_n)-\Delta t\bar{P}_{\text{ext}}| < 10^{-13}$, $\bar{\Sigma}_{\text{int}} \ge -10^{-15}$ |
| 5 | Custom IFT `jax.grad` | Rel err $< 10^{-10}$ vs complex-step/FD |
| 6 | Adiabatic & Stiff Mass-Action | RHS match $< 10^{-14}$, $c_i > 0$, $K_{\text{eq}}(T) < 10^{-12}$, $|\Delta E|/|E_0| < 10^{-13}$ |
| 7 | Butler–Volmer + PNP Cell | Gauss Law $< 10^{-13}$, port energy balance $< 10^{-13}$ |
| 8 | 1D/2D/3D Staggered DEC | $d_1 d_0 = 0.0$, $d_2 d_1 = 0.0$, adjoint $< 10^{-15}$ |
| 9 | Compressible Thermo-NS + Poiseuille | $O(\Delta x^2)$ spatial convergence, $|\Delta E|/|E_0| < 10^{-13}$ |
| 10 | 2D Resistive MHD | $\|\nabla_h \cdot \mathbf{B}\|_\infty < 10^{-15}$, $|\Delta E_{\text{tot}}|/|E_0| < 10^{-13}$ |
| 11 | Multiplicative Stochastic GENERIC | KS $p > 0.05$ with $k_B \nabla \cdot M$; $p < 10^{-10}$ without |
| 12 | Equilibrium $S(\mathbf{k})$ at $\text{CFL} > 1$ | All $\mathbf{k}$ within $3\sigma$ MC band; pathwise conservation $< 10^{-14}$ |
| 13 | Non-Equilibrium Giant Fluctuations | $S_{\text{neq}}(k) \propto k^{-4}$ slope/prefactor within $95\%$ CI |
| 14 | Jarzynski & Crooks Theorems | $\Delta F$ within $95\%$ bootstrap CI |
| 15 | Differentiable Mori–Zwanzig OOD | Within FIM uncertainty; $10\times$ OOD $|\Delta E|/|E_0| < 10^{-13}$ |
