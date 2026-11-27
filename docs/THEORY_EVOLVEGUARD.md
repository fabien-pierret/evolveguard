# Formal Mathematical Foundations of EvolveGuard (Theorems 1–4)

> **Author:** Fabien Pierret (*Independent Researcher*, ORCID `0009-0001-1223-2170`)  
> **Lineage:** Directly extends Pierret (2026), Paper 1 (`DOI: 10.5281/zenodo.24591340`, Heavy-Tail $\mathrm{Q\text{-}DSR}_\nu$), Paper 2 (`DOI: 10.5281/zenodo.24591378`, KV-Cache & Eval Loopholes), and Paper 3 (`DOI: 10.5281/zenodo.24591422`, Minimax $\mathrm{SIPS}_\infty$ & Manski–Rosenbaum Bounds).  
> **Epistemic Standard:** Strictly classical extreme-value theory, stochastic geometry, adaptive information theory, causal partial identification, and minimax decision theory (*zero quantum woo*).

---

## 1. Problem Formulation: Evolutionary LLM Search on Finite Stochastic Data

Consider an LLM-driven evolutionary program-search engine (`AlphaEvolve`, `OpenEvolve`, `MadEvolve`, `QuantEvolve`, `ShinkaEvolve`, `SwarmEvolve`) optimizing a trading strategy, alpha factor, or agent policy $\theta \in \Theta$ against a fixed finite in-sample dataset $\mathcal{D} = \{r_t\}_{t=1}^T$ (returns, cross-sectional era targets, or reward trajectories) under the complete null hypothesis $H_0$:
$$\mathbb{E}[r_{t,\mathrm{OOS}} \mid \mathcal{F}_{t-1}] = 0, \qquad \mathrm{Var}(r_t) = \sigma^2 < \infty.$$

Each candidate program $\theta$ maps to an in-sample signal/position vector $w(\theta) \in \mathcal{H}_d \subset \mathbb{R}^T$ lying in an effective $d$-dimensional realizable strategy subspace ($2 \le d \le T$, normalized to $\|w(\theta)\|_2 = 1$ for standardized PnL/IC evaluation, or bounded $w_t(\theta) \in [-1, 1]$ for studentized Sharpe evaluation). Let $\varepsilon = r / \sigma \in \mathbb{R}^T$ denote the standardized null realization, $\varepsilon_{\mathcal{H}} = \Pi_{\mathcal{H}_d}\varepsilon$ its projection onto $\mathcal{H}_d$, and $R_d = \|\varepsilon_{\mathcal{H}}\|_2$ the total exploitable noise norm in $\mathcal{H}_d$. The empirical in-sample test statistic is:
$$\widehat{Z}(\theta) = \langle w(\theta), \varepsilon_{\mathcal{H}} \rangle.$$

An evolutionary run proceeds for $G \ge 1$ generations with $\lambda \ge 1$ offspring evaluated per generation (total evaluations $N = G\lambda$), maintaining a MAP-Elites archive of $B \ge 1$ behavioral niches across $I \ge 1$ islands. At generation $g$, a semantic LLM diff mutates parent $w^{(g)}$ into offspring:
$$w_{\mathrm{child},j} = \cos(\theta_g)\,w^{(g)} + \sin(\theta_g)\,u_j, \qquad u_j \perp w^{(g)},\; u_j \in \mathbb{S}^{d-2} \subset \mathcal{H}_d,$$
where $\rho_g = \cos(\theta_g) \in [0, 1)$ is the **genealogical inheritance correlation** between parent and mutant. The elitist ratchet retains the best child iff $\max_{1 \le j \le \lambda} \widehat{Z}(w_{\mathrm{child},j}) > \widehat{Z}(w^{(g)})$.

---

## 2. Theorem 1 — The Genealogical Ratchet Law & Slepian Reversal

### Statement
Let $Z_g = \widehat{Z}(w^{(g)}) = R_d \cos \phi_g \ge 0$ be the parent score at generation $g$, and let $M_{\lambda,g} = \max_{1 \le j \le \lambda} \langle u_j, e_\perp^{(g)} \rangle$, where $e_\perp^{(g)} = (\varepsilon_{\mathcal{H}} - Z_g w^{(g)}) / \sqrt{R_d^2 - Z_g^2}$ is the unit residual noise direction orthogonal to $w^{(g)}$.

1. **Exact Optimal-Step Recursion (Adaptive Diff Scaling):**  
   If the evolutionary operator selects the optimal step angle $\theta_g^* = \arctan\!\big(\frac{\sqrt{R_d^2 - Z_g^2}}{Z_g} M_{\lambda,g}^+\big)$ (where $x^+ = \max(0, x)$), then the squared noise residual obeys the exact multiplicative contraction:
   $$R_d^2 - Z_{g+1}^2 = (R_d^2 - Z_g^2)\,\big(1 - (M_{\lambda,g}^+)^2\big).$$
   Consequently, conditioned on $R_d$ with isotropic initialization $\mathbb{E}[Z_0^2 \mid R_d] = R_d^2 / d$, the exact expected squared alignment after $G$ generations is:
   $$\mathbb{E}\!\left[Z_G^2 \mid R_d\right] = R_d^2 \left[1 - \left(1 - \frac{1}{d}\right)\left(1 - \frac{c_2(\lambda, d)}{d-1}\right)^G\right],$$
   where $c_2(\lambda, d) = (d-1)\,\mathbb{E}\!\big[(M_{\lambda}^+)^2\big] \to c_2(\lambda) := \mathbb{E}\!\big[(\max(0, \max_{1 \le j \le \lambda} \xi_j))^2\big]$ as $d \to \infty$ ($\xi_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, with $c_2(1) = \tfrac{1}{2}$ and $c_2(\lambda) \sim 2\ln\lambda$ for large $\lambda$).

   In the unsaturated regime $G c_2(\lambda) \ll d$ under Gaussian noise ($\mathbb{E}[R_d^2] = d$):
   $$\sqrt{\mathbb{E}[Z_G^2]} = \sqrt{1 + G\,c_2(\lambda)} + O\!\left(\frac{G^{3/2} c_2(\lambda)^{3/2}}{d}\right) = \Theta\!\left(\sqrt{G \max(1, \ln \lambda)}\right),$$
   strictly breaking the static i.i.d. Bailey–López de Prado bound $\mathbb{E}[Z_{\mathrm{static}}^*(G\lambda)] = \Theta(\sqrt{2\ln(G\lambda)})$ by a polynomial factor $\Theta(\sqrt{G / \ln(G\lambda)})$.

2. **Exact Fixed-Correlation Ceiling ($\rho_g \equiv \rho \in (0, 1)$):**  
   When mutations preserve fixed parent-child correlation $\rho = \cos\theta$, a child beats its parent iff $M_{\lambda,g} > \sqrt{\frac{1-\rho}{1+\rho}} \frac{Z_g}{\sqrt{R_d^2 - Z_g^2}}$. Hence the median trajectory converges monotonically toward the exact fixed-point ceiling:
   $$Z_{\mathrm{cap}}(\rho; \lambda, d, R_d) = \frac{R_d}{\sqrt{1 + \dfrac{1 - \rho}{1 + \rho} \cdot \dfrac{d - 1}{\mu_\lambda^2}}}, \qquad \mu_\lambda = \mathbb{E}\!\left[\max_{1 \le j \le \lambda} \xi_j\right].$$

3. **Corollary 1.1 (Slepian Reversal — Refutation of `MadEvolve` Sec. 7):**  
   In a *static* non-adaptive catalog of $N = G\lambda$ equi-correlated strategies with pairwise correlation $\rho > 0$, Slepian's inequality (1962) guarantees $\mathbb{E}[Z_{\mathrm{static}}^*(N; \rho)] \le \mathbb{E}[Z_{\mathrm{static}}^*(N; 0)] \sim \sqrt{2\ln N}$ (positive correlation is conservative). In *adaptive genealogical evolution*, $Z_{\mathrm{cap}}(\rho)$ is **strictly increasing in $\rho \in (0, 1)$** and exceeds $\mathbb{E}[Z_{\mathrm{static}}^*(G\lambda; 0)]$ whenever $\rho$ exceeds the critical threshold $\rho_{\mathrm{crit}}$ solving $Z_{\mathrm{cap}}(\rho_{\mathrm{crit}}) = \sqrt{2\ln(G\lambda)}$ and $G$ is sufficient to climb the ratchet. Positive genealogical correlation *amplifies* rather than dampens false discovery.

### Proof Sketch
Write $\varepsilon_{\mathcal{H}} = Z_g w^{(g)} + \sqrt{R_d^2 - Z_g^2}\,e_\perp^{(g)}$. Since $u_j \perp w^{(g)}$, $\langle w_{\mathrm{child},j}, \varepsilon_{\mathcal{H}} \rangle = \cos(\theta_g) Z_g + \sin(\theta_g)\sqrt{R_d^2 - Z_g^2}\langle u_j, e_\perp^{(g)}\rangle$. Maximizing $a \cos\theta + b \sin\theta$ over $\theta \in [0, \pi/2]$ for $a = Z_g \ge 0$ and $b = \sqrt{R_d^2 - Z_g^2} M_{\lambda,g}^+ \ge 0$ yields exact maximum $\sqrt{a^2 + b^2} = \sqrt{Z_g^2 + (R_d^2 - Z_g^2)(M_{\lambda,g}^+)^2}$. Subtracting from $R_d^2$ gives $R_d^2 - Z_{g+1}^2 = (R_d^2 - Z_g^2)(1 - (M_{\lambda,g}^+)^2)$. Because $u_1, \dots, u_\lambda$ are drawn isotropically on $\mathbb{S}^{d-2}$ independently of the history $(Z_0, \dots, Z_g)$ and radial norm $R_d$, taking conditional expectation inductively yields the exact closed form. For fixed $\rho$, solving $\rho Z + \sqrt{1-\rho^2}\sqrt{R_d^2 - Z^2}\mu_\lambda/\sqrt{d-1} = Z$ gives $Z_{\mathrm{cap}}(\rho)$ immediately. $\square$

---

## 3. Theorem 2 — MAP-Elites Genealogical Complexity & Heavy-Tail Fréchet Compounding

### Statement
Let an evolutionary MAP-Elites harness perform $N = G\lambda$ total evaluations across $B \ge 1$ behavioral niches and $I \ge 1$ islands, accepting exactly $U \in \{0, 1, \dots, N\}$ archive replacements (promotions where a mutant beats its target niche elite).

1. **Exact Adaptive Transcript Cardinality (`M_gen`):**  
   Conditioned on deterministic or fixed-seed LLM mutation templates queried solely on the current archive state (binary keep/reject feedback per evaluation), every reachable evolutionary transcript with at most $U$ archive promotions is uniquely indexed by the acceptance subset $S \subseteq \{1, \dots, N\}$ with $|S| \le U$. Hence the exact reachable hypothesis tree cardinality is bounded by the Hamming ball volume:
   $$M_{\mathrm{gen}}(N, U) = \sum_{u=0}^{U} \binom{N}{u} \le \left(\frac{e N}{U}\right)^U \quad (1 \le U \le N/2), \qquad \ln M_{\mathrm{gen}}(N, U) \le N\,h_2\!\left(\frac{U}{N}\right),$$
   and selecting the best niche out of $B$ MAP-Elites cells adds an outer multiplicity factor $B$ (yielding effective union-bound multiplicity $M_{\mathrm{eff}}^{\mathrm{tree}} = B \cdot M_{\mathrm{gen}}(N, U)$). For gated/continuous feedback emitting $q$ bits per evaluation, $\ln M_{\mathrm{eff}}^{\mathrm{evo}} \le U \ln(eN/U) + \ln B$ when feedback is bottlenecked to archive promotions, versus up to $q N \ln 2$ under unbottlenecked prompt-score leakage.

2. **Single-Big-Jump Heavy-Tail Radial Law (Student-$t_\nu$, $\nu > 2$):**  
   Suppose standardized returns follow a unit-variance Student-$t_\nu$ distribution ($\bar{F}(x) \sim \tilde{c}_\nu x^{-\nu}$ with $\tilde{c}_\nu = c_\nu ((\nu-2)/\nu)^{\nu/2}$). By the Subexponential Single-Big-Jump Principle for the $L_2$-norm $R_d = \|\varepsilon_{\mathcal{H}}\|_2$,
   $$\mathbb{P}\!\left(R_d^2 - d > x^2\right) \sim 2 d\,\tilde{c}_\nu\, x^{-\nu} \qquad (x \to \infty).$$
   Combining with Theorem 1 ($Z_G = R_d A_G$), the upper $(1-\alpha)$-quantile of the genealogically evolved null score exhibits **double compounding** — multiplying the geometric ratchet gain $A_G = \sqrt{1 - (1 - c_2(\lambda)/(d-1))^G}$ by the heavy-tail Fréchet radial envelope:
   $$Q_{1-\alpha}^{\mathrm{HT}}(Z_G) \approx A_G \sqrt{d + \left(\frac{2 d\,\tilde{c}_\nu}{\alpha}\right)^{2/\nu}}.$$
   In addition, for candidate-level heavy-tailed scores evaluated across $M_{\mathrm{eff}}^{\mathrm{evo}}$ effective adaptive hypotheses, Pierret's exact heavy-tail $\mathrm{Q\text{-}DSR}_\nu$ (`DOI: 10.5281/zenodo.24591340`):
   $$\mathrm{Q\text{-}DSR}_\nu^{\mathrm{evo}}(z;\, M_{\mathrm{eff}}^{\mathrm{evo}}, \nu) = \big[F_{t_\nu}(z)\big]^{M_{\mathrm{eff}}^{\mathrm{evo}}}$$
   guarantees finite-sample family-wise error control $\mathrm{FPR} \le \alpha$ whenever $z > \tau_\nu(\alpha; M_{\mathrm{eff}}^{\mathrm{evo}}) = F_{t_\nu}^{-1}((1-\alpha)^{1/M_{\mathrm{eff}}^{\mathrm{evo}}})$, whereas static $N$-indexed DSR and Gaussian-only adaptive tests collapse to $\mathrm{FPR} \to 1$.

3. **Corollary 2.1 (`SwarmEvolve` High-Throughput Overfitting Velocity):**  
   In latent-space KV-cache evolutionary swarms (`SwarmEvolve`, `arXiv:2611.08483`) where $\lambda = K_{\mathrm{swarm}} \in [50, 500]$ agents execute per round at $10\times$–$20\times$ higher wall-clock speed, the per-minute noise alignment velocity scales as $\Delta(Z_g^2)/\Delta t \propto \nu_{\mathrm{round}} \cdot \ln K_{\mathrm{swarm}}$ (Gaussian) and accelerates archive promotion count $U(t)$, driving a faster onset of the Evolutionary Overfitting Cliff unless gated by a finite-leakage evaluator.

---

## 4. Theorem 3 — The Certified `EvolveGuard` Minimax Evaluator

To replace vulnerable scalar (`Sharpe`) or linear-weighted (`w1*IS + w2*OOS - w3*DD`) evolutionary fitness functions, `EvolveGuard` maps every candidate program $\theta$ to a 4-pillar orthogonal failure vector $I(\theta) = (I_{\mathrm{mul}}^{\mathrm{evo}}, I_{\mathrm{OOD}}^{\mathrm{CPCV}}, I_{\mathrm{inv}}^{\mathrm{exec}}, I_{\mathrm{col}}^{\mathrm{arch}}) \in [0, 1]^4$:

1. **$I_{\mathrm{mul}}^{\mathrm{evo}}(\theta) = 1 - \mathrm{Q\text{-}DSR}_{\hat{\nu}}^{\mathrm{evo}}(\widehat{Z}_{\mathrm{purged}}(\theta); M_{\mathrm{eff}}^{\mathrm{evo}}, \hat{\nu})$:**  
   Tail-matched heavy-tail genealogical multiplicity index using Hill / MLE tail-index estimation $\hat{\nu}$ and effective genealogical multiplicity $M_{\mathrm{eff}}^{\mathrm{evo}}$ (combining static evaluations $N$, accepted promotions $U$, MAP-Elites niches $B$, and ratchet-adjusted equivalent null degrees).
2. **$I_{\mathrm{OOD}}^{\mathrm{CPCV}}(\theta)$:**  
   Purged & Embargoed Walk-Forward / Combinatorial Purged Cross-Validation (CPCV) collapse index:
   $$I_{\mathrm{OOD}}^{\mathrm{CPCV}}(\theta) = \mathrm{clip}\!\left(\max\!\left(\frac{\widehat{S}_{\mathrm{IS}} - \widehat{S}_{\mathrm{OOS,purged}}}{|\widehat{S}_{\mathrm{IS}}| + \epsilon},\; \mathrm{PBO}_{\mathrm{CPCV}}(\theta)\right), 0, 1\right),$$
   coupled with a **Thresholdout Validation Vault** (Dwork et al., 2015): the LLM never sees raw vault scores; it only receives a noisy binary promotion bit when $|\widehat{S}_{\mathrm{train}} - \widehat{S}_{\mathrm{vault}}| \le \tau_{\mathrm{to}}$, strictly bounding adaptive leakage to $U_{\mathrm{vault}}$ promotions.
3. **$I_{\mathrm{inv}}^{\mathrm{exec}}(\theta)$:**  
   Adversarial execution & outlier invariance fragility: measures worst relative degradation of purged performance under (a) $2\times$–$3\times$ transaction/slippage stress, (b) 1-period execution latency shift, (c) top-1% / bottom-1% winsorization (tail-day removal), and (d) $\pm 10\%$ feature/parameter jitter.
4. **$I_{\mathrm{col}}^{\mathrm{arch}}(\theta)$:**  
   Exact closed-form **Manski–Rosenbaum partial-identification sensitivity bound** (`DOI: 10.5281/zenodo.24591422`) over active-trading vs. abstained/cash periods at confounding level $\Gamma > 1$, exposing volatility-gating / Berkson collider selection tricks that delete crash days to inflate $\widehat{\mathrm{SR}}$.

### Minimax Fitness Certification
By Pierret (2026, Paper 3, Theorem 1), every linear/convex weighted fitness score $S_w(\theta) = \sum_{k=1}^4 w_k (1 - I_k(\theta))$ admits an adversarial single-mode mutant (e.g., an LLM diff that cheats solely via execution delay or Berkson crash-day filtering with $I_k = 1$, $I_{j \ne k} = 0$) with worst-case undetected failure risk $R_{\max}(S_w) = 1$. Conversely, the non-compensatory minimax veto:
$$\mathrm{SIPS}_\infty^{\mathrm{evo}}(\theta) = \max_{k \in \{\mathrm{mul}, \mathrm{OOD}, \mathrm{inv}, \mathrm{col}\}} I_k(\theta),$$
$$F_{\mathrm{EvolveGuard}}(\theta) = \begin{cases}
\widehat{S}_{\mathrm{purged}}(\theta)\,\big(1 - \mathrm{SIPS}_\infty^{\mathrm{evo}}(\theta)\big), & \text{if } \mathrm{SIPS}_\infty^{\mathrm{evo}}(\theta) \le \tau_{\mathrm{veto}} \text{ and } \mathrm{Q\text{-}DSR}_{\hat{\nu}}^{\mathrm{evo}}(\theta) \ge 1 - \alpha, \\
-\,\mathrm{SIPS}_\infty^{\mathrm{evo}}(\theta), & \text{otherwise (hard non-compensatory veto)},
\end{cases}$$
achieves **exact minimax risk $R_{\max} = 0$** against all single-mode reward-hacking strategies across the four orthogonal failure manifolds.

---

## 5. Theorem 4 — Optimal Evolutionary Stopping Horizon ($G^*$) & Compute-ROI Law

Suppose the realizable strategy subspace decomposes into a true persistent signal component of amplitude $\delta_{\mathrm{true}} = \langle w^*, \mu_{\mathrm{true}} \rangle \ge 0$ (aligned on an $s$-dimensional signal manifold) and finite-sample null noise $\varepsilon$ of dimension $d$. Under an **unguarded evaluator** optimizing raw in-sample score $\widehat{Z}_{\mathrm{IS}}(w) = \langle w, \mu_{\mathrm{true}} + \varepsilon \rangle$:

1. **The Evolutionary Overfitting Cliff:**  
   At generation $g$, the greedy ratchet aligns $w^{(g)}$ with the *composite* in-sample vector $v = \mu_{\mathrm{true}} + \varepsilon$ at rate $A_g = \sqrt{1 - (1 - c_2(\lambda)/(d-1))^g}$. Because the in-sample optimum $v / \|v\|_2$ has true out-of-sample alignment $\frac{\delta_{\mathrm{true}}}{\sqrt{\delta_{\mathrm{true}}^2 + R_d^2}}$, whenever an early semantically informed LLM proposal achieves partial true-signal alignment $\gamma_0$ while later random/noise-chasing mutations accumulate spurious orthogonal noise $Z_{\mathrm{noise}}(g) \propto \sqrt{g\,c_2(\lambda)}$, expected live out-of-sample Sharpe follows:
   $$\mathbb{E}\!\left[\mathrm{SR}_{\mathrm{OOS}}(g)\right] = \frac{\delta_{\mathrm{true}}\,\gamma(g)}{\sqrt{\gamma(g)^2 + \beta_{\mathrm{noise}}^2(g)}},$$
   which **strictly peaks at a finite optimal horizon $G^* < \infty$ and monotonically decays for all $g > G^*$** as $\beta_{\mathrm{noise}}(g)$ overtakes $\gamma(g)$ (the **Evolutionary Overfitting Cliff**).

2. **Certified Compute-Optimal Stopping Rule:**  
   Let $c_{\mathrm{eval}} > 0$ be the inference cost per candidate evaluation (\$/eval, e.g., Gemini Flash / Neon / SwarmEvolve). Define the net marginal certified surplus at generation $g$:
   $$\Delta J(g) = \Big(F_{\mathrm{EvolveGuard}}(\hat{\theta}_g) - F_{\mathrm{EvolveGuard}}(\hat{\theta}_{g-1})\Big) - \Delta \tau_{\mathrm{gen}}(g; \alpha, \hat{\nu}) - \eta_{\mathrm{roi}}\,\lambda c_{\mathrm{eval}}.$$
   Halting at the stopping time $G_{\mathrm{stop}} = \inf\{g \ge g_{\min} : \max_{j \in [g - W + 1, g]} \Delta J(j) \le 0 \text{ or } U_{\mathrm{vault}}(g) \ge U_{\max}\}$ provably:
   - prevents post-$G^*$ live OOS collapse (retaining the peak certified champion $\hat{\theta}_{g^*}$),
   - bounds total LLM expenditure to $C_{\mathrm{total}} = G_{\mathrm{stop}} \lambda c_{\mathrm{eval}}$,
   - dominates unguarded and linear-composite evaluators in expected live OOS Sharpe per dollar of compute. $\square$
