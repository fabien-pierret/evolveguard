# Limitations, Scope Boundaries & AI-Assistance Disclosure

> **Status:** Active research preprint — **NOT externally peer reviewed**. Produced via AI-assisted mathematical engineering under independent human direction (Fabien Pierret, ORCID `0009-0001-1223-2170`). External mathematical criticism and counterexamples are explicitly welcomed via GitHub Issues.

## 1. Exact Scope of the Lean 4 Certificate (`lean/EvolveGuardCore.lean`)
- **What IS machine-checked:** The deterministic rational algebraic cores over `ℚ` (ordered-field proofs transferring verbatim to `ℝ`) of **Theorem 1** (contraction recursion, Lagrange step-angle optimality, and Eq. 5 `Z_cap^2(ρ)` monotonicity) and **Theorem 3** (4-pillar linear-risk blindness vs. non-compensatory `SIPS_∞`), with explicit non-vacuity witnesses and zero `sorry`.
- **What is NOT machine-checked in Lean 4:** Measure-theoretic probability, spherical Gaussian extreme-value asymptotics, Student-`t_ν` single-big-jump tail theory (**Theorem 2**), optimal stopping stochastic processes (**Theorem 4**), and empirical simulation code. Those remain in Layer 2 (paper proofs) and Layer 3 (reproducible Python Monte Carlo).

## 2. Synthetic vs. Live Staked Numerai Performance
- Experiment 5 (`sim/run_all_experiments.py`) evaluates a realistic synthetic **Numerai v5.2** Competition-to-Live market generator (era-structured targets, 20-day target overlap requiring 4-era purging, nonlinear pairwise signals surviving OLS feature neutralization, and crowded linear tilts inverting in unseen live eras).
- While the `evolveguard` CLI and `numerai_pipeline.py` export submission-ready CSVs (`id,prediction` in `(0, 1)` with SHA-256 verification), synthetic out-of-sample performance is **not** a guarantee of live staked NMR returns under future market regime shifts.

## 3. Parameter Assumptions in Analytical Bounds
- Theorem 1 models an idealized elitist `(1+λ)` mutation geometry on the unit strategy sphere `𝕊^{d-1}` with effective dimension `d ≤ T` and constant parent-child correlation `ρ`. Real LLM code-mutation trees exhibit heterogeneous mutation step sizes, non-stationary correlation across generations, and non-elliptical return distributions; `Q-DSR_ν^evo` addresses fat tails via empirical EM Student-`t` degree-of-freedom estimation (`ν̂`), which still carries finite-sample estimation variance when `T` is small.
- Eq. (5) Slepian Reversal bound assumes `λ ≥ 2` so that the per-generation order-statistic constant `c_2(λ) > 0`.

## 4. Epistemic Hygiene
- Zero *quantum woo*: the `Q-DSR_ν` name reflects historical continuity with Pierret (2026) Paper 1 (`10.5281/zenodo.24591340`), where classical probability and extreme-value theory are used exclusively. No physical quantum mechanics is invoked anywhere in EvolveGuard.

## 5. Human Review Status
- Although `lean/EvolveGuardCore.lean` passed a dual independent agent audit (`lean/AUDIT_REPORT_2_AGENTS.md`) and automated CI verification, AI-assisted proofs and manuscripts can still harbor subtle modeling gaps or specification nuances that only domain-expert human reviewers catch. Every reported issue is logged transparently in [`ERRATA.md`](./ERRATA.md).
