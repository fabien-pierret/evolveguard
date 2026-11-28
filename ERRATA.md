# Errata & Audit Correction Log — EvolveGuard

All substantive mathematical, Lean 4, code, or documentation corrections discovered by internal audits or external human reviewers are logged chronologically below.

| Date (UTC) | Source | Component | Summary of Finding & Resolution |
| :--- | :--- | :--- | :--- |
| `2026-11-27` | Dual-Agent Audit (`AUDIT_REPORT_2_AGENTS.md`) | `lean/EvolveGuardCore.lean` & `paper_latex/main.tex` | Tightened Lean 4 scope wording everywhere (explicitly limited to deterministic rational algebraic cores over `ℚ` of Theorems 1 & 3); added explicit `G`-step induction (`ratchet_g_step_induction`), conditional attainment (`optimal_angle_attains_bound`), strict linear-vs-`SIPS_∞` separation for `τ ∈ [1/4, 1)`, explicit `λ ≥ 2` condition on Eq. (5), and non-vacuity witnesses for all conditional theorems. |
| `2026-11-27` | Self-Audit (`sim/run_all_experiments.py`) | `evolveguard/genealogical.py` | Replaced Hill tail estimator (downward-biased on Gaussian samples) with fast 3-step EM Student-`t` profile MLE and added exact joint variance propagation for `Z_G = R_d · A_G`, restoring `3.0%–5.4%` empirical FPR at `α = 5%` across all regimes. |

*Found an error, counterexample, or specification loophole? Open an Issue at https://github.com/fabien-pierret/evolveguard/issues.*
