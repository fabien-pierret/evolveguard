# Claims Ledger & Three-Layer Verification Matrix — EvolveGuard

> **Status:** Active research preprint (`v0.1.0`, 27 November 2026) — **NOT externally peer reviewed**; AI-assisted under independent human direction (see [`LIMITATIONS.md`](./LIMITATIONS.md)).  
> **Author:** Fabien Pierret (`ORCID: 0009-0001-1223-2170`)  
> **Permanent Archives:** CERN Zenodo DOI [`10.5281/zenodo.24608677`](https://zenodo.org/records/24608677) (Concept: `10.5281/zenodo.24608676`) · HAL `hal-05886204v1`

Every scientific claim in this repository is strictly classified into one of **three non-overlapping verification layers**. Nothing outside Layer 1 is claimed to be machine-checked by Lean 4.

---

## Layer 1 — Machine-Checked in Lean 4 (`v4.36.0`, `0 sorry`, Standard Kernel Axioms Only)

File: [`lean/EvolveGuardCore.lean`](./lean/EvolveGuardCore.lean) · Audited by 2 independent agents: [`lean/AUDIT_REPORT_2_AGENTS.md`](./lean/AUDIT_REPORT_2_AGENTS.md) · Verified automatically by GitHub Actions CI ([`.github/workflows/lean-verify.yml`](./.github/workflows/lean-verify.yml)) and [`scripts/check_lean_axioms.py`](./scripts/check_lean_axioms.py).

**Exact scope:** Deterministic rational algebraic cores over `ℚ` (ordered-field proofs transferring verbatim to `ℝ`). All 14 audited declarations depend **exclusively** on `[propext, Classical.choice, Quot.sound]`.

| Claim ID | Lean 4 Declaration(s) | Exact Mathematical Content Verified by Kernel | Explicit Non-Vacuity Witness |
| :---: | :--- | :--- | :--- |
| **L1-1** | `ratchet_exact_contraction`, `ratchet_g_step_induction` | Exact 1-step & closed-form `G`-step geometric contraction `E[Z_G^2 | R_d]` via recursive `ratPow` | Verified on concrete `ℚ` parameters |
| **L1-2** | `ratchet_monotone_and_bounded`, `ratchet_strict_climb` | Monotonicity and strict upward climb of null variance ratchet toward `R_d^2` under `q ∈ (0, 1)` | Verified |
| **L1-3** | `optimal_angle_dominates_any_step`, `optimal_angle_equality_iff`, `optimal_angle_attains_bound` | Lagrange step-angle algebraic upper bound (`Cauchy-Schwarz` / exact square deficit) + equality iff condition + attainment | `witness_optimal_angle_pythagorean` |
| **L1-4** | `zCapSq_denom_pos`, `slepian_reversal_strictly_increasing` | Strict denominator positivity and strict monotonicity of Eq. (5) `Z_cap^2(ρ)` on `ρ ∈ [0, 1)` (the algebraic driver of Slepian Reversal) | `slepian_reversal_nonvacuous_witness` |
| **L1-5** | `linear_evaluator_minimax_blindness`, `linear_blind_where_sips_vetoes`, `sips_infinity_blocks_every_single_mode_cheat` | Every 4-pillar convex linear risk evaluator admits single-mode cheat blindness for `τ ∈ [1/4, 1)`, whereas non-compensatory `SIPS_∞ = max_i r_i` blocks every single-mode breach | `witness_linear_separation_uniform_half` |

---

## Layer 2 — Analytical Proofs (Paper Only, NOT Formalized in Lean 4)

Documented in [`docs/THEORY_EVOLVEGUARD.md`](./docs/THEORY_EVOLVEGUARD.md) and [`paper_latex/EvolveGuard_Preprint_Pierret_2026.pdf`](./paper_latex/EvolveGuard_Preprint_Pierret_2026.pdf):

- **Probabilistic spherical geometry** on `𝕊^{d-1}` linking `(1+λ)` Gaussian/elliptical step projections to the contraction factor `c_2(λ)/(d-1)` and Slepian's classical static comparison inequality.
- **Theorem 2 (Heavy-Tail Single-Big-Jump & MAP-Elites Transcript `M_gen(N, U)`):** Student-`t_ν` radial tail scaling and effective adaptive multiplicity bounds.
- **Theorem 4 (Overfitting Cliff & Optimal Stopping `G*`):** Marginal live-Sharpe gain vs. genealogical noise ratchet increment stopping condition.

---

## Layer 3 — Reproducible Empirical Benchmarks (Python + Monte Carlo)

Deterministic output archive: [`sim/results/all_experiments.json`](./sim/results/all_experiments.json) (`SHA-256: 2c6b7fc25f4804a247704e7f7211d67c1176303d495d9dd27cda79abb39b0d8a`, runtime `68.09 s` on Apple M4 Max):

| Experiment | Claimed Empirical Result | Reproduction Script |
| :---: | :--- | :--- |
| **Exp 1** | `G=100, λ=10, d=252` (`N=1,000`): `12.92` MC vs `12.93` theory (`0.08%` err, `3.99×` static `3.24`); `18.92×` Slepian reversal at `ρ=0.98` (`9.23` vs `0.49`) | `sim/run_all_experiments.py` |
| **Exp 2** | `500` MC replicates (`α=5%`): static DSR `100.0%` FPR collapse; EvolveGuard `3.0%–5.4%` across `t_2.5..Gaussian` | `sim/run_all_experiments.py` |
| **Exp 3** | SwarmEvolve `λ=200`: `12.38` MC vs `12.39` Thm 1; Overfitting Cliff `-39.3%` unguarded (`2.47 → 1.50`) vs `G*=12.3` (`-72.6%` spend, `2.10` live Sharpe) | `sim/run_all_experiments.py` |
| **Exp 4** | `400` adversarial mutants: `100.0%` single-mode cheat veto vs `70%–100%` linear blindness, `0.0%` false reject on true alpha | `sim/run_all_experiments.py` |
| **Exp 5** | Synthetic Competition-to-Live Numerai v5.2 (`15` independent seeds, `24` unseen live eras): `+1.660` vs `+1.311` Live CORR Sharpe (`80%` win rate), `-74.0%` max feature exposure, `-42.4%` max drawdown | `sim/run_all_experiments.py` |
| **Exp 6** | Universal `5.11×` realized live Sharpe-per-dollar ROI across 4 LLM pricing tiers | `sim/run_all_experiments.py` |
