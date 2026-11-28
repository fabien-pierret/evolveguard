# Projet A — EvolveGuard & Competition-to-Live Numerai v5.2

[![Lean 4 & Pytest Verification CI](https://github.com/fabien-pierret/evolveguard/actions/workflows/lean-verify.yml/badge.svg)](https://github.com/fabien-pierret/evolveguard/actions/workflows/lean-verify.yml)
[![CERN Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24608677-0e6b4f)](https://zenodo.org/records/24608677)
[![HAL Archive](https://img.shields.io/badge/HAL-hal--05886204v1-1e40af)](https://hal.science/view/index/docid/5886204)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

> **Status:** Active research preprint (`v0.1.0`, 27 November 2026) — **NOT externally peer reviewed**; AI-assisted under human direction ([`CLAIMS.md`](./CLAIMS.md) · [`LIMITATIONS.md`](./LIMITATIONS.md) · [`ERRATA.md`](./ERRATA.md)).  
> **Author:** Fabien Pierret (*Independent Researcher*, [ORCID 0009-0001-1223-2170](https://orcid.org/0009-0001-1223-2170))  
> **EvolveGuard CERN Zenodo DOI #5:** [`10.5281/zenodo.24608677`](https://zenodo.org/records/24608677) *(Concept DOI: `10.5281/zenodo.24608676` · HAL `hal-05886204v1`)*  
> **Cryptographic Timestamp Provenance:** [`MANIFEST.sha256`](./MANIFEST.sha256) · DigiCert RFC 3161 TSA ([`MANIFEST.sha256.tsr`](./MANIFEST.sha256.tsr)) · Bitcoin OpenTimestamps ([`MANIFEST.sha256.ots`](./MANIFEST.sha256.ots)) · Software Heritage  
> **Ecosystem:** Part of **Wall Street Debug** (`wallstreetdebug.com` · `evolve.wallstreetdebug.com` · `audit.wallstreetdebug.com` · `proof.wallstreetdebug.com`)  
> **Foundation CERN Zenodo DOIs:** `10.5281/zenodo.24591062` · `10.5281/zenodo.24591340` ($\mathrm{Q\text{-}DSR}_\nu$) · `10.5281/zenodo.24591378` · `10.5281/zenodo.24591422` ($\mathrm{SIPS}_\infty$)

## Overview

**EvolveGuard** is the first mathematically certified anti-overfitting evaluator for LLM-driven evolutionary coding loops (`AlphaEvolve`, `OpenEvolve`, `MadEvolve`, `QuantEvolve`, `ShinkaEvolve`, `SwarmEvolve`) and quantitative tournament pipelines (`Numerai v5.2`).

### Core Verified Findings (SHA-256: `2c6b7fc25f4804a2...`)

- **Theorem 1 (Genealogical Ratchet & Slepian Reversal):** At $d=252, G=100, \lambda=10$ ($N=1{,}000$), adaptive evolution reaches null score **`12.92`** (`12.93` closed-form theory, `0.08%` error) vs **`3.24`** static Bailey–López de Prado (`3.99×`). Sweeping parent-child correlation $\rho: 0 \to 0.98$ reverses Slepian's inequality by **`18.92×`** (`9.23` vs `0.49`).
- **Theorem 2 (Heavy-Tail Single-Big-Jump & MAP-Elites Multiplicity):** Naive static DSR($N$) (e.g. `MadEvolve` Sec. 7) suffers **`100.0%`** false positives across all tail regimes; Gaussian genealogical tests overshoot to `17.8%` on $t_3$; EvolveGuard $\mathrm{Q\text{-}DSR}_\nu^{\mathrm{evo}}$ restores exact nominal $\alpha = 5\%$ control (**`3.0%–5.4%`**).
- **Theorem 3 (Minimax $\mathrm{SIPS}_\infty^{\mathrm{evo}}$ Hard Veto):** Rejects **`100.0%`** of all four single-mode evolutionary cheats (where linear evaluators suffer `70.0%–100.0%` blindness) with **`0.0%`** false rejection on genuine alpha.
- **Theorem 4 (Overfitting Cliff & Optimal Stopping $G^*$):** Automatically halts at $G^* = 12.3$, saving **`72.6%`** of LLM compute spend while delivering **`+40.0%`** higher realized live OOS Sharpe (`2.10` vs `1.50`) — a universal **`5.11×`** Sharpe-per-dollar Compute-ROI advantage.
- **Numerai v5.2 Competition-to-Live (15 Independent Markets):** Live CORR Sharpe **`+1.660`** vs `+1.311` (`+26.6%`, **`80.0%`** win rate), slashing Max Feature Exposure by **`-74.0%`** (`0.101` vs `0.390`) and Max Era Drawdown by **`-42.4%`**.

## Repository Map

- [`docs/`](./docs/) — Verified Nov 2026 arXiv prior-art audit + full formal proofs of Theorems 1–4
- [`lean/EvolveGuardCore.lean`](./lean/EvolveGuardCore.lean) — Standalone, zero-dependency Lean 4 (`v4.36.0`, `0 sorry`, standard kernel axioms only, dual-agent audited in [`lean/AUDIT_REPORT_2_AGENTS.md`](./lean/AUDIT_REPORT_2_AGENTS.md)) formalization of the **deterministic rational algebraic cores over $\mathbb{Q}$** (ordered-field proofs transferring to $\mathbb{R}$) of Theorem 1 (1-step & $G$-step ratchet contraction, Lagrange step-angle upper bound + conditional attainment, and Eq. 5 $Z_{\mathrm{cap}}^2(\rho)$ Slepian Reversal strict monotonicity on $[0, 1)$) and Theorem 3 (4-pillar linear-risk blindness & strict separation for $\tau \in [1/4, 1)$ vs. non-compensatory $\mathrm{SIPS}_\infty$). *(Probabilistic, heavy-tail, and optimal-stopping results in Theorems 1, 2, and 4 are proved analytically in `paper_latex/main.tex` and verified empirically in `sim/`.)*
- [`docs_site/`](./docs_site/) — SEO / AEO GitHub Pages showcase (`index.html`, `llms.txt`, JSON-LD, PDF & 300-DPI figures)
- [`evolveguard/`](./evolveguard/) — Installable Python package (`pip install -e ./evolveguard`), drop-in `OpenEvolve` `evaluator.py`, Numerai v5.2 pipeline, CLI, and `pytest` suite (`11/11` green)
- [`sim/`](./sim/) — Reproducible 6-experiment verification suite, deterministic JSON + SHA-256, 6 publication-ready 300-DPI figures, and Google Colab GPU scaling notebook
- [`paper_latex/`](./paper_latex/) — Camera-ready English PDF (`EvolveGuard_Preprint_Pierret_2026.pdf`) and arXiv/Zenodo LaTeX source
- [`saas_cloudflare/`](./saas_cloudflare/) — Cloudflare Worker Edge SaaS (`evolve.wallstreetdebug.com`) + verified TypeScript parity suite
- [`hermes_skill/evolveguard-auditor/`](./hermes_skill/evolveguard-auditor/) — Plug-and-play Hermes / Claude / Antigravity Skill
