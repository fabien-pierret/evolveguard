# EvolveGuard (`evolveguard`)

**Certified Anti-Overfitting Evaluator for Evolutionary LLM Search (`OpenEvolve`, `MadEvolve`, `SwarmEvolve`, `QuantEvolve`) and Competition-to-Live Numerai v5.2 Pipelines.**

> **Author:** Fabien Pierret ([ORCID 0009-0001-1223-2170](https://orcid.org/0009-0001-1223-2170))  
> **Foundation Research (CERN Zenodo):** `10.5281/zenodo.24591062` · `10.5281/zenodo.24591340` ($\mathrm{Q\text{-}DSR}_\nu$) · `10.5281/zenodo.24591378` · `10.5281/zenodo.24591422` ($\mathrm{SIPS}_\infty$)

## Why Standard Evaluators Collapse Under LLM Evolution

1. **Slepian Reversal (Theorem 1):** In static backtests, positive correlation $\rho$ reduces false discovery. In adaptive genealogical evolution (MAP-Elites / island models), positive parent-child inheritance $\rho \in (0.7, 0.98)$ **reverses Slepian's inequality**, escalating null overfitting from Bailey–López de Prado's $O(\sqrt{2\ln N})$ to $\Theta(\sqrt{G \cdot c_2(\lambda)})$ ($3\times$–$4\times$ higher at the same evaluation budget $N = G\lambda$).
2. **Heavy-Tail Compounding (Theorem 2):** Under Student-$t_\nu$ financial returns ($\nu \in [2.5, 4]$), adaptive tree cardinality $M_{\mathrm{gen}}(N, U) = \sum_{u=0}^{U}\binom{N}{u}$ compounds with the Single-Big-Jump radial tail, causing naive static DSR($N$) (e.g. `MadEvolve` Sec. 7) to suffer up to `100%` false-positive collapse.
3. **Minimax Hard Veto (Theorem 3):** `EvolveGuard` replaces linear weighted fitness averages with the non-compensatory minimax veto $\mathrm{SIPS}_\infty^{\mathrm{evo}} = \max(I_{\mathrm{mul}}^{\mathrm{evo}}, I_{\mathrm{OOD}}^{\mathrm{CPCV}}, I_{\mathrm{inv}}^{\mathrm{exec}}, I_{\mathrm{col}}^{\mathrm{arch}})$ + Thresholdout Validation Vault.
4. **Compute-Optimal Stopping $G^*$ (Theorem 4):** Automatically halts evolution before the post-$G^*$ Evolutionary Overfitting Cliff, protecting live out-of-sample Sharpe and LLM compute budget.

## Quickstart

```bash
pip install -e ./evolveguard

# 1. Audit an OpenEvolve / MadEvolve / SwarmEvolve run
evolveguard audit-run --sharpe 3.2 --T 252 --generations 50 --offspring 10 --cells 16 --rho 0.90 --nu 3.0

# 2. Run the Competition-to-Live Numerai v5.2 benchmark
evolveguard numerai-run --generations 12 --offspring 6 --submission-out ./live_submission.csv
```
