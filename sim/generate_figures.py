#!/usr/bin/env python3
"""
Generate 6 Publication-Grade 300 DPI Figures from `sim/results/all_experiments.json`.
Clean institutional academic aesthetic (compatible with PRX/ICML/JMLR LaTeX AND X Articles).

Author: Fabien Pierret (ORCID: 0009-0001-1223-2170)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "results" / "all_experiments.json"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication palette
NAVY = "#1B3B6F"
TEAL = "#0E8A78"
CRIMSON = "#C93B2B"
AMBER = "#D97706"
SLATE = "#475569"
PURPLE = "#6D28D9"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.2,
    }
)


def make_fig1(data: dict) -> None:
    p1a = data["exp1_slepian_reversal"]["panel_a"]
    p1b = data["exp1_slepian_reversal"]["panel_b"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    gens = np.array(p1a["generations"])
    ax1.plot(gens, p1a["evo_opt_mc"], "o-", color=CRIMSON, lw=2.2, ms=5, label="Adaptive Evolution (Opt-Step, MC)")
    ax1.plot(gens, p1a["evo_opt_theory"], "--", color="#111827", lw=1.6, label="Theorem 1 Closed-Form Law")
    ax1.plot(gens, p1a["evo_rho95_mc"], "s-", color=AMBER, lw=1.8, ms=4.5, label=r"Genealogical Evolution ($\rho = 0.95$)")
    ax1.plot(gens, p1a["evo_rho85_mc"], "^-", color=PURPLE, lw=1.6, ms=4.5, label=r"Genealogical Evolution ($\rho = 0.85$)")
    ax1.plot(gens, p1a["static_iid_mc"], "o-", color=NAVY, lw=1.8, ms=4.5, label=r"Static i.i.d. Null (BLdP / MadEvolve)")
    ax1.plot(gens, p1a["static_corr85_mc"], "v:", color=TEAL, lw=1.6, ms=4.5, label=r"Static Correlated ($\rho = 0.85$, Slepian)")
    ax1.set_title("A. Genealogical Ratchet vs. Static Multiple Testing (d = 252, λ = 10)")
    ax1.set_xlabel("Evolutionary Generations G  (Total Evaluations N = 10·G)")
    ax1.set_ylabel("Expected In-Sample Null Maximum E[Z*]")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="upper left")

    rhos = np.array(p1b["rhos"])
    ax2.plot(rhos, p1b["genealogical_evo_mc"], "o-", color=CRIMSON, lw=2.3, ms=5.5, label="Adaptive Genealogical Evolution (G=50, N=500)")
    ax2.plot(rhos, p1b["theorem1_ceiling"], "--", color="#111827", lw=1.6, label=r"Theorem 1 Fixed-Point Ceiling $Z_{\mathrm{cap}}(\rho)$")
    ax2.plot(rhos, p1b["static_correlated_mc"], "s-", color=TEAL, lw=2.1, ms=5.5, label="Static Correlated Catalog (N=500, Slepian)")
    ax2.fill_between(
        rhos,
        p1b["static_correlated_mc"],
        p1b["genealogical_evo_mc"],
        color=CRIMSON,
        alpha=0.10,
        label="Slepian Reversal Mirage Gap",
    )
    ax2.set_title("B. Slepian Reversal: Positive Correlation Amplifies Evolution")
    ax2.set_xlabel(r"Parent-Child Inheritance Correlation $\rho$")
    ax2.set_ylabel("Expected Null Champion Score E[Z*]")
    ax2.grid(True, alpha=0.8)
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_slepian_reversal_and_ratchet_law.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    rows = data["exp2_heavy_tail_fpr"]["rows"]
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    w = 0.25
    ax1.bar(x - w, [r["tau_static_gaussian_dsr"] for r in rows], width=w, color=SLATE, label="Naive Static DSR(N) Threshold")
    ax1.bar(x, [r["q95_empirical"] for r in rows], width=w, color=CRIMSON, label="Empirical 95% Null Quantile (MC)")
    ax1.bar(x + w, [r["tau_evolveguard_sbj_95"] for r in rows], width=w, color=TEAL, label=r"EvolveGuard Single-Big-Jump $\tau_{0.05}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("A. Heavy-Tail Single-Big-Jump Radial Quantile (G=40, λ=10, d=252)")
    ax1.set_xlabel("Return Tail Regime")
    ax1.set_ylabel("95% Critical Null Score Threshold")
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(loc="upper right")

    ax2.bar(x - w, [100 * r["fpr_static_dsr"] for r in rows], width=w, color=CRIMSON, label="Naive Static DSR(N) [MadEvolve Sec. 7]")
    ax2.bar(x, [100 * r["fpr_gaussian_ratchet"] for r in rows], width=w, color=AMBER, label="Gaussian Genealogical Test (No Heavy Tail)")
    ax2.bar(x + w, [100 * r["fpr_evolveguard"] for r in rows], width=w, color=TEAL, label=r"EvolveGuard Heavy-Tail Q-DSR$_\nu^{\mathrm{evo}}$")
    ax2.axhline(5.0, color="#111827", ls="--", lw=1.4, label=r"Nominal Target $\alpha = 5.0\%$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 112)
    ax2.set_title("B. Empirical False Positive Rate Collapse Under H₀ (Target α = 5%)")
    ax2.set_xlabel("Return Tail Regime")
    ax2.set_ylabel("Empirical False Positive Rate (%)")
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_heavy_tail_single_big_jump_and_fpr_collapse.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    pa = data["exp3_swarmevolve_and_cliff"]["panel_a_swarmevolve"]
    pb = data["exp3_swarmevolve_and_cliff"]["panel_b_cliff"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    rounds = np.array(pa["rounds"])
    colors = [NAVY, PURPLE, AMBER, CRIMSON]
    for sl, col in zip(pa["lambdas"], colors):
        ax1.plot(rounds, pa["mc_means"][str(sl)], "o-", color=col, lw=2.0, ms=4.5, label=f"Swarm λ = {sl} (MC)")
        ax1.plot(rounds, pa["theory_rms"][str(sl)], "--", color=col, lw=1.2, alpha=0.75)
    ax1.set_title("A. SwarmEvolve High-Throughput Overfitting Velocity (Cor. 2.1)")
    ax1.set_xlabel("Evolutionary Rounds G (Dashed = Theorem 1 Analytical Law)")
    ax1.set_ylabel("Null In-Sample Overfitting E[Z*]")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="lower right")

    gens = np.array(pb["generations"])
    ax2.plot(gens, pb["unguarded_is_mean"], "--", color=SLATE, lw=1.6, label="Unguarded In-Sample Sharpe (Mirage)")
    ax2.plot(gens, pb["unguarded_oos_mean"], "o-", color=CRIMSON, lw=2.1, ms=3.5, label="Unguarded LIVE Out-of-Sample Sharpe")
    ax2.plot(gens, pb["evolveguard_oos_mean"], "s-", color=TEAL, lw=2.3, ms=3.8, label="EvolveGuard Certified LIVE OOS Sharpe")
    stop_g = pb["evolveguard_mean_stop_generation"]
    ax2.axvline(stop_g, color=NAVY, ls=":", lw=1.8, label=f"EvolveGuard Mean Stop G* = {stop_g:.1f} (-{pb['compute_savings_pct']:.0f}% cost)")
    ax2.set_title("B. Evolutionary Overfitting Cliff & Certified Stopping (Theorem 4)")
    ax2.set_xlabel("Evolutionary Generation g")
    ax2.set_ylabel("Annualized Sharpe Ratio (Student-t₃.₅ Noise)")
    ax2.grid(True, alpha=0.8)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_swarmevolve_velocity_and_overfitting_cliff.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4(data: dict) -> None:
    archs = data["exp4_minimax_sips"]["archetypes"]
    keys = list(archs.keys())
    short_labels = [
        "1. Genealogical\nNoise Mirage",
        "2. Walk-Forward\nRegime Overfit",
        "3. Single-Spike\nExec Cheat",
        "4. Berkson\nAbstention Cheat",
        "5. Certified\nTrue Alpha",
    ]
    x = np.arange(len(keys))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))

    eg_rej = [100 * archs[k]["evolveguard_reject_rate"] for k in keys]
    lin_rej = [100 * archs[k]["linear_auditor_reject_rate"] for k in keys]

    ax1.bar(x - w / 2, lin_rej, width=w, color=AMBER, label="Linear Weighted Evaluator (mean(I) > 0.50)")
    ax1.bar(x + w / 2, eg_rej, width=w, color=NAVY, label=r"EvolveGuard Minimax $\mathrm{SIPS}_\infty^{\mathrm{evo}}$ Veto")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.2)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Rejection / Veto Rate (%)")
    ax1.set_title("A. Adversarial Single-Mode Cheat Rejection vs. True Alpha Retention")
    ax1.grid(True, axis="y", alpha=0.8)
    ax1.legend(loc="upper right")

    s_inf = [archs[k]["mean_sips_inf"] for k in keys]
    s_lin = [archs[k]["mean_sips_linear"] for k in keys]
    ax2.bar(x - w / 2, s_lin, width=w, color=SLATE, label="Linear Average Score mean(I)")
    ax2.bar(x + w / 2, s_inf, width=w, color=CRIMSON, label=r"Minimax $\mathrm{SIPS}_\infty^{\mathrm{evo}} = \max_k I_k$")
    ax2.axhline(0.50, color="#111827", ls="--", lw=1.4, label=r"Veto Threshold $\tau = 0.50$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.2)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Risk Index in [0, 1]")
    ax2.set_title("B. Why Linear Averages Hide Single-Mode Evolutionary Cheating")
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_minimax_sips_adversarial_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5(data: dict) -> None:
    e5 = data["exp5_numerai_live"]
    eg = e5["evolveguard"]
    un = e5["unguarded"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    eras = np.arange(1, e5["live_eras"] + 1)
    ax1.plot(eras, eg["mean_cum_corr_curve"], "o-", color=TEAL, lw=2.4, ms=4.5, label=f"EvolveGuard Champion (Live Sharpe {eg['mean_live_sharpe']:+.2f})")
    ax1.plot(eras, un["mean_cum_corr_curve"], "s--", color=CRIMSON, lw=2.0, ms=4.2, label=f"Unguarded Winner (Live Sharpe {un['mean_live_sharpe']:+.2f})")
    ax1.axhline(0.0, color="#111827", lw=0.9, ls=":")
    ax1.set_title(f"A. Numerai v5.2 Unseen Live Holdout Cumulative CORR ({e5['n_seeds']} Seeds)")
    ax1.set_xlabel("Strictly Unseen Live Tournament Era")
    ax1.set_ylabel("Mean Cumulative Live CORR")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="upper left")

    metrics = ["Live CORR\nSharpe", "Live Mean\nCORR (×10)", "Live Mean\nMMC (×20)", "Max Feature\nExposure (↓)", "Max Era\nDrawdown (×5, ↓)"]
    eg_vals = [eg["mean_live_sharpe"], eg["mean_live_corr"] * 10, eg["mean_live_mmc"] * 20, eg["mean_max_exposure"], eg["mean_max_drawdown"] * 5]
    un_vals = [un["mean_live_sharpe"], un["mean_live_corr"] * 10, un["mean_live_mmc"] * 20, un["mean_max_exposure"], un["mean_max_drawdown"] * 5]
    x = np.arange(len(metrics))
    w = 0.34
    ax2.bar(x - w / 2, un_vals, width=w, color=CRIMSON, alpha=0.88, label="Unguarded In-Sample Winner")
    ax2.bar(x + w / 2, eg_vals, width=w, color=TEAL, alpha=0.92, label="EvolveGuard Certified Champion")
    ax2.axhline(0.0, color="#111827", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics, fontsize=8.3)
    ax2.set_title(f"B. Competition-to-Live Metrics (EvolveGuard Win Rate: {100*eg['win_rate_vs_unguarded']:.0f}%)")
    ax2.grid(True, axis="y", alpha=0.8)
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_numerai_competition_to_live.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6(data: dict) -> None:
    e6 = data["exp6_compute_roi"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    cost_c = np.array(e6["cost_curve_neon_usd"])
    ax1.plot(cost_c, e6["unguarded_oos_curve"], "o-", color=CRIMSON, lw=2.0, ms=3.5, label="Unguarded Evolution (Post-G* Decay)")
    ax1.plot(cost_c, e6["evolveguard_oos_curve"], "s-", color=TEAL, lw=2.3, ms=3.8, label="EvolveGuard Certified Trajectory")
    ax1.axvline(e6["mean_stop_cost_neon_usd"], color=NAVY, ls="--", lw=1.6, label=f"EvolveGuard Halt (${e6['mean_stop_cost_neon_usd']:.2f})")
    ax1.set_title("A. Live OOS Sharpe vs. Cumulative LLM Inference Cost (Gemini 4 Neon)")
    ax1.set_xlabel("Cumulative LLM Inference Spend ($ USD)")
    ax1.set_ylabel("Realized Live Out-of-Sample Sharpe")
    ax1.grid(True, alpha=0.8)
    ax1.legend(loc="lower right")

    tiers = e6["tiers"]
    names = [t["tier"].replace(" (", "\n(") for t in tiers]
    roi_mult = [t["roi_multiplier"] for t in tiers]
    x = np.arange(len(names))
    bars = ax2.bar(x, roi_mult, width=0.55, color=[NAVY, TEAL, PURPLE, AMBER])
    for bar, val in zip(bars, roi_mult):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}×", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax2.axhline(1.0, color="#111827", ls="--", lw=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.4)
    ax2.set_ylim(0, max(roi_mult) * 1.22)
    ax2.set_ylabel("Live OOS Sharpe-per-Dollar Multiplier (vs. Unguarded)")
    ax2.set_title("B. Compute-ROI Efficiency Gain Across LLM Pricing Tiers")
    ax2.grid(True, axis="y", alpha=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_compute_roi_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    make_fig4(data)
    make_fig5(data)
    make_fig6(data)
    figs = sorted(FIG_DIR.glob("*.png"))
    print(f"Generated {len(figs)} 300-DPI figures in {FIG_DIR}:")
    for f in figs:
        print(f"  - {f.name} ({f.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
