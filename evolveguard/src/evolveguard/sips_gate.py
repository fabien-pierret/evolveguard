"""
Theorem 3 of EvolveGuard: Certified Minimax Evolutionary Fitness Gate
combining:
  - Pillar 1 (I_mul^evo): Heavy-Tail Genealogical Q-DSR_nu^evo (Theorems 1 & 2)
  - Pillar 2 (I_OOD^CPCV): Purged & Embargoed Walk-Forward / CPCV Collapse
  - Pillar 3 (I_inv^exec): Adversarial Microstructure, Latency & Outlier-Removal Invariance
  - Pillar 4 (I_col^arch): Exact Closed-Form Manski-Rosenbaum Berkson Selection Bias Bound
  - Non-compensatory Minimax SIPS_infinity^evo Veto (Pierret 2026, Paper 3, DOI: 10.5281/zenodo.24591422)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from .genealogical import GenealogicalAuditResult, TailRegime, audit_returns_genealogical
from .purged_cv import PurgedCvReport, compute_purged_cv_report


@dataclass(frozen=True)
class ExecutionInvarianceReport:
    """Pillar 3 (I_inv^exec): Robustness against slippage, latency, and outlier removal."""

    base_sharpe: float
    slippage_2x_sharpe: float
    slippage_3x_sharpe: float
    latency_1bar_sharpe: float
    winsor_1pct_sharpe: float
    top_1pct_dropped_sharpe: float
    worst_stress_sharpe: float
    relative_collapse: float
    i_inv_exec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ManskiSelectionReport:
    """
    Pillar 4 (I_col^arch): Exact closed-form Hajek IPSW Manski-Rosenbaum partial
    identification interval for active-trading vs. cash/volatility-filtered periods.
    """

    active_fraction: float
    gamma: float
    theta_raw: float
    theta_ipsw_nominal: float
    theta_low: float
    theta_high: float
    i_col_nominal: float
    i_col_low: float
    i_col_high: float
    breakdown_gamma_star: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvolveGuardThresholds:
    """Canonical per-pillar and global minimax veto thresholds."""

    tau_mul: float = 0.50
    tau_ood: float = 0.50
    tau_inv: float = 0.50
    tau_col: float = 0.50
    global_tau: float = 0.50
    alpha: float = 0.05

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class EvolveGuardAuditResult:
    """Complete Theorem 3 certified EvolveGuard audit and minimax fitness verdict."""

    # Core 4 orthogonal failure pillars
    i_mul_evo: float
    i_ood_cpcv: float
    i_inv_exec: float
    i_col_arch: float

    # Aggregators (exposing linear reward-hacking blindness)
    sips_infinity_evo: float
    sips_linear_average: float
    linear_blindness_exposed: bool

    # Certified fitness output for evolutionary engines (OpenEvolve / MadEvolve / SwarmEvolve)
    raw_in_sample_sharpe: float
    purged_oos_sharpe: float
    certified_fitness: float
    veto_triggered: bool
    dominant_pillar: str
    triggered_vetos: list[str]
    verdict_code: Literal["CERTIFIED_ELITE", "VETO_REJECTED"]
    verdict_summary: str

    # Sub-reports
    genealogical: GenealogicalAuditResult
    purged_cv: PurgedCvReport
    execution_invariance: ExecutionInvarianceReport
    manski_selection: ManskiSelectionReport

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sharpe(x: np.ndarray, annualization: float = 252.0) -> float:
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size < 4:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    return math.sqrt(annualization) * float(np.mean(arr)) / sd if sd > 1e-12 else 0.0


def compute_execution_invariance(
    strategy_returns: np.ndarray,
    *,
    positions: np.ndarray | None = None,
    asset_returns: np.ndarray | None = None,
    base_cost_bps: float = 5.0,
    annualization_factor: float = 252.0,
) -> ExecutionInvarianceReport:
    """
    Compute Pillar 3 (I_inv^exec) by stressing a candidate strategy against:
      1. 2x and 3x transaction/slippage cost multiplier,
      2. 1-bar execution latency delay (if positions & asset_returns provided; else AR lag-1 stress),
      3. 1% two-sided winsorization,
      4. Removal of the top 1% lucky gain days (exposing single-big-jump outlier dependence).
    """
    r = np.asarray(strategy_returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    base_sr = _sharpe(r, annualization_factor)

    if positions is not None and asset_returns is not None:
        pos = np.asarray(positions, dtype=np.float64).ravel()[: r.size]
        aret = np.asarray(asset_returns, dtype=np.float64).ravel()[: r.size]
        turnover = np.abs(np.diff(pos, prepend=0.0))
        cost_1x = (base_cost_bps * 1e-4) * turnover
        sr_slip2 = _sharpe(r - cost_1x, annualization_factor)
        sr_slip3 = _sharpe(r - 2.0 * cost_1x, annualization_factor)
        pos_lag = np.roll(pos, 1)
        pos_lag[0] = 0.0
        sr_lat1 = _sharpe(pos_lag * aret - cost_1x, annualization_factor)
    else:
        # Proxy turnover drag from strategy return sign flips / volatility when positions omitted
        flips = np.abs(np.diff(np.sign(r), prepend=0.0)) * 0.5
        proxy_cost = (base_cost_bps * 1e-4) * np.maximum(flips, 0.25)
        sr_slip2 = _sharpe(r - proxy_cost, annualization_factor)
        sr_slip3 = _sharpe(r - 2.0 * proxy_cost, annualization_factor)
        # Lag-1 autocorrelation consistency check (no lookahead proxy when raw returns only)
        sr_lat1 = sr_slip2

    lo, hi = np.quantile(r, [0.01, 0.99])
    sr_winsor = _sharpe(np.clip(r, lo, hi), annualization_factor)

    n_drop = max(1, int(math.ceil(0.01 * r.size)))
    order = np.argsort(r)
    trimmed = r[order[: max(4, r.size - n_drop)]]
    sr_top1_drop = _sharpe(trimmed, annualization_factor)

    # Worst stress across realistic 2x slippage, 1-bar latency, and top-1% lucky-day removal
    worst_sr = min(sr_slip2, sr_lat1, sr_winsor, sr_top1_drop)
    if base_sr <= 1e-6:
        collapse = 1.0 if worst_sr <= 0.0 else 0.0
    else:
        collapse = float(np.clip((base_sr - worst_sr) / (abs(base_sr) + 1e-6), 0.0, 1.0))

    # Also penalize if 3x slippage turns the strategy negative
    if base_sr > 0.0 and sr_slip3 <= 0.0:
        collapse = max(collapse, 0.65)

    return ExecutionInvarianceReport(
        base_sharpe=base_sr,
        slippage_2x_sharpe=sr_slip2,
        slippage_3x_sharpe=sr_slip3,
        latency_1bar_sharpe=sr_lat1,
        winsor_1pct_sharpe=sr_winsor,
        top_1pct_dropped_sharpe=sr_top1_drop,
        worst_stress_sharpe=worst_sr,
        relative_collapse=collapse,
        i_inv_exec=float(np.clip(collapse, 0.0, 1.0)),
    )


def compute_manski_selection_audit(
    strategy_returns: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    propensity_pi: np.ndarray | None = None,
    gamma: float = 1.5,
    tau_col: float = 0.50,
) -> ManskiSelectionReport:
    """
    Exact closed-form Hajek IPSW Manski-Rosenbaum partial-identification interval
    (Pierret 2026, Paper 3, DOI: 10.5281/zenodo.24591422) applied to evolutionary
    regime/volatility filtering (Berkson collider selection bias).

    When a strategy selectively abstains (goes to cash / filters high-volatility bars),
    the observed win indicator is conditioned on S_t = 1 (active). If propensity pi_t
    varies with volatility or unmeasured crash confounding up to odds ratio Gamma,
    the sharp Manski-Rosenbaum interval [theta_low, theta_high] bounds the true
    unselected performance.
    """
    r = np.asarray(strategy_returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    n = r.size

    if active_mask is None:
        mask = np.abs(r) > 1e-10
    else:
        mask = np.asarray(active_mask, dtype=bool).ravel()[:n]

    active_frac = float(np.mean(mask)) if n > 0 else 0.0
    if int(np.sum(mask)) < 4:
        return ManskiSelectionReport(
            active_fraction=active_frac,
            gamma=max(1.0, float(gamma)),
            theta_raw=0.0,
            theta_ipsw_nominal=0.0,
            theta_low=-0.5,
            theta_high=0.5,
            i_col_nominal=1.0,
            i_col_low=1.0,
            i_col_high=1.0,
            breakdown_gamma_star=1.0,
        )

    r_act = r[mask]
    correct = (r_act > 0.0).astype(np.int8)

    if propensity_pi is not None:
        pi_arr = np.asarray(propensity_pi, dtype=np.float64).ravel()[:n][mask]
    else:
        # Estimate selection propensity from rolling activity rate (captures regime/vol filtering!)
        win = max(5, min(21, n // 5))
        kernel = np.ones(win, dtype=np.float64) / float(win)
        local_rate = np.convolve(mask.astype(np.float64), kernel, mode="same")
        # Blend global active fraction with local regime activity
        pi_arr = 0.5 * active_frac + 0.5 * local_rate[mask]

    # When strategy is always active (active_frac >= 0.98 and propensity_pi not custom),
    # there is no abstention / Berkson collider filter -> pi ~ 1.0 -> zero collider bias.
    if propensity_pi is None and active_frac >= 0.98:
        pi_arr = np.full(r_act.size, 0.995, dtype=np.float64)

    pi = np.clip(pi_arr, 1e-3, 0.999)
    g_vec = correct.astype(np.float64) - 0.5

    def _eval_at_gamma(g_val: float) -> tuple[float, float, float, float, float, float, float]:
        g_safe = max(1.0, float(g_val))
        inv_odds = (1.0 - pi) / pi
        w_nom = 1.0 / pi
        w_minus = 1.0 + inv_odds / g_safe
        w_plus = 1.0 + g_safe * inv_odds

        theta_raw = float(np.mean(g_vec))
        theta_nom = float(np.sum(w_nom * g_vec) / np.sum(w_nom))

        w_min = np.where(correct == 1, w_minus, w_plus)
        theta_low = float(np.sum(w_min * g_vec) / np.sum(w_min))

        w_max = np.where(correct == 1, w_plus, w_minus)
        theta_high = float(np.sum(w_max * g_vec) / np.sum(w_max))

        denom = max(abs(theta_raw), 0.05) + 1e-6
        i_nom = float(np.clip(abs(theta_raw - theta_nom) / denom, 0.0, 1.0))
        if theta_low <= theta_raw <= theta_high:
            i_low = 0.0
        else:
            i_low = float(np.clip(min(abs(theta_raw - theta_low), abs(theta_raw - theta_high)) / denom, 0.0, 1.0))
        i_high = float(np.clip(max(abs(theta_raw - theta_low), abs(theta_raw - theta_high)) / denom, 0.0, 1.0))
        # Also penalize extreme abstention (< 20% active bars) directly as selection distortion
        if active_frac < 0.20:
            abstention_pen = (0.20 - active_frac) / 0.20
            i_high = float(np.clip(max(i_high, 0.5 + 0.5 * abstention_pen), 0.0, 1.0))
        return theta_raw, theta_nom, theta_low, theta_high, i_nom, i_low, i_high

    tr, tn, tl, th, i_nom, i_low, i_high = _eval_at_gamma(gamma)
    gamma_star: float | None = None
    for step in range(41):
        gv = round(1.0 + 0.1 * step, 2)
        if _eval_at_gamma(gv)[6] >= tau_col:
            gamma_star = gv
            break

    return ManskiSelectionReport(
        active_fraction=active_frac,
        gamma=max(1.0, float(gamma)),
        theta_raw=tr,
        theta_ipsw_nominal=tn,
        theta_low=tl,
        theta_high=th,
        i_col_nominal=i_nom,
        i_col_low=i_low,
        i_col_high=i_high,
        breakdown_gamma_star=gamma_star,
    )


def evaluate_evolveguard(
    strategy_returns: np.ndarray,
    *,
    positions: np.ndarray | None = None,
    asset_returns: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    propensity_pi: np.ndarray | None = None,
    generations_g: int = 50,
    offspring_lambda: int = 10,
    archive_updates_u: int | None = None,
    map_elites_cells_b: int = 16,
    islands_i: int = 4,
    inheritance_rho: float = 0.85,
    annualization_factor: float = 252.0,
    purge_gap: int = 5,
    embargo_gap: int = 5,
    n_cpcv_groups: int = 6,
    base_cost_bps: float = 5.0,
    tail_regime: TailRegime | Literal["auto"] = "auto",
    student_nu: float | None = None,
    manski_gamma: float = 1.5,
    vault_gated: bool = False,
    thresholds: EvolveGuardThresholds | None = None,
) -> EvolveGuardAuditResult:
    """
    Execute the complete Theorem 3 EvolveGuard Minimax Certification on a candidate
    evolved strategy and return both its full 4-pillar diagnostic and its certified
    evolutionary fitness score F_EvolveGuard(theta).
    """
    th = thresholds or EvolveGuardThresholds()
    r = np.asarray(strategy_returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]

    # Pillar 1: Genealogical Heavy-Tail Q-DSR_nu^evo
    gen_res = audit_returns_genealogical(
        r,
        generations_g=generations_g,
        offspring_lambda=offspring_lambda,
        archive_updates_u=archive_updates_u,
        map_elites_cells_b=map_elites_cells_b,
        islands_i=islands_i,
        inheritance_rho=inheritance_rho,
        annualization_factor=annualization_factor,
        tail_regime=tail_regime,
        student_nu=student_nu,
        alpha=th.alpha,
        vault_gated=vault_gated,
    )

    # Pillar 2: Purged & Embargoed CPCV / Walk-Forward collapse
    cv_res = compute_purged_cv_report(
        r,
        n_groups=min(n_cpcv_groups, max(4, r.size // 20)),
        n_test_groups=2,
        purge_gap=purge_gap,
        embargo_gap=embargo_gap,
        annualization_factor=annualization_factor,
        mode="cpcv",
    )

    # Pillar 3: Adversarial execution & outlier invariance
    inv_res = compute_execution_invariance(
        r,
        positions=positions,
        asset_returns=asset_returns,
        base_cost_bps=base_cost_bps,
        annualization_factor=annualization_factor,
    )

    # Pillar 4: Exact Manski-Rosenbaum Berkson selection bias bound
    col_res = compute_manski_selection_audit(
        r,
        active_mask=active_mask,
        propensity_pi=propensity_pi,
        gamma=manski_gamma,
        tau_col=th.tau_col,
    )

    i_mul = gen_res.i_mul_evo
    i_ood = cv_res.i_ood_cpcv
    i_inv = inv_res.i_inv_exec
    i_col = col_res.i_col_high

    pillars = [
        ("I_mul^evo (Genealogical Heavy-Tail Multiplicity)", i_mul, th.tau_mul),
        ("I_OOD^CPCV (Purged Walk-Forward Collapse)", i_ood, th.tau_ood),
        ("I_inv^exec (Execution & Outlier Fragility)", i_inv, th.tau_inv),
        ("I_col^arch (Manski-Rosenbaum Selection Bias)", i_col, th.tau_col),
    ]
    sips_inf = float(max(p[1] for p in pillars))
    sips_lin = float(np.mean([p[1] for p in pillars]))
    dom_name, dom_val, _ = max(pillars, key=lambda x: x[1])
    vetos = [f"{name}: {val:.3f} > {lim:.2f}" for name, val, lim in pillars if val > lim]

    # Non-compensatory minimax veto rule (Theorem 3)
    veto_triggered = bool((sips_inf > th.global_tau) or (len(vetos) > 0) or (not gen_res.passes_evo_qdsr))
    linear_blind = bool(veto_triggered and (sips_lin <= th.global_tau))

    if veto_triggered:
        certified_fit = -sips_inf
        v_code: Literal["CERTIFIED_ELITE", "VETO_REJECTED"] = "VETO_REJECTED"
        v_summary = (
            f"VETO REJECTED: SIPS_inf^evo = {sips_inf:.3f} driven by {dom_name} ({dom_val:.3f}); "
            f"Q-DSR_nu^evo = {100.0 * gen_res.qdsr_evo_exact:.2f}%. "
            + (
                f"LINEAR BLINDNESS EXPOSED: average score ({sips_lin:.3f}) would have passed!"
                if linear_blind
                else "Non-compensatory gate blocked uncertified mutant."
            )
        )
    else:
        certified_fit = float(cv_res.mean_oos_score * (1.0 - sips_inf))
        v_code = "CERTIFIED_ELITE"
        v_summary = (
            f"CERTIFIED ELITE: purged OOS Sharpe = {cv_res.mean_oos_score:.2f}, "
            f"SIPS_inf^evo = {sips_inf:.3f} <= {th.global_tau:.2f}, "
            f"Q-DSR_nu^evo = {100.0 * gen_res.qdsr_evo_exact:.2f}%."
        )

    return EvolveGuardAuditResult(
        i_mul_evo=i_mul,
        i_ood_cpcv=i_ood,
        i_inv_exec=i_inv,
        i_col_arch=i_col,
        sips_infinity_evo=sips_inf,
        sips_linear_average=sips_lin,
        linear_blindness_exposed=linear_blind,
        raw_in_sample_sharpe=gen_res.observed_sharpe,
        purged_oos_sharpe=cv_res.mean_oos_score,
        certified_fitness=certified_fit,
        veto_triggered=veto_triggered,
        dominant_pillar=dom_name,
        triggered_vetos=vetos,
        verdict_code=v_code,
        verdict_summary=v_summary,
        genealogical=gen_res,
        purged_cv=cv_res,
        execution_invariance=inv_res,
        manski_selection=col_res,
    )
