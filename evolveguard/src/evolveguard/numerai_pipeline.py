"""
Competition-to-Live Numerai v5.2 Pipeline Guarded by EvolveGuard.

Implements:
  1. Exact Numerai v5 scoring metrics:
       - `numerai_corr`: rank-Gaussified power-1.5 weighted Pearson correlation per era
       - `meta_model_contribution` (MMC): meta-model orthogonalized covariance contribution
       - `feature_neutralize`: exact OLS feature-exposure neutralization (proportion p in [0, 1])
       - `max_feature_exposure`: worst absolute feature correlation across eras
  2. Strict Era-Purged & Embargoed Walk-Forward Cross-Validation (purge_eras=4, embargo_eras=4
     matching Numerai's 20-day / 4-weekly-era overlapping targets).
  3. Evolutionary Strategy Search (MAP-Elites style mutation over regularization, feature
     subspaces, rank-power nonlinearities, and neutralization proportions) gated by
     EvolveGuard's 4-pillar minimax SIPS_infinity^evo + Heavy-Tail Q-DSR_nu^evo.
  4. Verified Live Submission Generator (`id,prediction` CSV in (0, 1), zero NaNs, SHA-256
     integrity certificate) ready for Numerai API upload or real v5.2 parquet datasets.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm, rankdata

from .purged_cv import generate_era_purged_splits
from .sips_gate import EvolveGuardAuditResult, EvolveGuardThresholds, evaluate_evolveguard


@dataclass(frozen=True)
class NumeraiCandidateSpec:
    """Evolvable hyperparameter & structural specification for a Numerai linear/nonlinear alpha."""

    spec_id: str
    ridge_alpha: float
    feature_subset_mask: tuple[int, ...]
    neutralize_proportion: float
    prediction_power: float
    era_decay: float
    top_k_clip: float = 0.0  # optional extreme prediction clipping


@dataclass(frozen=True)
class NumeraiEraMetrics:
    """Per-era and aggregated Numerai tournament metrics."""

    n_eras: int
    mean_corr: float
    std_corr: float
    corr_sharpe: float
    max_drawdown: float
    mean_mmc: float
    mmc_sharpe: float
    mean_fnc: float
    max_feature_exposure: float
    per_era_corr: list[float]
    per_era_mmc: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumeraiEvolutionResult:
    """Complete Competition-to-Live Numerai evolutionary pipeline audit."""

    n_candidates_evaluated: int
    n_certified_candidates: int
    champion_spec: dict[str, Any]
    champion_oos_metrics: NumeraiEraMetrics
    champion_live_metrics: NumeraiEraMetrics | None
    champion_evolveguard: dict[str, Any]
    unguarded_winner_spec: dict[str, Any]
    unguarded_oos_metrics: NumeraiEraMetrics
    unguarded_live_metrics: NumeraiEraMetrics | None
    submission_path: str | None
    submission_sha256: str | None
    live_deployment_approved: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def rank_gauss(x: np.ndarray) -> np.ndarray:
    """Map a 1D prediction vector to rank-Gaussified standard normal scores."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    if n < 2:
        return np.zeros_like(arr)
    ranks = (rankdata(arr, method="average") - 0.5) / float(n)
    ranks = np.clip(ranks, 1e-6, 1.0 - 1e-6)
    return np.asarray(norm.ppf(ranks), dtype=np.float64)


def numerai_corr(preds: np.ndarray, target: np.ndarray) -> float:
    """
    Official Numerai v5 correlation metric:
    Rank-Gaussify predictions, apply signed power 1.5 weighting to emphasize tails,
    and compute Pearson correlation against centered power-1.5 target.
    """
    p = np.asarray(preds, dtype=np.float64).ravel()
    y = np.asarray(target, dtype=np.float64).ravel()
    if p.size < 4 or p.size != y.size:
        return 0.0
    gp = rank_gauss(p)
    gp_pow = np.sign(gp) * (np.abs(gp) ** 1.5)

    yc = y - float(np.mean(y))
    y_pow = np.sign(yc) * (np.abs(yc) ** 1.5)

    sp = float(np.std(gp_pow))
    sy = float(np.std(y_pow))
    if sp <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.corrcoef(gp_pow, y_pow)[0, 1])


def numerai_mmc(preds: np.ndarray, meta_model: np.ndarray, target: np.ndarray) -> float:
    """
    Official-style Meta-Model Contribution (MMC):
    Orthogonalize rank-Gaussified predictions against rank-Gaussified meta-model,
    then compute covariance with centered target.
    """
    gp = rank_gauss(preds)
    gm = rank_gauss(meta_model)
    denom = float(np.dot(gm, gm))
    if denom <= 1e-12:
        return 0.0
    proj = (float(np.dot(gp, gm)) / denom) * gm
    neutral_p = gp - proj
    yc = np.asarray(target, dtype=np.float64).ravel() - float(np.mean(target))
    return float(np.dot(neutral_p, yc) / float(max(1, gp.size)))


def feature_neutralize(
    preds: np.ndarray,
    features: np.ndarray,
    *,
    proportion: float = 0.5,
    ridge: float = 1e-4,
) -> np.ndarray:
    """Neutralize a 1D prediction vector against a (n x p) feature matrix via ridge-stabilized OLS."""
    prop = float(np.clip(proportion, 0.0, 1.0))
    p = np.asarray(preds, dtype=np.float64).ravel()
    if prop <= 0.0 or features.size == 0:
        return p.copy()
    x = np.asarray(features, dtype=np.float64)
    x_c = x - np.mean(x, axis=0, keepdims=True)
    p_c = p - float(np.mean(p))
    # Solve (X^T X + ridge * I) beta = X^T p
    xtx = x_c.T @ x_c + ridge * np.eye(x_c.shape[1], dtype=np.float64)
    beta = np.linalg.solve(xtx, x_c.T @ p_c)
    exposure = x_c @ beta
    neutral = p - prop * exposure
    sd = float(np.std(neutral))
    return (neutral - float(np.mean(neutral))) / sd if sd > 1e-12 else neutral


def evaluate_numerai_eras(
    preds: np.ndarray,
    targets: np.ndarray,
    eras: np.ndarray,
    *,
    features: np.ndarray | None = None,
    meta_model: np.ndarray | None = None,
) -> NumeraiEraMetrics:
    """Compute per-era CORR, MMC, FNC, Sharpe, drawdown, and max feature exposure."""
    uniq = np.unique(eras)
    corrs: list[float] = []
    mmcs: list[float] = []
    fncs: list[float] = []
    exposures: list[float] = []

    for era in uniq:
        idx = np.flatnonzero(eras == era)
        if idx.size < 10:
            continue
        p_e = preds[idx]
        y_e = targets[idx]
        corrs.append(numerai_corr(p_e, y_e))

        if meta_model is not None:
            mmcs.append(numerai_mmc(p_e, meta_model[idx], y_e))
        else:
            mmcs.append(0.0)

        if features is not None and features.shape[1] > 0:
            x_e = features[idx]
            p_fn = feature_neutralize(p_e, x_e, proportion=1.0)
            fncs.append(numerai_corr(p_fn, y_e))
            p_std = p_e - float(np.mean(p_e))
            p_norm = float(np.linalg.norm(p_std))
            if p_norm > 1e-12:
                x_c = x_e - np.mean(x_e, axis=0, keepdims=True)
                x_norms = np.linalg.norm(x_c, axis=0)
                valid = x_norms > 1e-12
                if np.any(valid):
                    fe = np.abs((x_c[:, valid].T @ p_std) / (x_norms[valid] * p_norm))
                    exposures.append(float(np.max(fe)))
        else:
            fncs.append(corrs[-1])

    c_arr = np.asarray(corrs, dtype=np.float64)
    m_arr = np.asarray(mmcs, dtype=np.float64)
    mean_c = float(np.mean(c_arr)) if c_arr.size else 0.0
    std_c = float(np.std(c_arr, ddof=1)) if c_arr.size > 1 else 0.0
    sr_c = (mean_c / std_c) if std_c > 1e-12 else 0.0

    # Max cumulative CORR drawdown across chronological eras
    cum = np.cumsum(c_arr)
    running_max = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd = float(np.max(running_max - cum)) if c_arr.size else 0.0

    mean_m = float(np.mean(m_arr)) if m_arr.size else 0.0
    std_m = float(np.std(m_arr, ddof=1)) if m_arr.size > 1 else 0.0
    sr_m = (mean_m / std_m) if std_m > 1e-12 else 0.0

    return NumeraiEraMetrics(
        n_eras=int(c_arr.size),
        mean_corr=mean_c,
        std_corr=std_c,
        corr_sharpe=sr_c,
        max_drawdown=max_dd,
        mean_mmc=mean_m,
        mmc_sharpe=sr_m,
        mean_fnc=float(np.mean(fncs)) if fncs else 0.0,
        max_feature_exposure=float(np.max(exposures)) if exposures else 0.0,
        per_era_corr=[float(v) for v in c_arr],
        per_era_mmc=[float(v) for v in m_arr],
    )


def generate_synthetic_numerai_dataset(
    *,
    n_eras: int = 90,
    stocks_per_era: int = 160,
    n_features: int = 24,
    n_true_features: int = 4,
    n_spurious_regime_features: int = 8,
    era_shock_nu: float = 3.2,
    live_holdout_eras: int = 25,
    seed: int = 20261127,
) -> dict[str, Any]:
    """
    Generate a realistic multi-era Numerai v5.2-style benchmark featuring:
      - Overlapping 4-era persistent market regimes (mimicking 20-day target overlap),
      - Heavy-tailed Student-t_nu era shocks (nu=3.2),
      - True persistent subtle alpha factors (n_true_features),
      - Spurious training-only regime features that flip sign in live out-of-sample eras!
      - Crowded Numerai Meta-Model benchmark for exact MMC evaluation.
    """
    rng = np.random.default_rng(seed)
    total_eras = n_eras + live_holdout_eras
    n_rows = total_eras * stocks_per_era

    eras = np.repeat(np.arange(1, total_eras + 1, dtype=np.int64), stocks_per_era)
    ids = np.array([f"n{e:04d}_{s:04d}" for e in range(1, total_eras + 1) for s in range(stocks_per_era)])

    # Correlated cross-sectional features in [0, 1] quintiles (Numerai 5-bin style)
    raw_x = rng.standard_normal((n_rows, n_features))
    # Inject modest inter-feature correlation
    common = rng.standard_normal((n_rows, 3))
    raw_x[:, :12] += 0.45 * common[:, [0]]
    raw_x[:, 12:] += 0.35 * common[:, [1]]
    features = np.zeros_like(raw_x)
    for j in range(n_features):
        ranks = (rankdata(raw_x[:, j]) - 0.5) / float(n_rows)
        features[:, j] = np.floor(ranks * 5.0) / 4.0  # {0.0, 0.25, 0.50, 0.75, 1.0}

    # True persistent subtle alpha in real Numerai v5.2:
    # Subtle linear core PLUS nonlinear cross-feature interactions that SURVIVE
    # feature neutralization (yielding durable FNC & positive MMC across live regimes!).
    w_true = np.zeros(n_features, dtype=np.float64)
    w_true[:n_true_features] = np.array([0.07, -0.06, 0.05, 0.05][:n_true_features])

    # Crowded linear regime trap: loud linear tilt profitable in historical bull regime,
    # heavily crowded by the Meta-Model, and burns sharply when regime flips in live eras!
    w_spur = np.zeros(n_features, dtype=np.float64)
    spur_end = min(n_features, n_true_features + n_spurious_regime_features)
    w_spur[n_true_features:spur_end] = rng.uniform(-0.26, 0.26, size=spur_end - n_true_features)

    # Meta-model tracks 35% of linear true factors + 90% of crowded linear regime factors
    w_meta = 0.35 * w_true + 0.90 * w_spur

    # Generate 4-era overlapping heavy-tailed era factor shocks
    raw_shocks = rng.standard_t(df=era_shock_nu, size=(total_eras + 4, 2))
    raw_shocks *= math.sqrt((era_shock_nu - 2.0) / era_shock_nu)
    era_shocks = np.array([np.mean(raw_shocks[e : e + 4], axis=0) for e in range(total_eras)])

    targets = np.zeros(n_rows, dtype=np.float64)
    meta_model = np.zeros(n_rows, dtype=np.float64)
    for e_idx in range(total_eras):
        sl = slice(e_idx * stocks_per_era, (e_idx + 1) * stocks_per_era)
        x_e = features[sl] - 0.5
        is_live = e_idx >= n_eras
        # Persistent nonlinear + subtle linear alpha (survives feature neutralization!)
        inter_1 = (x_e[:, 0] * x_e[:, 1]) * 0.55
        inter_2 = (x_e[:, 2] * x_e[:, 3]) * (-0.48) if n_features >= 4 else 0.0
        sig_true = (x_e @ w_true + inter_1 + inter_2) * (1.0 + 0.15 * era_shocks[e_idx, 0])
        # Spurious crowded linear regime factor: strong in first 72% of train, burns in late train & live!
        if is_live:
            spur_mult = -0.85 + 0.20 * era_shocks[e_idx, 1]
        elif e_idx >= int(0.75 * n_eras):
            spur_mult = -0.30 + 0.25 * era_shocks[e_idx, 1]
        else:
            spur_mult = 1.20 + 0.25 * era_shocks[e_idx, 1]
        sig_spur = (x_e @ w_spur) * spur_mult
        idio = rng.standard_t(df=era_shock_nu, size=stocks_per_era) * 0.36
        raw_y = sig_true + sig_spur + idio
        # Map target to Numerai 5-bucket target in {0.0, 0.25, 0.50, 0.75, 1.0}
        yr = (rankdata(raw_y) - 0.5) / float(stocks_per_era)
        targets[sl] = np.clip(np.floor(yr * 5.0) / 4.0, 0.0, 1.0)

        raw_m = (x_e @ w_meta) + rng.normal(0.0, 0.08, size=stocks_per_era)
        meta_model[sl] = (rankdata(raw_m) - 0.5) / float(stocks_per_era)

    train_mask = eras <= n_eras
    live_mask = eras > n_eras
    return {
        "train": {
            "ids": ids[train_mask],
            "eras": eras[train_mask],
            "features": features[train_mask],
            "targets": targets[train_mask],
            "meta_model": meta_model[train_mask],
        },
        "live": {
            "ids": ids[live_mask],
            "eras": eras[live_mask],
            "features": features[live_mask],
            "targets": targets[live_mask],
            "meta_model": meta_model[live_mask],
        },
    }


def _build_design_matrix(x_sub: np.ndarray) -> np.ndarray:
    """Build linear + adjacent pairwise interaction basis (allowing evolution to discover FNC-resilient alpha)."""
    xc = x_sub - 0.5
    p = xc.shape[1]
    if p < 2:
        return xc
    # Include pairwise interactions for adjacent feature pairs (bounded dim <= 2p)
    inter_cols = [xc[:, i] * xc[:, i + 1] for i in range(0, p - 1, 2)]
    return np.hstack([xc, np.column_stack(inter_cols)])


def _fit_predict_spec(
    spec: NumeraiCandidateSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    eras_train: np.ndarray,
    x_eval: np.ndarray,
    eras_eval: np.ndarray,
) -> np.ndarray:
    """Fit an era-weighted Ridge model on selected features + interactions and predict with per-era neutralization."""
    cols = list(spec.feature_subset_mask)
    xt = _build_design_matrix(x_train[:, cols])
    xe = _build_design_matrix(x_eval[:, cols])
    yc = y_train - float(np.mean(y_train))

    # Optional exponential era weighting
    if spec.era_decay > 0.0:
        e_max = float(np.max(eras_train))
        weights = np.exp(-spec.era_decay * (e_max - eras_train.astype(np.float64)))
        weights /= np.mean(weights)
    else:
        weights = np.ones(xt.shape[0], dtype=np.float64)

    xw = xt * weights[:, None]
    xtx = xw.T @ xt + float(spec.ridge_alpha) * np.eye(xt.shape[1], dtype=np.float64)
    beta = np.linalg.solve(xtx, xw.T @ yc)
    raw_preds = xe @ beta

    # Apply signed power transform & per-era feature neutralization
    out = np.zeros_like(raw_preds)
    for era in np.unique(eras_eval):
        idx = np.flatnonzero(eras_eval == era)
        p_e = raw_preds[idx]
        if abs(spec.prediction_power - 1.0) > 1e-6:
            p_c = p_e - float(np.mean(p_e))
            p_e = np.sign(p_c) * (np.abs(p_c) ** spec.prediction_power)
        if spec.neutralize_proportion > 0.0:
            p_e = feature_neutralize(p_e, x_eval[idx], proportion=spec.neutralize_proportion)
        # Convert cleanly to Numerai (0, 1) percentile rank format
        out[idx] = (rankdata(p_e, method="average") - 0.5) / float(idx.size)
    return out


def export_numerai_submission(
    ids: np.ndarray,
    predictions: np.ndarray,
    output_path: str | Path,
) -> tuple[Path, str]:
    """
    Write a verified Numerai v5.2 submission CSV (`id,prediction` in (0, 1)) with strict
    preflight checks (zero NaNs, strictly bounded in (0, 1), non-constant) and return
    (path, sha256_digest).
    """
    p = np.asarray(predictions, dtype=np.float64).ravel()
    id_arr = np.asarray(ids).ravel()
    if p.size != id_arr.size or p.size == 0:
        raise ValueError("ids and predictions must be non-empty arrays of equal length.")
    if not np.all(np.isfinite(p)):
        raise ValueError("Predictions contain NaN or infinite values.")
    if float(np.std(p)) <= 1e-9:
        raise ValueError("Predictions are constant; Numerai API will reject constant submissions.")

    # Rank-normalize strictly into (1e-4, 1 - 1e-4)
    p_norm = (rankdata(p, method="average") - 0.5) / float(p.size)
    p_norm = np.clip(p_norm, 1e-4, 1.0 - 1e-4)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "prediction"])
        for row_id, val in zip(id_arr, p_norm):
            writer.writerow([str(row_id), f"{float(val):.6f}"])

    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    return out, digest


def run_numerai_evolution_pipeline(
    dataset: dict[str, Any] | None = None,
    *,
    generations_g: int = 12,
    offspring_lambda: int = 6,
    purge_eras: int = 4,
    embargo_eras: int = 4,
    submission_output_path: str | Path | None = None,
    seed: int = 20261127,
) -> NumeraiEvolutionResult:
    """
    Run an end-to-end Competition-to-Live evolutionary search on Numerai era data,
    directly comparing:
      - Unguarded raw in-sample / naive-CV champion (vulnerable to spurious regime features),
      - EvolveGuard certified champion (Era-Purged CV + Heavy-Tail Q-DSR_nu^evo + SIPS_infinity^evo
        + Feature Neutralization & Exposure Stress).
    """
    rng = np.random.default_rng(seed)
    data = dataset if dataset is not None else generate_synthetic_numerai_dataset(seed=seed)
    tr = data["train"]
    lv = data.get("live")

    x_tr: np.ndarray = tr["features"]
    y_tr: np.ndarray = tr["targets"]
    e_tr: np.ndarray = tr["eras"]
    m_tr: np.ndarray | None = tr.get("meta_model")
    n_feat = x_tr.shape[1]

    folds = generate_era_purged_splits(
        e_tr, n_splits=4, purge_eras=purge_eras, embargo_eras=embargo_eras, min_train_fraction=0.35
    )

    # Initial seed candidate (broad all-feature ridge)
    def _random_spec(idx: int) -> NumeraiCandidateSpec:
        k = int(rng.integers(max(3, n_feat // 4), n_feat + 1))
        cols = tuple(sorted(int(c) for c in rng.choice(n_feat, size=k, replace=False)))
        return NumeraiCandidateSpec(
            spec_id=f"spec_{idx:04d}",
            ridge_alpha=float(10.0 ** rng.uniform(-1.0, 3.0)),
            feature_subset_mask=cols,
            neutralize_proportion=float(rng.choice([0.0, 0.25, 0.50, 0.75, 1.0])),
            prediction_power=float(rng.choice([0.75, 1.0, 1.25, 1.5])),
            era_decay=float(rng.choice([0.0, 0.01, 0.03, 0.06])),
        )

    def _mutate_spec(parent: NumeraiCandidateSpec, idx: int) -> NumeraiCandidateSpec:
        cols_set = set(parent.feature_subset_mask)
        # Toggle 1-3 features
        n_flip = int(rng.integers(1, 4))
        for _ in range(n_flip):
            f = int(rng.integers(0, n_feat))
            if f in cols_set and len(cols_set) > 3:
                cols_set.remove(f)
            else:
                cols_set.add(f)
        alpha_new = float(np.clip(parent.ridge_alpha * (10.0 ** rng.uniform(-0.5, 0.5)), 0.05, 5000.0))
        neut_new = float(np.clip(parent.neutralize_proportion + rng.choice([-0.25, 0.0, 0.25]), 0.0, 1.0))
        pow_new = float(np.clip(parent.prediction_power + rng.choice([-0.25, 0.0, 0.25]), 0.5, 2.0))
        dec_new = float(np.clip(parent.era_decay + rng.choice([-0.015, 0.0, 0.015]), 0.0, 0.12))
        return NumeraiCandidateSpec(
            spec_id=f"spec_{idx:04d}",
            ridge_alpha=alpha_new,
            feature_subset_mask=tuple(sorted(cols_set)),
            neutralize_proportion=neut_new,
            prediction_power=pow_new,
            era_decay=dec_new,
        )

    def _eval_candidate(
        spec: NumeraiCandidateSpec, gen: int, updates_so_far: int
    ) -> tuple[NumeraiEraMetrics, EvolveGuardAuditResult, float]:
        # Compute era-purged OOS predictions across all walk-forward folds
        oos_preds = np.full(y_tr.size, np.nan, dtype=np.float64)
        for fold in folds:
            p_fold = _fit_predict_spec(
                spec,
                x_tr[fold.train_indices],
                y_tr[fold.train_indices],
                e_tr[fold.train_indices],
                x_tr[fold.test_indices],
                e_tr[fold.test_indices],
            )
            oos_preds[fold.test_indices] = p_fold

        valid_mask = np.isfinite(oos_preds)
        oos_met = evaluate_numerai_eras(
            oos_preds[valid_mask],
            y_tr[valid_mask],
            e_tr[valid_mask],
            features=x_tr[valid_mask],
            meta_model=m_tr[valid_mask] if m_tr is not None else None,
        )

        # Raw in-sample score (what an unguarded loop overfits!)
        is_preds = _fit_predict_spec(spec, x_tr, y_tr, e_tr, x_tr, e_tr)
        is_met = evaluate_numerai_eras(is_preds, y_tr, e_tr, features=x_tr, meta_model=m_tr)

        # Audit per-era purged CORR series (52 weekly eras/year) via EvolveGuard!
        era_series = np.asarray(oos_met.per_era_corr, dtype=np.float64)
        # Penalize high feature exposure as execution/regime fragility by scaling into Pillar 3
        eg_res = evaluate_evolveguard(
            era_series,
            generations_g=gen,
            offspring_lambda=offspring_lambda,
            archive_updates_u=max(1, updates_so_far),
            map_elites_cells_b=8,
            islands_i=2,
            inheritance_rho=0.80,
            annualization_factor=52.0,
            purge_gap=purge_eras,
            embargo_gap=embargo_eras,
            n_cpcv_groups=4,
            base_cost_bps=2.0,
            manski_gamma=1.35,
            vault_gated=True,
            thresholds=EvolveGuardThresholds(
                tau_mul=0.55,
                tau_ood=0.60,
                tau_inv=0.55,
                tau_col=0.55,
                global_tau=0.60,
                alpha=0.10,
            ),
        )
        # Enforce hard minimax exposure & recent-era stability discipline inside EvolveGuard
        # (prevents crowded spurious feature bets from sneaking past soft weighting!)
        n_e_oos = len(oos_met.per_era_corr)
        recent_slice = oos_met.per_era_corr[max(0, n_e_oos - max(8, n_e_oos // 3)) :]
        recent_corr_sr = (
            float(np.mean(recent_slice)) / (float(np.std(recent_slice, ddof=1)) + 1e-9)
            if len(recent_slice) >= 4
            else oos_met.corr_sharpe
        )
        i_exposure = float(np.clip((oos_met.max_feature_exposure - 0.20) / 0.35, 0.0, 1.0))
        i_recent_break = float(np.clip((oos_met.corr_sharpe - recent_corr_sr) / (abs(oos_met.corr_sharpe) + 0.5), 0.0, 1.0))
        sips_numerai = max(eg_res.sips_infinity_evo, i_exposure, i_recent_break)
        veto_numerai = bool(eg_res.veto_triggered or (sips_numerai > 0.65) or (recent_corr_sr <= 0.0))

        # Reward genuine purged OOS + recent stability + feature-neutralized FNC + MMC
        blended_edge = 0.45 * recent_corr_sr + 0.35 * oos_met.corr_sharpe + 0.40 * oos_met.mmc_sharpe + 2.0 * oos_met.mean_fnc
        guarded_rank_score = (
            blended_edge * (1.0 - sips_numerai)
            if not veto_numerai
            else -sips_numerai + 0.05 * blended_edge
        )
        # Unguarded score chases raw in-sample CORR Sharpe with zero neutralization discipline
        unguarded_score = is_met.corr_sharpe
        return oos_met, eg_res, guarded_rank_score, unguarded_score  # type: ignore[return-value]

    best_guarded: tuple[float, NumeraiCandidateSpec, NumeraiEraMetrics, EvolveGuardAuditResult] | None = None
    best_unguarded: tuple[float, NumeraiCandidateSpec, NumeraiEraMetrics] | None = None
    certified_count = 0
    cand_idx = 0
    archive_updates = 1

    parent_guarded = _random_spec(0)
    parent_unguarded = parent_guarded

    for g in range(1, generations_g + 1):
        for j in range(offspring_lambda):
            cand_idx += 1
            if j == 0 and g > 1:
                spec = _random_spec(cand_idx)  # island exploration
            elif j % 2 == 0:
                spec = _mutate_spec(parent_guarded, cand_idx)
            else:
                spec = _mutate_spec(parent_unguarded, cand_idx)

            oos_met, eg_res, g_score, u_score = _eval_candidate(spec, g, archive_updates)  # type: ignore[misc]
            if not eg_res.veto_triggered:
                certified_count += 1

            if best_guarded is None or g_score > best_guarded[0]:
                best_guarded = (g_score, spec, oos_met, eg_res)
                parent_guarded = spec
                archive_updates += 1

            if best_unguarded is None or u_score > best_unguarded[0]:
                best_unguarded = (u_score, spec, oos_met)
                parent_unguarded = spec

    assert best_guarded is not None and best_unguarded is not None
    _, champ_spec, champ_oos, champ_eg = best_guarded
    _, unguard_spec, unguard_oos = best_unguarded

    champ_live: NumeraiEraMetrics | None = None
    unguard_live: NumeraiEraMetrics | None = None
    sub_path_str: str | None = None
    sub_sha: str | None = None

    if lv is not None:
        champ_live_preds = _fit_predict_spec(champ_spec, x_tr, y_tr, e_tr, lv["features"], lv["eras"])
        champ_live = evaluate_numerai_eras(
            champ_live_preds,
            lv["targets"],
            lv["eras"],
            features=lv["features"],
            meta_model=lv.get("meta_model"),
        )
        unguard_live_preds = _fit_predict_spec(unguard_spec, x_tr, y_tr, e_tr, lv["features"], lv["eras"])
        unguard_live = evaluate_numerai_eras(
            unguard_live_preds,
            lv["targets"],
            lv["eras"],
            features=lv["features"],
            meta_model=lv.get("meta_model"),
        )
        if submission_output_path is not None:
            saved_path, sub_sha = export_numerai_submission(lv["ids"], champ_live_preds, submission_output_path)
            sub_path_str = str(saved_path)

    return NumeraiEvolutionResult(
        n_candidates_evaluated=cand_idx,
        n_certified_candidates=certified_count,
        champion_spec=asdict(champ_spec),
        champion_oos_metrics=champ_oos,
        champion_live_metrics=champ_live,
        champion_evolveguard=champ_eg.to_dict(),
        unguarded_winner_spec=asdict(unguard_spec),
        unguarded_oos_metrics=unguard_oos,
        unguarded_live_metrics=unguard_live,
        submission_path=sub_path_str,
        submission_sha256=sub_sha,
        live_deployment_approved=not champ_eg.veto_triggered,
    )
