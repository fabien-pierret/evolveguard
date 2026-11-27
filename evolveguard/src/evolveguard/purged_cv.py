"""
Purged & Embargoed Walk-Forward / Combinatorial Purged Cross-Validation (CPCV)
and Adaptive Thresholdout Validation Vault (Dwork et al. 2015) for EvolveGuard.

Eliminates:
  1. Overlapping-horizon label leakage (critical for Numerai 20-day / 4-era overlapping targets
     and multi-day trading signals, López de Prado 2018).
  2. Post-test serial correlation spillover via explicit embargo windows.
  3. Continuous adaptive leakage into LLM prompts via Thresholdout binary/noisy promotion gating.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PurgedFold:
    """Single chronological purged-and-embargoed train/test split."""

    fold_id: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    purged_count: int
    embargoed_count: int


@dataclass(frozen=True)
class PurgedCvReport:
    """Out-of-sample stability and Probability of Backtest Overfitting (PBO) summary."""

    n_samples: int
    n_folds: int
    purge_gap: int
    embargo_gap: int
    is_scores: list[float]
    oos_scores: list[float]
    mean_is_score: float
    mean_oos_score: float
    std_oos_score: float
    worst_oos_score: float
    is_to_oos_degradation: float
    pbo_fraction_negative_oos: float
    i_ood_cpcv: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_purged_walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    purge_gap: int = 5,
    embargo_gap: int = 5,
    min_train_fraction: float = 0.30,
) -> list[PurgedFold]:
    """
    Generate strictly chronological expanding-window walk-forward splits with explicit
    temporal purging before each test block and embargo after it.
    """
    if n_samples < 20:
        raise ValueError(f"n_samples must be >= 20, got {n_samples}")
    k = max(2, int(n_splits))
    purge = max(0, int(purge_gap))
    embargo = max(0, int(embargo_gap))

    start_test = max(purge + 5, int(round(n_samples * min_train_fraction)))
    rem = n_samples - start_test
    block = max(4, rem // k)

    folds: list[PurgedFold] = []
    for i in range(k):
        t_start = start_test + i * block
        t_end = n_samples if i == k - 1 else min(n_samples, t_start + block)
        if t_end - t_start < 3:
            continue
        train_end = max(0, t_start - purge)
        if train_end < 5:
            continue
        train_idx = np.arange(0, train_end, dtype=np.int64)
        test_idx = np.arange(t_start, t_end, dtype=np.int64)
        folds.append(
            PurgedFold(
                fold_id=i,
                train_indices=train_idx,
                test_indices=test_idx,
                purged_count=min(purge, t_start),
                embargoed_count=min(embargo, max(0, n_samples - t_end)),
            )
        )
    if not folds:
        raise ValueError("Unable to construct valid purged walk-forward splits with given parameters.")
    return folds


def generate_cpcv_splits(
    n_samples: int,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_gap: int = 5,
    embargo_gap: int = 5,
) -> list[PurgedFold]:
    """
    Generate Combinatorial Purged Cross-Validation (CPCV) splits across `n_groups`
    contiguous chronological blocks, testing every C(n_groups, n_test_groups) combination
    while purging `purge_gap` samples before every test group and embargoing `embargo_gap`
    samples after every test group.
    """
    if n_samples < n_groups * 4:
        raise ValueError(f"n_samples={n_samples} too small for n_groups={n_groups}")
    edges = np.linspace(0, n_samples, n_groups + 1, dtype=np.int64)
    group_ranges = [(int(edges[i]), int(edges[i + 1])) for i in range(n_groups)]
    purge = max(0, int(purge_gap))
    embargo = max(0, int(embargo_gap))

    folds: list[PurgedFold] = []
    for fold_id, test_combo in enumerate(itertools.combinations(range(n_groups), n_test_groups)):
        test_mask = np.zeros(n_samples, dtype=bool)
        purge_mask = np.zeros(n_samples, dtype=bool)
        embargo_mask = np.zeros(n_samples, dtype=bool)
        for g_idx in test_combo:
            s, e = group_ranges[g_idx]
            test_mask[s:e] = True
            if purge > 0:
                purge_mask[max(0, s - purge) : s] = True
            if embargo > 0:
                embargo_mask[e : min(n_samples, e + embargo)] = True

        excluded = test_mask | purge_mask | embargo_mask
        train_idx = np.flatnonzero(~excluded)
        test_idx = np.flatnonzero(test_mask)
        if train_idx.size < 5 or test_idx.size < 3:
            continue
        folds.append(
            PurgedFold(
                fold_id=fold_id,
                train_indices=train_idx,
                test_indices=test_idx,
                purged_count=int(np.sum(purge_mask & (~test_mask))),
                embargoed_count=int(np.sum(embargo_mask & (~test_mask))),
            )
        )
    return folds


def generate_era_purged_splits(
    eras: np.ndarray,
    *,
    n_splits: int = 5,
    purge_eras: int = 4,
    embargo_eras: int = 4,
    min_train_fraction: float = 0.35,
) -> list[PurgedFold]:
    """
    Era-aligned Purged & Embargoed Walk-Forward splits tailored for Numerai tournaments
    (where weekly eras have 20-day / 4-era forward-return overlap, so purge_eras >= 4
    and embargo_eras >= 4 strictly eliminate target leakage).
    """
    era_arr = np.asarray(eras)
    uniq_eras = np.unique(era_arr)
    n_eras = uniq_eras.size
    if n_eras < 12:
        raise ValueError(f"Need at least 12 distinct eras for era-purged CV, got {n_eras}")

    start_e = max(purge_eras + 4, int(round(n_eras * min_train_fraction)))
    block = max(2, (n_eras - start_e) // max(2, int(n_splits)))
    folds: list[PurgedFold] = []
    for i in range(max(2, int(n_splits))):
        e_start = start_e + i * block
        e_end = n_eras if i == int(n_splits) - 1 else min(n_eras, e_start + block)
        if e_end - e_start < 1:
            continue
        train_e_end = max(0, e_start - purge_eras)
        if train_e_end < 4:
            continue
        train_era_set = uniq_eras[:train_e_end]
        test_era_set = uniq_eras[e_start:e_end]
        train_idx = np.flatnonzero(np.isin(era_arr, train_era_set))
        test_idx = np.flatnonzero(np.isin(era_arr, test_era_set))
        folds.append(
            PurgedFold(
                fold_id=i,
                train_indices=train_idx,
                test_indices=test_idx,
                purged_count=min(purge_eras, e_start),
                embargoed_count=min(embargo_eras, max(0, n_eras - e_end)),
            )
        )
    return folds


def compute_purged_cv_report(
    returns: np.ndarray,
    *,
    n_groups: int = 6,
    n_test_groups: int = 2,
    purge_gap: int = 5,
    embargo_gap: int = 5,
    annualization_factor: float = 252.0,
    mode: str = "cpcv",
) -> PurgedCvReport:
    """
    Evaluate a strategy's return stream across Purged Walk-Forward or CPCV splits
    to compute Pillar 2 (I_OOD^CPCV) capturing out-of-sample degradation and PBO.
    """
    r = np.asarray(returns, dtype=np.float64).ravel()
    r = r[np.isfinite(r)]
    if mode == "walk_forward":
        folds = generate_purged_walk_forward_splits(
            r.size, n_splits=max(2, n_groups - 1), purge_gap=purge_gap, embargo_gap=embargo_gap
        )
    else:
        folds = generate_cpcv_splits(
            r.size,
            n_groups=n_groups,
            n_test_groups=n_test_groups,
            purge_gap=purge_gap,
            embargo_gap=embargo_gap,
        )

    def _sr(x: np.ndarray) -> float:
        if x.size < 3:
            return 0.0
        sd = float(np.std(x, ddof=1))
        return math.sqrt(annualization_factor) * float(np.mean(x)) / sd if sd > 1e-12 else 0.0

    is_scores = [_sr(r[f.train_indices]) for f in folds]
    oos_scores = [_sr(r[f.test_indices]) for f in folds]

    mean_is = float(np.mean(is_scores))
    mean_oos = float(np.mean(oos_scores))
    std_oos = float(np.std(oos_scores, ddof=1)) if len(oos_scores) > 1 else 0.0
    worst_oos = float(np.min(oos_scores))

    # IS-to-OOS collapse ratio in [0, 1]
    if mean_is <= 1e-6:
        degrad = 1.0 if mean_oos <= 0.0 else 0.0
    else:
        degrad = float(np.clip((mean_is - mean_oos) / (abs(mean_is) + 1e-6), 0.0, 1.0))

    # Chronological walk-forward tail check (catches non-stationary regime breaks where
    # early training blocks look strong but recent live-like blocks turn negative!)
    split_pt = max(10, int(round(0.65 * r.size)))
    early_sr = _sr(r[: max(4, split_pt - purge_gap)])
    recent_sr = _sr(r[split_pt:])
    if early_sr > 0.5 and recent_sr <= 0.0:
        regime_break = float(np.clip((early_sr - recent_sr) / (abs(early_sr) + 0.5), 0.65, 1.0))
    elif early_sr > 0.5:
        regime_break = float(np.clip((early_sr - recent_sr) / (abs(early_sr) + 0.5), 0.0, 1.0)) * 0.5
    else:
        regime_break = 0.0

    # Empirical PBO proxy: fraction of purged folds with non-positive OOS Sharpe or severe collapse
    pbo_neg = float(np.mean([1.0 if s <= 0.0 else 0.0 for s in oos_scores]))
    # Penalize fold-to-fold instability when worst fold collapses deeply below zero
    instability = float(np.clip(std_oos / (abs(mean_oos) + 1.0), 0.0, 1.0)) if mean_oos > 0 else 1.0
    i_ood = float(np.clip(max(degrad, pbo_neg, regime_break, 0.5 * degrad + 0.5 * instability), 0.0, 1.0))

    return PurgedCvReport(
        n_samples=r.size,
        n_folds=len(folds),
        purge_gap=purge_gap,
        embargo_gap=embargo_gap,
        is_scores=is_scores,
        oos_scores=oos_scores,
        mean_is_score=mean_is,
        mean_oos_score=mean_oos,
        std_oos_score=std_oos,
        worst_oos_score=worst_oos,
        is_to_oos_degradation=degrad,
        pbo_fraction_negative_oos=pbo_neg,
        i_ood_cpcv=i_ood,
    )


@dataclass(frozen=True)
class ThresholdoutDecision:
    """Audit trace of a single Thresholdout Validation Vault query."""

    query_index: int
    reported_score: float
    vault_accessed: bool
    vault_budget_remaining: int
    promoted: bool


class ThresholdoutVault:
    """
    Reusable Holdout / Thresholdout Validation Vault (Dwork et al., Science 2015)
    adapted for evolutionary LLM search loops.

    When |S_train - S_vault| <= threshold + gamma_noise: returns S_train without
    spending validation privacy budget (zero vault leakage!).
    When discrepancy exceeds threshold: spends 1 vault budget unit and returns
    a Laplace-perturbed vault score, capping total adaptive vault promotions to `budget`.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.25,
        sigma: float = 0.08,
        budget: int = 25,
        seed: int = 20261127,
    ) -> None:
        self.threshold = float(threshold)
        self.sigma = max(1e-6, float(sigma))
        self.budget = max(1, int(budget))
        self._rng = np.random.default_rng(seed)
        self._gamma = float(self._rng.laplace(0.0, 2.0 * self.sigma))
        self.queries_total = 0
        self.vault_accesses = 0
        self.best_reported = -math.inf

    @property
    def budget_remaining(self) -> int:
        return max(0, self.budget - self.vault_accesses)

    def evaluate(self, train_score: float, vault_score: float) -> ThresholdoutDecision:
        """Gate a candidate's train vs. vault score through the Thresholdout channel."""
        self.queries_total += 1
        tr = float(train_score)
        va = float(vault_score)

        if self.budget_remaining <= 0:
            # Budget exhausted: refuse to reveal vault information; return penalized score
            return ThresholdoutDecision(
                query_index=self.queries_total,
                reported_score=min(tr, 0.0),
                vault_accessed=False,
                vault_budget_remaining=0,
                promoted=False,
            )

        eta = float(self._rng.laplace(0.0, 4.0 * self.sigma))
        if abs(tr - va) <= self.threshold + self._gamma + eta:
            reported = tr
            accessed = False
        else:
            self.vault_accesses += 1
            reported = va + float(self._rng.laplace(0.0, self.sigma))
            self._gamma = float(self._rng.laplace(0.0, 2.0 * self.sigma))
            accessed = True

        promoted = reported > self.best_reported
        if promoted:
            self.best_reported = reported

        return ThresholdoutDecision(
            query_index=self.queries_total,
            reported_score=reported,
            vault_accessed=accessed,
            vault_budget_remaining=self.budget_remaining,
            promoted=promoted,
        )
