"""Unit tests for Purged/Embargoed CV, Thresholdout Vault, and Minimax SIPS Gate."""

from __future__ import annotations

import numpy as np

from evolveguard.purged_cv import (
    ThresholdoutVault,
    compute_purged_cv_report,
    generate_cpcv_splits,
    generate_era_purged_splits,
    generate_purged_walk_forward_splits,
)
from evolveguard.sips_gate import (
    compute_execution_invariance,
    compute_manski_selection_audit,
    evaluate_evolveguard,
)


def test_purged_splits_have_zero_overlap_and_exact_gap() -> None:
    wf = generate_purged_walk_forward_splits(300, n_splits=5, purge_gap=6, embargo_gap=4)
    assert len(wf) == 5
    for f in wf:
        assert int(np.max(f.train_indices)) <= int(np.min(f.test_indices)) - 6
        assert np.intersect1d(f.train_indices, f.test_indices).size == 0

    cpcv = generate_cpcv_splits(300, n_groups=6, n_test_groups=2, purge_gap=5, embargo_gap=5)
    assert len(cpcv) == 15  # C(6, 2)
    for f in cpcv:
        assert np.intersect1d(f.train_indices, f.test_indices).size == 0

    eras = np.repeat(np.arange(1, 61), 20)
    era_folds = generate_era_purged_splits(eras, n_splits=4, purge_eras=4, embargo_eras=4)
    assert len(era_folds) == 4
    for f in era_folds:
        assert int(np.max(eras[f.train_indices])) <= int(np.min(eras[f.test_indices])) - 4


def test_thresholdout_vault_conserves_budget_when_consistent() -> None:
    vault = ThresholdoutVault(threshold=0.30, sigma=0.05, budget=5, seed=99)
    for _ in range(10):
        dec = vault.evaluate(1.0, 1.01)
        assert dec.vault_budget_remaining <= 5
    # Consistent scores should rarely burn vault budget
    assert vault.vault_accesses < 5

    # Adversarial massive discrepancy burns budget and caps accesses at 5
    for _ in range(20):
        vault.evaluate(4.5, 0.0)
    assert vault.vault_accesses == 5
    assert vault.budget_remaining == 0


def test_minimax_sips_exposes_single_mode_cheating() -> None:
    rng = np.random.default_rng(42)
    # Construct a "lucky-spike" / single-mode fragile strategy: 99% zero/flat, 1% huge spikes
    r = rng.normal(0.0001, 0.004, size=500)
    r[[50, 150, 250, 350, 450]] = 0.08  # top 1% lucky days carry all profit
    inv = compute_execution_invariance(r, annualization_factor=252.0)
    assert inv.top_1pct_dropped_sharpe < 0.5 * inv.base_sharpe
    assert inv.i_inv_exec > 0.50

    # Construct a Berkson abstention strategy (only active 10% of days)
    r_berk = np.zeros(400)
    mask = np.zeros(400, dtype=bool)
    mask[:40] = True
    r_berk[:40] = rng.normal(0.01, 0.01, size=40)
    manski = compute_manski_selection_audit(r_berk, active_mask=mask, gamma=1.5)
    assert manski.active_fraction == 0.10
    assert manski.i_col_high >= 0.50

    # Full EvolveGuard audit must veto pure noise AND certify strong persistent signal
    r_noise = rng.standard_t(df=3.5, size=500) * 0.01
    res_noise = evaluate_evolveguard(r_noise, generations_g=40, offspring_lambda=10)
    assert res_noise.veto_triggered is True
    assert res_noise.certified_fitness < 0.0

    # Genuine strong persistent Gaussian-like alpha with low vault leakage
    r_true = rng.normal(0.004, 0.01, size=600)
    res_true = evaluate_evolveguard(
        r_true,
        generations_g=8,
        offspring_lambda=4,
        archive_updates_u=2,
        map_elites_cells_b=4,
        vault_gated=True,
        tail_regime="gaussian",
    )
    assert res_true.veto_triggered is False
    assert res_true.certified_fitness > 0.0
    cv = compute_purged_cv_report(r_true)
    assert cv.mean_oos_score > 2.0
