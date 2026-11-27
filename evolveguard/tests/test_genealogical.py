"""Unit tests for Theorems 1 & 2 (genealogical.py) and Theorem 4 (stopping.py)."""

from __future__ import annotations

import math
import numpy as np

from evolveguard.genealogical import (
    audit_returns_genealogical,
    bldp_expected_max_gaussian,
    compute_genealogical_audit,
    estimate_tail_index_hill,
    expected_pos_max_sq_gaussian,
    log_hamming_ball_volume,
    ratchet_fixed_rho_ceiling,
    ratchet_rms_theory,
    single_big_jump_radial_quantile,
)
from evolveguard.stopping import OptimalStoppingController


def test_theorem1_ratchet_and_slepian_reversal() -> None:
    d, g, lam = 252, 50, 10
    n = g * lam
    static_max = bldp_expected_max_gaussian(float(n))
    ratchet_rms = ratchet_rms_theory(g, lam, d)
    assert ratchet_rms > 3.0 * static_max
    assert math.isclose(ratchet_rms, 10.30, rel_tol=0.03)

    # Slepian reversal: fixed-rho ceiling is strictly increasing in rho
    cap_50 = ratchet_fixed_rho_ceiling(0.50, lam, d)
    cap_85 = ratchet_fixed_rho_ceiling(0.85, lam, d)
    cap_95 = ratchet_fixed_rho_ceiling(0.95, lam, d)
    assert cap_50 < cap_85 < cap_95
    assert cap_95 > 2.5 * static_max


def test_theorem2_hamming_ball_and_single_big_jump() -> None:
    # Exact binomial sum for small N=10, U=2: C(10,0)+C(10,1)+C(10,2) = 1 + 10 + 45 = 56
    assert math.isclose(math.exp(log_hamming_ball_volume(10, 2)), 56.0, rel_tol=1e-12)
    # Overflow-safe for huge N=5000, U=100
    lm = log_hamming_ball_volume(5000, 100)
    assert math.isfinite(lm) and lm > 300.0

    # Single-big-jump Student-t3 quantile strictly exceeds Gaussian radial quantile
    q_g = single_big_jump_radial_quantile(0.05, 50, 10, 252, tail_regime="gaussian", student_nu=100.0)
    q_t3 = single_big_jump_radial_quantile(0.05, 50, 10, 252, tail_regime="student_t", student_nu=3.0)
    assert q_t3 > q_g


def test_genealogical_audit_exposes_madevolve_false_green_light() -> None:
    # A backtest with z=4.5 after G=50, lam=10 (N=500) under Student-t3
    # passes naive static Gaussian DSR(500) (~3.5), but MUST be rejected by EvolveGuard!
    res = compute_genealogical_audit(
        t_stat_observed=4.5,
        sample_size_t=252,
        generations_g=50,
        offspring_lambda=10,
        map_elites_cells_b=16,
        inheritance_rho=0.90,
        tail_regime="student_t",
        student_nu=3.0,
        alpha=0.05,
    )
    assert res.naive_static_passes is True
    assert res.passes_evo_qdsr is False
    assert res.false_green_light_trap is True
    assert res.slepian_reversal_detected is True
    assert res.verdict_code == "GENEALOGICAL_MIRAGE"


def test_hill_estimator_separates_heavy_tails_from_gaussian() -> None:
    rng = np.random.default_rng(123)
    g_ret = rng.standard_normal(2000)
    t3_ret = rng.standard_t(df=3.0, size=2000)
    nu_g, _ = estimate_tail_index_hill(g_ret)
    nu_t3, _ = estimate_tail_index_hill(t3_ret)
    assert nu_t3 < 5.5
    assert nu_g > nu_t3 + 3.0


def test_returns_audit_and_stopping_controller() -> None:
    rng = np.random.default_rng(7)
    r = rng.standard_t(df=3.5, size=300) * 0.01
    res = audit_returns_genealogical(r, generations_g=30, offspring_lambda=10)
    assert 0.0 <= res.qdsr_evo_exact <= 1.0
    assert res.passes_evo_qdsr is False

    ctrl = OptimalStoppingController(offspring_lambda=10, cost_per_eval_usd=0.02, min_generations=3, patience_window=3)
    stopped_at = None
    for g in range(1, 20):
        # Improvement continues through generation 3, then plateaus
        fit = 0.4 * g if g <= 3 else 1.2
        dec = ctrl.step(generation=g, certified_fitness=fit, archive_updates=min(g, 3))
        if dec.should_stop:
            stopped_at = g
            break
    assert stopped_at is not None and 5 <= stopped_at <= 7
    assert expected_pos_max_sq_gaussian(1) == 0.5
