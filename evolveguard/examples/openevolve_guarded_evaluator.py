"""
Drop-in OpenEvolve / MadEvolve `evaluator.py` template wrapped with EvolveGuard.

Usage with OpenEvolve CLI:
    python openevolve-run.py initial_strategy.py openevolve_guarded_evaluator.py --iterations 100
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from evolveguard import CandidateStrategyPayload, EvolveGuardHarness

# Shared stateful harness (persists genealogical ledger across all evolutionary iterations)
HARNESS = EvolveGuardHarness(
    ledger_path=Path("./evolveguard_run_ledger.jsonl"),
    offspring_lambda=10,
    map_elites_cells_b=16,
    islands_i=4,
    annualization_factor=252.0,
    purge_gap=5,
    embargo_gap=5,
    base_cost_bps=5.0,
    manski_gamma=1.5,
    cost_per_eval_usd=0.015,
    max_budget_usd=35.0,
    vault_budget=20,
)


def _load_market_splits() -> tuple[np.ndarray, np.ndarray]:
    """Replace with your real OHLCV/returns loader (train_returns, locked_vault_returns)."""
    rng = np.random.default_rng(42)
    train_asset = rng.standard_t(df=3.5, size=504) * 0.012
    vault_asset = rng.standard_t(df=3.5, size=252) * 0.012
    return train_asset, vault_asset


def _backtest_candidate(module: object) -> CandidateStrategyPayload:
    """
    Expects candidate program to expose `generate_positions(returns: np.ndarray) -> np.ndarray`
    returning positions in [-1, 1].
    """
    train_asset, vault_asset = _load_market_splits()
    gen_fn = getattr(module, "generate_positions")
    pos_train = np.clip(np.asarray(gen_fn(train_asset), dtype=np.float64), -1.0, 1.0)
    pos_vault = np.clip(np.asarray(gen_fn(vault_asset), dtype=np.float64), -1.0, 1.0)

    # Strict 1-bar causal shift so signal at t trades return at t+1
    pos_tr_shift = np.roll(pos_train, 1); pos_tr_shift[0] = 0.0
    pos_va_shift = np.roll(pos_vault, 1); pos_va_shift[0] = 0.0

    turnover_tr = np.abs(np.diff(pos_tr_shift, prepend=0.0))
    turnover_va = np.abs(np.diff(pos_va_shift, prepend=0.0))
    cost = 5.0 * 1e-4

    strat_tr = pos_tr_shift * train_asset - cost * turnover_tr
    strat_va = pos_va_shift * vault_asset - cost * turnover_va

    # Behavioral niche descriptor for MAP-Elites (turnover bucket x active ratio bucket)
    avg_turn = float(np.mean(turnover_tr))
    active_ratio = float(np.mean(np.abs(pos_tr_shift) > 0.05))
    cell = f"turn_{min(3, int(avg_turn * 10))}_act_{min(3, int(active_ratio * 4))}"

    return CandidateStrategyPayload(
        train_returns=strat_tr,
        vault_returns=strat_va,
        positions=pos_tr_shift,
        asset_returns=train_asset,
        active_mask=np.abs(pos_tr_shift) > 0.05,
        behavioral_cell=cell,
    )


# Exact OpenEvolve entrypoint signature: evaluate(program_path) -> dict
evaluate = HARNESS.wrap_openevolve_evaluator(_backtest_candidate)


if __name__ == "__main__":
    print("EvolveGuard OpenEvolve evaluator ready. Pass this file to `openevolve-run.py`.")
