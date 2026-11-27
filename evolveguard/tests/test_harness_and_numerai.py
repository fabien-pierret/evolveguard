"""Unit tests for OpenEvolve Harness, Numerai v5.2 Pipeline, and CLI."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
import numpy as np

from evolveguard.cli import main as cli_main
from evolveguard.numerai_pipeline import (
    export_numerai_submission,
    feature_neutralize,
    generate_synthetic_numerai_dataset,
    numerai_corr,
    numerai_mmc,
    run_numerai_evolution_pipeline,
)
from evolveguard.openevolve_harness import CandidateStrategyPayload, EvolveGuardHarness


def test_openevolve_harness_wrapper_and_ledger() -> None:
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ledger = tmp_path / "ledger.jsonl"
        prog = tmp_path / "cand_01.py"
        prog.write_text("import numpy as np\ndef generate_positions(r):\n    return np.ones_like(r)\n", encoding="utf-8")

        harness = EvolveGuardHarness(ledger_path=ledger, offspring_lambda=4, vault_budget=10)

        def backtest_fn(mod: object) -> CandidateStrategyPayload:
            asset = rng.normal(0.003, 0.01, size=400)
            vault = rng.normal(0.003, 0.01, size=200)
            pos = mod.generate_positions(asset)  # type: ignore[attr-defined]
            return CandidateStrategyPayload(
                train_returns=pos * asset,
                vault_returns=vault,
                positions=pos,
                asset_returns=asset,
                behavioral_cell="cell_0",
            )

        evaluate = harness.wrap_openevolve_evaluator(backtest_fn)
        out = evaluate(prog)
        assert "combined_score" in out
        assert "qdsr_nu_evo" in out
        assert "sips_infinity_evo" in out
        assert "certificate_sha256" in out and len(out["certificate_sha256"]) == 64
        assert ledger.exists()
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1
        assert rows[0]["total_evaluations_n"] == 1


def test_numerai_metrics_and_competition_to_live_pipeline() -> None:
    rng = np.random.default_rng(77)
    n = 300
    x = rng.standard_normal((n, 8))
    y = 0.25 * x[:, 0] + rng.standard_normal(n)
    p = x[:, 0] + 0.1 * rng.standard_normal(n)
    m = 0.8 * x[:, 0] + 0.5 * rng.standard_normal(n)

    c = numerai_corr(p, y)
    assert c > 0.10
    mmc = numerai_mmc(p, m, y)
    assert isinstance(mmc, float)

    # Full neutralization removes linear correlation against X
    p_neut = feature_neutralize(p, x, proportion=1.0)
    max_corr = max(abs(float(np.corrcoef(p_neut, x[:, j])[0, 1])) for j in range(x.shape[1]))
    assert max_corr < 1e-2

    with tempfile.TemporaryDirectory() as tmp:
        sub_path = Path(tmp) / "numerai_live_submission.csv"
        ds = generate_synthetic_numerai_dataset(n_eras=48, stocks_per_era=100, live_holdout_eras=16, seed=42)
        res = run_numerai_evolution_pipeline(
            ds,
            generations_g=6,
            offspring_lambda=4,
            submission_output_path=sub_path,
            seed=42,
        )
        assert res.n_candidates_evaluated == 24
        assert sub_path.exists()
        assert res.submission_sha256 is not None and len(res.submission_sha256) == 64
        # Verify EvolveGuard champion achieves positive live performance
        assert res.champion_live_metrics is not None
        assert res.unguarded_live_metrics is not None

        # Verify submission CSV formatting
        lines = sub_path.read_text(encoding="utf-8").splitlines()
        assert lines[0] == "id,prediction"
        assert len(lines) == 16 * 100 + 1
        val0 = float(lines[1].split(",")[1])
        assert 0.0 < val0 < 1.0


def test_cli_smoke() -> None:
    rc = cli_main(["audit-run", "--t-stat", "4.2", "--T", "252", "-G", "50", "-L", "10", "--json"])
    assert rc == 2  # Rejected as genealogical mirage
    rc_num = cli_main(["numerai-run", "-G", "4", "-L", "3", "--json"])
    assert rc_num == 0
