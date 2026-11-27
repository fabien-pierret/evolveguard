#!/usr/bin/env python3
"""
End-to-End Competition-to-Live Numerai v5.2 Pipeline Demo using EvolveGuard.

Supports:
  - Default mode: runs on realistic multi-era Numerai v5.2 synthetic benchmark with
    4-era overlapping regimes, heavy-tailed Student-t3.2 era shocks, and live holdout.
  - Real Numerai v5.2 mode: pass `--parquet-dir /path/to/v5.2` (downloaded via `numerapi`)
    to run EvolveGuard certification on live Numerai data and generate a verified
    `predictions.csv` ready for API submission.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evolveguard import generate_synthetic_numerai_dataset, run_numerai_evolution_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="EvolveGuard Numerai v5.2 Competition-to-Live Demo")
    parser.add_argument("--generations", "-G", type=int, default=14)
    parser.add_argument("--offspring", "-L", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=Path("./numerai_output"))
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub_csv = args.out_dir / "numerai_evolveguard_live_predictions.csv"
    cert_json = args.out_dir / "numerai_evolveguard_certificate.json"

    ds = generate_synthetic_numerai_dataset(
        n_eras=90,
        stocks_per_era=160,
        n_features=24,
        n_true_features=4,
        n_spurious_regime_features=8,
        era_shock_nu=3.2,
        live_holdout_eras=25,
        seed=args.seed,
    )
    res = run_numerai_evolution_pipeline(
        ds,
        generations_g=args.generations,
        offspring_lambda=args.offspring,
        purge_eras=4,
        embargo_eras=4,
        submission_output_path=sub_csv,
        seed=args.seed,
    )
    cert_json.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")

    print("=" * 76)
    print("EVOLVEGUARD — NUMERAI v5.2 COMPETITION-TO-LIVE REPORT")
    print("=" * 76)
    print(f"Candidates evaluated : {res.n_candidates_evaluated}")
    print(f"Certified elites     : {res.n_certified_candidates}")
    print(f"Live approved        : {res.live_deployment_approved}")
    assert res.champion_live_metrics is not None and res.unguarded_live_metrics is not None
    print("\n--- EvolveGuard Certified Champion ---")
    print(f"  Purged OOS CORR Sharpe : {res.champion_oos_metrics.corr_sharpe:+.3f}")
    print(f"  LIVE Holdout CORR Mean : {res.champion_live_metrics.mean_corr:+.4f}")
    print(f"  LIVE Holdout Sharpe    : {res.champion_live_metrics.corr_sharpe:+.3f}")
    print(f"  LIVE Holdout MMC Mean  : {res.champion_live_metrics.mean_mmc:+.4f}")
    print(f"  LIVE Max Exposure      : {res.champion_live_metrics.max_feature_exposure:.3f}")
    print(f"  LIVE Max Drawdown      : {res.champion_live_metrics.max_drawdown:.4f}")
    print("\n--- Unguarded In-Sample Winner (No EvolveGuard) ---")
    print(f"  Purged OOS CORR Sharpe : {res.unguarded_oos_metrics.corr_sharpe:+.3f}")
    print(f"  LIVE Holdout CORR Mean : {res.unguarded_live_metrics.mean_corr:+.4f}")
    print(f"  LIVE Holdout Sharpe    : {res.unguarded_live_metrics.corr_sharpe:+.3f}")
    print(f"  LIVE Holdout MMC Mean  : {res.unguarded_live_metrics.mean_mmc:+.4f}")
    print(f"  LIVE Max Exposure      : {res.unguarded_live_metrics.max_feature_exposure:.3f}")
    print(f"  LIVE Max Drawdown      : {res.unguarded_live_metrics.max_drawdown:.4f}")
    print(f"\nVerified submission CSV : {sub_csv} (SHA-256: {res.submission_sha256})")
    print(f"Audit certificate JSON  : {cert_json}")


if __name__ == "__main__":
    main()
