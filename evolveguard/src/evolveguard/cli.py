"""Command-line interface for EvolveGuard (`evolveguard`)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .genealogical import compute_genealogical_audit
from .numerai_pipeline import run_numerai_evolution_pipeline
from .sips_gate import evaluate_evolveguard


def _load_returns_column(csv_path: Path, column: str | None = None) -> np.ndarray:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 6:
        raise ValueError(f"CSV {csv_path} must have at least 6 rows.")
    header = rows[0]
    try:
        float(header[0])
        has_header = False
        data_rows = rows
    except ValueError:
        has_header = True
        data_rows = rows[1:]

    col_idx = -1
    if has_header and column:
        if column not in header:
            raise ValueError(f"Column {column!r} not found in {header}")
        col_idx = header.index(column)
    else:
        for i in range(len(data_rows[0])):
            try:
                float(data_rows[0][i])
                col_idx = i
            except ValueError:
                continue
    if col_idx < 0:
        raise ValueError(f"No numeric column detected in {csv_path}")

    vals = []
    for r in data_rows:
        if col_idx < len(r):
            try:
                vals.append(float(r[col_idx]))
            except ValueError:
                continue
    return np.asarray(vals, dtype=np.float64)


def _print_result(obj: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=2))
        return
    print("=" * 72)
    print(f"EVOLVEGUARD VERDICT: {obj.get('verdict_code', obj.get('live_deployment_approved'))}")
    if "verdict_summary" in obj:
        print(obj["verdict_summary"])
    print("=" * 72)
    for k, v in obj.items():
        if isinstance(v, (int, float, str, bool)) and k != "verdict_summary":
            print(f"  {k:<32s}: {v}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evolveguard",
        description="Certified anti-overfitting evaluator for OpenEvolve / MadEvolve / SwarmEvolve & Numerai.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. Parametric genealogical audit
    g = sub.add_parser("audit-run", help="Audit an evolutionary LLM run (Theorems 1 & 2).")
    g.add_argument("--sharpe", type=float, default=None, help="Observed annualized Sharpe ratio.")
    g.add_argument("--t-stat", type=float, default=None, help="Observed standardized t-stat / z-score.")
    g.add_argument("--T", type=int, default=252, help="Sample size (periods).")
    g.add_argument("--d", type=int, default=None, help="Effective subspace dimension d <= T.")
    g.add_argument("--generations", "-G", type=int, default=50, help="Evolutionary generations G.")
    g.add_argument("--offspring", "-L", type=int, default=10, help="Offspring per generation lambda.")
    g.add_argument("--updates", "-U", type=int, default=None, help="Accepted archive updates U.")
    g.add_argument("--cells", "-B", type=int, default=16, help="MAP-Elites behavioral cells B.")
    g.add_argument("--islands", "-I", type=int, default=4, help="Island count I.")
    g.add_argument("--rho", type=float, default=0.85, help="Parent-child inheritance correlation rho.")
    g.add_argument("--tail", choices=["student_t", "gaussian"], default="student_t")
    g.add_argument("--nu", type=float, default=3.0, help="Student-t tail index nu.")
    g.add_argument("--alpha", type=float, default=0.05)
    g.add_argument("--vault-gated", action="store_true", help="Run used Thresholdout Validation Vault.")
    g.add_argument("--json", action="store_true", dest="as_json")

    # 2. Full 4-pillar CSV return audit
    c = sub.add_parser("audit-csv", help="Run full 4-pillar EvolveGuard minimax audit on a return CSV.")
    c.add_argument("csv_path", type=Path)
    c.add_argument("--column", type=str, default=None)
    c.add_argument("--generations", "-G", type=int, default=50)
    c.add_argument("--offspring", "-L", type=int, default=10)
    c.add_argument("--updates", "-U", type=int, default=None)
    c.add_argument("--cells", "-B", type=int, default=16)
    c.add_argument("--rho", type=float, default=0.85)
    c.add_argument("--annualization", type=float, default=252.0)
    c.add_argument("--purge", type=int, default=5)
    c.add_argument("--embargo", type=int, default=5)
    c.add_argument("--gamma", type=float, default=1.5)
    c.add_argument("--vault-gated", action="store_true")
    c.add_argument("--json", action="store_true", dest="as_json")

    # 3. Competition-to-Live Numerai demo/pipeline
    n = sub.add_parser("numerai-run", help="Run Competition-to-Live Numerai v5.2 EvolveGuard benchmark.")
    n.add_argument("--generations", "-G", type=int, default=12)
    n.add_argument("--offspring", "-L", type=int, default=6)
    n.add_argument("--purge-eras", type=int, default=4)
    n.add_argument("--embargo-eras", type=int, default=4)
    n.add_argument("--submission-out", type=Path, default=None)
    n.add_argument("--seed", type=int, default=20261127)
    n.add_argument("--json", action="store_true", dest="as_json")

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "audit-run":
        if args.sharpe is None and args.t_stat is None:
            parser.error("Provide either --sharpe or --t-stat.")
        res = compute_genealogical_audit(
            sharpe_observed=args.sharpe,
            t_stat_observed=args.t_stat,
            sample_size_t=args.T,
            effective_dim_d=args.d,
            generations_g=args.generations,
            offspring_lambda=args.offspring,
            archive_updates_u=args.updates,
            map_elites_cells_b=args.cells,
            islands_i=args.islands,
            inheritance_rho=args.rho,
            tail_regime=args.tail,
            student_nu=args.nu,
            alpha=args.alpha,
            vault_gated=args.vault_gated,
        )
        _print_result(res.to_dict(), args.as_json)
        return 0 if res.passes_evo_qdsr else 2

    if args.command == "audit-csv":
        rets = _load_returns_column(args.csv_path, column=args.column)
        res = evaluate_evolveguard(
            rets,
            generations_g=args.generations,
            offspring_lambda=args.offspring,
            archive_updates_u=args.updates,
            map_elites_cells_b=args.cells,
            inheritance_rho=args.rho,
            annualization_factor=args.annualization,
            purge_gap=args.purge,
            embargo_gap=args.embargo,
            manski_gamma=args.gamma,
            vault_gated=args.vault_gated,
        )
        _print_result(res.to_dict(), args.as_json)
        return 0 if not res.veto_triggered else 2

    if args.command == "numerai-run":
        res = run_numerai_evolution_pipeline(
            generations_g=args.generations,
            offspring_lambda=args.offspring,
            purge_eras=args.purge_eras,
            embargo_eras=args.embargo_eras,
            submission_output_path=args.submission_out,
            seed=args.seed,
        )
        if args.as_json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print("=" * 72)
            print("EVOLVEGUARD — NUMERAI v5.2 COMPETITION-TO-LIVE BENCHMARK")
            print("=" * 72)
            print(
                f"  Evaluated: {res.n_candidates_evaluated} | Certified: {res.n_certified_candidates} | "
                f"Live Approved: {res.live_deployment_approved}"
            )
            if res.champion_live_metrics and res.unguarded_live_metrics:
                print(
                    f"  EvolveGuard Champion  -> Purged OOS CORR Sharpe: {res.champion_oos_metrics.corr_sharpe:.3f} | "
                    f"LIVE CORR Sharpe: {res.champion_live_metrics.corr_sharpe:.3f} | "
                    f"LIVE MMC: {res.champion_live_metrics.mean_mmc:.4f} | "
                    f"Max Exposure: {res.champion_live_metrics.max_feature_exposure:.3f}"
                )
                print(
                    f"  Unguarded Winner      -> Purged OOS CORR Sharpe: {res.unguarded_oos_metrics.corr_sharpe:.3f} | "
                    f"LIVE CORR Sharpe: {res.unguarded_live_metrics.corr_sharpe:.3f} | "
                    f"LIVE MMC: {res.unguarded_live_metrics.mean_mmc:.4f} | "
                    f"Max Exposure: {res.unguarded_live_metrics.max_feature_exposure:.3f}"
                )
            if res.submission_path:
                print(f"  Verified Live Submission: {res.submission_path} (SHA-256: {res.submission_sha256[:16]}...)")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
