"""
Plug-and-Play Anti-Overfitting Evaluator Harness for:
  - OpenEvolve (algorithmicsuperintelligence/openevolve)
  - MadEvolve (arXiv:2605.23007)
  - QuantEvolve (arXiv:2510.18569)
  - ShinkaEvolve (arXiv:2509.19349)
  - SwarmEvolve (arXiv:2611.08483)

Provides:
  1. Stateful JSONL genealogical ledger tracking total evaluations N, accepted archive
     promotions U, MAP-Elites behavioral cells B, empirical parent-child correlation rho,
     and Thresholdout Validation Vault budget U_vault.
  2. Drop-in OpenEvolve `evaluate(program_path)` & Cascade (`evaluate_stage1`, `evaluate_stage2`)
     interface returning bottlenecked diagnostic artifacts (zero raw vault leakage!).
  3. Cryptographic SHA-256 certification digest for every passing elite.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .purged_cv import ThresholdoutVault
from .sips_gate import EvolveGuardAuditResult, EvolveGuardThresholds, evaluate_evolveguard
from .stopping import OptimalStoppingController, StoppingDecision


@dataclass(frozen=True)
class CandidateStrategyPayload:
    """Standardized output expected from a user backtest / strategy evaluation function."""

    train_returns: np.ndarray
    vault_returns: np.ndarray | None = None
    positions: np.ndarray | None = None
    asset_returns: np.ndarray | None = None
    active_mask: np.ndarray | None = None
    behavioral_cell: str = "default"
    parent_id: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class HarnessEvaluationOutput:
    """OpenEvolve-compatible evaluation payload with EvolveGuard certification."""

    candidate_id: str
    code_sha256: str
    generation: int
    total_evaluations_n: int
    archive_updates_u: int
    vault_accesses: int
    combined_score: float
    certified_fitness: float
    raw_in_sample_sharpe: float
    purged_oos_sharpe: float
    qdsr_nu_evo: float
    sips_infinity_evo: float
    veto_triggered: bool
    should_stop: bool
    stop_reason: str
    behavioral_cell: str
    certificate_sha256: str
    artifacts: dict[str, Any]

    def to_openevolve_dict(self) -> dict[str, Any]:
        """Return exact dictionary contract consumed by OpenEvolve / MAP-Elites."""
        return {
            "combined_score": float(self.combined_score),
            "certified_fitness": float(self.certified_fitness),
            "raw_in_sample_sharpe": float(self.raw_in_sample_sharpe),
            "purged_oos_sharpe": float(self.purged_oos_sharpe),
            "qdsr_nu_evo": float(self.qdsr_nu_evo),
            "sips_infinity_evo": float(self.sips_infinity_evo),
            "veto_triggered": bool(self.veto_triggered),
            "should_stop": bool(self.should_stop),
            "archive_updates_u": int(self.archive_updates_u),
            "total_evaluations_n": int(self.total_evaluations_n),
            "certificate_sha256": self.certificate_sha256,
            "artifacts": self.artifacts,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvolveGuardHarness:
    """
    Stateful drop-in anti-overfitting harness wrapping any OpenEvolve / MadEvolve /
    SwarmEvolve candidate evaluator.
    """

    def __init__(
        self,
        *,
        ledger_path: str | Path | None = None,
        offspring_lambda: int = 10,
        map_elites_cells_b: int = 16,
        islands_i: int = 4,
        annualization_factor: float = 252.0,
        purge_gap: int = 5,
        embargo_gap: int = 5,
        base_cost_bps: float = 5.0,
        manski_gamma: float = 1.5,
        cost_per_eval_usd: float = 0.015,
        max_budget_usd: float = 50.0,
        vault_budget: int = 25,
        vault_threshold: float = 0.25,
        vault_sigma: float = 0.08,
        thresholds: EvolveGuardThresholds | None = None,
        seed: int = 20261127,
    ) -> None:
        self.ledger_path = Path(ledger_path) if ledger_path is not None else None
        self.offspring_lambda = max(1, int(offspring_lambda))
        self.map_elites_cells_b = max(1, int(map_elites_cells_b))
        self.islands_i = max(1, int(islands_i))
        self.annualization_factor = float(annualization_factor)
        self.purge_gap = int(purge_gap)
        self.embargo_gap = int(embargo_gap)
        self.base_cost_bps = float(base_cost_bps)
        self.manski_gamma = float(manski_gamma)
        self.thresholds = thresholds or EvolveGuardThresholds()

        self.vault = ThresholdoutVault(
            threshold=vault_threshold,
            sigma=vault_sigma,
            budget=vault_budget,
            seed=seed,
        )
        self.stopper = OptimalStoppingController(
            offspring_lambda=self.offspring_lambda,
            map_elites_cells_b=self.map_elites_cells_b,
            cost_per_eval_usd=cost_per_eval_usd,
            max_budget_usd=max_budget_usd,
            max_vault_promotions=vault_budget,
            alpha=self.thresholds.alpha,
        )

        # In-memory archive state (per MAP-Elites cell)
        self.total_evaluations_n = 0
        self.archive_updates_u = 0
        self.cell_elites: dict[str, float] = {}
        self.cell_returns: dict[str, np.ndarray] = {}
        self.empirical_rhos: list[float] = []
        self.best_overall_certified = -math.inf

    def _estimate_inheritance_rho(self, cell: str, returns: np.ndarray) -> float:
        """Measure empirical parent-child return correlation rho for Theorem 1 tracking."""
        prev = self.cell_returns.get(cell)
        if prev is None or prev.size != returns.size or returns.size < 5:
            return float(np.mean(self.empirical_rhos)) if self.empirical_rhos else 0.85
        c_val = float(np.corrcoef(prev, returns)[0, 1])
        if math.isfinite(c_val):
            rho_obs = float(np.clip(c_val, 0.0, 0.995))
            self.empirical_rhos.append(rho_obs)
            return float(np.mean(self.empirical_rhos[-20:]))
        return 0.85

    def _build_bottlenecked_artifacts(
        self,
        audit: EvolveGuardAuditResult,
        stop_dec: StoppingDecision,
    ) -> dict[str, Any]:
        """
        Information-Bottleneck Feedback Channel for the LLM prompt:
        Exposes ONLY qualitative failure diagnostics & pillar buckets (never raw vault
        returns or exact target dates), preventing prompt-context data leakage.
        """
        hints: list[str] = []
        if audit.i_mul_evo > self.thresholds.tau_mul:
            hints.append(
                "MULTIPLICITY VETO: In-sample edge does not clear heavy-tail genealogical Q-DSR_nu. "
                "Simplify parameters and reduce feature degrees of freedom."
            )
        if audit.i_ood_cpcv > self.thresholds.tau_ood:
            hints.append(
                "WALK-FORWARD COLLAPSE: Purged & embargoed folds degrade sharply vs training. "
                "Eliminate lookback overfitting and regime-specific thresholds."
            )
        if audit.i_inv_exec > self.thresholds.tau_inv:
            hints.append(
                "EXECUTION FRAGILITY: Strategy breaks under 2x slippage, 1-bar latency, or top-1% "
                "outlier removal. Reduce turnover and avoid single-spike bets."
            )
        if audit.i_col_arch > self.thresholds.tau_col:
            hints.append(
                "BERKSON SELECTION BIAS: Manski-Rosenbaum bound flags excessive cash/volatility "
                "abstention filtering. Increase stable active participation across regimes."
            )
        if not hints:
            hints.append("CERTIFIED ELITE: All 4 orthogonal EvolveGuard pillars cleared.")

        return {
            "verdict": audit.verdict_code,
            "dominant_pillar": audit.dominant_pillar,
            "sips_infinity_bucket": round(audit.sips_infinity_evo, 2),
            "qdsr_nu_bucket": round(audit.genealogical.qdsr_evo_exact, 2),
            "remediation_hints": hints,
            "stopping_status": stop_dec.stop_reason,
        }

    def evaluate_payload(
        self,
        payload: CandidateStrategyPayload,
        *,
        code_text: str = "",
        candidate_id: str | None = None,
    ) -> HarnessEvaluationOutput:
        """Audit and score a single candidate strategy payload, updating the genealogical ledger."""
        self.total_evaluations_n += 1
        generation = max(1, math.ceil(self.total_evaluations_n / float(self.offspring_lambda)))
        cid = candidate_id or f"cand_{self.total_evaluations_n:05d}"
        code_hash = hashlib.sha256(code_text.encode("utf-8")).hexdigest()[:16]

        train_r = np.asarray(payload.train_returns, dtype=np.float64).ravel()
        rho_est = self._estimate_inheritance_rho(payload.behavioral_cell, train_r)

        # Optional Thresholdout Vault gating (breaks continuous vault leakage!)
        vault_gated = payload.vault_returns is not None
        vault_score_adj = None
        if payload.vault_returns is not None:
            v_r = np.asarray(payload.vault_returns, dtype=np.float64).ravel()
            tr_sr = (
                math.sqrt(self.annualization_factor) * float(np.mean(train_r)) / (float(np.std(train_r, ddof=1)) + 1e-12)
                if train_r.size > 3
                else 0.0
            )
            va_sr = (
                math.sqrt(self.annualization_factor) * float(np.mean(v_r)) / (float(np.std(v_r, ddof=1)) + 1e-12)
                if v_r.size > 3
                else 0.0
            )
            to_dec = self.vault.evaluate(tr_sr, va_sr)
            vault_score_adj = to_dec.reported_score

        # Effective updates counted conservatively (at least 1 once any elite exists)
        u_eff = max(1, self.vault.vault_accesses if vault_gated else self.archive_updates_u + 1)

        audit = evaluate_evolveguard(
            train_r,
            positions=payload.positions,
            asset_returns=payload.asset_returns,
            active_mask=payload.active_mask,
            generations_g=generation,
            offspring_lambda=self.offspring_lambda,
            archive_updates_u=u_eff,
            map_elites_cells_b=max(self.map_elites_cells_b, len(self.cell_elites) + 1),
            islands_i=self.islands_i,
            inheritance_rho=rho_est,
            annualization_factor=self.annualization_factor,
            purge_gap=self.purge_gap,
            embargo_gap=self.embargo_gap,
            base_cost_bps=self.base_cost_bps,
            manski_gamma=self.manski_gamma,
            vault_gated=vault_gated,
            thresholds=self.thresholds,
        )

        # If vault-gated and vault reported non-positive score, enforce vault veto too
        combined_score = audit.certified_fitness
        veto = audit.veto_triggered
        if vault_score_adj is not None and (not veto):
            if vault_score_adj <= 0.0:
                veto = True
                combined_score = -max(audit.sips_infinity_evo, 0.55)
            else:
                combined_score = float(min(audit.purged_oos_sharpe, vault_score_adj) * (1.0 - audit.sips_infinity_evo))

        # Update MAP-Elites cell archive iff candidate strictly beats incumbent
        prev_best = self.cell_elites.get(payload.behavioral_cell, -math.inf)
        if combined_score > prev_best:
            self.cell_elites[payload.behavioral_cell] = combined_score
            self.cell_returns[payload.behavioral_cell] = train_r.copy()
            self.archive_updates_u += 1
        if combined_score > self.best_overall_certified:
            self.best_overall_certified = combined_score

        stop_dec = self.stopper.step(
            generation=generation,
            certified_fitness=max(0.0, self.best_overall_certified),
            archive_updates=self.archive_updates_u,
            vault_promotions=self.vault.vault_accesses,
        )

        cert_body = json.dumps(
            {
                "candidate_id": cid,
                "code_sha256": code_hash,
                "generation": generation,
                "n": self.total_evaluations_n,
                "u": self.archive_updates_u,
                "combined_score": round(combined_score, 6),
                "qdsr_nu_evo": round(audit.genealogical.qdsr_evo_exact, 6),
                "sips_infinity_evo": round(audit.sips_infinity_evo, 6),
                "veto": veto,
            },
            sort_keys=True,
        )
        cert_digest = hashlib.sha256(cert_body.encode("utf-8")).hexdigest()

        out = HarnessEvaluationOutput(
            candidate_id=cid,
            code_sha256=code_hash,
            generation=generation,
            total_evaluations_n=self.total_evaluations_n,
            archive_updates_u=self.archive_updates_u,
            vault_accesses=self.vault.vault_accesses,
            combined_score=combined_score,
            certified_fitness=audit.certified_fitness,
            raw_in_sample_sharpe=audit.raw_in_sample_sharpe,
            purged_oos_sharpe=audit.purged_oos_sharpe,
            qdsr_nu_evo=audit.genealogical.qdsr_evo_exact,
            sips_infinity_evo=audit.sips_infinity_evo,
            veto_triggered=veto,
            should_stop=stop_dec.should_stop,
            stop_reason=stop_dec.stop_reason,
            behavioral_cell=payload.behavioral_cell,
            certificate_sha256=cert_digest,
            artifacts=self._build_bottlenecked_artifacts(audit, stop_dec),
        )

        if self.ledger_path is not None:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            record = out.to_dict()
            record["timestamp_unix"] = time.time()
            record["pillars"] = {
                "i_mul_evo": audit.i_mul_evo,
                "i_ood_cpcv": audit.i_ood_cpcv,
                "i_inv_exec": audit.i_inv_exec,
                "i_col_arch": audit.i_col_arch,
            }
            with self.ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        return out

    def wrap_openevolve_evaluator(
        self,
        backtest_fn: Callable[[Any], CandidateStrategyPayload],
    ) -> Callable[[str | Path], dict[str, Any]]:
        """
        Wrap a user backtest function `backtest_fn(loaded_module) -> CandidateStrategyPayload`
        into a drop-in OpenEvolve `evaluate(program_path) -> dict` evaluator.
        """

        def evaluate(program_path: str | Path) -> dict[str, Any]:
            path = Path(program_path)
            code_text = path.read_text(encoding="utf-8") if path.exists() else ""
            try:
                spec = importlib.util.spec_from_file_location(f"evolved_mod_{self.total_evaluations_n}", path)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot load candidate module at {path}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                payload = backtest_fn(mod)
            except Exception as exc:  # noqa: BLE001
                self.total_evaluations_n += 1
                return {
                    "combined_score": -1.0,
                    "veto_triggered": True,
                    "should_stop": False,
                    "artifacts": {"verdict": "EXECUTION_ERROR", "error": f"{type(exc).__name__}: {exc}"},
                }

            res = self.evaluate_payload(payload, code_text=code_text, candidate_id=path.stem)
            return res.to_openevolve_dict()

        return evaluate
