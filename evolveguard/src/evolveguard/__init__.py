"""
EvolveGuard: Certified Anti-Overfitting Evaluator for Evolutionary LLM Search
(OpenEvolve, MadEvolve, SwarmEvolve, QuantEvolve) and Competition-to-Live Numerai Pipelines.

Author: Fabien Pierret (ORCID: 0009-0001-1223-2170)
"""

from .genealogical import (
    GenealogicalAuditResult,
    audit_returns_genealogical,
    bldp_expected_max_gaussian,
    compute_genealogical_audit,
    estimate_tail_index_hill,
    expected_max_gaussian_exact,
    expected_pos_max_sq_gaussian,
    log_hamming_ball_volume,
    ratchet_fixed_rho_ceiling,
    ratchet_rms_theory,
    single_big_jump_radial_quantile,
)
from .numerai_pipeline import (
    NumeraiCandidateSpec,
    NumeraiEraMetrics,
    NumeraiEvolutionResult,
    evaluate_numerai_eras,
    export_numerai_submission,
    feature_neutralize,
    generate_synthetic_numerai_dataset,
    numerai_corr,
    numerai_mmc,
    rank_gauss,
    run_numerai_evolution_pipeline,
)
from .openevolve_harness import (
    CandidateStrategyPayload,
    EvolveGuardHarness,
    HarnessEvaluationOutput,
)
from .purged_cv import (
    PurgedCvReport,
    PurgedFold,
    ThresholdoutDecision,
    ThresholdoutVault,
    compute_purged_cv_report,
    generate_cpcv_splits,
    generate_era_purged_splits,
    generate_purged_walk_forward_splits,
)
from .sips_gate import (
    EvolveGuardAuditResult,
    EvolveGuardThresholds,
    ExecutionInvarianceReport,
    ManskiSelectionReport,
    compute_execution_invariance,
    compute_manski_selection_audit,
    evaluate_evolveguard,
)
from .stopping import OptimalStoppingController, StoppingDecision

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "GenealogicalAuditResult",
    "audit_returns_genealogical",
    "bldp_expected_max_gaussian",
    "compute_genealogical_audit",
    "estimate_tail_index_hill",
    "expected_max_gaussian_exact",
    "expected_pos_max_sq_gaussian",
    "log_hamming_ball_volume",
    "ratchet_fixed_rho_ceiling",
    "ratchet_rms_theory",
    "single_big_jump_radial_quantile",
    "PurgedCvReport",
    "PurgedFold",
    "ThresholdoutDecision",
    "ThresholdoutVault",
    "compute_purged_cv_report",
    "generate_cpcv_splits",
    "generate_era_purged_splits",
    "generate_purged_walk_forward_splits",
    "EvolveGuardAuditResult",
    "EvolveGuardThresholds",
    "ExecutionInvarianceReport",
    "ManskiSelectionReport",
    "compute_execution_invariance",
    "compute_manski_selection_audit",
    "evaluate_evolveguard",
    "OptimalStoppingController",
    "StoppingDecision",
    "CandidateStrategyPayload",
    "EvolveGuardHarness",
    "HarnessEvaluationOutput",
    "NumeraiCandidateSpec",
    "NumeraiEraMetrics",
    "NumeraiEvolutionResult",
    "evaluate_numerai_eras",
    "export_numerai_submission",
    "feature_neutralize",
    "generate_synthetic_numerai_dataset",
    "numerai_corr",
    "numerai_mmc",
    "rank_gauss",
    "run_numerai_evolution_pipeline",
]
