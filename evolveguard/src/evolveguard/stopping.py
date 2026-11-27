"""
Theorem 4 of EvolveGuard: Optimal Evolutionary Stopping Horizon (G*) and
Compute-ROI Controller.

Prevents the post-G* Evolutionary Overfitting Cliff by tracking marginal certified
fitness gain against marginal heavy-tail genealogical penalty and LLM evaluation cost.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .genealogical import TailRegime, single_big_jump_radial_quantile


@dataclass(frozen=True)
class StoppingDecision:
    """Per-generation stopping audit result (Theorem 4)."""

    generation: int
    total_evaluations: int
    archive_updates: int
    total_cost_usd: float
    best_certified_fitness: float
    marginal_certified_gain: float
    marginal_threshold_penalty: float
    net_marginal_surplus: float
    stagnation_streak: int
    should_stop: bool
    stop_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OptimalStoppingController:
    """
    Stateful stopping-time monitor implementing Theorem 4 for OpenEvolve / MadEvolve /
    SwarmEvolve runs.

    Halts evolution once:
      1. The vault / promotion budget U_max is exhausted, OR
      2. The maximum USD compute budget is reached, OR
      3. For `patience_window` consecutive generations, the marginal certified fitness
         surplus Delta J(g) = Delta F_cert(g) - Delta tau_gen(g) - roi_weight * lam * c_eval <= 0.
    """

    def __init__(
        self,
        *,
        offspring_lambda: int = 10,
        map_elites_cells_b: int = 16,
        cost_per_eval_usd: float = 0.015,
        max_budget_usd: float = 50.0,
        roi_weight: float = 0.25,
        min_generations: int = 5,
        patience_window: int = 6,
        max_vault_promotions: int = 25,
        tail_regime: TailRegime = "student_t",
        student_nu: float = 3.0,
        alpha: float = 0.05,
    ) -> None:
        self.offspring_lambda = max(1, int(offspring_lambda))
        self.map_elites_cells_b = max(1, int(map_elites_cells_b))
        self.cost_per_eval_usd = max(0.0, float(cost_per_eval_usd))
        self.max_budget_usd = max(0.0, float(max_budget_usd))
        self.roi_weight = max(0.0, float(roi_weight))
        self.min_generations = max(1, int(min_generations))
        self.patience_window = max(1, int(patience_window))
        self.max_vault_promotions = max(1, int(max_vault_promotions))
        self.tail_regime: TailRegime = tail_regime
        self.student_nu = float(student_nu)
        self.alpha = float(alpha)

        self.best_certified_fitness = 0.0
        self.prev_tau = 0.0
        self.stagnation_streak = 0
        self.history: list[StoppingDecision] = []

    def step(
        self,
        *,
        generation: int,
        certified_fitness: float,
        archive_updates: int,
        vault_promotions: int = 0,
    ) -> StoppingDecision:
        """Record generation `generation` outcome and decide whether to halt evolution."""
        g = max(1, int(generation))
        n_evals = g * self.offspring_lambda
        u_upd = max(0, int(archive_updates))
        total_cost = n_evals * self.cost_per_eval_usd
        gen_cost = self.offspring_lambda * self.cost_per_eval_usd

        # Compute smooth Theorem 1+2 marginal heavy-tail genealogical threshold increment
        # scaled to annualized Sharpe units (per-year horizon sqrt(T/ann) ~ 1 for T=252, ann=252)
        d_eff = 252
        cur_tau = (
            single_big_jump_radial_quantile(
                self.alpha,
                generations_g=g,
                offspring_lambda=self.offspring_lambda,
                effective_dim_d=d_eff,
                tail_regime=self.tail_regime,
                student_nu=self.student_nu,
            )
            / math.sqrt(float(d_eff))
        ) * math.sqrt(math.log(float(self.map_elites_cells_b) + 1.0))
        delta_tau = max(0.0, cur_tau - self.prev_tau) if g > 1 else 0.0
        self.prev_tau = cur_tau

        cur_fit = float(certified_fitness)
        delta_fit = max(0.0, cur_fit - self.best_certified_fitness)
        if cur_fit > self.best_certified_fitness:
            self.best_certified_fitness = cur_fit

        net_surplus = delta_fit - delta_tau - self.roi_weight * gen_cost
        if net_surplus <= 0.0:
            self.stagnation_streak += 1
        else:
            self.stagnation_streak = 0

        should_stop = False
        reason = "CONTINUE"
        if vault_promotions >= self.max_vault_promotions:
            should_stop = True
            reason = f"VAULT_BUDGET_EXHAUSTED (U_vault={vault_promotions} >= {self.max_vault_promotions})"
        elif self.max_budget_usd > 0.0 and total_cost >= self.max_budget_usd:
            should_stop = True
            reason = f"COMPUTE_BUDGET_REACHED (${total_cost:.2f} >= ${self.max_budget_usd:.2f})"
        elif g >= self.min_generations and self.stagnation_streak >= self.patience_window:
            should_stop = True
            reason = (
                f"OPTIMAL_STOPPING_HORIZON_G* (net marginal certified surplus <= 0 "
                f"for {self.stagnation_streak} consecutive generations)"
            )

        dec = StoppingDecision(
            generation=g,
            total_evaluations=n_evals,
            archive_updates=u_upd,
            total_cost_usd=total_cost,
            best_certified_fitness=self.best_certified_fitness,
            marginal_certified_gain=delta_fit,
            marginal_threshold_penalty=delta_tau,
            net_marginal_surplus=net_surplus,
            stagnation_streak=self.stagnation_streak,
            should_stop=should_stop,
            stop_reason=reason,
        )
        self.history.append(dec)
        return dec
