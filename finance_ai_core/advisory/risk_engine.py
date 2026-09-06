"""
Financial risk assessment & real-time advisory engine.

Design notes
------------
- Two independent checks, both feeding into the same AdvisoryEvent stream:
    1. Category-level budget safety margin: has this transaction pushed a
       specific budgeted category (e.g. "Entertainment: $200/mo") past a
       safe-zone threshold (default 80%)?
    2. 50/30/20 rule compliance: across the whole month, is spending on
       needs/wants/savings within the recommended proportions of income?
- The engine is a pure function of (transactions, budgets, income) - it has
  no DB access itself. The API layer queries Postgres for the current
  month's transactions/budgets and passes plain dataclasses in. This keeps
  the risk logic trivially unit-testable and reusable (e.g. in a Celery
  nightly job) without spinning up Django/FastAPI machinery.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from finance_ai_core.common.types import (
    CATEGORY_TO_BUDGET_GROUP,
    AdvisoryEvent,
    BudgetGroup,
    Category,
    Severity,
    Transaction,
)

# Standard 50/30/20 targets. Exposed as a constant so the API layer / tests
# can override for users who set custom targets.
DEFAULT_BUDGET_GROUP_TARGETS: dict[BudgetGroup, float] = {
    BudgetGroup.NEEDS: 0.50,
    BudgetGroup.WANTS: 0.30,
    BudgetGroup.SAVINGS: 0.20,
}

# How far over/under a 50/30/20 target is tolerated before we consider it
# "off track" vs. "on track". e.g. 0.05 = 5 percentage points of slack.
_RULE_TOLERANCE = 0.05


@dataclass
class CategoryBudget:
    category: Category
    allocated_amount: Decimal


@dataclass
class BudgetSafetyStatus:
    category: Category
    allocated: Decimal
    spent: Decimal
    pct_used: float
    severity: Severity


class RiskEngine:
    """Central risk/advisory logic. Instantiate once per request/job and
    call the two check methods (or `full_assessment` for both at once)."""

    def __init__(
        self,
        safe_zone_pct: float = 0.80,
        critical_zone_pct: float = 1.00,
        budget_group_targets: Optional[dict[BudgetGroup, float]] = None,
    ) -> None:
        if not 0 < safe_zone_pct <= critical_zone_pct:
            raise ValueError("safe_zone_pct must be > 0 and <= critical_zone_pct")
        self.safe_zone_pct = safe_zone_pct
        self.critical_zone_pct = critical_zone_pct
        self.budget_group_targets = budget_group_targets or DEFAULT_BUDGET_GROUP_TARGETS

    # ---- Category-level budget safety -------------------------------------

    def check_category_budget(
        self,
        user_id: str,
        transactions: list[Transaction],
        budgets: list[CategoryBudget],
        triggering_transaction: Optional[Transaction] = None,
    ) -> list[AdvisoryEvent]:
        """Compare cumulative spend per category against its allocated
        budget and emit alerts for categories in the safe/critical zone."""
        spent_by_category: dict[Category, Decimal] = defaultdict(lambda: Decimal("0"))
        for txn in transactions:
            spent_by_category[txn.category] += txn.amount

        events: list[AdvisoryEvent] = []
        for budget in budgets:
            if budget.allocated_amount <= 0:
                continue  # avoid division by zero; no budget set = nothing to compare
            spent = spent_by_category.get(budget.category, Decimal("0"))
            pct_used = float(spent / budget.allocated_amount)

            severity = self._severity_for_pct(pct_used)
            if severity is None:
                continue  # under safe-zone threshold, nothing to report

            events.append(AdvisoryEvent(
                user_id=user_id,
                severity=severity,
                category=budget.category,
                threshold_pct=round(pct_used * 100, 2),
                message=self._budget_message(budget.category, spent, budget.allocated_amount, pct_used, severity),
                triggered_by_transaction_id=(
                    triggering_transaction.raw_description if triggering_transaction else None
                ),
            ))
        return events

    def _severity_for_pct(self, pct_used: float) -> Optional[Severity]:
        if pct_used >= self.critical_zone_pct:
            return Severity.CRITICAL
        if pct_used >= self.safe_zone_pct:
            return Severity.WARNING
        return None

    def _budget_message(
        self, category: Category, spent: Decimal, allocated: Decimal,
        pct_used: float, severity: Severity,
    ) -> str:
        pct_str = f"{pct_used * 100:.0f}%"
        if severity == Severity.CRITICAL:
            return (
                f"You've exceeded your {category.value} budget: spent {spent} of "
                f"{allocated} ({pct_str}). Consider reallocating funds or pausing "
                f"spending in this category for the rest of the month."
            )
        return (
            f"Heads up: you've used {pct_str} of your {category.value} budget "
            f"({spent} of {allocated}). You're approaching your safe-zone limit."
        )

    # ---- 50/30/20 rule compliance ------------------------------------------

    def check_budget_rule(
        self,
        user_id: str,
        transactions: list[Transaction],
        monthly_income: Decimal,
    ) -> list[AdvisoryEvent]:
        """Assess whether needs/wants/savings spending this month is within
        the tolerance band of the 50/30/20 (or custom) targets."""
        if monthly_income <= 0:
            return []

        group_totals: dict[BudgetGroup, Decimal] = defaultdict(lambda: Decimal("0"))
        for txn in transactions:
            group = CATEGORY_TO_BUDGET_GROUP.get(txn.category, BudgetGroup.WANTS)
            group_totals[group] += txn.amount

        events: list[AdvisoryEvent] = []
        for group, target_pct in self.budget_group_targets.items():
            actual_pct = float(group_totals.get(group, Decimal("0")) / monthly_income)
            deviation = actual_pct - target_pct

            if deviation <= _RULE_TOLERANCE:
                continue  # on track or under target, no alert needed

            severity = Severity.CRITICAL if deviation > 2 * _RULE_TOLERANCE else Severity.WARNING
            events.append(AdvisoryEvent(
                user_id=user_id,
                severity=severity,
                category=None,
                threshold_pct=round(actual_pct * 100, 2),
                message=(
                    f"Your '{group.value}' spending is {actual_pct * 100:.0f}% of income "
                    f"this month, above the {target_pct * 100:.0f}% target from the "
                    f"50/30/20 rule."
                ),
            ))
        return events

    # ---- Convenience: run both checks together -----------------------------

    def full_assessment(
        self,
        user_id: str,
        transactions: list[Transaction],
        budgets: list[CategoryBudget],
        monthly_income: Decimal,
        triggering_transaction: Optional[Transaction] = None,
    ) -> list[AdvisoryEvent]:
        return [
            *self.check_category_budget(user_id, transactions, budgets, triggering_transaction),
            *self.check_budget_rule(user_id, transactions, monthly_income),
        ]
