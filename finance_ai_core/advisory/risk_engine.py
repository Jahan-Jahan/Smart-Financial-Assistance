"""
Financial risk assessment & real-time advisory engine.

Design notes
------------
- Two independent checks, both feeding into the same AdvisoryEvent stream:
    1. Category-level budget safety margin: has spending pushed a specific
       budgeted category (e.g. "Entertainment: $200/mo") past a safe-zone
       threshold (default 80%)?
    2. 50/30/20 rule compliance: across the whole month, is spending on
       needs/wants/savings within the recommended proportions of income?
       Needs and wants are *ceilings* (alert when above target); savings is a
       *floor* (alert when below target).
- The engine is a pure function of (transactions, budgets, income) - it has
  no DB access itself. The API layer loads the current month's transactions
  and budgets and passes plain dataclasses in (see `filter_month`).
- `assess_new_transaction` is the "real-time" entry point: it compares the
  state before and after a new transaction and only reports thresholds that
  this transaction *crossed*, so users are not alerted again on every purchase
  once they are already in the warning zone.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Optional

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

# How far off a 50/30/20 target is tolerated before we alert (0.05 = 5
# percentage points of slack). A deviation of more than twice the tolerance
# is reported as CRITICAL.
DEFAULT_RULE_TOLERANCE = 0.05

_SEVERITY_RANK = {None: 0, Severity.INFO: 1, Severity.WARNING: 2, Severity.CRITICAL: 3}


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
    severity: Optional[Severity]


def filter_month(transactions: Iterable[Transaction], year: int, month: int) -> list[Transaction]:
    """Keep only transactions dated in the given calendar month."""
    return [
        t for t in transactions
        if t.transaction_date.year == year and t.transaction_date.month == month
    ]


class RiskEngine:
    """Central risk/advisory logic. Stateless: instantiate once and reuse."""

    def __init__(
        self,
        safe_zone_pct: float = 0.80,
        critical_zone_pct: float = 1.00,
        budget_group_targets: Optional[dict[BudgetGroup, float]] = None,
        rule_tolerance: float = DEFAULT_RULE_TOLERANCE,
    ) -> None:
        if not 0 < safe_zone_pct <= critical_zone_pct:
            raise ValueError("safe_zone_pct must be > 0 and <= critical_zone_pct")
        if rule_tolerance < 0:
            raise ValueError("rule_tolerance must be >= 0")
        self.safe_zone_pct = safe_zone_pct
        self.critical_zone_pct = critical_zone_pct
        self.budget_group_targets = budget_group_targets or DEFAULT_BUDGET_GROUP_TARGETS
        self.rule_tolerance = rule_tolerance

    # ---- Category-level budget safety -------------------------------------

    def category_status(
        self, transactions: list[Transaction], budgets: list[CategoryBudget],
    ) -> list[BudgetSafetyStatus]:
        """Spend vs. allocation for every budgeted category (alert or not)."""
        spent_by_category: dict[Category, Decimal] = defaultdict(lambda: Decimal("0"))
        for txn in transactions:
            spent_by_category[txn.category] += txn.amount

        statuses = []
        for budget in budgets:
            if budget.allocated_amount <= 0:
                continue  # no usable budget set: nothing to compare against
            spent = spent_by_category.get(budget.category, Decimal("0"))
            pct_used = float(spent / budget.allocated_amount)
            statuses.append(BudgetSafetyStatus(
                category=budget.category, allocated=budget.allocated_amount, spent=spent,
                pct_used=pct_used, severity=self._severity_for_pct(pct_used),
            ))
        return statuses

    def check_category_budget(
        self,
        user_id: str,
        transactions: list[Transaction],
        budgets: list[CategoryBudget],
        triggering_transaction: Optional[Transaction] = None,
    ) -> list[AdvisoryEvent]:
        """Emit an alert for every category currently in the safe/critical zone.

        This reports the *state*; call `assess_new_transaction` instead if you
        only want alerts for thresholds a new transaction just crossed.
        """
        events = []
        for status in self.category_status(transactions, budgets):
            if status.severity is None:
                continue
            events.append(AdvisoryEvent(
                user_id=user_id,
                severity=status.severity,
                category=status.category,
                threshold_pct=round(status.pct_used * 100, 2),
                message=self._budget_message(
                    status.category, status.spent, status.allocated, status.pct_used, status.severity),
                triggered_by_transaction_id=(
                    triggering_transaction.id if triggering_transaction else None),
            ))
        return events

    def _severity_for_pct(self, pct_used: float) -> Optional[Severity]:
        if pct_used >= self.critical_zone_pct:
            return Severity.CRITICAL
        if pct_used >= self.safe_zone_pct:
            return Severity.WARNING
        return None

    @staticmethod
    def _budget_message(
        category: Category, spent: Decimal, allocated: Decimal,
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

    def group_percentages(
        self, transactions: list[Transaction], monthly_income: Decimal,
    ) -> dict[BudgetGroup, float]:
        """Share of income spent per budget group (0..1). Empty if income <= 0."""
        if monthly_income <= 0:
            return {}
        totals: dict[BudgetGroup, Decimal] = defaultdict(lambda: Decimal("0"))
        for txn in transactions:
            group = CATEGORY_TO_BUDGET_GROUP.get(txn.category, BudgetGroup.WANTS)
            totals[group] += txn.amount
        return {group: float(totals.get(group, Decimal("0")) / monthly_income)
                for group in self.budget_group_targets}

    def _rule_severity(self, group: BudgetGroup, actual_pct: float) -> Optional[Severity]:
        """Needs/wants: alert when ABOVE target. Savings: alert when BELOW target."""
        target = self.budget_group_targets[group]
        deviation = (target - actual_pct) if group == BudgetGroup.SAVINGS else (actual_pct - target)
        if deviation <= self.rule_tolerance:
            return None
        return Severity.CRITICAL if deviation > 2 * self.rule_tolerance else Severity.WARNING

    def check_budget_rule(
        self,
        user_id: str,
        transactions: list[Transaction],
        monthly_income: Decimal,
        include_savings_shortfall: bool = False,
        triggering_transaction: Optional[Transaction] = None,
    ) -> list[AdvisoryEvent]:
        """Assess whether needs/wants/savings are within the tolerance band of the
        50/30/20 (or custom) targets.

        `include_savings_shortfall` should only be True once the month is over
        (or nearly): early in the month nobody has saved yet, so a savings
        shortfall alert would be noise.
        """
        events = []
        for group, actual_pct in self.group_percentages(transactions, monthly_income).items():
            if group == BudgetGroup.SAVINGS and not include_savings_shortfall:
                continue
            severity = self._rule_severity(group, actual_pct)
            if severity is None:
                continue
            events.append(AdvisoryEvent(
                user_id=user_id,
                severity=severity,
                category=None,
                threshold_pct=round(actual_pct * 100, 2),
                message=self._rule_message(group, actual_pct),
                triggered_by_transaction_id=(
                    triggering_transaction.id if triggering_transaction else None),
            ))
        return events

    def _rule_message(self, group: BudgetGroup, actual_pct: float) -> str:
        target = self.budget_group_targets[group]
        if group == BudgetGroup.SAVINGS:
            return (
                f"Your savings are {actual_pct * 100:.0f}% of income this month, below "
                f"the {target * 100:.0f}% target from the 50/30/20 rule."
            )
        return (
            f"Your '{group.value}' spending is {actual_pct * 100:.0f}% of income "
            f"this month, above the {target * 100:.0f}% target from the 50/30/20 rule."
        )

    # ---- Real-time: only report thresholds crossed by the new transaction -----

    def assess_new_transaction(
        self,
        user_id: str,
        history: list[Transaction],
        new_transaction: Transaction,
        budgets: list[CategoryBudget],
        monthly_income: Decimal,
    ) -> list[AdvisoryEvent]:
        """Alerts caused by `new_transaction`.

        `history` must hold the same user's transactions for the same month,
        EXCLUDING the new one. An alert is returned only when the new
        transaction moves a category (or a 50/30/20 group) into a more severe
        zone than before.
        """
        events: list[AdvisoryEvent] = []
        after = [*history, new_transaction]

        before_status = {s.category: s for s in self.category_status(history, budgets)}
        for status in self.category_status(after, budgets):
            prev = before_status.get(status.category)
            prev_rank = _SEVERITY_RANK[prev.severity] if prev else 0
            if _SEVERITY_RANK[status.severity] > prev_rank:
                events.append(AdvisoryEvent(
                    user_id=user_id, severity=status.severity, category=status.category,
                    threshold_pct=round(status.pct_used * 100, 2),
                    message=self._budget_message(
                        status.category, status.spent, status.allocated, status.pct_used, status.severity),
                    triggered_by_transaction_id=new_transaction.id,
                ))

        pct_before = self.group_percentages(history, monthly_income)
        pct_after = self.group_percentages(after, monthly_income)
        for group, actual_pct in pct_after.items():
            if group == BudgetGroup.SAVINGS:
                continue  # a floor target cannot be "crossed" by spending; see check_budget_rule
            now = self._rule_severity(group, actual_pct)
            was = self._rule_severity(group, pct_before.get(group, 0.0))
            if _SEVERITY_RANK[now] > _SEVERITY_RANK[was]:
                events.append(AdvisoryEvent(
                    user_id=user_id, severity=now, category=None,
                    threshold_pct=round(actual_pct * 100, 2),
                    message=self._rule_message(group, actual_pct),
                    triggered_by_transaction_id=new_transaction.id,
                ))
        return events

    # ---- Convenience: run both state checks together -------------------------

    def full_assessment(
        self,
        user_id: str,
        transactions: list[Transaction],
        budgets: list[CategoryBudget],
        monthly_income: Decimal,
        triggering_transaction: Optional[Transaction] = None,
        include_savings_shortfall: bool = False,
    ) -> list[AdvisoryEvent]:
        return [
            *self.check_category_budget(user_id, transactions, budgets, triggering_transaction),
            *self.check_budget_rule(
                user_id, transactions, monthly_income,
                include_savings_shortfall=include_savings_shortfall,
                triggering_transaction=triggering_transaction),
        ]
