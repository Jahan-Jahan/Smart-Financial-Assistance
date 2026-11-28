"""
Necessity scoring: how essential vs. discretionary a given expense is,
on a 1 (pure luxury/discretionary) - 5 (essential/non-negotiable) scale.

Design notes
------------
- Deliberately rule-based rather than ML-based. Necessity is a subjective,
  low-label-volume judgment call (you won't have thousands of labeled
  "necessity" examples per user the way you might for category labels), so
  a transparent, explainable heuristic is more trustworthy and easier to
  tune than a black-box model here. This mirrors how real budgeting apps
  (e.g. YNAB-style "needs vs wants") work.
- Score = category prior, adjusted by keyword overrides and amount-based
  signals (e.g. an unusually large "Food" purchase is more likely a discretionary
  splurge than a routine grocery run).
"""
from __future__ import annotations

from decimal import Decimal
from typing import Optional

from finance_ai_core.common.textmatch import find_keywords
from finance_ai_core.common.types import Category, NecessityResult

# Baseline necessity prior per category (before keyword/amount adjustment).
_CATEGORY_PRIOR: dict[Category, int] = {
    Category.HOUSING: 5,
    Category.UTILITIES: 5,
    Category.HEALTH: 5,
    Category.FOOD: 4,          # groceries lean essential by default
    Category.TRANSPORT: 4,
    Category.SAVINGS: 5,
    Category.TECH: 2,
    Category.ENTERTAINMENT: 1,
    Category.OTHER: 3,
}

# Keywords that push a transaction's score UP toward essential, regardless
# of category prior (e.g. "prescription" under Health confirms essential;
# "rent" under Housing confirms essential).
_ESSENTIAL_KEYWORDS = (
    "rent", "mortgage", "insurance", "prescription", "electric bill",
    "water bill", "grocery", "groceries", "medical", "loan payment",
    "tuition", "childcare",
)

# Keywords that push the score DOWN toward discretionary even within a
# normally-essential category (e.g. "restaurant" under Food is less
# essential than "grocery").
_DISCRETIONARY_KEYWORDS = (
    "restaurant", "bar", "club", "concert", "cinema", "movie", "game",
    "luxury", "subscription", "coffee", "takeout", "delivery fee",
    "designer", "vacation", "hotel",
)


class NecessityScorer:
    """Assigns a 1-5 necessity score to a transaction description."""

    def __init__(
        self,
        category_prior: Optional[dict[Category, int]] = None,
        large_amount_threshold: Decimal = Decimal("150.00"),
    ) -> None:
        self.category_prior = category_prior or _CATEGORY_PRIOR
        self.large_amount_threshold = large_amount_threshold

    def score(
        self,
        description: str,
        category: Category,
        amount: Optional[Decimal] = None,
    ) -> NecessityResult:
        base = self.category_prior.get(category, 3)
        reasons = [f"base score {base} for category '{category.value}'"]

        # Whole-word matching: "rent" must not match "current", "bar" must not match "barber".
        essential_hits = find_keywords(description, _ESSENTIAL_KEYWORDS)
        discretionary_hits = find_keywords(description, _DISCRETIONARY_KEYWORDS)

        adjusted = base
        if essential_hits:
            adjusted += 1
            reasons.append(f"+1 for essential keyword(s): {', '.join(essential_hits)}")
        if discretionary_hits:
            adjusted -= 1
            reasons.append(f"-1 for discretionary keyword(s): {', '.join(discretionary_hits)}")

        if amount is not None and amount > self.large_amount_threshold:
            # A large, unusual amount within an otherwise-essential category
            # (e.g. a $400 "Food" charge) often signals a one-off splurge
            # rather than routine essential spending.
            if base >= 4:
                adjusted -= 1
                reasons.append(
                    f"-1: amount {amount} exceeds large-purchase threshold "
                    f"({self.large_amount_threshold}) for a normally-essential category"
                )

        final_score = max(1, min(5, adjusted))
        rationale = "; ".join(reasons) + f" -> final score {final_score}"
        return NecessityResult(score=final_score, rationale=rationale)
