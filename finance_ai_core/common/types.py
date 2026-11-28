"""
Shared domain types for finance_ai_core.

This module intentionally has ZERO dependencies on Django/FastAPI/DRF so that
the AI core stays fully decoupled from the web layer. The API layer is
responsible for mapping these dataclasses to/from DB rows and API schemas.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Optional


def _utcnow() -> datetime:
    """Timezone-aware UTC now (datetime.utcnow() is deprecated since Python 3.12)."""
    return datetime.now(timezone.utc)


class Category(str, Enum):
    """Budget categories. Kept as a closed enum so downstream ML models
    have a stable, finite label space."""

    FOOD = "Food"
    TECH = "Tech"
    UTILITIES = "Utilities"
    TRANSPORT = "Transport"
    ENTERTAINMENT = "Entertainment"
    HEALTH = "Health"
    HOUSING = "Housing"
    SAVINGS = "Savings"
    OTHER = "Other"


class BudgetGroup(str, Enum):
    """Maps categories to the 50/30/20 rule buckets."""

    NEEDS = "needs"        # ~50% of income
    WANTS = "wants"        # ~30% of income
    SAVINGS = "savings"    # ~20% of income


# Static mapping used by the risk engine. Kept here (not hardcoded in the
# engine) so it's a single source of truth reusable by NLP + advisory.
CATEGORY_TO_BUDGET_GROUP: dict[Category, BudgetGroup] = {
    Category.FOOD: BudgetGroup.NEEDS,
    Category.UTILITIES: BudgetGroup.NEEDS,
    Category.HOUSING: BudgetGroup.NEEDS,
    Category.TRANSPORT: BudgetGroup.NEEDS,
    Category.HEALTH: BudgetGroup.NEEDS,
    Category.TECH: BudgetGroup.WANTS,
    Category.ENTERTAINMENT: BudgetGroup.WANTS,
    Category.OTHER: BudgetGroup.WANTS,
    Category.SAVINGS: BudgetGroup.SAVINGS,
}


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class ExtractedReceipt:
    """Output of the OCR pipeline before it becomes a Transaction."""

    raw_text: str
    amount: Optional[Decimal] = None
    transaction_date: Optional[date] = None
    merchant_name: Optional[str] = None
    confidence: float = 0.0  # 0..1, mean OCR engine confidence
    line_items: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ClassificationResult:
    """Output of the NLP category classifier."""

    category: Category
    confidence: float  # 0..1
    scores: dict[str, float] = field(default_factory=dict)  # all class scores
    source: str = "rules"  # "rules" or "ml": which tier produced the answer


@dataclass
class NecessityResult:
    score: int  # 1 (pure discretionary) .. 5 (essential)
    rationale: str


@dataclass
class Transaction:
    """In-memory representation of a transaction as the AI core sees it.
    The API layer converts this to/from the `transactions` DB row."""

    user_id: str
    amount: Decimal
    transaction_date: date
    raw_description: str
    category: Category
    necessity_score: int
    merchant_name: Optional[str] = None
    source: str = "manual"  # 'manual' | 'ocr'
    id: Optional[str] = None  # assigned by the storage layer
    created_at: datetime = field(default_factory=_utcnow)


@dataclass
class AdvisoryEvent:
    """Mirrors the advisory_logs table."""

    user_id: str
    severity: Severity
    message: str
    threshold_pct: float
    triggered_by_transaction_id: Optional[str] = None
    category: Optional[Category] = None
    created_at: datetime = field(default_factory=_utcnow)
