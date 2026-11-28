"""Shared test helpers."""
from datetime import date
from decimal import Decimal

from finance_ai_core.common.types import Category, Transaction


def make_txn(amount: str, category: Category, txn_id: str = "t", when: date | None = None,
             description: str = "x", user_id: str = "u1") -> Transaction:
    return Transaction(
        user_id=user_id, amount=Decimal(amount), transaction_date=when or date(2025, 3, 10),
        raw_description=description, category=category, necessity_score=3, id=txn_id,
    )
