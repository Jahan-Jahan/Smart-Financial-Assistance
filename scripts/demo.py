"""Run the whole assistant in memory (no HTTP server, no OCR needed) and print what happens.

Usage:  python -m scripts.demo
"""
from __future__ import annotations

from datetime import date
from decimal import Decimal

from finance_ai_core.common.types import Category
from finance_api.db import Database
from finance_api.service import FinanceService


def main() -> None:
    service = FinanceService(Database(), today=lambda: date(2025, 4, 15))
    user = "demo-user"

    service.set_income(user, Decimal("3000"))
    service.set_budget(user, Category.ENTERTAINMENT, Decimal("100"))
    service.set_budget(user, Category.FOOD, Decimal("400"))
    print("Monthly income 3000; budgets: Entertainment 100, Food 400\n")

    purchases = [
        (date(2025, 3, 1), "1200", "Monthly rent payment"),
        (date(2025, 3, 3), "64.20", "Whole Foods grocery"),
        (date(2025, 3, 5), "15.99", "Netflix"),
        (date(2025, 3, 9), "72.00", "concert tickets"),
        (date(2025, 3, 12), "9.50", "Starbucks coffee"),
        (date(2025, 3, 20), "450", "new laptop at electronics store"),
    ]
    for when, amount, description in purchases:
        result = service.add_transaction(user, Decimal(amount), when, description)
        print(f"{when}  {amount:>8}  {description!r}")
        print(f"    -> {result.classification.category.value} "
              f"(confidence {result.classification.confidence:.2f}, via {result.classification.source}), "
              f"necessity {result.necessity.score}/5")
        for event in result.advisories:
            print(f"    !! [{event.severity.value.upper()}] {event.message}")

    summary = service.monthly_summary(user, 2025, 3)
    print(f"\nMarch summary: spent {summary['total_spent']} in {summary['transaction_count']} transactions")
    for group, share in summary["group_pct_of_income"].items():
        print(f"  {group:<8} {share * 100:5.1f}% of income")
    print("Closed month, so savings shortfall is evaluated:")
    for alert in summary["alerts"]:
        print(f"  [{alert.severity.value.upper()}] {alert.message}")


if __name__ == "__main__":
    main()
