from datetime import date
from decimal import Decimal

from finance_ai_core.common.types import AdvisoryEvent, Category, Severity
from finance_api.db import Database
from tests.helpers import make_txn


def test_transaction_roundtrip_assigns_id_and_keeps_decimal_precision():
    db = Database()
    saved = db.add_transaction(make_txn("12.34", Category.FOOD, txn_id=None, description="lunch"))
    assert saved.id
    [loaded] = db.list_transactions("u1")
    assert loaded.id == saved.id and loaded.amount == Decimal("12.34")
    assert loaded.category == Category.FOOD and loaded.transaction_date == date(2025, 3, 10)


def test_month_filter_handles_month_boundaries_and_december():
    db = Database()
    for day in (date(2025, 11, 30), date(2025, 12, 1), date(2025, 12, 31), date(2026, 1, 1)):
        db.add_transaction(make_txn("1", Category.FOOD, txn_id=None, when=day))
    assert len(db.list_transactions("u1", 2025, 12)) == 2
    assert len(db.list_transactions("u1", 2025, 11)) == 1
    assert len(db.list_transactions("u1", 2026, 1)) == 1
    assert len(db.list_transactions("u1")) == 4


def test_users_are_isolated():
    db = Database()
    db.add_transaction(make_txn("1", Category.FOOD, txn_id=None, user_id="alice"))
    assert db.list_transactions("bob") == []


def test_income_and_budget_upsert():
    db = Database()
    assert db.get_income("u1") is None
    db.set_income("u1", Decimal("3000"))
    db.set_income("u1", Decimal("3500.50"))
    assert db.get_income("u1") == Decimal("3500.50")
    db.upsert_budget("u1", Category.FOOD, Decimal("300"))
    db.upsert_budget("u1", Category.FOOD, Decimal("350"))
    [budget] = db.list_budgets("u1")
    assert budget.category == Category.FOOD and budget.allocated_amount == Decimal("350")


def test_delete_only_removes_own_transaction():
    db = Database()
    saved = db.add_transaction(make_txn("1", Category.FOOD, txn_id=None, user_id="alice"))
    assert db.delete_transaction("bob", saved.id) is False
    assert db.delete_transaction("alice", saved.id) is True
    assert db.delete_transaction("alice", saved.id) is False


def test_advisories_are_returned_newest_first():
    db = Database()
    db.add_advisories([
        AdvisoryEvent("u1", Severity.WARNING, "first", 85.0,
                      triggered_by_transaction_id="t1", category=Category.FOOD),
        AdvisoryEvent("u1", Severity.CRITICAL, "second", 120.0),
    ])
    db.add_advisories([])   # no-op
    events = db.list_advisories("u1")
    assert [e.message for e in events] == ["second", "first"]
    assert events[1].category == Category.FOOD and events[0].category is None
    assert db.list_advisories("u1", limit=1)[0].message == "second"
