from datetime import date
from decimal import Decimal

import pytest

from finance_ai_core.advisory.risk_engine import CategoryBudget, RiskEngine, filter_month
from finance_ai_core.common.types import Category, Severity
from tests.helpers import make_txn

INCOME = Decimal("3000")
ENT_BUDGET = [CategoryBudget(Category.ENTERTAINMENT, Decimal("200"))]


def test_category_budget_thresholds():
    engine = RiskEngine()
    assert engine.check_category_budget("u1", [make_txn("100", Category.ENTERTAINMENT)], ENT_BUDGET) == []
    warning = engine.check_category_budget("u1", [make_txn("160", Category.ENTERTAINMENT)], ENT_BUDGET)
    assert [e.severity for e in warning] == [Severity.WARNING]
    critical = engine.check_category_budget("u1", [make_txn("210", Category.ENTERTAINMENT)], ENT_BUDGET)
    assert [e.severity for e in critical] == [Severity.CRITICAL]


def test_zero_budget_is_ignored_instead_of_dividing_by_zero():
    budgets = [CategoryBudget(Category.FOOD, Decimal("0"))]
    assert RiskEngine().check_category_budget("u1", [make_txn("10", Category.FOOD)], budgets) == []


def test_alert_references_transaction_id_not_description():
    trigger = make_txn("210", Category.ENTERTAINMENT, txn_id="abc123", description="concert tickets")
    event = RiskEngine().check_category_budget("u1", [trigger], ENT_BUDGET, trigger)[0]
    assert event.triggered_by_transaction_id == "abc123"


def test_needs_and_wants_alert_when_above_target():
    engine = RiskEngine()
    events = engine.check_budget_rule("u1", [make_txn("2000", Category.HOUSING)], INCOME)   # 67% needs vs 50%
    assert len(events) == 1 and events[0].severity == Severity.CRITICAL
    assert engine.check_budget_rule("u1", [make_txn("1500", Category.HOUSING)], INCOME) == []   # exactly on target


def test_saving_more_than_the_target_is_never_an_alert():
    txns = [make_txn("1000", Category.HOUSING), make_txn("1050", Category.SAVINGS)]   # saves 35%
    assert RiskEngine().check_budget_rule("u1", txns, INCOME, include_savings_shortfall=True) == []


def test_savings_shortfall_only_reported_when_requested():
    engine = RiskEngine()
    txns = [make_txn("1500", Category.HOUSING)]   # saved nothing
    assert engine.check_budget_rule("u1", txns, INCOME) == []
    events = engine.check_budget_rule("u1", txns, INCOME, include_savings_shortfall=True)
    assert len(events) == 1 and "below" in events[0].message and events[0].severity == Severity.CRITICAL


def test_zero_income_disables_rule_checks():
    assert RiskEngine().check_budget_rule("u1", [make_txn("100", Category.FOOD)], Decimal("0")) == []


def test_assess_new_transaction_reports_only_newly_crossed_thresholds():
    engine = RiskEngine()
    history = [make_txn("150", Category.ENTERTAINMENT, "a")]
    crossing = make_txn("20", Category.ENTERTAINMENT, "b")      # 150 -> 170 = 85%: crosses the 80% line
    events = engine.assess_new_transaction("u1", history, crossing, ENT_BUDGET, INCOME)
    assert [(e.severity, e.triggered_by_transaction_id) for e in events] == [(Severity.WARNING, "b")]

    again = make_txn("5", Category.ENTERTAINMENT, "c")          # still in the warning zone: no repeat alert
    assert engine.assess_new_transaction("u1", [*history, crossing], again, ENT_BUDGET, INCOME) == []

    over = make_txn("40", Category.ENTERTAINMENT, "d")          # 175 -> 215 = 107%: escalates to critical
    escalated = engine.assess_new_transaction("u1", [*history, crossing, again], over, ENT_BUDGET, INCOME)
    assert [e.severity for e in escalated] == [Severity.CRITICAL]


def test_assess_new_transaction_checks_the_50_30_20_groups():
    engine = RiskEngine()
    events = engine.assess_new_transaction("u1", [], make_txn("2000", Category.HOUSING, "x"), [], INCOME)
    assert len(events) == 1 and events[0].category is None


def test_filter_month_and_validation():
    txns = [make_txn("1", Category.FOOD, when=date(2025, 3, 31)), make_txn("2", Category.FOOD, when=date(2025, 4, 1))]
    assert [t.amount for t in filter_month(txns, 2025, 3)] == [Decimal("1")]
    with pytest.raises(ValueError):
        RiskEngine(safe_zone_pct=1.2, critical_zone_pct=1.0)
    with pytest.raises(ValueError):
        RiskEngine(rule_tolerance=-0.1)
