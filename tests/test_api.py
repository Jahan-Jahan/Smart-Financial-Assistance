"""HTTP-level tests. Skipped automatically unless the API dependencies are installed
(pip install -r requirements-api.txt)."""
from decimal import Decimal

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from finance_api.db import Database  # noqa: E402
from finance_api.main import create_app  # noqa: E402
from finance_api.service import FinanceService  # noqa: E402


def client() -> TestClient:
    return TestClient(create_app(service=FinanceService(Database())))


def test_health():
    assert client().get("/health").json() == {"status": "ok"}


def test_add_and_list_transactions():
    c = client()
    body = {"amount": "4.50", "transaction_date": "2025-03-10", "description": "Starbucks coffee"}
    response = c.post("/users/u1/transactions", json=body)
    assert response.status_code == 201
    data = response.json()
    assert data["classification"]["category"] == "Food" and data["transaction"]["id"]
    listed = c.get("/users/u1/transactions", params={"year": 2025, "month": 3}).json()
    assert [t["id"] for t in listed] == [data["transaction"]["id"]]


def test_validation_errors_return_422():
    c = client()
    assert c.post("/users/u1/transactions", json={"amount": "-1", "transaction_date": "2025-03-10", "description": "x"}).status_code == 422
    assert c.get("/users/u1/transactions", params={"year": 2025}).status_code == 422


def test_budget_alert_flows_through_the_api():
    c = client()
    assert c.put("/users/u1/budgets/Entertainment", json={"allocated_amount": "100"}).status_code == 204
    c.post("/users/u1/transactions", json={"amount": "50", "transaction_date": "2025-03-10", "description": "Netflix"})
    second = c.post("/users/u1/transactions", json={"amount": "40", "transaction_date": "2025-03-11", "description": "cinema"})
    assert [a["severity"] for a in second.json()["advisories"]] == ["warning"]
    assert len(c.get("/users/u1/advisories").json()) == 1


def test_summary_and_delete():
    c = client()
    c.put("/users/u1/income", json={"monthly_income": "3000"})
    created = c.post("/users/u1/transactions", json={"amount": "100", "transaction_date": "2025-03-10", "description": "rent"}).json()
    summary = c.get("/users/u1/summary", params={"year": 2025, "month": 3}).json()
    assert summary["transaction_count"] == 1
    assert Decimal(summary["by_group"]["needs"]) == Decimal("100")
    assert c.delete(f"/users/u1/transactions/{created['transaction']['id']}").status_code == 204
    assert c.delete(f"/users/u1/transactions/{created['transaction']['id']}").status_code == 404


def test_receipt_upload_rejects_non_images():
    response = client().post("/users/u1/receipts/extract", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_dashboard_is_served_at_the_root_with_its_assets():
    c = client()
    page = c.get("/")
    assert page.status_code == 200 and "Smart Financial Assistance" in page.text
    assert c.get("/static/app.js").status_code == 200
    assert c.get("/static/styles.css").status_code == 200
