"""SQLite persistence for the finance assistant.

Plain `sqlite3` (standard library) keeps the project dependency-free for
storage; swapping in PostgreSQL later only requires re-implementing this one
class. Money is stored as TEXT holding a Decimal string, never as float.
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from finance_ai_core.advisory.risk_engine import CategoryBudget
from finance_ai_core.common.types import AdvisoryEvent, Category, Severity, Transaction

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    monthly_income TEXT
);
CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    amount TEXT NOT NULL,
    transaction_date TEXT NOT NULL,
    raw_description TEXT NOT NULL,
    merchant_name TEXT,
    category TEXT NOT NULL,
    necessity_score INTEGER NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_txn_user_date ON transactions (user_id, transaction_date);
CREATE TABLE IF NOT EXISTS budgets (
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    allocated_amount TEXT NOT NULL,
    PRIMARY KEY (user_id, category)
);
CREATE TABLE IF NOT EXISTS advisories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    threshold_pct REAL NOT NULL,
    category TEXT,
    triggered_by_transaction_id TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_adv_user ON advisories (user_id, id);
"""


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    start = date(year, month, 1)
    end = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return start.isoformat(), end.isoformat()


class Database:
    """Thread-safe (single shared connection guarded by a lock) so it can be
    used from FastAPI's worker threads."""

    def __init__(self, path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- users / income ------------------------------------------------------

    def set_income(self, user_id: str, monthly_income: Decimal) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO users (id, monthly_income) VALUES (?, ?) "
                "ON CONFLICT(id) DO UPDATE SET monthly_income = excluded.monthly_income",
                (user_id, str(monthly_income)),
            )

    def get_income(self, user_id: str) -> Optional[Decimal]:
        with self._lock:
            row = self._conn.execute("SELECT monthly_income FROM users WHERE id = ?", (user_id,)).fetchone()
        return Decimal(row["monthly_income"]) if row and row["monthly_income"] is not None else None

    # ---- budgets -------------------------------------------------------------

    def upsert_budget(self, user_id: str, category: Category, allocated_amount: Decimal) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO budgets (user_id, category, allocated_amount) VALUES (?, ?, ?) "
                "ON CONFLICT(user_id, category) DO UPDATE SET allocated_amount = excluded.allocated_amount",
                (user_id, category.value, str(allocated_amount)),
            )

    def list_budgets(self, user_id: str) -> list[CategoryBudget]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT category, allocated_amount FROM budgets WHERE user_id = ? ORDER BY category", (user_id,)
            ).fetchall()
        return [CategoryBudget(Category(r["category"]), Decimal(r["allocated_amount"])) for r in rows]

    # ---- transactions --------------------------------------------------------

    def add_transaction(self, txn: Transaction) -> Transaction:
        txn.id = txn.id or uuid.uuid4().hex
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO transactions (id, user_id, amount, transaction_date, raw_description, "
                "merchant_name, category, necessity_score, source, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (txn.id, txn.user_id, str(txn.amount), txn.transaction_date.isoformat(), txn.raw_description,
                 txn.merchant_name, txn.category.value, txn.necessity_score, txn.source,
                 txn.created_at.isoformat()),
            )
        return txn

    def list_transactions(
        self, user_id: str, year: Optional[int] = None, month: Optional[int] = None,
    ) -> list[Transaction]:
        query = "SELECT * FROM transactions WHERE user_id = ?"
        params: list = [user_id]
        if year is not None and month is not None:
            start, end = _month_bounds(year, month)
            query += " AND transaction_date >= ? AND transaction_date < ?"
            params += [start, end]
        query += " ORDER BY transaction_date, created_at, id"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_transaction(r) for r in rows]

    def delete_transaction(self, user_id: str, transaction_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM transactions WHERE id = ? AND user_id = ?", (transaction_id, user_id))
        return cursor.rowcount > 0

    @staticmethod
    def _row_to_transaction(row: sqlite3.Row) -> Transaction:
        return Transaction(
            user_id=row["user_id"], amount=Decimal(row["amount"]),
            transaction_date=date.fromisoformat(row["transaction_date"]),
            raw_description=row["raw_description"], category=Category(row["category"]),
            necessity_score=row["necessity_score"], merchant_name=row["merchant_name"],
            source=row["source"], id=row["id"], created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ---- advisories ----------------------------------------------------------

    def add_advisories(self, events: list[AdvisoryEvent]) -> None:
        if not events:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT INTO advisories (user_id, severity, message, threshold_pct, category, "
                "triggered_by_transaction_id, created_at) VALUES (?,?,?,?,?,?,?)",
                [(e.user_id, e.severity.value, e.message, e.threshold_pct,
                  e.category.value if e.category else None, e.triggered_by_transaction_id,
                  e.created_at.isoformat()) for e in events],
            )

    def list_advisories(self, user_id: str, limit: int = 50) -> list[AdvisoryEvent]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM advisories WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
            ).fetchall()
        return [AdvisoryEvent(
            user_id=r["user_id"], severity=Severity(r["severity"]), message=r["message"],
            threshold_pct=r["threshold_pct"], category=Category(r["category"]) if r["category"] else None,
            triggered_by_transaction_id=r["triggered_by_transaction_id"],
            created_at=datetime.fromisoformat(r["created_at"]),
        ) for r in rows]
