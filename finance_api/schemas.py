"""Pydantic request/response models for the HTTP API."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from finance_ai_core.common.types import Category, Severity


class IncomeIn(BaseModel):
    monthly_income: Decimal = Field(gt=0, description="Net monthly income")


class BudgetIn(BaseModel):
    allocated_amount: Decimal = Field(gt=0, description="Monthly budget for the category")


class TransactionIn(BaseModel):
    amount: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    transaction_date: date
    description: str = Field(min_length=1, max_length=200)
    merchant_name: Optional[str] = Field(default=None, max_length=120)
    category: Optional[Category] = Field(
        default=None, description="Override the automatic category (e.g. after reviewing an OCR suggestion)")
    source: str = Field(default="manual", pattern="^(manual|ocr)$")


class ClassificationOut(BaseModel):
    category: Category
    confidence: float
    source: str


class NecessityOut(BaseModel):
    score: int
    rationale: str


class AdvisoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    severity: Severity
    message: str
    threshold_pct: float
    category: Optional[Category] = None
    triggered_by_transaction_id: Optional[str] = None
    created_at: datetime


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    amount: Decimal
    transaction_date: date
    raw_description: str
    merchant_name: Optional[str] = None
    category: Category
    necessity_score: int
    source: str


class AddTransactionOut(BaseModel):
    transaction: TransactionOut
    classification: ClassificationOut
    necessity: NecessityOut
    advisories: list[AdvisoryOut]


class ReceiptOut(BaseModel):
    amount: Optional[Decimal] = None
    transaction_date: Optional[date] = None
    merchant_name: Optional[str] = None
    confidence: float
    raw_text: str
    warnings: list[str]
    suggested_category: Optional[ClassificationOut] = None


class BudgetStatusOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    category: Category
    allocated: Decimal
    spent: Decimal
    pct_used: float
    severity: Optional[Severity] = None


class SummaryOut(BaseModel):
    year: int
    month: int
    total_spent: Decimal
    transaction_count: int
    monthly_income: Optional[Decimal] = None
    by_category: dict[Category, Decimal]
    by_group: dict[str, Decimal]
    group_pct_of_income: dict[str, float]
    budgets: list[BudgetStatusOut]
    alerts: list[AdvisoryOut]
    month_is_over: bool
