"""Use cases of the finance assistant, independent of any web framework.

The HTTP layer (main.py) only validates input and maps errors; everything that
matters is testable here with plain Python objects.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Callable, Optional

from finance_ai_core.advisory.risk_engine import RiskEngine
from finance_ai_core.common.types import (
    CATEGORY_TO_BUDGET_GROUP,
    AdvisoryEvent,
    BudgetGroup,
    Category,
    ClassificationResult,
    ExtractedReceipt,
    NecessityResult,
    Transaction,
)
from finance_ai_core.nlp.classifier import MLCategoryClassifier, TransactionClassifier
from finance_ai_core.nlp.necessity import NecessityScorer
from finance_api.db import Database
from finance_api.settings import Settings

logger = logging.getLogger(__name__)

MAX_DESCRIPTION_LENGTH = 200


@dataclass
class AddTransactionResult:
    transaction: Transaction
    classification: ClassificationResult
    necessity: NecessityResult
    advisories: list[AdvisoryEvent]


@dataclass
class ReceiptExtraction:
    receipt: ExtractedReceipt
    suggested_category: Optional[ClassificationResult]


class FinanceService:
    def __init__(
        self,
        db: Database,
        classifier: Optional[TransactionClassifier] = None,
        necessity_scorer: Optional[NecessityScorer] = None,
        risk_engine: Optional[RiskEngine] = None,
        receipt_extractor_factory: Optional[Callable[[], "ReceiptPipeline"]] = None,
        today: Callable[[], date] = date.today,
    ) -> None:
        self.db = db
        self.classifier = classifier or TransactionClassifier()
        self.necessity_scorer = necessity_scorer or NecessityScorer()
        self.risk_engine = risk_engine or RiskEngine()
        self._receipt_factory = receipt_extractor_factory
        self._receipt_pipeline: Optional[ReceiptPipeline] = None
        self._today = today

    # ---- settings ------------------------------------------------------------

    def set_income(self, user_id: str, monthly_income: Decimal) -> None:
        if monthly_income <= 0:
            raise ValueError("monthly_income must be positive")
        self.db.set_income(user_id, monthly_income)

    def set_budget(self, user_id: str, category: Category, allocated_amount: Decimal) -> None:
        if allocated_amount <= 0:
            raise ValueError("allocated_amount must be positive")
        self.db.upsert_budget(user_id, category, allocated_amount)

    # ---- transactions --------------------------------------------------------

    def add_transaction(
        self,
        user_id: str,
        amount: Decimal,
        transaction_date: date,
        description: str,
        merchant_name: Optional[str] = None,
        category: Optional[Category] = None,
        source: str = "manual",
    ) -> AddTransactionResult:
        """Classify, score, store and assess a new transaction.

        If `category` is given (user override or confirmed OCR suggestion) it is
        used as-is; otherwise the classifier picks one.
        """
        description = description.strip()
        if amount <= 0:
            raise ValueError("amount must be positive")
        if not description:
            raise ValueError("description must not be empty")
        if len(description) > MAX_DESCRIPTION_LENGTH:
            raise ValueError(f"description must be at most {MAX_DESCRIPTION_LENGTH} characters")

        if category is None:
            classification = self.classifier.classify(description)
        else:
            classification = ClassificationResult(category=category, confidence=1.0, source="user")
        necessity = self.necessity_scorer.score(description, classification.category, amount)

        # History must be read BEFORE saving so it excludes the new transaction.
        history = self.db.list_transactions(user_id, transaction_date.year, transaction_date.month)
        saved = self.db.add_transaction(Transaction(
            user_id=user_id, amount=amount, transaction_date=transaction_date,
            raw_description=description, category=classification.category,
            necessity_score=necessity.score, merchant_name=merchant_name, source=source,
        ))

        events = self.risk_engine.assess_new_transaction(
            user_id, history, saved, self.db.list_budgets(user_id),
            self.db.get_income(user_id) or Decimal("0"),
        )
        self.db.add_advisories(events)
        return AddTransactionResult(saved, classification, necessity, events)

    def list_transactions(self, user_id: str, year: Optional[int] = None, month: Optional[int] = None):
        return self.db.list_transactions(user_id, year, month)

    def delete_transaction(self, user_id: str, transaction_id: str) -> bool:
        return self.db.delete_transaction(user_id, transaction_id)

    # ---- receipts ------------------------------------------------------------

    def extract_receipt(self, image_bytes: bytes) -> ReceiptExtraction:
        """OCR a receipt photo and suggest a category. Nothing is stored: OCR is
        error-prone, so the client reviews the fields and then calls
        `add_transaction` with the confirmed values (source="ocr")."""
        if self._receipt_factory is None:
            raise RuntimeError("Receipt extraction is not configured")
        if self._receipt_pipeline is None:
            self._receipt_pipeline = self._receipt_factory()
        receipt = self._receipt_pipeline.extract(image_bytes)

        text_for_category = receipt.merchant_name or receipt.raw_text[:MAX_DESCRIPTION_LENGTH]
        suggestion = self.classifier.classify(text_for_category) if text_for_category.strip() else None
        return ReceiptExtraction(receipt, suggestion)

    # ---- reporting -----------------------------------------------------------

    def monthly_summary(self, user_id: str, year: int, month: int) -> dict:
        transactions = self.db.list_transactions(user_id, year, month)
        income = self.db.get_income(user_id)
        budgets = self.db.list_budgets(user_id)

        by_category: dict[Category, Decimal] = defaultdict(lambda: Decimal("0"))
        by_group: dict[BudgetGroup, Decimal] = defaultdict(lambda: Decimal("0"))
        for txn in transactions:
            by_category[txn.category] += txn.amount
            by_group[CATEGORY_TO_BUDGET_GROUP.get(txn.category, BudgetGroup.WANTS)] += txn.amount

        month_is_over = (year, month) < (self._today().year, self._today().month)
        alerts = self.risk_engine.full_assessment(
            user_id, transactions, budgets, income or Decimal("0"),
            include_savings_shortfall=month_is_over,
        )
        group_pct = self.risk_engine.group_percentages(transactions, income) if income else {}
        return {
            "year": year, "month": month,
            "total_spent": sum((t.amount for t in transactions), Decimal("0")),
            "transaction_count": len(transactions),
            "monthly_income": income,
            "by_category": dict(by_category),
            "by_group": dict(by_group),
            "group_pct_of_income": {g.value: round(p, 4) for g, p in group_pct.items()},
            "budgets": self.risk_engine.category_status(transactions, budgets),
            "alerts": alerts,
            "month_is_over": month_is_over,
        }

    def list_advisories(self, user_id: str, limit: int = 50) -> list[AdvisoryEvent]:
        return self.db.list_advisories(user_id, limit)


class ReceiptPipeline:
    """Decode image bytes -> preprocess -> OCR -> parse. Imports OpenCV lazily so
    the rest of the service works without the OCR dependencies installed."""

    def __init__(self, extractor, preprocessor) -> None:
        self.extractor = extractor
        self.preprocessor = preprocessor

    def extract(self, image_bytes: bytes) -> ExtractedReceipt:
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode the uploaded image")
        return self.extractor.extract(self.preprocessor.process(image_array=image))


def build_receipt_pipeline(engine_name: str = "tesseract") -> ReceiptPipeline:
    from finance_ai_core.ocr.extractor import EasyOCREngine, ReceiptExtractor, TesseractEngine
    from finance_ai_core.ocr.preprocessor import ReceiptPreprocessor

    engine = EasyOCREngine() if engine_name == "easyocr" else TesseractEngine()
    return ReceiptPipeline(ReceiptExtractor(engine), ReceiptPreprocessor())


def build_service(settings: Optional[Settings] = None) -> FinanceService:
    """Wire the default production object graph from settings."""
    settings = settings or Settings.from_env()
    ml = MLCategoryClassifier()
    if settings.classifier_model_path:
        ml.load(settings.classifier_model_path)
        logger.info("Loaded classifier model from %s", settings.classifier_model_path)
    else:
        logger.info("No CLASSIFIER_MODEL_PATH set: using keyword rules only")
    return FinanceService(
        Database(settings.database_path),
        classifier=TransactionClassifier(ml_classifier=ml),
        receipt_extractor_factory=lambda: build_receipt_pipeline(settings.ocr_engine),
    )
