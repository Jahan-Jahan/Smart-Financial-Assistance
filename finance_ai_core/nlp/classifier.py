"""
Transaction category classifier.

Design notes
------------
- Two-tier design:
    1. `KeywordRuleClassifier`  - zero-training, deterministic fallback.
       Always available, used when no trained model exists yet (cold start)
       or when the ML model's confidence is too low to trust.
    2. `MLCategoryClassifier`   - TF-IDF + Logistic Regression, trained on
       labeled transaction descriptions. Retrainable as more user data
       accumulates (e.g. via a scheduled Celery job in the API layer).
- `TransactionClassifier` composes both: try the ML model, and if its top
  confidence falls below a threshold, fall back to keyword rules (better to
  give a plausible guess than a low-confidence wrong one silently).
- This module has no I/O side effects beyond joblib persistence, so it's
  easy to unit test with in-memory strings.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from finance_ai_core.common.types import Category, ClassificationResult

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Tier 1: keyword rule-based fallback (no training required)
# --------------------------------------------------------------------------

_KEYWORD_MAP: dict[Category, list[str]] = {
    Category.FOOD: [
        "coffee", "restaurant", "cafe", "grocery", "groceries", "starbucks",
        "mcdonald", "pizza", "food", "lunch", "dinner", "breakfast", "diner",
        "supermarket", "bakery", "takeout", "doordash", "uber eats", "grubhub",
    ],
    Category.TECH: [
        "software", "subscription", "saas", "laptop", "app store", "steam",
        "github", "aws", "openai", "cloud", "electronics", "phone", "computer",
        "monitor", "keyboard", "adobe", "microsoft", "apple store",
    ],
    Category.UTILITIES: [
        "electric", "electricity", "water bill", "gas bill", "internet bill",
        "utility", "utilities", "broadband", "phone bill", "wifi", "isp",
    ],
    Category.TRANSPORT: [
        "uber", "lyft", "taxi", "gas station", "fuel", "parking", "metro",
        "subway", "train ticket", "bus fare", "toll", "car service", "flight",
    ],
    Category.ENTERTAINMENT: [
        "netflix", "spotify", "movie", "cinema", "concert", "game", "gaming",
        "bar", "club", "theatre", "theater", "hulu", "disney+", "ticket",
    ],
    Category.HEALTH: [
        "pharmacy", "doctor", "clinic", "hospital", "dental", "gym",
        "medicine", "prescription", "insurance premium", "therapy",
    ],
    Category.HOUSING: [
        "rent", "mortgage", "landlord", "hoa", "home insurance", "furniture",
    ],
    Category.SAVINGS: [
        "transfer to savings", "investment", "deposit", "401k", "brokerage",
    ],
}


class KeywordRuleClassifier:
    """Deterministic keyword matcher. Confidence is a simple heuristic:
    proportion of category keywords matched relative to how many keywords
    that category has, capped at 0.9 (rules are never "fully" confident
    the way a calibrated model can be)."""

    def __init__(self, keyword_map: Optional[dict[Category, list[str]]] = None) -> None:
        self.keyword_map = keyword_map or _KEYWORD_MAP

    def classify(self, description: str) -> ClassificationResult:
        text = description.lower()
        scores: dict[str, float] = {cat.value: 0.0 for cat in Category}

        for category, keywords in self.keyword_map.items():
            hits = sum(1 for kw in keywords if kw in text)
            if hits:
                scores[category.value] = min(0.9, 0.4 + 0.15 * hits)

        best_category_value = max(scores, key=scores.get)
        best_score = scores[best_category_value]

        if best_score == 0.0:
            return ClassificationResult(
                category=Category.OTHER, confidence=0.2, scores=scores,
            )
        return ClassificationResult(
            category=Category(best_category_value), confidence=best_score, scores=scores,
        )


# --------------------------------------------------------------------------
# Tier 2: trainable ML classifier
# --------------------------------------------------------------------------

class MLCategoryClassifier:
    """TF-IDF + Logistic Regression pipeline for transaction description
    classification. Small, fast, interpretable - a good fit for the modest
    (hundreds-to-low-thousands of rows per user) datasets typical of a
    personal finance app, versus a heavier transformer model."""

    def __init__(self) -> None:
        self._pipeline: Optional[Pipeline] = None
        self._classes: list[str] = []

    @property
    def is_trained(self) -> bool:
        return self._pipeline is not None

    def train(self, descriptions: list[str], labels: list[str]) -> None:
        if len(descriptions) != len(labels):
            raise ValueError("descriptions and labels must be the same length")
        if len(set(labels)) < 2:
            raise ValueError("Need at least 2 distinct categories to train a classifier")

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True, ngram_range=(1, 2), min_df=1, stop_words="english",
            )),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
        pipeline.fit(descriptions, labels)
        self._pipeline = pipeline
        self._classes = list(pipeline.named_steps["clf"].classes_)
        logger.info("Trained MLCategoryClassifier on %d examples, %d classes",
                    len(descriptions), len(self._classes))

    def classify(self, description: str) -> ClassificationResult:
        if not self.is_trained:
            raise RuntimeError("Model has not been trained or loaded yet")

        proba = self._pipeline.predict_proba([description])[0]
        scores = {cls: float(p) for cls, p in zip(self._classes, proba)}
        best_class = max(scores, key=scores.get)
        return ClassificationResult(
            category=Category(best_class), confidence=scores[best_class], scores=scores,
        )

    def save(self, path: str | Path) -> None:
        import joblib
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model")
        joblib.dump({"pipeline": self._pipeline, "classes": self._classes}, path)

    def load(self, path: str | Path) -> None:
        import joblib
        payload = joblib.load(path)
        self._pipeline = payload["pipeline"]
        self._classes = payload["classes"]


# --------------------------------------------------------------------------
# Composed classifier: ML first, keyword fallback on low confidence
# --------------------------------------------------------------------------

class TransactionClassifier:
    """Public entry point used by the API layer.

    Strategy: use the trained ML model if available and confident; otherwise
    fall back to keyword rules. This gives sensible behavior from day one
    (before any user has enough labeled data to train on) while still
    improving automatically as `ml_classifier.train()` is (re)run on more data.
    """

    def __init__(
        self,
        ml_classifier: Optional[MLCategoryClassifier] = None,
        rule_classifier: Optional[KeywordRuleClassifier] = None,
        ml_confidence_threshold: float = 0.55,
    ) -> None:
        self.ml_classifier = ml_classifier or MLCategoryClassifier()
        self.rule_classifier = rule_classifier or KeywordRuleClassifier()
        self.ml_confidence_threshold = ml_confidence_threshold

    def classify(self, description: str) -> ClassificationResult:
        description = self._normalize(description)
        if self.ml_classifier.is_trained:
            result = self.ml_classifier.classify(description)
            if result.confidence >= self.ml_confidence_threshold:
                return result
            logger.debug(
                "ML confidence %.2f below threshold %.2f, falling back to rules",
                result.confidence, self.ml_confidence_threshold,
            )
        return self.rule_classifier.classify(description)

    @staticmethod
    def _normalize(description: str) -> str:
        text = description.strip()
        text = re.sub(r"\s+", " ", text)
        return text
