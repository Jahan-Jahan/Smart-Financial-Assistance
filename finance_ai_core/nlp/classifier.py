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
       accumulates (e.g. via a scheduled job in the API layer).
- `TransactionClassifier` composes both: try the ML model, and if its top
  confidence falls below a threshold, fall back to keyword rules (better to
  give a plausible guess than a low-confidence wrong one silently).
- Keyword matching is whole-word and longest-match-first: "Barnes & Noble"
  does not match "bar", and "Uber Eats" is counted once for Food instead of
  also matching "uber" for Transport.
- This module has no I/O side effects beyond joblib persistence, so it's
  easy to unit test with in-memory strings.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from finance_ai_core.common.textmatch import keyword_pattern
from finance_ai_core.common.types import Category, ClassificationResult

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Tier 1: keyword rule-based fallback (no training required)
# --------------------------------------------------------------------------

_KEYWORD_MAP: dict[Category, list[str]] = {
    Category.FOOD: [
        "coffee", "restaurant", "cafe", "grocery", "groceries", "starbucks",
        "mcdonald", "mcdonalds", "pizza", "food", "lunch", "dinner", "breakfast",
        "diner", "supermarket", "bakery", "takeout", "doordash", "uber eats",
        "grubhub",
    ],
    Category.TECH: [
        "software", "saas", "laptop", "app store", "steam",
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

_CATEGORY_ORDER = {cat: i for i, cat in enumerate(Category)}


class KeywordRuleClassifier:
    """Deterministic keyword matcher.

    Confidence is a simple heuristic: 0.4 + 0.15 per distinct matched keyword,
    capped at 0.9 (rules are never "fully" confident the way a calibrated
    model can be). Longer keywords are matched first and their text span is
    consumed, so a phrase like "uber eats" is not also counted as "uber".
    """

    def __init__(self, keyword_map: Optional[dict[Category, list[str]]] = None) -> None:
        self.keyword_map = keyword_map or _KEYWORD_MAP
        # (keyword, category) pairs, longest keyword first.
        self._entries = sorted(
            ((kw, cat) for cat, kws in self.keyword_map.items() for kw in kws),
            key=lambda entry: -len(entry[0]),
        )

    def classify(self, description: str) -> ClassificationResult:
        text = description.lower()
        hits: dict[Category, int] = defaultdict(int)

        for keyword, category in self._entries:
            text, n_matches = keyword_pattern(keyword).subn(lambda m: " " * len(m.group()), text)
            if n_matches:
                hits[category] += 1

        scores: dict[str, float] = {cat.value: 0.0 for cat in Category}
        for category, n_hits in hits.items():
            scores[category.value] = min(0.9, 0.4 + 0.15 * n_hits)

        if not hits:
            return ClassificationResult(
                category=Category.OTHER, confidence=0.2, scores=scores, source="rules",
            )

        # Highest score wins; ties are broken by the fixed Category order so the
        # result is deterministic.
        best = max(hits, key=lambda cat: (scores[cat.value], -_CATEGORY_ORDER[cat]))
        return ClassificationResult(
            category=best, confidence=scores[best.value], scores=scores, source="rules",
        )


# --------------------------------------------------------------------------
# Tier 2: trainable ML classifier
# --------------------------------------------------------------------------

_DIGITS_AND_SYMBOLS = re.compile(r"[\d#*]+")


def _strip_numbers(text: str) -> str:
    """TF-IDF preprocessor: lowercase and drop store numbers / reference codes
    (e.g. "STARBUCKS #4821" -> "starbucks"), which carry no category signal.
    Module-level so the fitted pipeline can be pickled."""
    return _DIGITS_AND_SYMBOLS.sub(" ", text.lower())


class MLCategoryClassifier:
    """TF-IDF + Logistic Regression pipeline for transaction description
    classification. Small, fast, interpretable - a good fit for the modest
    (hundreds-to-low-thousands of rows per user) datasets typical of a
    personal finance app, versus a heavier transformer model.

    analyzer="char_wb" (default) uses character 2-5 grams inside word
    boundaries, which is more robust to typos and merchant-name variants
    ("STARBUCKS", "Starbux"); it scored higher than word n-grams on unseen
    merchants in eval/evaluate_classifier.py. analyzer="word" uses word 1-2 grams.
    """

    def __init__(self, analyzer: str = "char_wb") -> None:
        if analyzer not in ("word", "char_wb"):
            raise ValueError("analyzer must be 'word' or 'char_wb'")
        self.analyzer = analyzer
        self._pipeline: Optional[Pipeline] = None
        self._classes: list[str] = []

    @property
    def is_trained(self) -> bool:
        return self._pipeline is not None

    def _build_pipeline(self) -> Pipeline:
        if self.analyzer == "word":
            vectorizer = TfidfVectorizer(
                preprocessor=_strip_numbers, ngram_range=(1, 2), min_df=1, stop_words="english",
            )
        else:
            vectorizer = TfidfVectorizer(
                preprocessor=_strip_numbers, analyzer="char_wb", ngram_range=(2, 5), min_df=1,
            )
        return Pipeline([
            ("tfidf", vectorizer),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])

    def train(self, descriptions: list[str], labels: list[str]) -> None:
        if len(descriptions) != len(labels):
            raise ValueError("descriptions and labels must be the same length")
        if len(set(labels)) < 2:
            raise ValueError("Need at least 2 distinct categories to train a classifier")
        valid = {c.value for c in Category}
        unknown = sorted(set(labels) - valid)
        if unknown:
            raise ValueError(f"Unknown category labels: {unknown}; expected a subset of {sorted(valid)}")

        pipeline = self._build_pipeline()
        pipeline.fit(descriptions, labels)
        self._pipeline = pipeline
        self._classes = list(pipeline.named_steps["clf"].classes_)
        logger.info("Trained MLCategoryClassifier(%s) on %d examples, %d classes",
                    self.analyzer, len(descriptions), len(self._classes))

    def classify(self, description: str) -> ClassificationResult:
        if not self.is_trained:
            raise RuntimeError("Model has not been trained or loaded yet")

        proba = self._pipeline.predict_proba([description])[0]
        scores = {cls: float(p) for cls, p in zip(self._classes, proba)}
        best_class = max(scores, key=scores.get)
        return ClassificationResult(
            category=Category(best_class), confidence=scores[best_class], scores=scores, source="ml",
        )

    def save(self, path: str | Path) -> None:
        import joblib
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model")
        joblib.dump(
            {"pipeline": self._pipeline, "classes": self._classes, "analyzer": self.analyzer}, path,
        )

    def load(self, path: str | Path) -> None:
        """Load a model saved with `save`. Only load files you created yourself:
        joblib/pickle can execute arbitrary code when loading untrusted files."""
        import joblib
        payload = joblib.load(path)
        self._pipeline = payload["pipeline"]
        self._classes = payload["classes"]
        self.analyzer = payload.get("analyzer", "word")


# --------------------------------------------------------------------------
# Composed classifier: ML first, keyword fallback on low confidence
# --------------------------------------------------------------------------

class TransactionClassifier:
    """Public entry point used by the API layer.

    Strategy: use the trained ML model if available and confident. When it is
    not confident, prefer a keyword-rule match if there is one; if the rules
    match nothing, keep the model's (low-confidence) guess instead of the rules'
    default "Other". Without a trained model, only the rules are used. This
    gives sensible behavior from day one (before any user has enough labeled
    data to train on) while improving as `ml_classifier.train()` is re-run on
    more data. (Measured in eval/evaluate_classifier.py: falling back to the
    rules' default "Other" on low confidence lowered accuracy.)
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
        ml_result: Optional[ClassificationResult] = None
        if self.ml_classifier.is_trained:
            ml_result = self.ml_classifier.classify(description)
            if ml_result.confidence >= self.ml_confidence_threshold:
                return ml_result
            logger.debug(
                "ML confidence %.2f below threshold %.2f, consulting rules",
                ml_result.confidence, self.ml_confidence_threshold,
            )

        rule_result = self.rule_classifier.classify(description)
        rules_matched = max(rule_result.scores.values()) > 0
        if ml_result is not None and not rules_matched:
            # Rules know nothing about this text (they would answer "Other" by
            # default). The model's low-confidence guess is more informative
            # than that default, and the low confidence stays visible to callers.
            return ml_result
        return rule_result

    @staticmethod
    def _normalize(description: str) -> str:
        return re.sub(r"\s+", " ", description.strip())
