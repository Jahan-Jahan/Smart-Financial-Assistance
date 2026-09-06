"""
Text extraction + structured field parsing for receipts.

Design notes
------------
- The OCR *engine* is abstracted behind `OCREngine` so EasyOCR / Tesseract
  are interchangeable and the field-parsing logic (regex/heuristics) is
  engine-agnostic and unit-testable with plain strings, no image I/O needed.
- EasyOCR and pytesseract are imported lazily (inside __init__/methods) so
  importing this module doesn't require either to be installed unless you
  actually instantiate that engine - keeps the package lightweight for
  users who only want the NLP/advisory modules.
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional

import easyocr

import numpy as np

from finance_ai_core.common.types import ExtractedReceipt

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# OCR engine abstraction
# --------------------------------------------------------------------------

class OCREngine(ABC):
    """Common interface so extractor logic doesn't care which OCR backend
    is running underneath."""

    @abstractmethod
    def read_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        """Return a list of (line_text, confidence) tuples, confidence in [0,1]."""
        raise NotImplementedError


class EasyOCREngine(OCREngine):
    """Wraps EasyOCR. Lazily loads the reader (GPU/CPU) on first use since
    model loading is expensive (~seconds) and shouldn't happen at import time."""

    def __init__(self, languages: Optional[list[str]] = None, gpu: bool = False) -> None:
        self.languages = languages or ["en"]
        self.gpu = gpu
        self._reader = None  # lazy singleton

    def _get_reader(self):
        if self._reader is None:
              # local import: heavy optional dependency
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
        return self._reader

    def read_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        reader = self._get_reader()
        results = reader.readtext(image, detail=1)  # [(bbox, text, conf), ...]
        return [(text.strip(), float(conf)) for _bbox, text, conf in results if text.strip()]


class TesseractEngine(OCREngine):
    """Wraps pytesseract as a lighter-weight alternative to EasyOCR
    (no torch dependency, faster cold start, slightly lower accuracy on
    noisy/low-res receipts)."""

    def __init__(self, lang: str = "eng", psm: int = 6) -> None:
        self.lang = lang
        self.psm = psm  # 6 = "assume a single uniform block of text"

    def read_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        import pytesseract  # local import: optional dependency
        config = f"--psm {self.psm}"
        data = pytesseract.image_to_data(
            image, lang=self.lang, config=config,
            output_type=pytesseract.Output.DICT,
        )
        lines: dict[int, list[tuple[str, float]]] = {}
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if not text:
                continue
            line_key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            conf = max(float(data["conf"][i]), 0.0) / 100.0
            lines.setdefault(line_key[2], []).append((text, conf))

        merged: list[tuple[str, float]] = []
        for words in lines.values():
            line_text = " ".join(w for w, _ in words)
            avg_conf = sum(c for _, c in words) / len(words)
            merged.append((line_text, avg_conf))
        return merged


# --------------------------------------------------------------------------
# Field-parsing heuristics (engine-agnostic, testable with raw strings)
# --------------------------------------------------------------------------

# Matches "$12.99", "12.99", "USD 12.99", "12,99" (EU decimal) etc.
_AMOUNT_PATTERN = re.compile(
    r"(?:total|amount due|balance due|grand total|amount)?\s*[:\-]?\s*"
    r"[$€£]?\s*(\d{1,3}(?:[,.]\d{3})*(?:[.,]\d{2}))",
    re.IGNORECASE,
)
_TOTAL_LINE_KEYWORDS = ("total", "amount due", "balance due", "grand total")

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b"), "%m/%d/%Y"),
    (re.compile(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b"), "%Y-%m-%d"),
    (re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{2,4})\b"), "%d %b %Y"),
]


def _parse_amount(line: str) -> Optional[Decimal]:
    match = _AMOUNT_PATTERN.search(line)
    if not match:
        return None
    raw = match.group(1).replace(",", "")
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def _parse_date(text: str) -> Optional[date]:
    for pattern, fmt in _DATE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        candidate = match.group(0)
        # normalize 2-digit years and month-name formats before strptime
        for candidate_fmt in (fmt, fmt.replace("%Y", "%y")):
            try:
                parsed = datetime.strptime(candidate, candidate_fmt)
                # sanity bound: reject dates absurdly far in past/future
                if 2000 <= parsed.year <= datetime.now(timezone.utc).year + 1:
                    return parsed.date()
            except ValueError:
                continue
    return None


def _guess_merchant_name(lines: list[str]) -> Optional[str]:
    """Heuristic: the merchant name is almost always in the first few
    non-empty lines, is not purely numeric, and is reasonably short."""
    for line in lines[:5]:
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"[\d\s\-/.:$,]+", stripped):
            continue  # looks like a date/amount/phone number, skip
        if len(stripped) > 60:
            continue  # unlikely to be a store name
        return stripped
    return None


class ReceiptExtractor:
    """High-level entry point: image -> ExtractedReceipt (raw text + parsed
    structured fields). Combines an OCREngine with the parsing heuristics
    above."""

    def __init__(self, engine: OCREngine) -> None:
        self.engine = engine

    def extract(self, image: np.ndarray) -> ExtractedReceipt:
        lines_with_conf = self.engine.read_text(image)
        lines = [text for text, _conf in lines_with_conf]
        raw_text = "\n".join(lines)

        if not lines:
            return ExtractedReceipt(
                raw_text="", confidence=0.0,
                warnings=["OCR returned no text; check image quality"],
            )

        avg_confidence = sum(c for _, c in lines_with_conf) / len(lines_with_conf)
        amount = self._extract_total_amount(lines)
        txn_date = self._extract_date(lines, raw_text)
        merchant = _guess_merchant_name(lines)

        warnings = []
        if amount is None:
            warnings.append("Could not confidently extract a total amount")
        if txn_date is None:
            warnings.append("Could not confidently extract a transaction date")

        return ExtractedReceipt(
            raw_text=raw_text,
            amount=amount,
            transaction_date=txn_date,
            merchant_name=merchant,
            confidence=round(avg_confidence, 3),
            line_items=lines,
            warnings=warnings,
        )

    def _extract_total_amount(self, lines: list[str]) -> Optional[Decimal]:
        # Prefer lines explicitly labeled as a total; fall back to the
        # largest monetary value found anywhere (receipts often print the
        # grand total as the largest number on the page).
        for line in lines:
            if any(kw in line.lower() for kw in _TOTAL_LINE_KEYWORDS):
                amount = _parse_amount(line)
                if amount is not None:
                    return amount

        candidates = [a for a in (_parse_amount(l) for l in lines) if a is not None]
        return max(candidates) if candidates else None

    def _extract_date(self, lines: list[str], raw_text: str) -> Optional[date]:
        for line in lines:
            parsed = _parse_date(line)
            if parsed:
                return parsed
        return _parse_date(raw_text)
