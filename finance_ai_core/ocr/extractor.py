"""
Text extraction + structured field parsing for receipts.

Design notes
------------
- The OCR *engine* is abstracted behind `OCREngine` so EasyOCR / Tesseract
  are interchangeable and the field-parsing logic (regex/heuristics) is
  engine-agnostic and unit-testable with plain strings, no image I/O needed.
- EasyOCR and pytesseract are imported lazily (inside methods), so importing
  this module does not require either of them. Only instantiating and using
  an engine does.
- Money parsing is locale-aware (1,234.50 vs 1.234,50 vs 12,99) and ignores
  percentages, dates and phone-like numbers.
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional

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
        """Return a list of (line_text, confidence) tuples in reading order,
        confidence in [0, 1]."""
        raise NotImplementedError


def group_boxes_into_lines(
    boxes: list[tuple[list[list[float]], str, float]],
) -> list[tuple[str, float]]:
    """Merge word-level OCR boxes into text lines.

    `boxes` items are (bbox, text, confidence) where bbox is a list of four
    (x, y) corner points (EasyOCR format). Boxes whose vertical centers are
    closer than half the median box height are placed on the same line and
    joined left-to-right. This keeps a label ("Total") and its value
    ("10.80") on the same line even when the engine reports them separately.
    """
    items = []
    for bbox, text, conf in boxes:
        text = text.strip()
        if not text:
            continue
        ys = [p[1] for p in bbox]
        xs = [p[0] for p in bbox]
        items.append({
            "text": text, "conf": float(conf),
            "y": (min(ys) + max(ys)) / 2, "x": min(xs), "h": max(ys) - min(ys),
        })
    if not items:
        return []

    median_h = float(np.median([it["h"] for it in items])) or 1.0
    items.sort(key=lambda it: it["y"])

    rows: list[list[dict]] = []
    for it in items:
        if rows and abs(it["y"] - np.mean([r["y"] for r in rows[-1]])) < 0.5 * median_h:
            rows[-1].append(it)
        else:
            rows.append([it])

    lines = []
    for row in rows:
        row.sort(key=lambda it: it["x"])
        lines.append((" ".join(it["text"] for it in row),
                      sum(it["conf"] for it in row) / len(row)))
    return lines


class EasyOCREngine(OCREngine):
    """Wraps EasyOCR. Lazily loads the reader (GPU/CPU) on first use since
    model loading is expensive (~seconds) and shouldn't happen at import time."""

    def __init__(self, languages: Optional[list[str]] = None, gpu: bool = False) -> None:
        self.languages = languages or ["en"]
        self.gpu = gpu
        self._reader = None  # lazy singleton

    def _get_reader(self):
        if self._reader is None:
            import easyocr  # local import: heavy optional dependency (needs torch)
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
        return self._reader

    def read_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        results = self._get_reader().readtext(image, detail=1)  # [(bbox, text, conf), ...]
        return group_boxes_into_lines(results)


class TesseractEngine(OCREngine):
    """Wraps pytesseract as a lighter-weight alternative to EasyOCR
    (no torch dependency, faster cold start, needs the tesseract binary)."""

    def __init__(self, lang: str = "eng", psm: int = 6) -> None:
        self.lang = lang
        self.psm = psm  # 6 = "assume a single uniform block of text"

    def read_text(self, image: np.ndarray) -> list[tuple[str, float]]:
        import pytesseract  # local import: optional dependency
        data = pytesseract.image_to_data(
            image, lang=self.lang, config=f"--psm {self.psm}",
            output_type=pytesseract.Output.DICT,
        )
        # Group words by (block, paragraph, line). Keying on the line number
        # alone would merge unrelated lines from different blocks.
        lines: dict[tuple[int, int, int], list[tuple[str, float]]] = {}
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if not text:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            conf = max(float(data["conf"][i]), 0.0) / 100.0
            lines.setdefault(key, []).append((text, conf))

        merged: list[tuple[str, float]] = []
        for key in sorted(lines):
            words = lines[key]
            merged.append((" ".join(w for w, _ in words), sum(c for _, c in words) / len(words)))
        return merged


# --------------------------------------------------------------------------
# Money parsing
# --------------------------------------------------------------------------

# A numeric token that is not glued to letters or date/phone separators and is
# not followed by '%'. Examples matched: 42.99, $5, 1,234.50, 12,99, 1.234,50.
_NUMBER_TOKEN = re.compile(
    r"(?<![\w.,/\-])(?P<cur>[$€£]\s*)?"
    r"(?P<num>\d+(?:[.,]\d+)*)"
    r"(?![\w/\-])(?!\s*%)(?![.,]\d)"
)

_TOTAL_STRONG = re.compile(
    r"\b(grand\s+total|total\s+due|amount\s+due|balance\s+due|amount\s+payable|total\s+payable)\b",
    re.IGNORECASE,
)
_TOTAL_WEAK = re.compile(r"\btotal\b", re.IGNORECASE)
# Lines that contain the word "total" but are not the amount to pay.
_NOT_THE_TOTAL = re.compile(
    r"\b(sub\s*-?\s*total|total\s+(items?|qty|quantity|savings?|saved|discount|tax|vat))\b",
    re.IGNORECASE,
)
# Lines whose amounts must not be used when inferring the total from the largest number.
_INFERENCE_BLACKLIST = re.compile(
    r"\b(sub\s*-?\s*total|tax|vat|change|cash|tender(ed)?|tip|discount|savings?|visa|mastercard|card)\b",
    re.IGNORECASE,
)
_AMOUNT_ONLY_LINE = re.compile(r"[\s$€£\d.,]+")


def _to_decimal(number: str) -> Optional[Decimal]:
    """Convert '1,234.50', '1.234,50', '12,99', '1,234' or '42' to Decimal.

    Rule: when both separators appear, the right-most one is the decimal mark.
    With a single separator type, a 3-digit tail means thousands grouping
    ('1,234' -> 1234) and a 1-2 digit tail means decimals ('12,99' -> 12.99).
    """
    has_dot, has_comma = "." in number, "," in number
    if has_dot and has_comma:
        decimal_mark = "." if number.rfind(".") > number.rfind(",") else ","
        thousands = "," if decimal_mark == "." else "."
        normalized = number.replace(thousands, "").replace(decimal_mark, ".")
    elif has_dot or has_comma:
        sep = "." if has_dot else ","
        parts = number.split(sep)
        if len(parts) > 2:                      # '1,234,567' -> grouping only
            if not all(len(p) == 3 for p in parts[1:]):
                return None
            normalized = "".join(parts)
        elif len(parts[1]) == 3:                # '1,234' -> thousands
            normalized = "".join(parts)
        elif len(parts[1]) in (1, 2):           # '12,99' -> decimals
            normalized = f"{parts[0]}.{parts[1]}"
        else:
            return None
    else:
        normalized = number
    try:
        return Decimal(normalized)
    except InvalidOperation:
        return None


def find_amounts(line: str, money_format_only: bool = False) -> list[Decimal]:
    """All monetary amounts on a line, left to right.

    With `money_format_only=True`, only numbers that look like money (a
    currency symbol or exactly 1-2 decimals) are returned, so quantities and
    reference numbers are ignored.
    """
    amounts = []
    for match in _NUMBER_TOKEN.finditer(line):
        raw = match.group("num")
        looks_like_money = bool(match.group("cur")) or bool(re.search(r"[.,]\d{1,2}$", raw))
        if money_format_only and not looks_like_money:
            continue
        value = _to_decimal(raw)
        if value is not None:
            amounts.append(value)
    return amounts


def _parse_amount(line: str) -> Optional[Decimal]:
    """Last amount on a line (the value is usually printed at the right edge)."""
    amounts = find_amounts(line)
    return amounts[-1] if amounts else None


# --------------------------------------------------------------------------
# Date parsing
# --------------------------------------------------------------------------

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}

_ISO_DATE = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})(?!\d)")
_DAY_MONTH_NAME = re.compile(
    r"(?<!\w)(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4}|\d{2})(?!\d)")
_MONTH_NAME_DAY = re.compile(
    r"(?<!\w)([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4}|\d{2})(?!\d)")


def _year(raw: str) -> int:
    value = int(raw)
    return 2000 + value if len(raw) == 2 else value


def _make_date(year: int, month: int, day: int) -> Optional[date]:
    if not 2000 <= year <= datetime.now(timezone.utc).year + 1:
        return None  # sanity bound: reject absurd dates (OCR noise)
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date_with_ambiguity(text: str, dayfirst: bool = False) -> tuple[Optional[date], bool]:
    """Find the first valid date in `text`.

    Returns (date, ambiguous). A numeric date such as 03/04/2024 is ambiguous
    when both parts are <= 12; it is read month-first unless `dayfirst=True`.
    """
    if m := _ISO_DATE.search(text):
        parsed = _make_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if parsed:
            return parsed, False

    for m in _NUMERIC_DATE.finditer(text):
        a, b, year = int(m.group(1)), int(m.group(2)), _year(m.group(3))
        if a > 12 and b <= 12:
            day, month, ambiguous = a, b, False
        elif b > 12 and a <= 12:
            month, day, ambiguous = a, b, False
        elif a <= 12 and b <= 12:
            day, month = (a, b) if dayfirst else (b, a)
            ambiguous = a != b
        else:
            continue
        parsed = _make_date(year, month, day)
        if parsed:
            return parsed, ambiguous

    for m in _DAY_MONTH_NAME.finditer(text):
        month = _MONTHS.get(m.group(2)[:3].lower())
        if month and (parsed := _make_date(_year(m.group(3)), month, int(m.group(1)))):
            return parsed, False

    for m in _MONTH_NAME_DAY.finditer(text):
        month = _MONTHS.get(m.group(1)[:3].lower())
        if month and (parsed := _make_date(_year(m.group(3)), month, int(m.group(2)))):
            return parsed, False

    return None, False


def _parse_date(text: str, dayfirst: bool = False) -> Optional[date]:
    return parse_date_with_ambiguity(text, dayfirst)[0]


# --------------------------------------------------------------------------
# Merchant guess
# --------------------------------------------------------------------------

_GENERIC_HEADER = re.compile(
    r"^(tax\s+)?(receipt|invoice|welcome|thank\s*you|customer\s+copy|merchant\s+copy|copy)\b",
    re.IGNORECASE,
)


def _guess_merchant_name(lines: list[str]) -> Optional[str]:
    """Heuristic: the merchant name is almost always in the first few
    non-empty lines, is not purely numeric, and is reasonably short."""
    for line in lines[:5]:
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"[\d\s\-/.:$,]+", stripped):
            continue  # looks like a date/amount/phone number
        if _GENERIC_HEADER.match(stripped):
            continue  # generic header such as "RECEIPT" / "WELCOME"
        if not re.search(r"[A-Za-z]{2,}", stripped):
            continue  # no real word in it
        if len(stripped) > 60:
            continue  # unlikely to be a store name
        return stripped
    return None


# --------------------------------------------------------------------------
# High-level extractor
# --------------------------------------------------------------------------

class ReceiptExtractor:
    """High-level entry point: image -> ExtractedReceipt (raw text + parsed
    structured fields). Combines an OCREngine with the parsing heuristics
    above.

    `dayfirst=True` reads ambiguous numeric dates (03/04/2024) as day/month.
    """

    def __init__(self, engine: OCREngine, dayfirst: bool = False) -> None:
        self.engine = engine
        self.dayfirst = dayfirst

    def extract(self, image: np.ndarray) -> ExtractedReceipt:
        return self.from_lines(self.engine.read_text(image))

    def from_lines(self, lines_with_conf: list[tuple[str, float]]) -> ExtractedReceipt:
        """Parse fields from OCR output. Useful on its own for testing and for
        re-parsing stored raw text without running OCR again."""
        lines = [text for text, _conf in lines_with_conf]
        if not lines:
            return ExtractedReceipt(
                raw_text="", confidence=0.0,
                warnings=["OCR returned no text; check image quality"],
            )

        warnings: list[str] = []
        amount, inferred = self._extract_total_amount(lines)
        if amount is None:
            warnings.append("Could not confidently extract a total amount")
        elif inferred:
            warnings.append("No 'total' line found; amount inferred as the largest value on the receipt")

        txn_date, ambiguous = self._extract_date(lines)
        if txn_date is None:
            warnings.append("Could not confidently extract a transaction date")
        elif ambiguous:
            warnings.append(
                f"Date is ambiguous (day/month order); read as "
                f"{'day-first' if self.dayfirst else 'month-first'}: {txn_date.isoformat()}")

        avg_confidence = sum(c for _, c in lines_with_conf) / len(lines_with_conf)
        return ExtractedReceipt(
            raw_text="\n".join(lines),
            amount=amount,
            transaction_date=txn_date,
            merchant_name=_guess_merchant_name(lines),
            confidence=round(avg_confidence, 3),
            line_items=lines,
            warnings=warnings,
        )

    @staticmethod
    def _total_priority(line: str) -> int:
        """2 = explicit amount-to-pay label, 1 = plain 'total', 0 = not a total line."""
        if _NOT_THE_TOTAL.search(line):
            return 0
        if _TOTAL_STRONG.search(line):
            return 2
        return 1 if _TOTAL_WEAK.search(line) else 0

    def _extract_total_amount(self, lines: list[str]) -> tuple[Optional[Decimal], bool]:
        """Returns (amount, inferred). Prefer labeled total lines (strongest label
        wins, then the last such line, since totals are printed near the bottom);
        fall back to the largest money-formatted value outside tax/change/tip lines."""
        labeled: list[tuple[int, Decimal]] = []
        for i, line in enumerate(lines):
            priority = self._total_priority(line)
            if not priority:
                continue
            amounts = find_amounts(line)
            if not amounts and i + 1 < len(lines) and _AMOUNT_ONLY_LINE.fullmatch(lines[i + 1].strip() or "x"):
                amounts = find_amounts(lines[i + 1])  # OCR split the label and its value
            if amounts:
                labeled.append((priority, amounts[-1]))
        if labeled:
            best = max(p for p, _ in labeled)
            return [a for p, a in labeled if p == best][-1], False

        candidates = []
        for line in lines:
            if _INFERENCE_BLACKLIST.search(line):
                continue
            candidates.extend(find_amounts(line, money_format_only=True))
        return (max(candidates), True) if candidates else (None, False)

    def _extract_date(self, lines: list[str]) -> tuple[Optional[date], bool]:
        for line in lines:
            parsed, ambiguous = parse_date_with_ambiguity(line, self.dayfirst)
            if parsed:
                return parsed, ambiguous
        return parse_date_with_ambiguity("\n".join(lines), self.dayfirst)
