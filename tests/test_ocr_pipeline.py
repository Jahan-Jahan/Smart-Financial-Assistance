"""End-to-end OCR test with the real Tesseract engine (skipped when it is not installed)."""
import json
import shutil
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest


def _require_ocr_stack():
    pytest.importorskip("cv2")
    pytest.importorskip("pytesseract")
    pytest.importorskip("PIL")
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract binary not found")


def _generate(tmp_path: Path):
    from eval.make_synthetic_receipts import FONT_CANDIDATES, generate

    if not any(Path(f).exists() for f in FONT_CANDIDATES):
        pytest.skip("no monospace TrueType font available for rendering test receipts")
    return generate(tmp_path, count=12, seed=7)


def test_clean_receipts_are_extracted_exactly_through_the_full_pipeline(tmp_path):
    _require_ocr_stack()
    import cv2

    from finance_ai_core.ocr.extractor import ReceiptExtractor, TesseractEngine
    from finance_ai_core.ocr.preprocessor import ReceiptPreprocessor

    labels = [lab for lab in _generate(tmp_path) if lab["condition"] == "clean"]
    assert labels
    extractor, pre = ReceiptExtractor(TesseractEngine()), ReceiptPreprocessor()
    for label in labels:
        gray = cv2.imread(str(tmp_path / label["file"]), cv2.IMREAD_GRAYSCALE)
        receipt = extractor.extract(pre.process(image_array=gray))
        assert receipt.amount == Decimal(label["total"]), label
        assert receipt.transaction_date == date.fromisoformat(label["date"]), label


def test_tesseract_engine_keeps_separate_blocks_on_separate_lines(tmp_path):
    _require_ocr_stack()
    import cv2

    from finance_ai_core.ocr.extractor import TesseractEngine

    label = _generate(tmp_path)[0]
    gray = cv2.imread(str(tmp_path / label["file"]), cv2.IMREAD_GRAYSCALE)
    lines = [text for text, _ in TesseractEngine().read_text(gray)]
    assert len(lines) >= 8                       # header, date, items, subtotal, tax, total ...
    assert sum("TOTAL" in line.upper() for line in lines) >= 1
