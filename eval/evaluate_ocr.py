"""Evaluate receipt field extraction (OCR + parsing) against labeled images.

Compares two variants on every image: raw grayscale vs the full preprocessing
pipeline, and breaks accuracy down by image condition.

labels.json format (one entry per image; add your own photos the same way):
    [{"file": "images/receipt_000.png", "merchant": "CAFE ROMA",
      "date": "2025-03-19", "total": "32.67", "condition": "clean"}, ...]

Usage:
    python -m eval.make_synthetic_receipts --out eval/receipts --count 60
    python -m eval.evaluate_ocr --dir eval/receipts --engine tesseract
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import cv2

from finance_ai_core.ocr.extractor import EasyOCREngine, ReceiptExtractor, TesseractEngine
from finance_ai_core.ocr.preprocessor import ReceiptPreprocessor


def _norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def score_receipt(result, label: dict) -> dict[str, bool]:
    return {
        "total": result.amount is not None and result.amount == Decimal(label["total"]),
        "date": result.transaction_date == date.fromisoformat(label["date"]),
        "merchant": _norm(result.merchant_name) == _norm(label["merchant"]),
    }


def evaluate(directory: Path, engine_name: str, limit: int | None) -> dict:
    labels = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    if limit:
        labels = labels[:limit]
    engine = TesseractEngine() if engine_name == "tesseract" else EasyOCREngine()
    extractor = ReceiptExtractor(engine)
    preprocessor = ReceiptPreprocessor()

    # hits[variant][condition][field] -> [correct, total]
    hits: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    for i, label in enumerate(labels, 1):
        gray = cv2.imread(str(directory / label["file"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"warning: could not read {label['file']}, skipped")
            continue
        variants = {"raw_gray": gray, "preprocessed": preprocessor.process(image_array=gray)}
        for variant, image in variants.items():
            correct = score_receipt(extractor.extract(image), label)
            for key in (label.get("condition", "unknown"), "ALL"):
                for field, ok in correct.items():
                    cell = hits[variant][key][field]
                    cell[0] += int(ok)
                    cell[1] += 1
        if i % 10 == 0:
            print(f"  processed {i}/{len(labels)}")

    report = {v: {c: {f: round(ok / n, 3) for f, (ok, n) in fields.items()} | {"n": next(iter(fields.values()))[1]}
                  for c, fields in conds.items()} for v, conds in hits.items()}
    return {"engine": engine_name, "n_images": len(labels), "accuracy": report}


def to_markdown(report: dict) -> str:
    rows = ["| Variant | Condition | n | Total | Date | Merchant |", "|---|---|---|---|---|---|"]
    for variant, conds in report["accuracy"].items():
        for cond in sorted(conds, key=lambda c: (c == "ALL", c)):
            m = conds[cond]
            rows.append(f"| {variant} | {cond} | {m['n']} | {m['total']:.2f} | {m['date']:.2f} | {m['merchant']:.2f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="eval/receipts")
    ap.add_argument("--engine", choices=["tesseract", "easyocr"], default="tesseract")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    result = evaluate(Path(args.dir), args.engine, args.limit)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "ocr_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    table = to_markdown(result)
    (Path(args.out) / "ocr_eval.md").write_text(table + "\n", encoding="utf-8")
    print(table)
