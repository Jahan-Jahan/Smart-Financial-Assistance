"""Train the ML transaction classifier from a labeled CSV and save it.

CSV columns: description, category   (category must be one of the Category values).

Usage:
    python -m scripts.train_classifier --data eval/data/transactions.csv --out models/classifier.joblib
Then run the API with:  CLASSIFIER_MODEL_PATH=models/classifier.joblib
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from finance_ai_core.nlp.classifier import MLCategoryClassifier


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="models/classifier.joblib")
    ap.add_argument("--analyzer", choices=["char_wb", "word"], default="char_wb")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    model = MLCategoryClassifier(analyzer=args.analyzer)
    model.train([r["description"] for r in rows], [r["category"] for r in rows])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"Trained on {len(rows)} rows, saved to {args.out}")


if __name__ == "__main__":
    main()
