"""Evaluate the transaction classifier on UNSEEN merchants.

Rows are split by merchant (GroupShuffleSplit), so the test set contains only
merchants the model never saw during training. This measures generalisation,
not memorisation of merchant strings. Compared systems:
    rules            keyword rules only (no training)
    ml_word          TF-IDF word 1-2 grams + logistic regression
    ml_char          TF-IDF char 2-5 grams + logistic regression
    composed_char    ml_char, falling back to rules below a confidence threshold

Usage:
    python -m eval.make_synthetic_transactions
    python -m eval.evaluate_classifier --data eval/data/transactions.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from finance_ai_core.nlp.classifier import KeywordRuleClassifier, MLCategoryClassifier, TransactionClassifier

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]


def load(path: Path) -> tuple[list[str], list[str], list[str]]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["description"] for r in rows], [r["category"] for r in rows], [r["merchant"] for r in rows]


def metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}


def evaluate(path: Path, n_splits: int, test_size: float, seed: int) -> dict:
    X, y, groups = load(path)
    X, y, groups = np.array(X, dtype=object), np.array(y), np.array(groups)
    splitter = GroupShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=seed)
    rules = KeywordRuleClassifier()

    runs: dict[str, list[dict[str, float]]] = {}

    def record(name: str, y_true, y_pred) -> None:
        runs.setdefault(name, []).append(metrics(list(y_true), list(y_pred)))

    for train_idx, test_idx in splitter.split(X, y, groups):
        X_tr, y_tr, X_te, y_te = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
        record("rules", y_te, [rules.classify(d).category.value for d in X_te])

        models = {}
        for analyzer, name in (("word", "ml_word"), ("char_wb", "ml_char")):
            model = MLCategoryClassifier(analyzer=analyzer)
            model.train(list(X_tr), list(y_tr))
            models[name] = model
            record(name, y_te, [model.classify(d).category.value for d in X_te])

        for threshold in THRESHOLDS:
            composed = TransactionClassifier(ml_classifier=models["ml_char"], ml_confidence_threshold=threshold)
            record(f"composed_char@{threshold}", y_te, [composed.classify(d).category.value for d in X_te])

    summary = {name: {k: round(float(np.mean([r[k] for r in rs])), 3) for k in rs[0]}
               | {"accuracy_std": round(float(np.std([r["accuracy"] for r in rs])), 3)}
               for name, rs in runs.items()}
    return {"n_rows": len(X), "n_merchants": int(len(set(groups))), "n_splits": n_splits,
            "test_size": test_size, "results": summary}


def to_markdown(report: dict) -> str:
    rows = ["| System | Accuracy | Macro-F1 | Accuracy std |", "|---|---|---|---|"]
    for name, m in report["results"].items():
        rows.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['accuracy_std']:.3f} |")
    return "\n".join(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="eval/data/transactions.csv")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    report = evaluate(Path(args.data), args.splits, args.test_size, args.seed)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "classifier_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = to_markdown(report)
    (Path(args.out) / "classifier_eval.md").write_text(table + "\n", encoding="utf-8")
    print(f"{report['n_rows']} rows, {report['n_merchants']} merchants, {args.splits} grouped splits")
    print(table)
