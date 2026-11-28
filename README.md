# Smart Financial Assistance

Personal-finance assistant that turns a receipt photo or a bank-statement line into a categorized,
scored transaction, and warns you when spending drifts away from your budget.

- **Receipt OCR**: image preprocessing (deskew, denoise, adaptive threshold) + Tesseract/EasyOCR + locale-aware
  parsing of total, date and merchant.
- **Transaction classification**: TF-IDF + logistic regression on character n-grams, with a keyword-rule
  fallback that works from day one with no training data.
- **Necessity score** (1-5) with a human-readable rationale.
- **Risk engine**: per-category budget safe zones and the 50/30/20 rule. Alerts fire only when a new
  transaction *crosses* a threshold, so you are not re-warned on every purchase.
- **HTTP API** (FastAPI + SQLite) and a framework-free core library.

## Architecture

```
finance_ai_core/            pure Python, no web framework, no database
  ocr/        preprocessor.py   image -> clean grayscale
              extractor.py      OCR engines + parsing (amount, date, merchant)
  nlp/        classifier.py     rules + ML + composed classifier
              necessity.py      1-5 necessity score with rationale
  advisory/   risk_engine.py    budget safe zones, 50/30/20, "crossed a threshold" alerts
  common/     types.py          dataclasses/enums shared by every layer
finance_api/                storage + use cases + HTTP
  db.py       SQLite repository          service.py   use cases (framework-free, fully tested)
  main.py     FastAPI routes             schemas.py   request/response models
eval/                       evaluation data generators and scripts
scripts/                    demo and model training
```

The API layer is deliberately thin: everything that matters lives in `service.py` and `finance_ai_core`,
which are tested without HTTP.

## Quick start

```bash
pip install -r requirements.txt            # core library only
python -m scripts.demo                     # runs the full flow in memory, prints classifications and alerts
```

Receipt OCR needs the Tesseract binary (`apt install tesseract-ocr`, `brew install tesseract`, or the
UB Mannheim installer on Windows):

```bash
pip install -r requirements-api.txt
uvicorn finance_api.main:app --reload      # http://localhost:8000/docs
# or
docker build -t finance-assistant . && docker run -p 8000:8000 -v finance-data:/data finance-assistant
```

Train and use the ML classifier (otherwise keyword rules are used):

```bash
python -m scripts.train_classifier --data eval/data/transactions.csv --out models/classifier.joblib
CLASSIFIER_MODEL_PATH=models/classifier.joblib uvicorn finance_api.main:app
```

Using the library directly:

```python
from decimal import Decimal
from finance_ai_core.nlp.classifier import TransactionClassifier
from finance_ai_core.ocr.extractor import ReceiptExtractor

TransactionClassifier().classify("Starbucks coffee run")       # Category.FOOD, confidence 0.70
receipt = ReceiptExtractor(engine=None).from_lines([("CAFE ROMA", 0.9), ("Subtotal 10.00", 0.9), ("Total 10.80", 0.9)])
receipt.amount                                                   # Decimal("10.80")
```

## API

| Method | Path | Purpose |
|---|---|---|
| PUT | `/users/{id}/income` | set monthly income |
| PUT | `/users/{id}/budgets/{category}` | set a category budget |
| POST | `/users/{id}/transactions` | classify, score, store and assess a transaction (returns new alerts) |
| GET | `/users/{id}/transactions?year=&month=` | list transactions |
| DELETE | `/users/{id}/transactions/{tid}` | delete a transaction |
| POST | `/users/{id}/receipts/extract` | upload a receipt image, get parsed fields + suggested category (nothing is stored) |
| GET | `/users/{id}/summary?year=&month=` | totals, 50/30/20 shares, budget status, alerts |
| GET | `/users/{id}/advisories` | alert history |

Receipt extraction is a two-step flow on purpose: OCR is error-prone, so the client shows the parsed
fields for confirmation and then posts the confirmed values with `source: "ocr"`.

**There is no authentication**: `user_id` is trusted as given. Put real auth in front of it before
exposing it to other people.

## Evaluation

Both evaluations run on **synthetic data**, so treat the numbers as optimistic upper bounds, and replace
the data with your own to get real numbers (see below). Environment: Tesseract 5.3.4, OpenCV 5.0.0,
scikit-learn 1.9.1.

### Receipt OCR (`python -m eval.make_synthetic_receipts && python -m eval.evaluate_ocr`)

60 rendered receipts (4 degradation types x 15) with known ground truth. Exact-match accuracy per field:

| Variant | Condition | n | Total | Date | Merchant |
|---|---|---|---|---|---|
| raw grayscale | clean | 15 | 1.00 | 1.00 | 1.00 |
| raw grayscale | low light | 15 | 0.27 | 0.27 | 0.33 |
| raw grayscale | noisy | 15 | 0.93 | 1.00 | 1.00 |
| raw grayscale | rotated | 15 | 0.80 | 0.87 | 1.00 |
| raw grayscale | **all** | 60 | **0.75** | **0.78** | **0.83** |
| preprocessed | clean | 15 | 1.00 | 1.00 | 1.00 |
| preprocessed | low light | 15 | 1.00 | 1.00 | 1.00 |
| preprocessed | noisy | 15 | 1.00 | 0.87 | 1.00 |
| preprocessed | rotated | 15 | 1.00 | 1.00 | 1.00 |
| preprocessed | **all** | 60 | **1.00** | **0.97** | **1.00** |

The preprocessing pipeline is what makes uneven lighting and tilted photos workable. Real photos (blur,
crumpled paper, thermal-print fading, different fonts) are harder: add your own images and labels to
`eval/receipts/labels.json` (format in `eval/evaluate_ocr.py`).

### Transaction classifier (`python -m eval.make_synthetic_transactions && python -m eval.evaluate_classifier`)

1,440 labeled descriptions from 239 merchants, split **by merchant** (5 grouped splits, 30% held out),
so the test set contains only merchants the model has never seen. About a third of the merchants are
pure invented brand names that no model can categorize, which caps the achievable accuracy.

| System | Accuracy | Macro-F1 |
|---|---|---|
| keyword rules only | 0.358 | 0.440 |
| ML, word n-grams | 0.566 | 0.565 |
| ML, character n-grams | 0.603 | 0.588 |
| **composed** (char ML, rules when a rule matches and ML is unsure) | **0.67** | **0.66** |

The composed classifier is flat across confidence thresholds 0.3 to 0.7 (accuracy 0.665-0.674), so the
default of 0.55 is not a sensitive setting. An earlier version that fell back to the rules' default
"Other" on low confidence scored lower, which is why the current fallback keeps the model's guess when
no rule matches.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Unit tests for every module, an end-to-end Tesseract test (skipped automatically if Tesseract is not
installed), database tests, and HTTP tests (skipped unless FastAPI is installed). GitHub Actions runs
the suite on Python 3.10 and 3.12.

## Limitations and roadmap

- English only. Persian support (EasyOCR `fa`, Persian keywords, Toman amounts, Jalali dates) is the
  most valuable next step.
- Amounts are single-currency; no currency detection or conversion.
- The classifier is trained on synthetic data. Collect real labeled transactions (the API already stores
  user-confirmed categories) and retrain.
- No authentication, SQLite only, single process. Swap `finance_api/db.py` for PostgreSQL for multi-user use.
- Line-item extraction is not implemented; only total, date and merchant are parsed.

## License

MIT, see `LICENSE`.
