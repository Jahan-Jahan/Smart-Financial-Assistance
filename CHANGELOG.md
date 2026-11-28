# Changelog

## 0.3.0

### Fixed
- **OCR import**: `extractor.py` imported `easyocr` at module level, so the whole OCR module failed to
  import without EasyOCR/PyTorch even when only Tesseract was needed. Heavy imports are now lazy.
- **Amount parsing**
  - `12,99` was read as 1299 (100x too large); locale-aware parsing now handles `12,99`, `1,234.50`,
    `1.234,50` and `1,234`.
  - A `Subtotal` line was returned instead of `Total`; subtotal/tax/savings lines are excluded and the
    strongest total label wins (`Amount due` > `Total`).
  - Plain-integer totals (`Total 15`) were missed; percentages (`Tax 8.25%`), dates and phone numbers
    are no longer read as amounts.
  - A label and its value on separate OCR lines (`TOTAL` / `5.60`) are now joined.
- **Date parsing**: added `15 March 2024`, `March 15, 2024`, day-first numeric dates, two-digit years,
  a plausibility range, and an "ambiguous date" warning (`dayfirst` option).
- **Tesseract line grouping**: lines were keyed by line number only, merging unrelated lines from
  different blocks. They are now keyed by (block, paragraph, line).
- **Keyword matching**: substring matches caused false positives ("Barnes & Noble" and "barber" matched
  `bar`; "current" matched `rent`). Matching is now whole-word and longest-match-first, so
  "Uber Eats" counts once as Food instead of also matching `uber`. The generic keyword `subscription`
  no longer ties with brand names ("Netflix subscription" is Entertainment).
- **Risk engine**
  - The savings target was treated as a ceiling: saving 35% raised a CRITICAL alert and saving 0% raised
    none. Savings is now a floor (shortfall alert, opt-in via `include_savings_shortfall`).
  - `triggered_by_transaction_id` held the transaction description; it now holds the transaction id.
  - `check_category_budget` re-alerted on every purchase once over the threshold; the new
    `assess_new_transaction` reports only thresholds the new transaction crossed.
- `datetime.utcnow()` (deprecated in Python 3.12) replaced by timezone-aware UTC.

### Changed
- Deskew uses a projection-profile search instead of `cv2.minAreaRect`, whose angle convention differs
  between OpenCV versions. Skew beyond the configured limit is ignored.
- `TransactionClassifier`: when the ML model is unsure and no keyword rule matches, it keeps the model's
  guess instead of the rules' default "Other" (accuracy on unseen merchants 0.60 -> 0.67 in the
  evaluation below). `MLCategoryClassifier` defaults to character n-grams.
- Code moved into proper packages (`__init__.py` files, package version in `finance_ai_core/__init__.py`);
  requirements split into core / ocr / api / dev.

### Added
- Web dashboard served at `/` (plain HTML/CSS/JS, no build step): add transactions, scan receipts with a
  review step, income and budgets, category and 50/30/20 charts, alerts, history.
- `finance_api`: SQLite storage, service layer, FastAPI app (transactions, receipt extraction, monthly
  summary, advisories), Dockerfile.
- Evaluation: synthetic receipt generator + OCR evaluation, synthetic transaction generator + grouped
  (unseen-merchant) classifier evaluation.
- 70+ unit/integration tests (including an end-to-end Tesseract test), GitHub Actions CI, `scripts/demo.py`,
  `scripts/train_classifier.py`.
