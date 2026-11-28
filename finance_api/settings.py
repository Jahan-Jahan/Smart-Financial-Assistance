"""Runtime configuration, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_path: str = "finance.db"
    classifier_model_path: str | None = None   # joblib file produced by scripts/train_classifier.py
    ocr_engine: str = "tesseract"               # "tesseract" or "easyocr"
    max_upload_bytes: int = 10 * 1024 * 1024

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_path=os.getenv("DATABASE_PATH", "finance.db"),
            classifier_model_path=os.getenv("CLASSIFIER_MODEL_PATH") or None,
            ocr_engine=os.getenv("OCR_ENGINE", "tesseract").lower(),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        )
