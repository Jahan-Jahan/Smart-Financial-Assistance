"""FastAPI application. Thin by design: validation and HTTP mapping only.

Run:        uvicorn finance_api.main:app --reload
Dashboard:  http://localhost:8000/        (static HTML/JS in finance_api/static)
API docs:   http://localhost:8000/docs

NOTE: there is no authentication. `user_id` in the URL is trusted as given, so
this is a demo/single-user setup. Put real auth (e.g. OAuth2/JWT) in front of it
before exposing it to other people.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from finance_ai_core.common.types import Category
from finance_api import schemas
from finance_api.service import FinanceService, build_service
from finance_api.settings import Settings

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
STATIC_DIR = Path(__file__).parent / "static"


def create_app(service: Optional[FinanceService] = None, settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Smart Financial Assistance", version="0.3.0")
    state = {"service": service}

    def get_service() -> FinanceService:
        # Built lazily so importing this module (e.g. for docs/tests) has no side effects.
        if state["service"] is None:
            state["service"] = build_service(settings)
        return state["service"]

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.put("/users/{user_id}/income", status_code=204)
    def set_income(user_id: str, body: schemas.IncomeIn, svc: FinanceService = Depends(get_service)) -> None:
        svc.set_income(user_id, body.monthly_income)

    @app.put("/users/{user_id}/budgets/{category}", status_code=204)
    def set_budget(
        user_id: str, category: Category, body: schemas.BudgetIn, svc: FinanceService = Depends(get_service),
    ) -> None:
        svc.set_budget(user_id, category, body.allocated_amount)

    @app.post("/users/{user_id}/transactions", response_model=schemas.AddTransactionOut, status_code=201)
    def add_transaction(
        user_id: str, body: schemas.TransactionIn, svc: FinanceService = Depends(get_service),
    ) -> schemas.AddTransactionOut:
        try:
            result = svc.add_transaction(
                user_id, body.amount, body.transaction_date, body.description,
                merchant_name=body.merchant_name, category=body.category, source=body.source)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return schemas.AddTransactionOut(
            transaction=schemas.TransactionOut.model_validate(result.transaction),
            classification=schemas.ClassificationOut(
                category=result.classification.category, confidence=result.classification.confidence,
                source=result.classification.source),
            necessity=schemas.NecessityOut(score=result.necessity.score, rationale=result.necessity.rationale),
            advisories=[schemas.AdvisoryOut.model_validate(e) for e in result.advisories],
        )

    @app.get("/users/{user_id}/transactions", response_model=list[schemas.TransactionOut])
    def list_transactions(
        user_id: str,
        year: Optional[int] = Query(default=None, ge=2000, le=2100),
        month: Optional[int] = Query(default=None, ge=1, le=12),
        svc: FinanceService = Depends(get_service),
    ):
        if (year is None) != (month is None):
            raise HTTPException(status_code=422, detail="Provide both year and month, or neither")
        return svc.list_transactions(user_id, year, month)

    @app.delete("/users/{user_id}/transactions/{transaction_id}", status_code=204)
    def delete_transaction(user_id: str, transaction_id: str, svc: FinanceService = Depends(get_service)) -> None:
        if not svc.delete_transaction(user_id, transaction_id):
            raise HTTPException(status_code=404, detail="Transaction not found")

    @app.post("/users/{user_id}/receipts/extract", response_model=schemas.ReceiptOut)
    async def extract_receipt(
        user_id: str, file: UploadFile = File(...), svc: FinanceService = Depends(get_service),
    ) -> schemas.ReceiptOut:
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Image is too large")
        try:
            result = svc.extract_receipt(data)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        receipt = result.receipt
        suggestion = result.suggested_category
        return schemas.ReceiptOut(
            amount=receipt.amount, transaction_date=receipt.transaction_date,
            merchant_name=receipt.merchant_name, confidence=receipt.confidence,
            raw_text=receipt.raw_text, warnings=receipt.warnings,
            suggested_category=schemas.ClassificationOut(
                category=suggestion.category, confidence=suggestion.confidence, source=suggestion.source,
            ) if suggestion else None,
        )

    @app.get("/users/{user_id}/summary", response_model=schemas.SummaryOut)
    def summary(
        user_id: str,
        year: int = Query(ge=2000, le=2100),
        month: int = Query(ge=1, le=12),
        svc: FinanceService = Depends(get_service),
    ):
        data = svc.monthly_summary(user_id, year, month)
        data["by_group"] = {g.value: v for g, v in data["by_group"].items()}
        return data

    @app.get("/users/{user_id}/advisories", response_model=list[schemas.AdvisoryOut])
    def advisories(
        user_id: str, limit: int = Query(default=50, ge=1, le=200), svc: FinanceService = Depends(get_service),
    ):
        return svc.list_advisories(user_id, limit)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
