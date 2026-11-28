"""finance_api: storage + orchestration + HTTP layer on top of finance_ai_core.

    db.py        SQLite repository (stdlib only)
    service.py   framework-free use cases: add transaction, extract receipt, summary
    schemas.py   Pydantic request/response models
    main.py      FastAPI application (thin: validation + HTTP mapping only)
"""
