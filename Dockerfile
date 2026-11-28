FROM python:3.12-slim

# Tesseract OCR engine + the shared lib OpenCV needs
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-ocr.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY finance_ai_core ./finance_ai_core
COPY finance_api ./finance_api

# SQLite file lives on a volume so data survives container restarts
ENV DATABASE_PATH=/data/finance.db
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "finance_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
