FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CV_ASSURE_PUBLIC_MODE=1 \
    CV_ASSURE_MAX_UPLOAD_MB=100

WORKDIR /app

# OpenCV headless and Pillow runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml AGENTS.md ./
COPY cv_assure/ ./cv_assure/
COPY backend/ ./backend/
COPY policies/ ./policies/
COPY frontend/dist/ ./frontend/dist/

# Install CPU-only PyTorch and project dependencies from pyproject.toml
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu .

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
