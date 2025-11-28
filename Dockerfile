# =========================
# 1) Builder stage
# =========================
FROM python:3.10-slim AS builder

WORKDIR /app

# Install build tools only in the builder stage
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Choose which requirements file to use at build time:
#   docker build -t rag-app .                            # uses requirements.txt
#   docker build --build-arg REQUIREMENTS_FILE=requirements-gpu.txt -t rag-app-gpu .
ARG REQUIREMENTS_FILE=requirements.txt

COPY requirements.txt ./
# If you have GPU-specific requirements, harmless if not used, this file will be used when requested:
COPY requirements-gpu.txt ./

# Install Python deps into a separate prefix (/install) to copy later
RUN pip install --no-cache-dir --prefix=/install -r ${REQUIREMENTS_FILE}


# =========================
# 2) Runtime stage
# =========================
FROM python:3.10-slim

# Do not write .pyc files and use unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Runtime system dependencies only (no build-essential here)
# - poppler-utils    : for pdf2image / PDF operations
# - tesseract-ocr    : for OCR
# - libglib2.0-0, libgl1 : for image/PDF libs (e.g., PyMuPDF)
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils \
    tesseract-ocr \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Expose Streamlit default port
EXPOSE 8501

# The app reads config from .env via python-dotenv.
# We don't override your OLLAMA_* / DATA_DIR / etc. here.
CMD ["streamlit", "run", "src/app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
