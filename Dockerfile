# Stage 1: builder — install all deps and run tests
FROM python:3.11-slim AS builder

# Install system dependencies required for OpenCV and other packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy and install all dependencies (including dev)
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# Copy source and tests
COPY src/ src/
COPY tests/ tests/
COPY pyproject.toml .

# Run tests — build fails if tests fail
RUN PYTHONPATH=/build pip install --no-cache-dir -e . --prefix=/install \
    && PYTHONPATH=/build python -m pytest tests/ -v --tb=short


# Stage 2: production — minimal image with non-root user
FROM python:3.11-slim AS production

# Install only runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Copy installed packages from builder (runtime only — no dev tools)
COPY --from=builder /install /usr/local

# Copy application source
COPY --from=builder /build/src/ src/

# Switch to non-root user
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
