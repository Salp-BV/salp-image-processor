# Stage 1: Builder stage
FROM python:3.11-slim-bookworm AS builder

WORKDIR /app

# Install curl and ca-certificates for downloading model weights with retries
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create isolated virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Pre-bake high-accuracy lightweight U2Net ONNX weights (168MB) with SHA-256 verification
RUN mkdir -p models && \
    curl -sSL --retry 5 --retry-delay 2 --connect-timeout 30 \
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx" \
    -o models/u2net.onnx && \
    echo "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491  models/u2net.onnx" | sha256sum -c -

# Stage 2: Final minimal & rootless runtime stage
FROM python:3.11-slim-bookworm AS runner

# Create dedicated unprivileged non-root system user & group
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /sbin/nologin -M appuser

WORKDIR /app

# Install curl, wget, and ca-certificates for Coolify health probes
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment and model from builder stage (root:root read-only)
COPY --chown=root:root --from=builder /opt/venv /opt/venv
COPY --chown=root:root --from=builder /app/models /app/models
COPY --chown=root:root --chmod=0644 app.py /app/app.py

# Keep /app and /opt/venv root-owned (0755); only /app/.cache and /tmp writable by appuser
RUN mkdir -p /app/.cache /tmp && \
    chown root:root /app /opt/venv /app/models && \
    chmod 0755 /app /opt/venv /app/models && \
    chown -R appuser:appgroup /app/.cache /tmp && \
    chmod 1777 /tmp

USER appuser

# Environment configuration: enforce single-threaded CPU execution and suppress spin-waiting
ENV PATH="/opt/venv/bin:$PATH" \
    PORT=8080 \
    PYTHONUNBUFFERED=1 \
    OMP_WAIT_POLICY=PASSIVE \
    OMP_NUM_THREADS=2 \
    ONNX_NUM_THREADS=2 \
    GOMP_SPINCOUNT=0 \
    KMP_BLOCKTIME=0 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

EXPOSE 8080

# Health check probe tuned for Coolify reverse proxy with grace period
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Start Uvicorn bound to port 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
