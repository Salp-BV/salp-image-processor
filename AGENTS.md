# Agentic Onboarding: Salp Image Processor

> **Goal**: FastAPI image background removal and studio contact shadow microservice powered by **Two-Stage YOLOv8x-seg + BiRefNet PyTorch FP16 CUDA on Verda Serverless NVIDIA L40S GPUs** (`app_gpu.py`, Python 3.11) with edge color decontamination (`decontaminate_and_despill`).

## 1. Project Identity

- **Framework & Image Stack**: FastAPI (Python 3.11), PIL (Pillow), NumPy, Torchvision.
- **GPU Primary**: Two-Stage YOLOv8x-seg + BiRefNet PyTorch FP16 CUDA on Verda Serverless NVIDIA L40S (`app_gpu.py`, `Dockerfile.gpu`).
- **CPU Cold Standby**: Standalone Python 3.10-slim-bookworm + `u2net.onnx` (`168MB`) fallback (`app.py`, `Dockerfile`).
- **Media Output**: Processed assets served via Bunny.net CDN (`salp-media-cdn.b-cdn.net`).

## 2. Golden Paths

Run tests locally as the mandatory pre-push quality gate:

```bash
pytest                    # Linux / macOS
.\.venv\Scripts\pytest    # Windows
```

## 3. Non-Negotiable Pipeline & Security Invariants

1. **Dual-Header Constant-Time Auth**: Zero-trust API gating accepts `Authorization: Bearer <token>` or `X-Api-Key: <token>`, validated in constant-time via `secrets.compare_digest()` against `IMAGE_PROCESSOR_API_KEY`, `VERDA_API_KEY`, or `RUNPOD_API_KEY`.
2. **Stage 1 — Global Alpha Matting**: Full-frame `1024x1024` BiRefNet PyTorch FP16 segmentation preserving fine geometries (wireframes, slender stems, headphone headband arches). Smooth noise-floor thresholding maps `[0.15, 0.85]` to `[0.0, 1.0]`.
3. **Stage 2 — Color Decontamination & Despill (`decontaminate_and_despill`)**: Vectorized edge chroma neutralization. Samples background color from the image perimeter where `alpha < 0.05`, then unmixes `F = (I - (1 - alpha) * B) / alpha` on semi-transparent edge pixels (`0.02 < alpha < 0.92`) to eliminate ambient colored backdrop bleed.
4. **Stage 3 — Canvas Normalization & Studio Contact Shadow**: Auto-centers foreground with `85%` proportional fit on a `1:1` square canvas clamped to `[1000px, 2048px]`. Guarantees `100%` pure `#FFFFFF` (`[255, 255, 255]`) perimeter and corner purity, with a soft Gaussian-blurred ground contact shadow beneath the object base.
5. **Observability & PII Scrubbing**: GlitchTip / Sentry error tracking MUST scrub `Authorization` and `X-Api-Key` headers before transmission.

## 4. Global Skills & On-Demand Reference Docs

- **Git & Release Flow**: Follow global `/git-staging`, `/git-promote-main`, and `/git-full-release` skills (`feat/*` -> `staging` via Squash-and-Merge; `staging` -> `main` via Merge Commit, never squash).
- **Error Triage**: Use global `glitchtip-triage` skill (GlitchTip project slug: `salp-image-processor`).
- **Secrets & Credentials**: Use global `salp-secrets` skill (`salp-exec --scope ...`). Never read `.env*` or dump raw secrets.
- **Deployment & Scaling Reference**: Read [`agent-docs/verda-deployment.md`](agent-docs/verda-deployment.md) on demand for Verda Serverless GPU direct endpoints, replica scaling (`0-4` prod / `0-2` staging, `300s` idle), `scripts/provision_verda.py`, `.github/workflows/deploy-verda.yml`, GHCR tags, `"should_use_cached_image": True` warm-up SLA, CPU cold standby, and decommissioned Hetzner Coolify routes.
