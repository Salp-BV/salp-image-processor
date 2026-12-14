# Verda Serverless GPU Deployment & Cold Standby Fallback

On-demand deployment and infrastructure reference for `salp-image-processor`. Load this document when provisioning, scaling, debugging cold starts, updating container images, or working with the CPU cold-standby fallback.

## Verda Serverless GPU (Primary)

- **Deployment & Architecture**: Verda Serverless `NVIDIA L40S` GPU container deployments (`Dockerfile.gpu`, PyTorch FP16, Scale-to-Zero).
- **Direct Endpoints**: Scaled-to-zero serverless GPU container deployments accessible directly via:
  - **Production**: `https://containers.datacrunch.io/salp-img-production`
  - **Staging**: `https://containers.datacrunch.io/salp-img-staging`
- **Hardware & Scale-to-Zero Provisioning**: Dedicated NVIDIA L40S GPU per replica (`0` to `4` replicas in production, `0` to `2` in staging, scaling down after `300s` idle).
- **Automated Provisioning**: Managed via `scripts/provision_verda.py` and GitHub Actions `.github/workflows/deploy-verda.yml`.
  - **Production Image**: `ghcr.io/salp-bv/salp-image-processor:gpu-main`
  - **Staging Image**: `ghcr.io/salp-bv/salp-image-processor:gpu-staging`
- **Warm Cache & Performance SLA**: `"should_use_cached_image": True` enabled by default for rapid wake-up (`~25s`) from scale-to-zero state. Warm inference latency SLA `< 2.5s`.
- **Dual-Header Authentication**: Zero-trust API gating accepts either `Authorization: Bearer <token>` or `X-Api-Key: <token>`, validated in constant-time via `secrets.compare_digest()` against `IMAGE_PROCESSOR_API_KEY`, `VERDA_API_KEY`, or `RUNPOD_API_KEY`. Use the `salp-secrets` vault (`salp-exec`) when running provisioning or live endpoint checks.

## Cold Standby CPU Architecture

- Standalone CPU `Dockerfile` (`app.py`) uses `Python 3.10-slim-bookworm` + `u2net.onnx` (`168MB`) as a cold standby fallback image.
- Legacy Hetzner Node 1 Coolify PaaS routes (`image.salp.shop` / `staging.image.salp.shop`) are decommissioned in Coolify and DNS in favor of direct Verda serverless GPU endpoints.

## Media Output

- Processed image assets are served via Bunny.net CDN (`salp-media-cdn.b-cdn.net`).
