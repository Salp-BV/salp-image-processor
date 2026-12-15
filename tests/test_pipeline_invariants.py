"""
Offline unit tests for core Salp Image Processor pipeline & security invariants.
Runs completely offline on CPU with BiRefNet/ONNX mocked (zero GPU required).
"""

import io
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]

_APP_GPU_MODULE = None
_APP_CPU_MODULE = None


def _load_app_gpu():
    """Import app_gpu safely in CPU-only environments without torch/transformers."""
    global _APP_GPU_MODULE
    if _APP_GPU_MODULE is not None:
        return _APP_GPU_MODULE

    if "torch" not in sys.modules:
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        sys.modules["torch"] = mock_torch

    if "torchvision" not in sys.modules:
        mock_torchvision = MagicMock()
        mock_transforms = MagicMock()
        mock_torchvision.transforms = mock_transforms
        sys.modules["torchvision"] = mock_torchvision
        sys.modules["torchvision.transforms"] = mock_transforms

    if "transformers" not in sys.modules:
        sys.modules["transformers"] = MagicMock()

    import app_gpu

    _APP_GPU_MODULE = app_gpu
    return _APP_GPU_MODULE


def _load_app_cpu():
    """Import app (CPU standby) safely without an ONNX model file on disk."""
    global _APP_CPU_MODULE
    if _APP_CPU_MODULE is not None:
        return _APP_CPU_MODULE

    if "onnxruntime" not in sys.modules:
        sys.modules["onnxruntime"] = MagicMock()
        import app as app_cpu
    else:
        with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
            import app as app_cpu

    _APP_CPU_MODULE = app_cpu
    return _APP_CPU_MODULE


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _run_mocked_remove_background(
    monkeypatch,
    app_gpu,
    source_image: Image.Image,
    mask_pil: Image.Image,
    api_key: str = "test-pipeline-key",
    extra_payload: dict | None = None,
):
    """Execute POST /remove-background with mocked network fetch and BiRefNet inference."""
    image_bytes = _encode_png(source_image)

    monkeypatch.setattr(app_gpu, "IMAGE_PROCESSOR_API_KEY", api_key)
    monkeypatch.setattr(app_gpu, "VERDA_API_KEY", "")
    monkeypatch.setattr(app_gpu, "fetch_image_securely", lambda _url: image_bytes)
    monkeypatch.setattr(app_gpu, "image_transforms", MagicMock())
    monkeypatch.setattr(app_gpu, "biref_model", MagicMock())
    mock_transforms = MagicMock()
    mock_transforms.ToPILImage = lambda: (lambda _pred: mask_pil)
    monkeypatch.setattr(app_gpu, "transforms", mock_transforms)

    payload = {"image_url": "https://salp-media-cdn.b-cdn.net/products/synthetic.png"}
    if extra_payload:
        payload.update(extra_payload)

    client = TestClient(app_gpu.app)
    resp = client.post(
        "/remove-background",
        json=payload,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    return resp


# ---------------------------------------------------------------------------
# Stage 2: Color Decontamination & Despill
# ---------------------------------------------------------------------------


def test_stage2_decontaminate_and_despill_unmixes_colored_fringe_preserves_opaque_core():
    app_gpu = _load_app_gpu()
    size = 200
    bg_color = np.array([255, 255, 0], dtype=np.float32)  # Bright yellow backdrop
    fg_color = np.array([20, 40, 180], dtype=np.float32)  # Dark navy product

    rgb = np.tile(bg_color, (size, size, 1))
    alpha = np.zeros((size, size), dtype=np.uint8)

    # Semi-transparent fringe ring (alpha = 128 -> ~0.502, strictly inside 0.02 < alpha < 0.92)
    fringe_alpha_u8 = 128
    fringe_alpha = fringe_alpha_u8 / 255.0
    blended_fringe = np.round(fringe_alpha * fg_color + (1.0 - fringe_alpha) * bg_color)
    rgb[44:156, 44:156] = blended_fringe
    alpha[44:156, 44:156] = fringe_alpha_u8

    # Opaque core (alpha = 255 -> 1.0, must NOT be altered)
    rgb[54:146, 54:146] = fg_color
    alpha[54:146, 54:146] = 255

    orig_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    mask_img = Image.fromarray(alpha, mode="L")

    cleaned = app_gpu.decontaminate_and_despill(orig_img, mask_img)
    assert cleaned.mode == "RGBA"
    cleaned_np = np.array(cleaned)

    # Alpha channel must be preserved verbatim
    assert np.array_equal(cleaned_np[:, :, 3], alpha)

    # Opaque core pixels must remain completely uncorrupted
    core_rgb = cleaned_np[54:146, 54:146, :3]
    assert np.all(core_rgb == fg_color.astype(np.uint8))

    # Semi-transparent fringe pixels must have yellow backdrop bleed unmixed back toward fg_color
    top_fringe_rgb = cleaned_np[45:53, 60:140, :3].astype(np.float32)
    assert float(np.mean(top_fringe_rgb[:, :, 0])) < 30.0  # Red reduced from ~137 -> ~20
    assert float(np.mean(top_fringe_rgb[:, :, 1])) < 50.0  # Green reduced from ~147 -> ~40
    assert float(np.mean(top_fringe_rgb[:, :, 2])) > 170.0  # Blue restored from ~90 -> ~180


def test_stage2_decontaminate_and_despill_fallback_when_no_transparent_border():
    app_gpu = _load_app_gpu()
    size = 80
    rgb = np.full((size, size, 3), [120, 140, 160], dtype=np.uint8)
    # Entire border opaque (alpha = 255), small semi-transparent interior patch -> falls back to white bg
    alpha = np.full((size, size), 255, dtype=np.uint8)
    alpha[30:50, 30:50] = 150

    cleaned = app_gpu.decontaminate_and_despill(
        Image.fromarray(rgb, mode="RGB"),
        Image.fromarray(alpha, mode="L"),
    )
    cleaned_np = np.array(cleaned)
    assert cleaned.mode == "RGBA"
    assert np.array_equal(cleaned_np[0:10, 0:10, :3], rgb[0:10, 0:10])
    assert np.array_equal(cleaned_np[:, :, 3], alpha)


# ---------------------------------------------------------------------------
# Stage 3: Canvas Normalization (1:1 [1000, 2048], ~85% Fit), #FFFFFF Purity & Contact Shadow
# ---------------------------------------------------------------------------


def test_stage3_canvas_normalization_85pct_fit_white_perimeter_and_contact_shadow(monkeypatch):
    app_gpu = _load_app_gpu()
    src_w, src_h = 1400, 1200
    # Colored studio backdrop with dark navy product occupying 1200x800
    rgb = np.full((src_h, src_w, 3), [235, 225, 210], dtype=np.uint8)
    rgb[200:1000, 100:1300] = [25, 45, 95]

    mask = np.zeros((src_h, src_w), dtype=np.uint8)
    mask[200:1000, 100:1300] = 255

    resp = _run_mocked_remove_background(
        monkeypatch,
        app_gpu,
        Image.fromarray(rgb, mode="RGB"),
        Image.fromarray(mask, mode="L"),
    )
    assert resp.status_code == 200, resp.text
    assert "image/jpeg" in resp.headers.get("content-type", "")

    out_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    out_w, out_h = out_img.size
    out_np = np.array(out_img)

    # 1. 1:1 square output matching raw_dim=1400 within [1000, 2048]
    assert out_w == out_h == 1400

    # 2. Pure #FFFFFF [255, 255, 255] on all 4 corners and outer 5-pixel perimeter
    corners = [out_np[0, 0], out_np[0, out_w - 1], out_np[out_h - 1, 0], out_np[out_h - 1, out_w - 1]]
    for idx, corner in enumerate(corners):
        assert np.array_equal(corner, [255, 255, 255]), f"Corner {idx} not pure white: {corner}"

    assert np.all(out_np[0:5, :] == 255), "Top 5px perimeter must be pure #FFFFFF"
    assert np.all(out_np[out_h - 5 : out_h, :] == 255), "Bottom 5px perimeter must be pure #FFFFFF"
    assert np.all(out_np[:, 0:5] == 255), "Left 5px perimeter must be pure #FFFFFF"
    assert np.all(out_np[:, out_w - 5 : out_w] == 255), "Right 5px perimeter must be pure #FFFFFF"

    # 3. ~85% foreground proportional fit & auto-centering
    navy_mask = (out_np[:, :, 2].astype(np.int16) - out_np[:, :, 0].astype(np.int16) > 30) & (out_np[:, :, 0] < 80)
    ys, xs = np.where(navy_mask)
    assert len(xs) > 0 and len(ys) > 0
    fg_x0, fg_x1 = int(xs.min()), int(xs.max())
    fg_y0, fg_y1 = int(ys.min()), int(ys.max())
    measured_w = fg_x1 - fg_x0 + 1
    measured_h = fg_y1 - fg_y0 + 1

    expected_w = int(1400 * 0.85)  # 1190px
    assert abs(measured_w - expected_w) <= 6, f"Expected ~{expected_w}px width (85%), got {measured_w}px"
    assert abs((measured_w / measured_h) - (1200 / 800)) < 0.03
    assert abs(((fg_x0 + fg_x1) / 2.0) - (out_w / 2.0)) <= 4.0
    assert abs(((fg_y0 + fg_y1) / 2.0) - (out_h / 2.0)) <= 4.0

    # 4. Studio ground contact shadow present directly beneath object base (and absent above top edge)
    center_x_slice = slice(out_w // 2 - 200, out_w // 2 + 200)
    below_base_strip = out_np[fg_y1 + 4 : min(out_h - 10, fg_y1 + 45), center_x_slice]
    above_top_strip = out_np[max(10, fg_y0 - 45) : fg_y0 - 4, center_x_slice]

    assert float(np.min(below_base_strip)) < 235.0, "Expected visible darkened ground contact shadow beneath object base"
    assert float(np.mean(below_base_strip)) < float(np.mean(above_top_strip)) - 5.0
    assert float(np.min(above_top_strip)) >= 250.0, "Area above product top edge should remain clean studio white"


@pytest.mark.parametrize(
    ("src_w", "src_h", "expected_canvas"),
    [
        (850, 820, 1000),   # Clamped up to 1000px floor
        (2600, 1800, 2048),  # Clamped down to 2048px ceiling
    ],
)
def test_stage3_canvas_clamped_to_1000_2048_bounds(monkeypatch, src_w, src_h, expected_canvas):
    app_gpu = _load_app_gpu()
    rgb = np.full((src_h, src_w, 3), [240, 240, 240], dtype=np.uint8)
    margin_x, margin_y = int(src_w * 0.08), int(src_h * 0.12)
    rgb[margin_y : src_h - margin_y, margin_x : src_w - margin_x] = [30, 50, 90]

    mask = np.zeros((src_h, src_w), dtype=np.uint8)
    mask[margin_y : src_h - margin_y, margin_x : src_w - margin_x] = 255

    resp = _run_mocked_remove_background(
        monkeypatch,
        app_gpu,
        Image.fromarray(rgb, mode="RGB"),
        Image.fromarray(mask, mode="L"),
    )
    assert resp.status_code == 200, resp.text
    out_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    assert out_img.size == (expected_canvas, expected_canvas)

    out_np = np.array(out_img)
    for corner in (
        out_np[0, 0],
        out_np[0, expected_canvas - 1],
        out_np[expected_canvas - 1, 0],
        out_np[expected_canvas - 1, expected_canvas - 1],
    ):
        assert np.array_equal(corner, [255, 255, 255])


# ---------------------------------------------------------------------------
# Dual-Header Constant-Time Auth (FastAPI TestClient)
# ---------------------------------------------------------------------------


def test_dual_header_auth_gpu_accepts_bearer_and_x_api_key_and_rejects_missing_or_invalid(monkeypatch):
    app_gpu = _load_app_gpu()
    monkeypatch.setattr(app_gpu, "IMAGE_PROCESSOR_API_KEY", "gpu-primary-secret")
    monkeypatch.setattr(app_gpu, "VERDA_API_KEY", "verda-secondary-secret")

    client = TestClient(app_gpu.app)

    # Legacy RUNPOD_API_KEY must not exist or be accepted
    assert not hasattr(app_gpu, "RUNPOD_API_KEY")

    # Missing token -> 401/403 fail-closed
    resp_missing = client.post("/remove-background", json={"image_url": "https://example.com/a.jpg"})
    assert resp_missing.status_code in (401, 403)

    # Invalid Bearer token -> 401/403
    resp_bad_bearer = client.post(
        "/remove-background",
        json={"image_url": "https://example.com/a.jpg"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert resp_bad_bearer.status_code in (401, 403)

    # Invalid X-Api-Key -> 401/403
    resp_bad_xkey = client.post(
        "/remove-background",
        json={"image_url": "https://example.com/a.jpg"},
        headers={"X-Api-Key": "wrong-key"},
    )
    assert resp_bad_xkey.status_code in (401, 403)

    # Valid Authorization: Bearer passes auth (hits 422 Pydantic validation for missing image_url)
    with patch.object(app_gpu.secrets, "compare_digest", wraps=app_gpu.secrets.compare_digest) as spy_cmp:
        resp_ok_bearer = client.post(
            "/remove-background",
            json={},
            headers={"Authorization": "Bearer gpu-primary-secret"},
        )
        assert resp_ok_bearer.status_code == 422
        assert any("image_url" in err.get("loc", []) for err in resp_ok_bearer.json()["detail"])
        assert spy_cmp.called

    # Valid X-Api-Key passes auth (hits 422 Pydantic validation for missing image_url)
    with patch.object(app_gpu.secrets, "compare_digest", wraps=app_gpu.secrets.compare_digest) as spy_cmp:
        resp_ok_xkey = client.post(
            "/remove-background",
            json={},
            headers={"X-Api-Key": "verda-secondary-secret"},
        )
        assert resp_ok_xkey.status_code == 422
        assert any("image_url" in err.get("loc", []) for err in resp_ok_xkey.json()["detail"])
        assert spy_cmp.called


def test_dual_header_auth_gpu_fails_closed_500_when_unconfigured(monkeypatch):
    app_gpu = _load_app_gpu()
    monkeypatch.setattr(app_gpu, "IMAGE_PROCESSOR_API_KEY", "")
    monkeypatch.setattr(app_gpu, "VERDA_API_KEY", "")

    client = TestClient(app_gpu.app)
    resp = client.post(
        "/remove-background",
        json={"image_url": "https://example.com/a.jpg"},
        headers={"Authorization": "Bearer anything"},
    )
    assert resp.status_code == 500


def test_auth_cpu_standby_rejects_missing_and_invalid_and_accepts_valid_bearer(monkeypatch):
    app_cpu = _load_app_cpu()
    monkeypatch.setattr(app_cpu, "IMAGE_PROCESSOR_API_KEY", "cpu-standby-secret")

    client = TestClient(app_cpu.app)

    resp_missing = client.post("/remove-background", json={"image_url": "https://example.com/a.jpg"})
    assert resp_missing.status_code == 401

    resp_invalid = client.post(
        "/remove-background",
        json={"image_url": "https://example.com/a.jpg"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert resp_invalid.status_code == 403

    resp_valid = client.post(
        "/remove-background",
        json={},
        headers={"Authorization": "Bearer cpu-standby-secret"},
    )
    assert resp_valid.status_code == 422
    assert any("image_url" in err.get("loc", []) for err in resp_valid.json()["detail"])


# ---------------------------------------------------------------------------
# Pre-Auth 64 KB Body Cap, Strict Pydantic Validation & Sanitized Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_pre_auth_body_cap_rejects_oversized_content_length_with_413(target):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    client = TestClient(mod.app)
    oversized = b'{"image_url":"https://example.com/' + (b"a" * 70_000) + b'.jpg"}'

    # Unauthenticated request must still be rejected with 413 BEFORE auth or JSON parsing
    resp = client.post(
        "/remove-background",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert "64KB" in resp.json()["detail"]


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_pre_auth_body_cap_rejects_streaming_chunked_body_over_64kb_with_413(target):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    client = TestClient(mod.app)

    def _chunk_stream():
        for _ in range(10):
            yield b"x" * 8_192

    resp = client.post(
        "/remove-background",
        content=_chunk_stream(),
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
    assert "64KB" in resp.json()["detail"]


@pytest.mark.parametrize("target", ["gpu", "cpu"])
@pytest.mark.parametrize(
    "bad_payload",
    [
        {"image_url": "file:///etc/passwd"},
        {"image_url": "ftp://example.com/a.jpg"},
        {"image_url": "https://example.com/a.jpg", "min_resolution": 32},
        {"image_url": "https://example.com/a.jpg", "min_resolution": 5000},
        {"image_url": "https://example.com/a.jpg", "min_resolution": "not-an-int"},
    ],
)
def test_pydantic_schema_rejects_invalid_payloads(monkeypatch, target, bad_payload):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    monkeypatch.setattr(mod, "IMAGE_PROCESSOR_API_KEY", "test-schema-key")
    client = TestClient(mod.app)

    resp = client.post(
        "/remove-background",
        json=bad_payload,
        headers={"Authorization": "Bearer test-schema-key"},
    )
    assert resp.status_code == 422


def test_sanitized_errors_do_not_echo_raw_exception_details(monkeypatch):
    app_gpu = _load_app_gpu()
    monkeypatch.setattr(app_gpu, "IMAGE_PROCESSOR_API_KEY", "test-err-key")
    monkeypatch.setattr(app_gpu, "fetch_image_securely", lambda _url: b"not-a-valid-image")

    client = TestClient(app_gpu.app)
    resp_400 = client.post(
        "/remove-background",
        json={"image_url": "https://salp-media-cdn.b-cdn.net/products/corrupt.jpg", "title": "Legacy Title Field"},
        headers={"Authorization": "Bearer test-err-key"},
    )
    assert resp_400.status_code == 400
    assert resp_400.json()["detail"] == "Invalid image format or corrupted image data."

    # Verify 500 error also hides raw exception string while still reporting to Sentry
    valid_img = Image.fromarray(np.full((900, 900, 3), 120, dtype=np.uint8), mode="RGB")
    monkeypatch.setattr(app_gpu, "fetch_image_securely", lambda _url: _encode_png(valid_img))
    monkeypatch.setattr(app_gpu, "image_transforms", MagicMock(side_effect=RuntimeError("CUDA_INTERNAL_SECRET_TRACE")))
    with patch.object(app_gpu.sentry_sdk, "capture_exception") as mock_capture:
        resp_500 = client.post(
            "/remove-background",
            json={"image_url": "https://salp-media-cdn.b-cdn.net/products/good.png"},
            headers={"Authorization": "Bearer test-err-key"},
        )
    assert resp_500.status_code == 500
    assert resp_500.json()["detail"] == "GPU image processing failed."
    assert "CUDA_INTERNAL_SECRET_TRACE" not in resp_500.json()["detail"]
    mock_capture.assert_called_once()


# ---------------------------------------------------------------------------
# Sentry PII / Auth Header Case-Insensitive Scrubbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["gpu", "cpu"])
@pytest.mark.parametrize(
    ("auth_header", "api_key_header"),
    [
        ("authorization", "x-api-key"),
        ("Authorization", "X-Api-Key"),
        ("AUTHORIZATION", "X-API-KEY"),
        ("AuThOrIzAtIoN", "x-ApI-kEy"),
    ],
)
def test_scrub_sentry_event_case_insensitive_headers(target, auth_header, api_key_header):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    event = {
        "request": {
            "url": "https://containers.datacrunch.io/salp-img-staging/remove-background",
            "headers": {
                auth_header: "Bearer super-secret-token",
                api_key_header: "raw-api-key-value",
                "Content-Type": "application/json",
            },
        }
    }

    scrubbed = mod.scrub_sentry_event(event, {})
    headers = scrubbed["request"]["headers"]
    assert headers[auth_header] == "[SCRUBBED]"
    assert headers[api_key_header] == "[SCRUBBED]"
    assert headers["Content-Type"] == "application/json"


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_scrub_sentry_event_handles_missing_or_none_headers(target):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    assert mod.scrub_sentry_event({}, {}) == {}
    assert mod.scrub_sentry_event({"request": None}, {}) == {"request": None}
    assert mod.scrub_sentry_event({"request": {"headers": None}}, {}) == {"request": {"headers": None}}


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_build_sentry_init_kwargs_compatible_with_v2_and_v3(target, monkeypatch):
    import sentry_sdk.consts

    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    # Simulate sentry-sdk v3 where send_default_pii is removed from DEFAULT_OPTIONS
    monkeypatch.setattr(sentry_sdk.consts, "DEFAULT_OPTIONS", {"dsn": None, "environment": None})
    kwargs_v3 = mod._build_sentry_init_kwargs("https://abc@glitchtip.salp.shop/1", "staging", 1.0)
    assert "send_default_pii" not in kwargs_v3
    assert kwargs_v3["before_send"] is mod.scrub_sentry_event

    # Simulate sentry-sdk v2 where send_default_pii is supported
    monkeypatch.setattr(sentry_sdk.consts, "DEFAULT_OPTIONS", {"send_default_pii": False})
    kwargs_v2 = mod._build_sentry_init_kwargs("https://abc@glitchtip.salp.shop/1", "staging", 1.0)
    assert kwargs_v2["send_default_pii"] is False


# ---------------------------------------------------------------------------
# AGENTS.md Byte-Budget & Instruction Standard Guard
# ---------------------------------------------------------------------------


def test_agents_md_byte_budget_and_no_claude_md():
    agents_md = REPO_ROOT / "AGENTS.md"
    assert agents_md.is_file(), "AGENTS.md must exist at repository root"
    size_bytes = agents_md.stat().st_size
    assert size_bytes <= 12288, f"AGENTS.md exceeds 12 KiB budget: {size_bytes} bytes > 12288 bytes"

    ignored_dirs = {".git", ".venv", "__pycache__", ".pytest_cache"}
    claude_files = [
        p
        for p in REPO_ROOT.rglob("CLAUDE.md")
        if not any(part in ignored_dirs for part in p.relative_to(REPO_ROOT).parts)
    ]
    assert claude_files == [], f"CLAUDE.md is prohibited by Salp AGENTS.md standard: {claude_files}"
