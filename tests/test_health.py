import importlib
import socket
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
import urllib3.util.connection
from fastapi import HTTPException
from PIL import Image

from scripts.provision_verda import (
    API_BASE,
    ensure_deployment_resumed,
    get_auth_headers,
    provision,
    select_available_compute,
    update_deployment_scaling,
)

_APP_GPU_MODULE = None


def _load_app_gpu():
    """Import app_gpu once safely even in CPU-only test environments without torch/transformers."""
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


def test_syntax_and_import():
    # Verify provisioning and application scripts compile cleanly
    import py_compile
    py_compile.compile("scripts/provision_verda.py", doraise=True)
    py_compile.compile("app_gpu.py", doraise=True)
    py_compile.compile("app.py", doraise=True)
    assert True


def test_app_gpu_enforces_ipv4_gai_family():
    app_gpu = _load_app_gpu()
    assert app_gpu is not None
    assert urllib3.util.connection.allowed_gai_family() == socket.AF_INET


def test_fetch_image_securely_timeout_raises_504():
    app_gpu = _load_app_gpu()
    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get") as mock_get:
        mock_getaddrinfo.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        mock_get.side_effect = requests.exceptions.ConnectTimeout("Connection to salp-media-cdn.b-cdn.net timed out")

        with pytest.raises(HTTPException) as exc_info:
            app_gpu.fetch_image_securely("https://salp-media-cdn.b-cdn.net/products/test.jpg")

        assert exc_info.value.status_code == 504
        assert exc_info.value.detail == "Image download timed out."
        assert "salp-media-cdn.b-cdn.net" not in exc_info.value.detail
        mock_getaddrinfo.assert_called_once_with("salp-media-cdn.b-cdn.net", None, socket.AF_INET)


def test_fetch_image_securely_request_exception_raises_502():
    app_gpu = _load_app_gpu()
    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get") as mock_get:
        mock_getaddrinfo.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        mock_get.side_effect = requests.exceptions.ConnectionError("Upstream reset connection internal-detail-xyz")

        with pytest.raises(HTTPException) as exc_info:
            app_gpu.fetch_image_securely("https://righteouslight.s2-tastewp.com/wp-content/uploads/test.jpg")

        assert exc_info.value.status_code == 502
        assert exc_info.value.detail == "Image download failed."
        assert "internal-detail-xyz" not in exc_info.value.detail


def test_fetch_image_securely_passes_headers_pins_ip_and_streams_bytes():
    app_gpu = _load_app_gpu()
    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get") as mock_get:
        mock_getaddrinfo.return_value = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "image/jpeg"}
        mock_resp.iter_content.return_value = [b"fake-", b"image-", b"bytes"]
        mock_get.return_value = mock_resp

        result = app_gpu.fetch_image_securely("https://righteouslight.s2-tastewp.com/wp-content/uploads/test.jpg")
        assert result == b"fake-image-bytes"

        args, kwargs = mock_get.call_args
        assert args[0] == "https://93.184.216.34/wp-content/uploads/test.jpg"
        assert kwargs["headers"]["Host"] == "righteouslight.s2-tastewp.com"
        assert kwargs["headers"]["User-Agent"] == "Salp-Image-Processor/2.0 (Zero-Trust Security Bot)"
        assert kwargs["headers"]["Accept"] == "image/*,*/*;q=0.8"
        assert kwargs["timeout"] == (5.0, 15.0)
        assert kwargs["stream"] is True


def test_update_deployment_scaling():
    headers = {"Authorization": "Bearer mock-token", "Content-Type": "application/json"}
    with patch("requests.patch") as mock_patch:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_patch.return_value = mock_resp

        update_deployment_scaling("salp-img-staging", headers)

        mock_patch.assert_called_once()
        call_url = mock_patch.call_args[0][0]
        call_json = mock_patch.call_args[1]["json"]
        assert call_url == f"{API_BASE}/container-deployments/salp-img-staging/scaling"
        assert call_json["scaling"]["concurrent_requests_per_replica"] == 2
        assert call_json["scaling"]["max_replicas"] == 2


def test_update_deployment_scaling_production():
    headers = {"Authorization": "Bearer mock-token", "Content-Type": "application/json"}
    with patch("requests.patch") as mock_patch:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_patch.return_value = mock_resp

        update_deployment_scaling("salp-img-production", headers)

        mock_patch.assert_called_once()
        call_url = mock_patch.call_args[0][0]
        call_json = mock_patch.call_args[1]["json"]
        assert call_url == f"{API_BASE}/container-deployments/salp-img-production/scaling"
        assert call_json["scaling"]["concurrent_requests_per_replica"] == 2
        assert call_json["scaling"]["max_replicas"] == 4


def test_update_deployment_scaling_fallback():
    headers = {"Authorization": "Bearer mock-token", "Content-Type": "application/json"}
    with patch("requests.patch") as mock_patch:
        resp_fail = MagicMock()
        resp_fail.status_code = 400
        resp_fail.text = "Unknown field 'scaling'"

        resp_ok = MagicMock()
        resp_ok.status_code = 200

        mock_patch.side_effect = [resp_fail, resp_ok]

        update_deployment_scaling("salp-img-staging", headers)

        assert mock_patch.call_count == 2
        call_json = mock_patch.call_args[1]["json"]
        assert "min_replicas" in call_json


def test_detect_and_repair_hand_occlusion_repairs_thumbs_and_removes_wrist():
    app_gpu = _load_app_gpu()
    w, h = 800, 800
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_np = np.zeros((h, w), dtype=np.float32)

    # Dark brown cork journal at x=210..575, y=50..760
    rgb[50:760, 210:576] = [82, 45, 32]
    mask_np[50:760, 210:576] = 1.0

    # Horizontal orange elastic strap at y=240..258
    rgb[240:258, 210:576] = [205, 95, 35]

    # Left thumb (skin color) indenting left edge + dark cast shadow
    rgb[450:550, 180:255] = [220, 172, 138]
    rgb[450:550, 255:266] = [30, 18, 12]
    mask_np[450:550, 210:255] = 0.0  # BiRefNet carved out thumb-bite hole on left

    # Right thumb (skin color) indenting right edge + dark cast shadow
    rgb[460:560, 530:600] = [222, 175, 140]
    rgb[460:560, 518:530] = [30, 18, 12]
    mask_np[460:560, 530:576] = 1.0  # BiRefNet kept right thumb in foreground

    # Floating severed right wrist in foreground mask
    rgb[520:670, 595:665] = [226, 180, 146]
    mask_np[520:670, 595:665] = 1.0

    orig_img = Image.fromarray(rgb, mode="RGB")
    repaired_img, repaired_mask, meta = app_gpu.detect_and_repair_hand_occlusion(orig_img, mask_np)

    assert meta["hand_repaired"] is True
    assert 0.01 < meta["occlusion_ratio"] < 0.22

    # Floating right wrist must be removed from the mask
    assert float(np.max(repaired_mask[530:660, 600:660])) < 0.05

    # Left and right journal edges across the thumb-bite rows must be restored in the mask
    assert float(np.mean(repaired_mask[470:540, 215:570])) > 0.95

    # Skin pixels in the thumb-bite zones must be replaced with dark brown cork texture
    repaired_np = np.array(repaired_img, dtype=np.float32)
    assert float(np.mean(repaired_np[470:540, 215:255, 0])) < 115.0
    assert float(np.mean(repaired_np[470:540, 530:570, 0])) < 115.0

    # Orange elastic strap must be preserved intact
    assert float(np.mean(repaired_np[244:254, 220:565, 0])) > 190.0


def test_detect_and_repair_hand_occlusion_clean_product_untouched():
    app_gpu = _load_app_gpu()
    w, h = 800, 800
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_np = np.zeros((h, w), dtype=np.float32)

    # Clean unobstructed brown cork journal
    rgb[60:740, 220:580] = [85, 48, 34]
    rgb[230:248, 220:580] = [205, 95, 35]
    mask_np[60:740, 220:580] = 1.0

    orig_img = Image.fromarray(rgb, mode="RGB")
    repaired_img, repaired_mask, meta = app_gpu.detect_and_repair_hand_occlusion(orig_img, mask_np)

    assert meta["hand_repaired"] is False
    assert meta["occlusion_ratio"] == 0.0
    assert repaired_img is orig_img
    assert np.array_equal(repaired_mask, mask_np)


def test_detect_and_repair_hand_occlusion_heavy_occlusion_raises_422():
    app_gpu = _load_app_gpu()
    w, h = 800, 800
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_np = np.zeros((h, w), dtype=np.float32)

    # Product with >= 25% human skin/body occlusion
    rgb[100:700, 200:600] = [60, 45, 35]
    mask_np[100:700, 200:600] = 1.0
    rgb[450:700, 200:600] = [220, 172, 138]

    orig_img = Image.fromarray(rgb, mode="RGB")
    with pytest.raises(HTTPException) as exc_info:
        app_gpu.detect_and_repair_hand_occlusion(orig_img, mask_np)

    assert exc_info.value.status_code == 422
    assert "HUMAN_OR_PROP_OCCLUSION_DETECTED" in exc_info.value.detail


def test_detect_and_repair_hand_occlusion_tapered_product_with_minor_flecks_untouched():
    app_gpu = _load_app_gpu()
    w, h = 800, 800
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_np = np.zeros((h, w), dtype=np.float32)

    # Dark brown bag/wallet wide across upper 6%-35%, tapering inward by >25% below y=300
    rgb[80:300, 180:620] = [78, 46, 33]
    mask_np[80:300, 180:620] = 1.0
    rgb[300:700, 270:530] = [78, 46, 33]
    mask_np[300:700, 270:530] = 1.0

    # Minor tan/gold buckle accent (small warm patch, far below concentrated hand-in-indent threshold)
    rgb[360:395, 380:420] = [215, 168, 128]

    orig_img = Image.fromarray(rgb, mode="RGB")
    repaired_img, repaired_mask, meta = app_gpu.detect_and_repair_hand_occlusion(orig_img, mask_np)

    assert meta["hand_repaired"] is False
    assert meta["occlusion_ratio"] == 0.0
    assert repaired_img is orig_img
    assert np.array_equal(repaired_mask, mask_np)


def test_detect_and_repair_hand_occlusion_lifestyle_border_hands_raises_422():
    app_gpu = _load_app_gpu()
    w, h = 800, 800
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    mask_np = np.zeros((h, w), dtype=np.float32)

    # Cork product in center (core_all_p90_r >= 142) with arms/hands extending to left & right frame borders
    rgb[160:640, 200:600] = [95, 58, 42]
    rgb[340:420, 260:540] = [155, 118, 88]
    mask_np[160:640, 200:600] = 1.0
    rgb[320:480, 0:220] = [225, 180, 146]
    mask_np[320:480, 0:220] = 1.0
    rgb[320:480, 580:800] = [225, 180, 146]
    mask_np[320:480, 580:800] = 1.0

    orig_img = Image.fromarray(rgb, mode="RGB")
    with pytest.raises(HTTPException) as exc_info:
        app_gpu.detect_and_repair_hand_occlusion(orig_img, mask_np)

    assert exc_info.value.status_code == 422
    assert "HUMAN_OR_PROP_OCCLUSION_DETECTED" in exc_info.value.detail


def test_get_auth_headers_requires_verda_credentials(monkeypatch):
    import scripts.provision_verda as pv
    monkeypatch.delenv("VERDA_CLIENT_ID", raising=False)
    monkeypatch.delenv("VERDA_CLIENT_SECRET", raising=False)
    monkeypatch.setattr(pv, "VERDA_CLIENT_ID", "")
    monkeypatch.setattr(pv, "VERDA_CLIENT_SECRET", "")

    with pytest.raises(RuntimeError, match="VERDA_CLIENT_ID or VERDA_CLIENT_SECRET is not configured"):
        get_auth_headers()


@pytest.mark.parametrize(
    ("env_name", "expected_deployment"),
    [
        ("staging", "salp-img-staging"),
        ("production", "salp-img-production"),
    ],
)
def test_provision_fallback_uses_datacrunch_domain(env_name, expected_deployment):
    with patch("scripts.provision_verda.get_auth_headers", return_value={"Authorization": "Bearer tok"}), \
         patch("scripts.provision_verda.ensure_ghcr_credentials", return_value="ghcr-salp-registry"), \
         patch("scripts.provision_verda.verda_secret_exists", return_value=False), \
         patch("scripts.provision_verda.select_available_compute", return_value={"name": "RTX PRO 6000", "size": 1}), \
         patch("scripts.provision_verda.update_deployment_scaling"), \
         patch("scripts.provision_verda.ensure_deployment_resumed"), \
         patch("scripts.provision_verda.time.sleep"), \
         patch("requests.get") as mock_get, \
         patch("requests.patch") as mock_patch:
        list_resp = MagicMock(status_code=200)
        list_resp.json.return_value = [{"name": expected_deployment}]
        detail_resp = MagicMock(status_code=200)
        detail_resp.json.return_value = {"status": "provisioning", "endpoint_base_url": None}
        mock_get.side_effect = [list_resp] + [detail_resp] * 12

        patch_resp = MagicMock(status_code=200)
        mock_patch.return_value = patch_resp

        result = provision(env_name)
        assert result == f"https://containers.datacrunch.io/{expected_deployment}/remove-background"


def test_ensure_deployment_resumed_resumes_paused_deployment():
    with patch("requests.get") as mock_get, patch("requests.post") as mock_post:
        mock_get.return_value = MagicMock(status_code=200, json=lambda: {"status": "paused"})
        mock_post.return_value = MagicMock(status_code=200, text="resumed")

        ensure_deployment_resumed("salp-img-staging", {"Authorization": "Bearer tok"})

        mock_get.assert_called_once_with(
            f"{API_BASE}/container-deployments/salp-img-staging/status",
            headers={"Authorization": "Bearer tok"},
            timeout=20,
        )
        mock_post.assert_called_once_with(
            f"{API_BASE}/container-deployments/salp-img-staging/resume",
            headers={"Authorization": "Bearer tok"},
            timeout=30,
        )


def test_ensure_deployment_resumed_noop_when_active():
    with patch("requests.get") as mock_get, patch("requests.post") as mock_post:
        mock_get.return_value = MagicMock(status_code=200, json=lambda: {"status": "healthy"})

        ensure_deployment_resumed("salp-img-staging", {"Authorization": "Bearer tok"})

        mock_post.assert_not_called()


def test_select_available_compute_prefers_l40s_when_available():
    with patch("requests.get") as mock_get:
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: [
                {"name": "L40S", "size": 1, "is_available": True},
                {"name": "RTX PRO 6000", "size": 1, "is_available": True},
            ],
        )
        assert select_available_compute({"Authorization": "Bearer tok"}) == {"name": "L40S", "size": 1}


def test_select_available_compute_falls_back_when_l40s_unavailable():
    with patch("requests.get") as mock_get:
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: [
                {"name": "L40S", "size": 1, "is_available": False},
                {"name": "RTX PRO 6000", "size": 1, "is_available": True},
                {"name": "H100", "size": 1, "is_available": True},
            ],
        )
        assert select_available_compute({"Authorization": "Bearer tok"}) == {"name": "RTX PRO 6000", "size": 1}


def test_select_available_compute_defaults_on_error():
    with patch("requests.get", side_effect=requests.RequestException("boom")):
        assert select_available_compute({"Authorization": "Bearer tok"}) == {"name": "L40S", "size": 1}


def test_select_available_compute_never_escalates_to_h100_or_higher():
    from scripts.provision_verda import PREFERRED_COMPUTE_TYPES

    assert PREFERRED_COMPUTE_TYPES == ("L40S", "RTX PRO 6000")
    with patch("requests.get") as mock_get:
        mock_get.return_value = MagicMock(
            status_code=200,
            json=lambda: [
                {"name": "L40S", "size": 1, "is_available": False},
                {"name": "RTX PRO 6000", "size": 1, "is_available": False},
                {"name": "H100", "size": 1, "is_available": True},
                {"name": "B200", "size": 1, "is_available": True},
            ],
        )
        assert select_available_compute({"Authorization": "Bearer tok"}) == {"name": "L40S", "size": 1}


_APP_CPU_MODULE = None


def _load_app_cpu():
    """Import app (CPU) once safely even without an ONNX model file on disk."""
    global _APP_CPU_MODULE
    if _APP_CPU_MODULE is not None:
        return _APP_CPU_MODULE

    if "onnxruntime" not in sys.modules:
        mock_ort = MagicMock()
        sys.modules["onnxruntime"] = mock_ort
        import app as app_cpu
    else:
        with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
            import app as app_cpu

    _APP_CPU_MODULE = app_cpu
    return _APP_CPU_MODULE


@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://127.0.0.1/admin",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::ffff:127.0.0.1]/secret",
        "https://[::1]/secret",
        "http://127.0.0.1/admin",
    ],
)
def test_app_gpu_ssrf_blocks_redirect_to_internal_targets(redirect_target):
    app_gpu = _load_app_gpu()
    redirect_resp = MagicMock()
    redirect_resp.status_code = 302
    redirect_resp.headers = {"Location": redirect_target}

    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get", return_value=redirect_resp) as mock_get:
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ]

        with pytest.raises(HTTPException) as exc_info:
            app_gpu.fetch_image_securely("https://cdn.example.com/start.jpg")

        assert exc_info.value.status_code == 400
        assert mock_get.call_count == 1
        assert mock_get.call_args[1]["allow_redirects"] is False


@pytest.mark.parametrize(
    "redirect_target",
    [
        "https://127.0.0.1/admin",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::ffff:127.0.0.1]/secret",
        "http://169.254.169.254/latest/meta-data/",
    ],
)
def test_app_cpu_ssrf_blocks_redirect_to_internal_targets(redirect_target):
    app_cpu = _load_app_cpu()
    redirect_resp = MagicMock()
    redirect_resp.status_code = 302
    redirect_resp.headers = {"Location": redirect_target}

    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get", return_value=redirect_resp) as mock_get:
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ]

        with pytest.raises(HTTPException) as exc_info:
            app_cpu.fetch_image_securely("https://cdn.example.com/start.jpg")

        assert exc_info.value.status_code == 400
        assert mock_get.call_count == 1
        assert mock_get.call_args[1]["allow_redirects"] is False


def test_app_gpu_ssrf_follows_valid_public_redirect():
    app_gpu = _load_app_gpu()
    redirect_resp = MagicMock()
    redirect_resp.status_code = 302
    redirect_resp.headers = {"Location": "https://cdn2.example.com/final.jpg"}

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "image/jpeg"}
    ok_resp.iter_content.return_value = [b"valid-jpg-bytes"]

    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch(
        "requests.Session.get", side_effect=[redirect_resp, ok_resp]
    ) as mock_get:
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ]
        data = app_gpu.fetch_image_securely("https://cdn.example.com/start.jpg")
        assert data == b"valid-jpg-bytes"
        assert mock_get.call_count == 2
        assert mock_get.call_args_list[0][0][0] == "https://93.184.216.34/start.jpg"
        assert mock_get.call_args_list[0][1]["headers"]["Host"] == "cdn.example.com"
        assert mock_get.call_args_list[0][1]["allow_redirects"] is False
        assert mock_get.call_args_list[1][0][0] == "https://93.184.216.34/final.jpg"
        assert mock_get.call_args_list[1][1]["headers"]["Host"] == "cdn2.example.com"
        assert mock_get.call_args_list[1][1]["allow_redirects"] is False


@pytest.mark.parametrize(
    "bad_ip",
    [
        "10.0.0.1",
        "172.16.0.5",
        "192.168.1.10",
        "127.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.5",
        "::ffff:169.254.169.254",
    ],
)
def test_app_gpu_ssrf_blocks_multi_record_dns_with_internal_ip(bad_ip):
    app_gpu = _load_app_gpu()
    records = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (bad_ip, 0)),
    ]
    with patch("socket.getaddrinfo", return_value=records), patch("requests.Session.get") as mock_get:
        with pytest.raises(HTTPException) as exc_info:
            app_gpu.fetch_image_securely("https://dual-record.example.com/image.jpg")

        assert exc_info.value.status_code == 400
        assert "SSRF Security Violation" in exc_info.value.detail
        assert bad_ip not in exc_info.value.detail
        mock_get.assert_not_called()


@pytest.mark.parametrize(
    "bad_ip",
    [
        "10.0.0.1",
        "127.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "::ffff:127.0.0.1",
        "::ffff:192.168.1.1",
    ],
)
def test_app_cpu_ssrf_blocks_multi_record_dns_with_internal_ip(bad_ip):
    app_cpu = _load_app_cpu()
    records = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (bad_ip, 0)),
    ]
    with patch("socket.getaddrinfo", return_value=records), patch("requests.Session.get") as mock_get:
        with pytest.raises(HTTPException) as exc_info:
            app_cpu.fetch_image_securely("https://dual-record.example.com/image.jpg")

        assert exc_info.value.status_code == 400
        assert "SSRF Security Violation" in exc_info.value.detail
        assert bad_ip not in exc_info.value.detail
        mock_get.assert_not_called()


@pytest.mark.parametrize(
    ("env_var", "env_val"),
    [
        ("APP_ENV", "production"),
        ("APP_ENV", "prod"),
        ("ENVIRONMENT", "production"),
        ("ENVIRONMENT", "prod"),
    ],
)
def test_https_enforced_in_production_for_both_env_vars(monkeypatch, env_var, env_val):
    app_gpu = _load_app_gpu()
    app_cpu = _load_app_cpu()
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv(env_var, env_val)

    with pytest.raises(HTTPException) as gpu_exc:
        app_gpu.fetch_image_securely("http://cdn.example.com/photo.jpg")
    assert gpu_exc.value.status_code == 400

    with pytest.raises(HTTPException) as cpu_exc:
        app_cpu.fetch_image_securely("http://cdn.example.com/photo.jpg")
    assert cpu_exc.value.status_code == 400


@pytest.mark.parametrize(
    ("env_var", "env_val"),
    [
        ("APP_ENV", "production"),
        ("ENVIRONMENT", "prod"),
    ],
)
def test_openapi_docs_disabled_in_production(monkeypatch, env_var, env_val):
    app_gpu = _load_app_gpu()
    app_cpu = _load_app_cpu()
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    monkeypatch.setenv(env_var, env_val)

    reloaded_gpu = importlib.reload(app_gpu)
    assert reloaded_gpu.app.docs_url is None
    assert reloaded_gpu.app.redoc_url is None
    assert reloaded_gpu.app.openapi_url is None

    with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
        reloaded_cpu = importlib.reload(app_cpu)
    assert reloaded_cpu.app.docs_url is None
    assert reloaded_cpu.app.redoc_url is None
    assert reloaded_cpu.app.openapi_url is None

    # Restore non-production module state for subsequent tests
    monkeypatch.delenv(env_var, raising=False)
    importlib.reload(app_gpu)
    with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
        importlib.reload(app_cpu)


@pytest.mark.parametrize(
    ("env_name", "expected_deployment", "expected_secret_ref"),
    [
        ("staging", "salp-img-staging", "salp-inference-key-staging"),
        ("production", "salp-img-production", "salp-inference-key-prod"),
    ],
)
def test_provision_uses_verda_secret_store_references(env_name, expected_deployment, expected_secret_ref):
    with patch("scripts.provision_verda.get_auth_headers", return_value={"Authorization": "Bearer tok"}), \
         patch("scripts.provision_verda.ensure_ghcr_credentials", return_value="ghcr-salp-registry"), \
         patch("scripts.provision_verda.verda_secret_exists", return_value=True), \
         patch("scripts.provision_verda.select_available_compute", return_value={"name": "L40S", "size": 1}), \
         patch("scripts.provision_verda.update_deployment_scaling"), \
         patch("scripts.provision_verda.ensure_deployment_resumed"), \
         patch("scripts.provision_verda.time.sleep"), \
         patch("requests.get") as mock_get, \
         patch("requests.patch") as mock_patch:
        list_resp = MagicMock(status_code=200)
        list_resp.json.return_value = [{"name": expected_deployment}]
        detail_resp = MagicMock(status_code=200)
        detail_resp.json.return_value = {
            "status": "healthy",
            "endpoint_base_url": f"https://containers.datacrunch.io/{expected_deployment}",
        }
        mock_get.side_effect = [list_resp, detail_resp]
        mock_patch.return_value = MagicMock(status_code=200)

        provision(env_name)

        patch_payload = mock_patch.call_args[1]["json"]
        env_entries = {e["name"]: e for e in patch_payload["containers"][0]["env"]}
        assert env_entries["IMAGE_PROCESSOR_API_KEY"] == {
            "name": "IMAGE_PROCESSOR_API_KEY",
            "value_or_reference_to_secret": expected_secret_ref,
            "type": "secret",
        }
        assert env_entries["VERDA_API_KEY"] == {
            "name": "VERDA_API_KEY",
            "value_or_reference_to_secret": expected_secret_ref,
            "type": "secret",
        }
        assert env_entries["SENTRY_DSN"] == {
            "name": "SENTRY_DSN",
            "value_or_reference_to_secret": "salp-img-sentry-dsn",
            "type": "secret",
        }


def test_provision_sentry_dsn_graceful_fallback_when_secret_missing(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    with patch("scripts.provision_verda.get_auth_headers", return_value={"Authorization": "Bearer tok"}), \
         patch("scripts.provision_verda.ensure_ghcr_credentials", return_value="ghcr-salp-registry"), \
         patch("scripts.provision_verda.verda_secret_exists", return_value=False), \
         patch("scripts.provision_verda.select_available_compute", return_value={"name": "L40S", "size": 1}), \
         patch("scripts.provision_verda.update_deployment_scaling"), \
         patch("scripts.provision_verda.ensure_deployment_resumed"), \
         patch("scripts.provision_verda.time.sleep"), \
         patch("requests.get") as mock_get, \
         patch("requests.patch") as mock_patch:
        list_resp = MagicMock(status_code=200)
        list_resp.json.return_value = [{"name": "salp-img-staging"}]
        detail_resp = MagicMock(status_code=200)
        detail_resp.json.return_value = {
            "status": "healthy",
            "endpoint_base_url": "https://containers.datacrunch.io/salp-img-staging",
        }
        mock_get.side_effect = [list_resp, detail_resp]
        mock_patch.return_value = MagicMock(status_code=200)

        provision("staging")

        patch_payload = mock_patch.call_args[1]["json"]
        env_names = {e["name"] for e in patch_payload["containers"][0]["env"]}
        assert "SENTRY_DSN" not in env_names


@pytest.mark.parametrize("target", ["gpu", "cpu"])
@pytest.mark.parametrize("bad_ct", ["text/html", "application/json", "text/plain; charset=utf-8", ""])
def test_fetch_image_securely_rejects_non_image_content_type(target, bad_ct):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": bad_ct} if bad_ct else {}
    mock_resp.iter_content.return_value = [b"<html>not an image</html>"]

    with patch("socket.getaddrinfo") as mock_getaddrinfo, patch("requests.Session.get", return_value=mock_resp):
        mock_getaddrinfo.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ]
        with pytest.raises(HTTPException) as exc_info:
            mod.fetch_image_securely("https://cdn.example.com/fake.jpg")

        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "Invalid Content-Type: response must be an image."


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_pinned_ip_adapter_preserves_tls_sni_and_assert_hostname(target):
    mod = _load_app_gpu() if target == "gpu" else _load_app_cpu()
    adapter = mod._PinnedIPHTTPAdapter(pinned_ip="93.184.216.34", server_hostname="cdn.example.com")
    assert adapter.poolmanager.connection_pool_kw["server_hostname"] == "cdn.example.com"
    assert adapter.poolmanager.connection_pool_kw["assert_hostname"] == "cdn.example.com"


@pytest.mark.parametrize("env_val", [None, "", "staging", "production"])
def test_docs_fail_closed_unless_development(monkeypatch, env_val):
    app_gpu = _load_app_gpu()
    app_cpu = _load_app_cpu()
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    if env_val is not None:
        monkeypatch.setenv("APP_ENV", env_val)

    reloaded_gpu = importlib.reload(app_gpu)
    assert reloaded_gpu.app.docs_url is None
    assert reloaded_gpu.app.openapi_url is None

    with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
        reloaded_cpu = importlib.reload(app_cpu)
    assert reloaded_cpu.app.docs_url is None
    assert reloaded_cpu.app.openapi_url is None


def test_docs_enabled_only_in_development(monkeypatch):
    app_gpu = _load_app_gpu()
    app_cpu = _load_app_cpu()
    monkeypatch.setenv("APP_ENV", "development")

    reloaded_gpu = importlib.reload(app_gpu)
    assert reloaded_gpu.app.docs_url == "/docs"
    assert reloaded_gpu.app.openapi_url == "/openapi.json"

    with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
        reloaded_cpu = importlib.reload(app_cpu)
    assert reloaded_cpu.app.docs_url == "/docs"
    assert reloaded_cpu.app.openapi_url == "/openapi.json"

    # Restore default fail-closed state
    monkeypatch.delenv("APP_ENV", raising=False)
    importlib.reload(app_gpu)
    with patch("onnxruntime.InferenceSession", return_value=MagicMock()):
        importlib.reload(app_cpu)
