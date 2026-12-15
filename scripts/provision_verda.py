#!/usr/bin/env python3
"""
Autonomous Verda Serverless GPU Container Provisioner
Uses the official Verda Cloud REST API (v1) to idempotently manage serverless GPU deployments.
"""
import os
import sys
import time

import requests

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def load_vault_env() -> None:
    """No-op kept for backwards compatibility; credentials are injected into os.environ via salp-exec."""
    return None

VERDA_CLIENT_ID = os.getenv("VERDA_CLIENT_ID", "").strip()
VERDA_CLIENT_SECRET = os.getenv("VERDA_CLIENT_SECRET", "").strip()
IMAGE_PROCESSOR_API_KEY = os.getenv("IMAGE_PROCESSOR_API_KEY", "").strip()
GITHUB_PACKAGES_PAT = os.getenv("GITHUB_PACKAGES_PAT", "").strip()

API_BASE = "https://api.verda.com/v1"

def get_auth_headers() -> dict:
    client_id = os.getenv("VERDA_CLIENT_ID", VERDA_CLIENT_ID).strip()
    client_secret = os.getenv("VERDA_CLIENT_SECRET", VERDA_CLIENT_SECRET).strip()
    if not client_id or not client_secret:
        raise RuntimeError(
            "VERDA_CLIENT_ID or VERDA_CLIENT_SECRET is not configured. "
            "Run via: salp-exec --scope ai-providers,github-packages -- python scripts/provision_verda.py <staging|production>"
        )

    token_url = f"{API_BASE}/oauth2/token"
    payload = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret
    }
    resp = requests.post(token_url, json=payload, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to authenticate with Verda OAuth2 endpoint: {resp.status_code} - {resp.text}")
    token = resp.json().get("access_token")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }

def ensure_ghcr_credentials(headers: dict):
    cred_name = os.getenv("VERDA_REGISTRY_CREDENTIAL", "ghcr-salp-registry-v2").strip() or "ghcr-salp-registry-v2"
    resp = requests.get(f"{API_BASE}/container-registry-credentials", headers=headers, timeout=45)
    if resp.status_code == 200:
        creds = resp.json()
        if any(c.get("name") == cred_name for c in creds):
            print(f"✅ Container Registry Credential '{cred_name}' is verified.")
            return cred_name

    if not GITHUB_PACKAGES_PAT:
        print("⚠️ Warning: GITHUB_PACKAGES_PAT not found. Assuming registry is already registered.")
        return cred_name

    print(f"📦 Registering GHCR credentials '{cred_name}' in Verda...")
    reg_payload = {
        "name": cred_name,
        "type": "ghcr",
        "username": "jopperdeplop",
        "access_token": GITHUB_PACKAGES_PAT
    }
    reg_resp = requests.post(f"{API_BASE}/container-registry-credentials", headers=headers, json=reg_payload, timeout=20)
    if reg_resp.status_code in [200, 201]:
        print(f"✅ Successfully registered GHCR credentials '{cred_name}'.")
    else:
        print(f"Notice: registration response {reg_resp.status_code} - {reg_resp.text}")
    return cred_name

def update_deployment_scaling(deployment_name: str, headers: dict) -> None:
    """Updates deployment scaling using the dedicated /scaling sub-endpoint."""
    print(f"⚙️ Updating scaling configuration for '{deployment_name}' via /scaling sub-endpoint...")
    scaling_payload = {
        "scaling": {
            "min_replicas": 0,
            "max_replicas": 4 if "production" in deployment_name else 2,
            "scale_down_delay_seconds": 300,
            "concurrent_requests_per_replica": 2,
        }
    }
    scaling_resp = requests.patch(
        f"{API_BASE}/container-deployments/{deployment_name}/scaling",
        headers=headers,
        json=scaling_payload,
        timeout=30
    )
    if scaling_resp.status_code not in [200, 201, 204]:
        # Fallback to unwrapped format if sub-endpoint expects flat dictionary
        flat_payload = {
            "min_replicas": 0,
            "max_replicas": 4 if "production" in deployment_name else 2,
            "scale_down_delay_seconds": 300,
            "concurrent_requests_per_replica": 2,
        }
        fallback_resp = requests.patch(
            f"{API_BASE}/container-deployments/{deployment_name}/scaling",
            headers=headers,
            json=flat_payload,
            timeout=30
        )
        if fallback_resp.status_code not in [200, 201, 204]:
            raise RuntimeError(
                f"Failed to update deployment scaling: {scaling_resp.status_code} - {scaling_resp.text} "
                f"(fallback status: {fallback_resp.status_code} - {fallback_resp.text})"
            )
        print("✅ Scaling configuration updated successfully (unwrapped payload).")
    else:
        print("✅ Scaling configuration updated successfully.")


PREFERRED_COMPUTE_TYPES = ("L40S", "RTX PRO 6000")
SENTRY_DSN_SECRET_NAME = "salp-img-sentry-dsn"


def verda_secret_exists(headers: dict, secret_name: str) -> bool:
    """Checks whether a named secret exists in the Verda secret store without exposing values."""
    try:
        resp = requests.get(f"{API_BASE}/secrets", headers=headers, timeout=20)
        if resp.status_code != 200:
            return False
        items = resp.json() or []
        return any(
            (item.get("name") if isinstance(item, dict) else str(item)) == secret_name
            for item in items
        )
    except Exception:
        return False


def select_available_compute(
    headers: dict,
    preferred_types: tuple[str, ...] = PREFERRED_COMPUTE_TYPES,
    size: int = 1,
) -> dict:
    """Selects the first cost-optimal GPU compute tier currently available on Verda Serverless."""
    fallback = {"name": preferred_types[0], "size": size}
    try:
        resp = requests.get(
            f"{API_BASE}/serverless-compute-resources",
            headers=headers,
            timeout=20,
        )
        if resp.status_code != 200:
            print(f"⚠️ Could not query Verda compute availability ({resp.status_code}); defaulting to {fallback['name']}.")
            return fallback

        resources = resp.json() or []
        available = {
            (str(r.get("name", "")).strip(), r.get("size"))
            for r in resources
            if r.get("is_available")
        }
        for gpu_name in preferred_types:
            if (gpu_name, size) in available:
                if gpu_name != preferred_types[0]:
                    print(f"⚠️ Preferred GPU '{preferred_types[0]}' unavailable; automatically selecting '{gpu_name}' (size={size}).")
                else:
                    print(f"✅ Selected GPU compute '{gpu_name}' (size={size}).")
                return {"name": gpu_name, "size": size}

        print(f"⚠️ None of {preferred_types} reported available (size={size}); falling back to {fallback['name']}.")
        return fallback
    except Exception as exc:
        print(f"⚠️ Compute availability check failed ({exc}); defaulting to {fallback['name']}.")
        return fallback


def ensure_deployment_resumed(deployment_name: str, headers: dict) -> None:
    """Automatically resumes a paused Verda deployment (e.g. after billing balance top-up)."""
    status_resp = requests.get(
        f"{API_BASE}/container-deployments/{deployment_name}/status",
        headers=headers,
        timeout=20,
    )
    if status_resp.status_code != 200:
        return

    current_status = str((status_resp.json() or {}).get("status", "")).strip().lower()
    if current_status != "paused":
        return

    print(f"▶️ Deployment '{deployment_name}' is paused. Resuming via /resume...")
    resume_resp = requests.post(
        f"{API_BASE}/container-deployments/{deployment_name}/resume",
        headers=headers,
        timeout=30,
    )
    if resume_resp.status_code not in [200, 201, 202, 204]:
        raise RuntimeError(
            f"Failed to resume paused deployment '{deployment_name}': "
            f"{resume_resp.status_code} - {resume_resp.text}"
        )
    print(f"✅ Resumed paused deployment '{deployment_name}'.")


def provision(env_name: str = "staging"):
    is_prod = env_name.lower() in ["prod", "production"]
    deployment_name = "salp-img-production" if is_prod else "salp-img-staging"
    default_tag = "gpu-main" if is_prod else "gpu-staging"
    image_tag = os.getenv("IMAGE_TAG", default_tag)
    image_name = f"ghcr.io/salp-bv/salp-image-processor:{image_tag}"

    print(f"\n🚀 Initiating Verda Serverless Deployment for '{deployment_name}' ({env_name})...")
    headers = get_auth_headers()
    cred_name = ensure_ghcr_credentials(headers)

    # Check existing deployments
    resp = requests.get(f"{API_BASE}/container-deployments", headers=headers, timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"Failed to list container deployments: {resp.status_code} - {resp.text}")
    existing_deployments = resp.json()
    existing = next((d for d in existing_deployments if d.get("name") == deployment_name), None)

    api_key_secret_ref = "salp-inference-key-prod" if is_prod else "salp-inference-key-staging"
    env_vars = [
        {"name": "PORT", "value_or_reference_to_secret": "8080", "type": "plain"},
        {"name": "IMAGE_PROCESSOR_API_KEY", "value_or_reference_to_secret": api_key_secret_ref, "type": "secret"},
        {"name": "VERDA_API_KEY", "value_or_reference_to_secret": api_key_secret_ref, "type": "secret"},
        {"name": "ENVIRONMENT", "value_or_reference_to_secret": env_name, "type": "plain"},
        {"name": "APP_ENV", "value_or_reference_to_secret": env_name, "type": "plain"},
    ]

    sentry_dsn_env = os.getenv("SENTRY_DSN", "").strip()
    if verda_secret_exists(headers, SENTRY_DSN_SECRET_NAME):
        env_vars.append(
            {
                "name": "SENTRY_DSN",
                "value_or_reference_to_secret": SENTRY_DSN_SECRET_NAME,
                "type": "secret",
            }
        )
    elif sentry_dsn_env:
        env_vars.append(
            {
                "name": "SENTRY_DSN",
                "value_or_reference_to_secret": sentry_dsn_env,
                "type": "plain",
            }
        )
    else:
        print(
            "⚠️ Verda Sentry DSN secret store entry not found and SENTRY_DSN env var unset; "
            "skipping SENTRY_DSN injection."
        )

    container_def = {
        "name": f"{deployment_name}-0",
        "image": image_name,
        "should_use_cached_image": True,
        "exposed_port": 8080,
        "healthcheck": {
            "enabled": True,
            "port": 8080,
            "path": "/ping"
        },
        "env": env_vars
    }

    scaling_def = {
        "min_replica_count": 0,
        "max_replica_count": 4 if is_prod else 2,
        "scale_down_policy": {
            "delay_seconds": 300
        },
        "scale_up_policy": {
            "delay_seconds": 10
        },
        "queue_message_ttl_seconds": 300,
        "concurrent_requests_per_replica": 2,
        "scaling_triggers": {
            "queue_load": {
                "threshold": 2
            },
            "cpu_utilization": {
                "enabled": False,
                "threshold": 80
            },
            "gpu_utilization": {
                "enabled": False,
                "threshold": 80
            }
        }
    }

    selected_compute = select_available_compute(headers, size=1)

    if existing:
        print(f"🔄 Updating existing deployment '{deployment_name}' with image '{image_name}'...")
        patch_payload = {
            "containers": [container_def],
            "compute": selected_compute,
            "container_registry_settings": {
                "is_private": True,
                "credentials": {
                    "name": cred_name
                }
            }
        }
        patch_resp = requests.patch(f"{API_BASE}/container-deployments/{deployment_name}", headers=headers, json=patch_payload, timeout=30)
        if patch_resp.status_code not in [200, 201, 204]:
            raise RuntimeError(f"Failed to update deployment: {patch_resp.status_code} - {patch_resp.text}")
        print("✅ Update submitted successfully.")

        update_deployment_scaling(deployment_name, headers)
        ensure_deployment_resumed(deployment_name, headers)
    else:
        print(f"✨ Creating new serverless deployment '{deployment_name}' on Verda ({selected_compute['name']} GPU, Scale-to-Zero)...")
        create_payload = {
            "name": deployment_name,
            "container_registry_settings": {
                "is_private": True,
                "credentials": {
                    "name": cred_name
                }
            },
            "compute": selected_compute,
            "scaling": scaling_def,
            "containers": [container_def],
            "is_spot": False
        }
        create_resp = requests.post(f"{API_BASE}/container-deployments", headers=headers, json=create_payload, timeout=30)
        if create_resp.status_code not in [200, 201]:
            raise RuntimeError(f"Failed to create deployment: {create_resp.status_code} - {create_resp.text}")
        print(f"✅ Deployment '{deployment_name}' created successfully.")

        update_deployment_scaling(deployment_name, headers)
        ensure_deployment_resumed(deployment_name, headers)

    # Retrieve endpoint base URL
    print("🌐 Fetching deployment endpoint details...")
    endpoint_url = None
    for _ in range(12):
        get_resp = requests.get(f"{API_BASE}/container-deployments/{deployment_name}", headers=headers, timeout=20)
        if get_resp.status_code == 200:
            dep_info = get_resp.json()
            endpoint_url = dep_info.get("endpoint_base_url")
            status = dep_info.get("status", "unknown")
            print(f"   Status: {status} | Endpoint: {endpoint_url or 'Provisioning...'}")
            if endpoint_url:
                break
        time.sleep(3)

    if not endpoint_url:
        endpoint_url = f"https://containers.datacrunch.io/{deployment_name}"

    clean_base = endpoint_url.rstrip("/")
    remove_bg_url = f"{clean_base}/remove-background"
    ping_url = f"{clean_base}/ping"
    health_url = f"{clean_base}/health"

    print("\n" + "="*70)
    print(f"🎉 VERDA DEPLOYMENT READY: {deployment_name}")
    print(f"🔗 Public Base URL:     {clean_base}")
    print(f"🚀 Remove Background:  {remove_bg_url}")
    print(f"🩺 Liveness Probe:      {ping_url}")
    print(f"🩺 Readiness Probe:     {health_url}")
    print("="*70)
    return remove_bg_url

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "staging"
    provision(target)
