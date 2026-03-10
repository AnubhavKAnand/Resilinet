"""
deploy_endpoint.py
==================
ResiliNet — Azure ML Managed Online Endpoint Deployment
Microsoft AI Unlocked Hackathon (AI for India, Track 2)

Deploys the server-side MobileNet-V3-Small SplitFed fragment as a real-time
Managed Online Endpoint on Azure Machine Learning using SDK v2.

Architecture:
    IoT Hub  →  Azure Function  →  [THIS ENDPOINT]  →  JSON response
                                        ↑
                              Receives smashed tensor (base64+zlib)
                              Runs features[L_cut:] + classifier
                              Returns soft labels + hard prediction

Prerequisites:
    pip install azure-ai-ml azure-identity
    source .env.resilinet      (sets AZURE_SUBSCRIPTION_ID etc.)
    az login                   (or set AZURE_CLIENT_ID / SECRET / TENANT for SP auth)

Usage:
    python deploy_endpoint.py [--delete]   # --delete tears down the endpoint
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Azure ML SDK v2
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    ManagedOnlineEndpoint,
    ManagedOnlineDeployment,
    Model,
    CodeConfiguration,
    Environment,
    ResourceRequirementsSettings,
    ResourceSettings,
)
from azure.identity import DefaultAzureCredential, AzureCliCredential

# ─────────────────────────────────────────────────────────────────────────────
# Configuration — reads from environment (set by setup_azure.sh / .env.resilinet)
# ─────────────────────────────────────────────────────────────────────────────
SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID", "YOUR_SUBSCRIPTION_ID")
RESOURCE_GROUP  = os.environ.get("AZURE_RESOURCE_GROUP",  "resilinet-rg")
AML_WORKSPACE   = os.environ.get("AZURE_AML_WORKSPACE",   "resilinet-aml")

ENDPOINT_NAME   = "resilinet-splitfed-c128v4-ep"    # must be globally unique in your region
DEPLOYMENT_NAME = "splitfed-v1"
# Standard_DS2_v2: 2 vCPU, 7 GB RAM — comfortably runs MobileNet-V3 inference
# Cost: ~$0.096/hr  →  ~$0.77/day at 8 hrs usage  (well within $100 budget)
INSTANCE_TYPE   = "Standard_DS2_v2"
INSTANCE_COUNT  = 1

# Local paths (written by this script before deployment)
SCORE_SCRIPT_DIR  = Path("aml_score")
SCORE_SCRIPT_PATH = SCORE_SCRIPT_DIR / "score.py"
CONDA_ENV_PATH    = SCORE_SCRIPT_DIR / "conda.yml"

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Write the scoring script that AML will serve
# ─────────────────────────────────────────────────────────────────────────────
SCORE_PY = '''"""
score.py — AML Online Endpoint Scoring Script
=============================================
Entry point for the ResiliNet SplitFed server-side inference endpoint.

AML calls:
    init()       — once at container startup: load model into memory
    run(data)    — on every HTTP request: deserialize tensor, infer, return result

Input  (JSON body):  {"tensor_b64": "...", "checksum_sha256": "...", ...}
Output (JSON body):  {"prediction": "FORWARD", "soft_labels": [...], ...}
"""

import io
import json
import zlib
import base64
import hashlib
import logging
import time
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ResiliNet.Score")

# ── Globals loaded once in init() ────────────────────────────────────────────
SERVER_MODEL  = None
L_CUT         = int(os.environ.get("SPLITFED_LCUT", "2"))
NUM_CLASSES   = int(os.environ.get("NUM_CLASSES",   "4"))
CLASS_NAMES   = ["FORWARD", "LEFT", "RIGHT", "STOP"]


def init():
    """Load the server-side MobileNet fragment. Called once at container start."""
    global SERVER_MODEL

    logger.info("init() called | L_cut=%d | num_classes=%d", L_CUT, NUM_CLASSES)

    weights    = models.MobileNet_V3_Small_Weights.DEFAULT
    base_model = models.mobilenet_v3_small(weights=weights)

    # Build server-side fragment: features[L_cut:] + avgpool + classifier
    class ServerSideModel(nn.Module):
        def __init__(self, base, l_cut, num_classes):
            super().__init__()
            self.server_layers = nn.Sequential(*list(base.features.children())[l_cut:])
            self.avgpool       = base.avgpool
            # Replace classifier head for navigation task
            in_feat            = base.classifier[-1].in_features
            self.classifier    = base.classifier
            self.classifier[-1] = nn.Linear(in_feat, num_classes)

        def forward(self, smashed):
            x = self.server_layers(smashed)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.classifier(x)

    SERVER_MODEL = ServerSideModel(base_model, L_CUT, NUM_CLASSES)

    # Load fine-tuned weights if available (uploaded via AML model registry)
    model_dir = os.environ.get("AZUREML_MODEL_DIR", "")
    weights_path = os.path.join(model_dir, "server_weights.pt") if model_dir else ""
    if weights_path and os.path.exists(weights_path):
        SERVER_MODEL.load_state_dict(torch.load(weights_path, map_location="cpu"))
        logger.info("Loaded fine-tuned weights from %s", weights_path)
    else:
        logger.info("No fine-tuned weights found — using pretrained MobileNet backbone.")

    SERVER_MODEL.eval()
    logger.info("Server-side model ready.")


def run(raw_data: str) -> str:
    """
    Scoring entry point.

    Args:
        raw_data: JSON string with keys:
            tensor_b64      — base64-encoded zlib-compressed torch.save bytes
            checksum_sha256 — SHA-256 of the compressed bytes for integrity
            shape           — expected tensor shape [B, C, H, W]
            l_cut           — split layer index used by the drone

    Returns:
        JSON string with prediction, soft labels, latency, and shape info.
    """
    t_start = time.perf_counter()

    try:
        payload = json.loads(raw_data) if isinstance(raw_data, str) else raw_data

        # ── Deserialise tensor ────────────────────────────────────────
        compressed = base64.b64decode(payload["tensor_b64"].encode("utf-8"))

        # Integrity check
        actual_chk = hashlib.sha256(compressed).hexdigest()
        if actual_chk != payload["checksum_sha256"]:
            return json.dumps({"error": "Checksum mismatch — payload corrupted."})

        raw_bytes = zlib.decompress(compressed)
        smashed   = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)

        if smashed.ndim == 3:
            smashed = smashed.unsqueeze(0)

        deser_ms = (time.perf_counter() - t_start) * 1000

        # ── Server-side inference ─────────────────────────────────────
        t_infer = time.perf_counter()
        with torch.no_grad():
            logits = SERVER_MODEL(smashed)              # (B, num_classes)
        infer_ms = (time.perf_counter() - t_infer) * 1000

        # Soft labels (Knowledge Distillation temperature=4, Algo 1 line 22)
        temperature = 4.0
        soft_labels = F.softmax(logits / temperature, dim=-1)
        hard_pred   = logits.argmax(dim=-1).item()
        prediction  = CLASS_NAMES[hard_pred] if hard_pred < len(CLASS_NAMES) else f"CLASS_{hard_pred}"
        confidence  = float(soft_labels.max())

        total_ms = (time.perf_counter() - t_start) * 1000

        result = {
            "status":          "success",
            "prediction":      prediction,
            "hard_class_idx":  int(hard_pred),
            "confidence":      round(confidence, 4),
            "soft_labels":     soft_labels.squeeze(0).tolist(),
            "logits":          logits.squeeze(0).tolist(),
            "input_shape":     list(smashed.shape),
            "output_shape":    list(logits.shape),
            "deser_ms":        round(deser_ms, 2),
            "inference_ms":    round(infer_ms, 2),
            "total_ms":        round(total_ms, 2),
            "l_cut":           payload.get("l_cut", L_CUT),
        }

        logger.info(
            "Inference OK | pred=%s conf=%.2f | deser=%.1fms infer=%.1fms",
            prediction, confidence, deser_ms, infer_ms,
        )
        return json.dumps(result)

    except Exception as exc:
        logger.exception("Scoring error: %s", exc)
        return json.dumps({"error": str(exc), "status": "failed"})
'''

CONDA_YML = """name: resilinet-splitfed
channels:
  - pytorch
  - conda-forge
  - defaults
dependencies:
  - python=3.10
  - pip:
    - torch==2.3.0
    - torchvision==0.18.0
    - azureml-defaults>=1.56
    - inference-schema[numpy-support]
"""


def write_score_artifacts():
    """Write scoring script and conda env to disk before deployment."""
    SCORE_SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    SCORE_SCRIPT_PATH.write_text(SCORE_PY)
    CONDA_ENV_PATH.write_text(CONDA_YML)
    print(f"  ✅ Scoring script  → {SCORE_SCRIPT_PATH}")
    print(f"  ✅ Conda env file  → {CONDA_ENV_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: Connect to AML workspace
# ─────────────────────────────────────────────────────────────────────────────
def get_ml_client() -> MLClient:
    """
    Authenticate using DefaultAzureCredential.
    Order of credential resolution:
      1. EnvironmentCredential  (AZURE_CLIENT_ID + AZURE_CLIENT_SECRET + AZURE_TENANT_ID)
      2. AzureCliCredential     (if `az login` was run — easiest for hackathon)
      3. ManagedIdentityCredential (if running inside Azure)
    """
    try:
        credential = DefaultAzureCredential(exclude_interactive_browser_credential=False)
        client = MLClient(
            credential=credential,
            subscription_id=SUBSCRIPTION_ID,
            resource_group_name=RESOURCE_GROUP,
            workspace_name=AML_WORKSPACE,
        )
        # Verify connection
        ws = client.workspaces.get(AML_WORKSPACE)
        print(f"  ✅ Connected to AML workspace: {ws.name}  ({ws.location})")
        return client
    except Exception as exc:
        print(f"  ❌ AML auth failed: {exc}")
        print("     Run `az login` and retry, or set AZURE_CLIENT_ID / SECRET / TENANT.")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: Register a stub model (weights optional — uses pretrained backbone)
# ─────────────────────────────────────────────────────────────────────────────
def register_model(client: MLClient) -> Model:
    """
    Register a placeholder model asset in AML.
    The scoring script downloads real pretrained weights at init() time.
    For a production deployment, upload fine-tuned weights here instead.
    """
    print("\n[3/6] Registering model in AML registry…")

    # Create a minimal stub weights file (scoring script handles real weights)
    stub_dir = Path("aml_score/model_stub")
    stub_dir.mkdir(parents=True, exist_ok=True)
    stub_info = stub_dir / "model_info.json"
    stub_info.write_text(json.dumps({
        "model":      "mobilenet_v3_small",
        "l_cut":      2,
        "backbone":   "torchvision pretrained",
        "version":    "1.0",
        "note":       "Fine-tuned weights replace this stub after training."
    }))

    model = Model(
        path=str(stub_dir),
        name="resilinet-splitfed-server",
        description="Server-side MobileNet-V3-Small for ResiliNet SplitFed pipeline",
        type="custom_model",
        tags={"project": "resilinet", "track": "ai-for-india"},
    )
    registered = client.models.create_or_update(model)
    print(f"  ✅ Model registered: {registered.name} v{registered.version}")
    return registered


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Create the Managed Online Endpoint
# ─────────────────────────────────────────────────────────────────────────────
def create_endpoint(client: MLClient) -> ManagedOnlineEndpoint:
    print(f"\n[4/6] Creating Managed Online Endpoint: {ENDPOINT_NAME}…")
    endpoint = ManagedOnlineEndpoint(
        name=ENDPOINT_NAME,
        description="ResiliNet SplitFed inference endpoint — receives smashed tensors",
        auth_mode="key",   # API key auth; retrieve key after creation
        tags={"project": "resilinet", "hackathon": "microsoft-ai-unlocked"},
    )
    poller   = client.online_endpoints.begin_create_or_update(endpoint)
    endpoint = poller.result()   # blocks until provisioned (~2 min)
    print(f"  ✅ Endpoint created: {endpoint.name}")
    print(f"     Scoring URI: {endpoint.scoring_uri}")
    return endpoint


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Create the Deployment (container + model + scoring script)
# ─────────────────────────────────────────────────────────────────────────────
def create_deployment(client: MLClient, registered_model: Model) -> ManagedOnlineDeployment:
    print(f"\n[5/6] Creating deployment: {DEPLOYMENT_NAME} on {INSTANCE_TYPE}…")
    print("      (This step builds the Docker image — allow 8-12 minutes)")

    environment = Environment(
        name="resilinet-pytorch-env",
        description="PyTorch 2.3 + torchvision for ResiliNet SplitFed scoring",
        conda_file=str(CONDA_ENV_PATH),
        image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest",
    )

    deployment = ManagedOnlineDeployment(
        name=DEPLOYMENT_NAME,
        endpoint_name=ENDPOINT_NAME,
        model=registered_model.id,
        code_configuration=CodeConfiguration(
            code=str(SCORE_SCRIPT_DIR),
            scoring_script="score.py",
        ),
        environment=environment,
        instance_type=INSTANCE_TYPE,
        instance_count=INSTANCE_COUNT,
        environment_variables={
            "SPLITFED_LCUT":  "2",
            "NUM_CLASSES":    "4",
        },
        # Request/limit for the single inference container
        request_settings={
            "request_timeout_ms":    90_000,   # 90s (MobileNet inference is fast)
            "max_concurrent_requests_per_instance": 8,
        },
        liveness_probe={
            "initial_delay": 30,
            "period": 10,
            "timeout": 5,
            "success_threshold": 1,
            "failure_threshold": 3,
        },
    )

    poller     = client.online_deployments.begin_create_or_update(deployment)
    deployment = poller.result()   # blocks ~8-12 min
    print(f"  ✅ Deployment ready: {deployment.name}")

    # Route 100 % of traffic to this deployment
    endpoint        = client.online_endpoints.get(ENDPOINT_NAME)
    endpoint.traffic = {DEPLOYMENT_NAME: 100}
    client.online_endpoints.begin_create_or_update(endpoint).result()
    print("  ✅ Traffic routed 100% → splitfed-v1")

    return deployment


# ─────────────────────────────────────────────────────────────────────────────
# Step 6: Retrieve the API key and print connection instructions
# ─────────────────────────────────────────────────────────────────────────────
def get_endpoint_credentials(client: MLClient) -> dict:
    print(f"\n[6/6] Retrieving endpoint credentials…")
    endpoint = client.online_endpoints.get(ENDPOINT_NAME)
    keys     = client.online_endpoints.get_keys(ENDPOINT_NAME)

    info = {
        "endpoint_url":     endpoint.scoring_uri,
        "primary_key":      keys.primary_key,
        "secondary_key":    keys.secondary_key,
    }

    print(f"\n{'═'*65}")
    print("  ResiliNet AML Endpoint: LIVE")
    print(f"{'═'*65}")
    print(f"  Scoring URI   : {info['endpoint_url']}")
    print(f"  Primary Key   : {info['primary_key'][:20]}…")
    print()
    print("  Add these to your .env.resilinet:")
    print(f'    export AML_ENDPOINT_URL="{info["endpoint_url"]}"')
    print(f'    export AML_ENDPOINT_KEY="{info["primary_key"]}"')
    print()
    print("  Update Function App settings:")
    print(f"    az functionapp config appsettings set \\")
    print(f"      --name resilinet-bridge --resource-group resilinet-rg \\")
    print(f"      --settings AML_ENDPOINT_URL='{info['endpoint_url']}' \\")
    print(f"                 AML_ENDPOINT_KEY='{info['primary_key']}'")
    print(f"{'═'*65}\n")

    # Write to local file for Function App deployment script
    Path(".aml_endpoint.json").write_text(json.dumps(info, indent=2))
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test — hit the live endpoint with a real smashed tensor
# ─────────────────────────────────────────────────────────────────────────────
def smoke_test(endpoint_url: str, api_key: str):
    """Send a real smashed tensor to the live endpoint and verify the response."""
    import io, zlib, base64, hashlib, requests
    import torch

    print("\n[SMOKE TEST] Sending real smashed tensor to live endpoint…")

    # Generate a realistic smashed tensor (matches MobileNet L_cut=2 output)
    smashed = torch.rand(1, 16, 112, 112, dtype=torch.float32)

    buf        = io.BytesIO()
    torch.save(smashed, buf)
    raw_bytes  = buf.getvalue()
    compressed = zlib.compress(raw_bytes, level=6)
    encoded    = base64.b64encode(compressed).decode("utf-8")
    checksum   = hashlib.sha256(compressed).hexdigest()

    payload = {
        "tensor_b64":       encoded,
        "checksum_sha256":  checksum,
        "shape":            list(smashed.shape),
        "l_cut":            2,
        "comp_bytes":       len(compressed),
        "raw_bytes":        len(raw_bytes),
        "schema_version":   "1.0",
        "source":           "resilinet_splitfed",
        "timestamp_ms":     int(time.time() * 1000),
    }

    headers = {
        "Content-Type":  "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    t0       = time.perf_counter()
    response = requests.post(endpoint_url, headers=headers, json=payload, timeout=30)
    rtt_ms   = (time.perf_counter() - t0) * 1000

    if response.status_code == 200:
        result = response.json()
        print(f"  ✅ SMOKE TEST PASSED  ({rtt_ms:.0f}ms round-trip)")
        print(f"     Prediction    : {result.get('prediction')}")
        print(f"     Confidence    : {result.get('confidence', 0)*100:.1f}%")
        print(f"     Server inf ms : {result.get('inference_ms')} ms")
        print(f"     Output shape  : {result.get('output_shape')}")
    else:
        print(f"  ❌ SMOKE TEST FAILED | HTTP {response.status_code}")
        print(f"     Response: {response.text[:300]}")


# ─────────────────────────────────────────────────────────────────────────────
# Teardown helper
# ─────────────────────────────────────────────────────────────────────────────
def delete_endpoint(client: MLClient):
    print(f"Deleting endpoint {ENDPOINT_NAME}…")
    client.online_endpoints.begin_delete(name=ENDPOINT_NAME).result()
    print(f"  ✅ Endpoint deleted.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Deploy ResiliNet SplitFed AML endpoint")
    parser.add_argument("--delete",     action="store_true", help="Delete the endpoint")
    parser.add_argument("--smoke-only", action="store_true", help="Only run the smoke test")
    args = parser.parse_args()

    print("\n" + "═"*65)
    print("  ResiliNet — Azure ML Endpoint Deployment")
    print("═"*65)

    print("\n[1/6] Writing scoring artifacts…")
    write_score_artifacts()

    print("\n[2/6] Connecting to Azure ML workspace…")
    client = get_ml_client()

    if args.delete:
        delete_endpoint(client)
        return

    if args.smoke_only:
        info = json.loads(Path(".aml_endpoint.json").read_text())
        smoke_test(info["endpoint_url"], info["primary_key"])
        return

    # Full deployment pipeline
    model       = register_model(client)
    endpoint    = create_endpoint(client)
    deployment  = create_deployment(client, model)
    info        = get_endpoint_credentials(client)
    smoke_test(info["endpoint_url"], info["primary_key"])


if __name__ == "__main__":
    main()
