"""
azure_function_bridge/
├── function_app.py        ← main entry point (this file)
├── host.json
└── requirements.txt

ResiliNet — IoT Hub → Azure ML Endpoint Bridge
Azure Function (Python 3.10, Consumption plan)

Trigger:  Azure Event Hub (IoT Hub built-in endpoint)
          Fires whenever a drone sends a D2C smashed-data message.

Action:
  1. Parse the IoT Hub message JSON
  2. Validate it is a ResiliNet SplitFed payload (source == "resilinet_splitfed")
  3. Forward the payload to the Azure ML Managed Online Endpoint via HTTP POST
  4. Log the prediction result + latency to Application Insights

Deploy:
    # One-time: install Azure Functions Core Tools
    npm install -g azure-functions-core-tools@4 --unsafe-perm true

    # From the azure_function_bridge/ directory:
    func azure functionapp publish resilinet-bridge --python

Environment variables (set by setup_azure.sh or via portal):
    IOTHUB_EVENTHUB_CONN_STR   — IoT Hub service connection string
    IOTHUB_EVENTHUB_NAME       — "messages/events"
    AML_ENDPOINT_URL           — scoring URI from deploy_endpoint.py
    AML_ENDPOINT_KEY           — primary key from deploy_endpoint.py
"""

import json
import logging
import os
import time
from typing import List

import azure.functions as func
import requests

# ─────────────────────────────────────────────────────────────────────────────
# App + Logger
# ─────────────────────────────────────────────────────────────────────────────
app = func.FunctionApp()
logger = logging.getLogger("ResiliNet.Bridge")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration from environment variables
# ─────────────────────────────────────────────────────────────────────────────
AML_ENDPOINT_URL = os.environ.get("AML_ENDPOINT_URL", "")
AML_ENDPOINT_KEY = os.environ.get("AML_ENDPOINT_KEY", "")
IOTHUB_CONN_STR  = os.environ.get("IOTHUB_EVENTHUB_CONN_STR", "")
EVENTHUB_NAME    = os.environ.get("IOTHUB_EVENTHUB_NAME", "messages/events")

# HTTP session (reused across invocations for connection pooling)
_SESSION = requests.Session()
_SESSION.headers.update({
    "Content-Type":  "application/json",
    "Authorization": f"Bearer {AML_ENDPOINT_KEY}",
})

# ─────────────────────────────────────────────────────────────────────────────
# Main Trigger: IoT Hub Event Hub
# ─────────────────────────────────────────────────────────────────────────────
@app.function_name(name="IotHubToAmlBridge")
@app.event_hub_message_trigger(
    arg_name="events",
    event_hub_name="%IOTHUB_EVENTHUB_NAME%",         # resolves from app settings
    connection="IOTHUB_EVENTHUB_CONN_STR",            # app setting name
    consumer_group="$Default",
    cardinality="many",                               # batch trigger for efficiency
    data_type="string",
)
def iot_hub_to_aml(events: List[func.EventHubEvent]):
    """
    Batch Event Hub trigger.
    Each invocation may receive 1-N messages (cardinality="many").
    We process each in a tight loop and forward to AML in parallel if needed.
    """
    if not AML_ENDPOINT_URL:
        logger.error("AML_ENDPOINT_URL not configured. Set it in Function App settings.")
        return

    processed = 0
    errors    = 0

    for event in events:
        try:
            _process_event(event)
            processed += 1
        except Exception as exc:
            logger.error("Failed to process event: %s", exc)
            errors += 1

    logger.info("Batch complete | processed=%d errors=%d", processed, errors)


def _process_event(event: func.EventHubEvent):
    """
    Process a single IoT Hub D2C message.

    Steps:
      1. Decode the event body (UTF-8 JSON)
      2. Validate ResiliNet payload schema
      3. Attach IoT Hub metadata (device ID, enqueued time)
      4. Forward to AML endpoint
      5. Log result
    """
    t0 = time.perf_counter()

    # ── 1. Decode body ────────────────────────────────────────────────
    raw_body = event.get_body().decode("utf-8")
    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        logger.warning("Non-JSON IoT Hub message — skipping. Preview: %s", raw_body[:80])
        return

    # ── 2. Validate schema ────────────────────────────────────────────
    if payload.get("source") != "resilinet_splitfed":
        logger.debug("Ignoring non-SplitFed message (source=%s)", payload.get("source"))
        return

    required_fields = {"tensor_b64", "checksum_sha256", "shape", "l_cut"}
    missing = required_fields - set(payload.keys())
    if missing:
        logger.warning("Incomplete SplitFed payload — missing: %s", missing)
        return

    # ── 3. Enrich with IoT Hub metadata ──────────────────────────────
    device_id      = event.iothub_metadata.get("connection-device-id", "unknown")
    enqueued_time  = event.enqueued_time.isoformat() if event.enqueued_time else "unknown"

    payload["device_id"]     = device_id
    payload["enqueued_time"] = enqueued_time

    logger.info(
        "Received SplitFed payload | device=%s l_cut=%s shape=%s comp_kb=%.1f",
        device_id,
        payload.get("l_cut"),
        payload.get("shape"),
        payload.get("comp_bytes", 0) / 1024,
    )

    # ── 4. Forward to AML endpoint ────────────────────────────────────
    aml_result = _call_aml_endpoint(payload)

    # ── 5. Log result ─────────────────────────────────────────────────
    bridge_ms = (time.perf_counter() - t0) * 1000
    if aml_result:
        logger.info(
            "✅ Inference complete | device=%s prediction=%s confidence=%.1f%% "
            "inf_ms=%.1f bridge_ms=%.1f",
            device_id,
            aml_result.get("prediction"),
            aml_result.get("confidence", 0) * 100,
            aml_result.get("inference_ms", 0),
            bridge_ms,
        )
    else:
        logger.error("❌ AML inference failed for device=%s", device_id)


def _call_aml_endpoint(payload: dict, max_retries: int = 2) -> dict:
    """
    POST the SplitFed payload to the Azure ML Managed Online Endpoint.

    Implements simple exponential back-off (×2) for transient failures.
    Timeout set to 15s — MobileNet inference is <100ms, so 15s covers
    any cold-start latency on the first request after idle.

    Returns parsed response dict, or None on failure.
    """
    body = json.dumps(payload)

    for attempt in range(max_retries + 1):
        try:
            response = _SESSION.post(
                AML_ENDPOINT_URL,
                data=body,
                timeout=15,
            )

            if response.status_code == 200:
                return response.json()

            # 429 = rate-limited; 503 = endpoint scaling up
            if response.status_code in (429, 503) and attempt < max_retries:
                wait = 2 ** attempt
                logger.warning("HTTP %d — retrying in %ds…", response.status_code, wait)
                time.sleep(wait)
                continue

            logger.error(
                "AML endpoint HTTP %d | body: %s",
                response.status_code,
                response.text[:200],
            )
            return None

        except requests.Timeout:
            logger.warning("AML endpoint timeout (attempt %d/%d)", attempt + 1, max_retries + 1)
            if attempt < max_retries:
                time.sleep(2 ** attempt)
        except requests.ConnectionError as exc:
            logger.error("AML endpoint connection error: %s", exc)
            return None

    return None


# ─────────────────────────────────────────────────────────────────────────────
# HTTP Trigger: Health check (for Azure Portal / monitoring)
# ─────────────────────────────────────────────────────────────────────────────
@app.function_name(name="HealthCheck")
@app.route(route="health", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def health_check(req: func.HttpRequest) -> func.HttpResponse:
    """
    GET /api/health
    Returns the bridge status and AML endpoint configuration.
    Useful for verifying the Function App is running before the demo.
    """
    status = {
        "status":            "healthy",
        "bridge":            "resilinet-iot-aml-bridge",
        "aml_endpoint_set":  bool(AML_ENDPOINT_URL),
        "iothub_set":        bool(IOTHUB_CONN_STR),
        "timestamp":         time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    # Optionally ping the AML endpoint to verify it's alive
    if AML_ENDPOINT_URL and req.params.get("deep") == "1":
        try:
            probe = _SESSION.get(
                AML_ENDPOINT_URL.replace("/score", ""),
                timeout=5,
            )
            status["aml_endpoint_reachable"] = probe.status_code < 500
        except Exception:
            status["aml_endpoint_reachable"] = False

    return func.HttpResponse(
        json.dumps(status, indent=2),
        status_code=200,
        mimetype="application/json",
    )


# ─────────────────────────────────────────────────────────────────────────────
# HTTP Trigger: Manual test — simulate an IoT message without a real drone
# ─────────────────────────────────────────────────────────────────────────────
@app.function_name(name="TestInference")
@app.route(route="test_inference", methods=["POST"], auth_level=func.AuthLevel.FUNCTION)
def test_inference(req: func.HttpRequest) -> func.HttpResponse:
    """
    POST /api/test_inference
    Accepts a SplitFed payload JSON directly (bypassing IoT Hub).
    Useful for end-to-end testing from curl or the Streamlit dashboard.

    Example curl:
        curl -X POST https://<func>.azurewebsites.net/api/test_inference?code=<KEY> \\
             -H "Content-Type: application/json" \\
             -d @smashed_payload.json
    """
    try:
        payload = req.get_json()
    except ValueError:
        return func.HttpResponse("Invalid JSON body.", status_code=400)

    if not AML_ENDPOINT_URL:
        return func.HttpResponse(
            json.dumps({"error": "AML_ENDPOINT_URL not configured."}),
            status_code=503,
            mimetype="application/json",
        )

    result = _call_aml_endpoint(payload)

    if result:
        return func.HttpResponse(
            json.dumps(result, indent=2),
            status_code=200,
            mimetype="application/json",
        )
    else:
        return func.HttpResponse(
            json.dumps({"error": "AML endpoint call failed."}),
            status_code=502,
            mimetype="application/json",
        )
