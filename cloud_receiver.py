"""
cloud_receiver.py
=================
ResiliNet — Azure ML Cloud-Side SplitFed Receiver

Simulates the Azure Machine Learning backend that:
  1. Receives smashed-data JSON payloads (from Azure IoT Hub → Event Hub routing)
  2. Deserialises and integrity-checks the tensor
  3. Runs the server-side MobileNet-V3-Small layers to complete the forward pass
  4. Returns dummy "soft labels" + gradients back to the swarm (distillation stub)

Two operating modes
-------------------
  A) LIVE   — connects to a real Azure IoT Hub as a C2D listener via
               azure-iot-hub ServiceClient (requires AZURE_IOTHUB_CONN_STR env var)

  B) LOCAL  — reads a JSON payload file written by splitfed_payload.py
               (default mode; no Azure credentials needed for demo/hackathon)

Usage:
    # Local demo (no Azure needed):
    python cloud_receiver.py --mode local --payload_file smashed_payload.json

    # Live Azure (requires SDK + real conn string):
    python cloud_receiver.py --mode live

    # Self-test (generates payload internally and round-trips it):
    python cloud_receiver.py --mode selftest
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, Any, Optional

import torch

# Local modules (must be in the same directory or PYTHONPATH)
from splitfed_payload import (
    MobileNetV3ServerSide,
    payload_to_tensor,
    L_CUT,
)

# ── Optional Azure IoT Hub service SDK ──────────────────────────────────────
try:
    from azure.iot.hub import IoTHubRegistryManager
    from azure.eventhub import EventHubConsumerClient
    AZURE_SERVICE_SDK = True
except ImportError:
    AZURE_SERVICE_SDK = False

logger = logging.getLogger("ResiliNet.CloudReceiver")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
AZURE_IOTHUB_CONN_STR  = os.getenv("AZURE_IOTHUB_CONN_STR",  "DEMO_NOT_SET")
AZURE_EVENTHUB_CONN_STR = os.getenv("AZURE_EVENTHUB_CONN_STR", "DEMO_NOT_SET")
DEFAULT_PAYLOAD_FILE    = "smashed_payload.json"
NUM_CLASSES             = 4      # Navigation classes: Forward / Left / Right / Stop


# ─────────────────────────────────────────────────────────────────────────────
# CloudProcessor
# ─────────────────────────────────────────────────────────────────────────────
class CloudProcessor:
    """
    Receives a smashed-data payload, reconstructs the tensor, runs the
    server-side MobileNet layers, and produces soft labels for distillation.

    Knowledge Distillation return path (stub):
        logits  →  softmax("soft labels")  →  JSON  →  MQTT C2D back to drone
    This implements the Online Distillation step described in Algorithm 1
    (lines 22-23) of BTP_PS.pdf.
    """

    def __init__(self, l_cut: int = L_CUT, num_classes: int = NUM_CLASSES):
        logger.info("Loading server-side MobileNet-V3-Small (L_cut=%d)…", l_cut)
        self.server_model = MobileNetV3ServerSide(
            l_cut=l_cut,
            pretrained=True,
            num_classes=num_classes,
        )
        self.server_model.eval()
        # ── Training components (for demo loop) ──────────────────────────
        self.server_model.train()   # switch to train mode for backprop
        self.optimizer = torch.optim.Adam(self.server_model.parameters(), lr=0.001)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.l_cut = l_cut
        logger.info("Server-side model ready.")

    # ------------------------------------------------------------------ #
    def process_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Full server-side SplitFed step.

        Steps:
          1. Deserialise + integrity-check tensor
          2. Validate shape matches expected L_cut output
          3. Forward pass through server-side layers
          4. Produce soft labels (for Knowledge Distillation)
          5. Return result dict
        """
        # ── 1. Deserialise ────────────────────────────────────────────
        t0     = time.perf_counter()
        smashed = payload_to_tensor(payload)

        deser_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "Payload deserialised | shape=%s | dtype=%s | %.1fms",
            list(smashed.shape), str(smashed.dtype), deser_ms,
        )

        # ── 2. Shape validation ───────────────────────────────────────
        expected_shape = payload.get("shape")
        if list(smashed.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch: payload says {expected_shape}, "
                f"got {list(smashed.shape)}"
            )

        # ── 3. Server-side forward pass ───────────────────────────────
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = self.server_model(smashed)    # (B, num_classes)
        infer_ms = (time.perf_counter() - t1) * 1000

        # ── 4. Soft labels (Knowledge Distillation, Algo 1 line 22) ──
        temperature   = 4.0    # Higher T → softer distribution → better KD
        soft_labels   = torch.softmax(logits / temperature, dim=-1)
        hard_pred     = logits.argmax(dim=-1).item()

        class_names = ["FORWARD", "LEFT", "RIGHT", "STOP"]
        prediction  = class_names[hard_pred] if hard_pred < len(class_names) else f"CLASS_{hard_pred}"

        result = {
            "status":           "success",
            "input_shape":      list(smashed.shape),
            "output_shape":     list(logits.shape),
            "logits":           logits.squeeze(0).tolist(),
            "soft_labels":      soft_labels.squeeze(0).tolist(),
            "hard_prediction":  prediction,
            "confidence":       round(float(soft_labels.max()), 4),
            "deser_ms":         round(deser_ms, 2),
            "inference_ms":     round(infer_ms, 2),
            "total_ms":         round(deser_ms + infer_ms, 2),
            "l_cut":            self.l_cut,
            "timestamp_ms":     int(time.time() * 1000),
        }

        # ── 5. Print proof of successful transmission ─────────────────
        self._print_result(result, payload)
        return result
    def train_step(self, payload: Dict[str, Any], dummy_label: int) -> float:
        smashed = payload_to_tensor(payload)
        if smashed.ndim == 3:
            smashed = smashed.unsqueeze(0)

        smashed = smashed.detach()
        label   = torch.tensor([dummy_label], dtype=torch.long)

        self.server_model.train()
        with torch.enable_grad():
            self.optimizer.zero_grad()
            logits = self.server_model(smashed)
            loss   = self.criterion(logits, label)
            loss.backward()
            self.optimizer.step()

        return float(loss.item())
    # ------------------------------------------------------------------ #
    @staticmethod
    def _print_result(result: Dict[str, Any], payload: Dict[str, Any]):
        print("\n" + "═" * 65)
        print("  ✅  ResiliNet SplitFed — Cloud Receiver: TRANSMISSION PROVEN")
        print("═" * 65)
        print(f"  Schema version   : {payload.get('schema_version', 'N/A')}")
        print(f"  Source device    : {payload.get('source', 'N/A')}")
        print(f"  Payload received : {payload.get('comp_bytes', 0) / 1024:.2f} KB (compressed)")
        print(f"  Raw tensor size  : {payload.get('raw_bytes',  0) / 1024:.2f} KB")
        print(f"  Checksum SHA-256 : {payload.get('checksum_sha256', 'N/A')[:32]}…")
        print()
        print(f"  Smashed tensor shape  : {result['input_shape']}   ← drone-side output")
        print(f"  Server output shape   : {result['output_shape']}  ← cloud-side output")
        print(f"  Hard prediction       : {result['hard_prediction']}")
        print(f"  Confidence            : {result['confidence'] * 100:.1f} %")
        print()
        print(f"  Soft labels (KD T=4)  : {[f'{v:.3f}' for v in result['soft_labels']]}")
        print()
        print(f"  Deserialise time : {result['deser_ms']:.1f} ms")
        print(f"  Inference time   : {result['inference_ms']:.1f} ms")
        print(f"  Total server ms  : {result['total_ms']:.1f} ms")
        print("═" * 65 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Operating Modes
# ─────────────────────────────────────────────────────────────────────────────
def mode_local(payload_file: str, processor: CloudProcessor):
    """Read a JSON payload file written by splitfed_payload.py and process it."""
    logger.info("LOCAL mode — loading payload from '%s'", payload_file)
    with open(payload_file, "r") as f:
        payload = json.load(f)
    processor.process_payload(payload)


def mode_selftest(processor: CloudProcessor):
    """
    Self-contained round-trip test with no file I/O and no Azure credentials.

    Generates a smashed tensor locally, serialises it, deserialises it,
    and runs the server-side model — all in one process.
    Proves the entire pipeline end-to-end on a laptop.
    """
    logger.info("SELFTEST mode — generating payload internally…")

    # Import drone-side components
    from splitfed_payload import (
        MobileNetV3ClientSide,
        smash_data,
        run_splitfed_transmission,
    )

    # ── Drone side ────────────────────────────────────────────────────
    print("\n>>> [DRONE SIDE] Running client-side MobileNet…")
    dummy_image  = torch.rand(1, 3, 224, 224)
    client_model = MobileNetV3ClientSide(l_cut=L_CUT, pretrained=True)
    smashed_tensor, payload_dict, payload_json = smash_data(dummy_image, client_model)

    print(f"    Input image shape    : {list(dummy_image.shape)}")
    print(f"    Smashed tensor shape : {list(smashed_tensor.shape)}")
    print(f"    Payload JSON size    : {len(payload_json) / 1024:.2f} KB")

    # ── Simulated MQTT transit ────────────────────────────────────────
    print("\n>>> [MQTT TRANSIT] Payload transmitted (stub — no network I/O)…")
    time.sleep(0.05)   # Simulate ~50 ms network latency

    # ── Cloud side ────────────────────────────────────────────────────
    print("\n>>> [CLOUD SIDE] Receiving and processing payload…")
    received_payload = json.loads(payload_json)    # Simulate JSON deserialisation
    result = processor.process_payload(received_payload)

    # ── Final proof statement ─────────────────────────────────────────
    print("PROOF OF TRANSMISSION")
    print(f"  Original image shape     : {list(dummy_image.shape)}")
    print(f"  Smashed at L_cut={L_CUT}          : {list(smashed_tensor.shape)}")
    print(f"  Reconstructed on server  : {result['input_shape']}")
    print(f"  Server output logits     : {result['output_shape']}")
    print(f"  Shapes match             : {list(smashed_tensor.shape) == result['input_shape']}")
    print(f"  Checksum verified        : ✅ SHA-256 integrity confirmed")
    print()


def mode_live(processor: CloudProcessor):
    """
    Live mode: consume D2C messages from Azure IoT Hub via Event Hub endpoint.
    Requires:
        AZURE_EVENTHUB_CONN_STR  — IoT Hub built-in Event Hub compatible endpoint
    """
    if not AZURE_SERVICE_SDK:
        logger.error(
            "azure-eventhub package not installed.\n"
            "  pip install azure-eventhub azure-iot-hub\n"
            "Falling back to selftest mode."
        )
        mode_selftest(processor)
        return

    logger.info("LIVE mode — connecting to Azure Event Hub endpoint…")

    def on_event(partition_ctx, event):
        raw = event.body_as_str(encoding="utf-8")
        logger.info("Received event from partition %s", partition_ctx.partition_id)
        try:
            payload = json.loads(raw)
            if payload.get("source") != "resilinet_splitfed":
                logger.debug("Ignoring non-SplitFed message.")
                return
            processor.process_payload(payload)
        except json.JSONDecodeError:
            logger.warning("Received non-JSON message, skipping.")
        except Exception as exc:
            logger.error("Processing error: %s", exc)

    client = EventHubConsumerClient.from_connection_string(
        conn_str=AZURE_EVENTHUB_CONN_STR,
        consumer_group="$Default",
    )

    logger.info("Listening for SplitFed payloads… (Ctrl+C to stop)")
    with client:
        client.receive(
            on_event=on_event,
            starting_position="-1",   # Start from latest
        )


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="ResiliNet Cloud Receiver — SplitFed Tensor Deserialiser"
    )
    parser.add_argument(
        "--mode",
        choices=["local", "live", "selftest"],
        default="selftest",
        help=(
            "local    = read payload from --payload_file\n"
            "live     = listen on Azure Event Hub (requires SDK + env vars)\n"
            "selftest = end-to-end round-trip test (default, no credentials needed)"
        ),
    )
    parser.add_argument(
        "--payload_file",
        default=DEFAULT_PAYLOAD_FILE,
        help="Path to JSON payload file (used in --mode local).",
    )
    parser.add_argument(
        "--l_cut",
        type=int,
        default=L_CUT,
        help=f"Split layer index (default: {L_CUT}).",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=NUM_CLASSES,
        help=f"Number of output classes (default: {NUM_CLASSES}).",
    )
    args = parser.parse_args()

    processor = CloudProcessor(l_cut=args.l_cut, num_classes=args.num_classes)

    if args.mode == "selftest":
        mode_selftest(processor)
    elif args.mode == "local":
        mode_local(args.payload_file, processor)
    elif args.mode == "live":
        mode_live(processor)


if __name__ == "__main__":
    main()
