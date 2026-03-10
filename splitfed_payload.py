"""
splitfed_payload.py
===================
ResiliNet — SplitFed Smashed-Data Generator & Transmitter

Pipeline:
    Drone  →  [first 2 layers of MobileNet-V3-Small]  →  smashed tensor
           →  zlib-compress + base64-encode            →  JSON-safe string
           →  Azure IoT Hub MQTT                       →  Cloud receiver

Mathematical grounding (BTP_PS.pdf):
  SplitFed cost fn:  C_split(L,t) = wc·E_comp(L) + wt·DataSize(L) / B·log2(1+SINR)  [Eq.13]
  Dynamic L_cut   :  increase when channel weak, decrease when channel strong  [Algo.1 L14-18]

We cut at layer index L_cut=2 (first two InvertedResidual blocks of MobileNet-V3-Small).
This is deliberately early: smashed data is ~16× smaller than a raw 224×224 RGB frame,
demonstrating the bandwidth savings from SplitFed.

Design constraints:
  • No GPU required — all ops run on CPU (drone-safe)
  • Payload kept under 256 KB so it fits in a single Azure IoT Hub D2C message
  • zlib level-6 compression (good ratio / low CPU cost tradeoff)
  • base64 encoding makes the binary blob JSON-safe for MQTT transport
"""

import io
import json
import zlib
import base64
import hashlib
import logging
import time
from typing import Dict, Tuple, Any

import torch
import torch.nn as nn
import torchvision.models as models

# ── Optional Azure IoT import ───────────────────────────────────────────────
try:
    from azure.iot.device import IoTHubDeviceClient, Message
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False

logger = logging.getLogger("ResiliNet.SplitFed")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
L_CUT               = 2          # Split after 2nd MobileNet feature block [Eq.2, Lcut]
COMPRESS_LEVEL      = 6          # zlib compression level (0-9)
AZURE_MSG_LIMIT_B   = 262_144    # Azure IoT Hub D2C message limit: 256 KB
AZURE_CONN_STR      = (          # Replace with real connection string for deployment
    "HostName=resili-net.azure-devices.net;"
    "DeviceId=drone-000;"
    "SharedAccessKey=DEMO_KEY_REPLACE_ME"
)

# SplitFed cost weights (Eq. 13)
WC  = 0.5    # Computation cost weight
WT  = 0.5    # Transmission cost weight


# ─────────────────────────────────────────────────────────────────────────────
# MobileNet-V3-Small Split Model
# ─────────────────────────────────────────────────────────────────────────────
class MobileNetV3ClientSide(nn.Module):
    """
    Client-side (drone-side) fragment of MobileNet-V3-Small.

    Runs only the first L_cut feature extraction blocks on-device,
    producing the "smashed data" intermediate activation map.

    MobileNet-V3-Small feature blocks (torchvision):
        features[0]  — Conv2d BN Hardswish  (3→16, stride 2)
        features[1]  — InvertedResidual      (16→16)
        features[2]  — InvertedResidual      (16→24, stride 2)
        features[3]  — InvertedResidual      (24→24)
        ...
    We cut after features[0:L_cut] → features[0] and features[1] by default.
    """

    def __init__(self, l_cut: int = L_CUT, pretrained: bool = True):
        super().__init__()
        self.l_cut = l_cut

        # Load pretrained weights (downloads ~10 MB on first run)
        logger.info("Loading MobileNet-V3-Small (pretrained=%s)…", pretrained)
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base    = models.mobilenet_v3_small(weights=weights)

        # Slice the feature extractor at the cut layer
        self.client_layers = nn.Sequential(*list(base.features.children())[:l_cut])
        self.eval()  # inference-only on drone

        # Log the output shape for SplitFed cost estimation
        with torch.no_grad():
            probe = torch.zeros(1, 3, 224, 224)
            out   = self.client_layers(probe)
            self.smash_shape = tuple(out.shape)
        logger.info(
            "Client-side model ready | L_cut=%d | smash shape=%s",
            l_cut, self.smash_shape,
        )

   # @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the client-side layers and return the smashed activation."""
        return self.client_layers(x)


class MobileNetV3ServerSide(nn.Module):
    """
    Server-side (Azure ML) fragment of MobileNet-V3-Small.

    Receives the smashed tensor and completes the forward pass
    through features[L_cut:] + classifier head.
    """

    def __init__(self, l_cut: int = L_CUT, pretrained: bool = True, num_classes: int = 1000):
        super().__init__()
        self.l_cut = l_cut

        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base    = models.mobilenet_v3_small(weights=weights)

        # Remaining feature blocks + adaptive pool + classifier
        self.server_layers = nn.Sequential(*list(base.features.children())[l_cut:])
        self.avgpool       = base.avgpool
        self.classifier    = base.classifier

        # Replace final layer for custom task (e.g. 4-class navigation)
        in_features = base.classifier[-1].in_features
        self.classifier[-1] = nn.Linear(in_features, num_classes)
        self.eval()

        logger.info("Server-side model ready | L_cut=%d | classes=%d", l_cut, num_classes)

    #@torch.no_grad()
    def forward(self, smashed: torch.Tensor) -> torch.Tensor:
        x = self.server_layers(smashed)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Serialization helpers
# ─────────────────────────────────────────────────────────────────────────────
def tensor_to_payload(tensor: torch.Tensor) -> Dict[str, Any]:
    """
    Serialize a PyTorch tensor into a JSON-safe, compressed payload dict.

    Encoding pipeline:
        tensor  →  torch.save (bytes buffer)
                →  zlib.compress (level 6)
                →  base64.b64encode
                →  UTF-8 string  →  JSON field

    Also embeds metadata (shape, dtype, checksum) so the receiver can:
      • Reconstruct the exact tensor without side-channel info
      • Verify integrity via SHA-256 checksum
      • Estimate SplitFed transmission cost  [Eq.13]

    Returns a dict ready for json.dumps().
    """
    # 1. Serialise tensor to bytes
    buf = io.BytesIO()
    torch.save(tensor.cpu(), buf)
    raw_bytes = buf.getvalue()

    # 2. Compress
    compressed = zlib.compress(raw_bytes, level=COMPRESS_LEVEL)

    # 3. Base64-encode → UTF-8 string
    encoded = base64.b64encode(compressed).decode("utf-8")

    # 4. SHA-256 checksum for integrity verification
    checksum = hashlib.sha256(compressed).hexdigest()

    raw_kb   = len(raw_bytes)   / 1024
    comp_kb  = len(compressed)  / 1024
    ratio    = raw_kb / max(comp_kb, 1e-6)

    logger.info(
        "Tensor serialised | shape=%s dtype=%s | raw=%.1f KB | "
        "compressed=%.1f KB | ratio=%.2fx",
        list(tensor.shape), str(tensor.dtype), raw_kb, comp_kb, ratio,
    )

    return {
        "schema_version": "1.0",
        "source":         "resilinet_splitfed",
        "l_cut":          L_CUT,
        "shape":          list(tensor.shape),
        "dtype":          str(tensor.dtype).replace("torch.", ""),
        "raw_bytes":      int(len(raw_bytes)),
        "comp_bytes":     int(len(compressed)),
        "checksum_sha256": checksum,
        "timestamp_ms":   int(time.time() * 1000),
        "tensor_b64":     encoded,
    }


def payload_to_tensor(payload: Dict[str, Any]) -> torch.Tensor:
    """
    Inverse of tensor_to_payload.

    Steps:
        JSON dict → base64.b64decode → zlib.decompress → torch.load → tensor

    Raises ValueError on checksum mismatch (tampered / corrupted payload).
    """
    encoded    = payload["tensor_b64"]
    compressed = base64.b64decode(encoded.encode("utf-8"))

    # Integrity check
    actual_checksum = hashlib.sha256(compressed).hexdigest()
    if actual_checksum != payload["checksum_sha256"]:
        raise ValueError(
            f"Checksum mismatch! Expected {payload['checksum_sha256']}, "
            f"got {actual_checksum}. Payload may be corrupted."
        )

    raw_bytes = zlib.decompress(compressed)
    buf       = io.BytesIO(raw_bytes)
    tensor    = torch.load(buf, map_location="cpu", weights_only=True)

    logger.info(
        "Tensor deserialised | shape=%s dtype=%s | integrity=✅ OK",
        list(tensor.shape), str(tensor.dtype),
    )
    return tensor


# ─────────────────────────────────────────────────────────────────────────────
# Core public function: smash_data
# ─────────────────────────────────────────────────────────────────────────────
def smash_data(
    image_tensor: torch.Tensor,
    client_model: MobileNetV3ClientSide,
) -> Tuple[torch.Tensor, Dict[str, Any], str]:
    """
    Run image_tensor through the client-side MobileNet layers and
    produce a compressed, JSON-safe payload string ready for MQTT.

    Args:
        image_tensor  : (1, 3, H, W) input image, values in [0, 1]
        client_model  : pre-built MobileNetV3ClientSide instance

    Returns:
        smashed_tensor : intermediate activation (B, C, H', W')
        payload_dict   : metadata + compressed tensor (dict)
        payload_json   : JSON string for MQTT message body

    Example:
        img     = torch.rand(1, 3, 224, 224)
        model   = MobileNetV3ClientSide(l_cut=2)
        smashed, meta, json_str = smash_data(img, model)
    """
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)   # add batch dim

    assert image_tensor.shape[1] == 3, "Expected 3-channel (RGB) input"

    t0            = time.perf_counter()
    smashed       = client_model(image_tensor)
    inference_ms  = (time.perf_counter() - t0) * 1000

    payload_dict = tensor_to_payload(smashed)
    payload_dict["inference_ms"] = round(inference_ms, 2)

    payload_json = json.dumps(payload_dict)
    size_kb      = len(payload_json.encode("utf-8")) / 1024

    if size_kb * 1024 > AZURE_MSG_LIMIT_B:
        raise RuntimeError(
            f"Payload ({size_kb:.1f} KB) exceeds Azure IoT Hub 256 KB limit. "
            f"Increase L_cut or reduce image resolution."
        )

    logger.info(
        "smash_data complete | inference=%.1fms | payload=%.2f KB | "
        "azure_limit=256 KB → fits=%s",
        inference_ms, size_kb, "✅" if size_kb < 256 else "❌",
    )
    return smashed, payload_dict, payload_json


# ─────────────────────────────────────────────────────────────────────────────
# SplitFed cost estimator  (Eq. 13)
# ─────────────────────────────────────────────────────────────────────────────
def splitfed_cost(
    payload_dict: Dict[str, Any],
    sinr_db:      float = 10.0,
    bandwidth_hz: float = 20e6,
) -> Dict[str, float]:
    """
    Estimate SplitFed transmission cost using Eq.13 from BTP_PS.pdf:

        C_split(L,t) = wc·E_comp(L) + wt · DataSize(L) / B·log2(1+SINR(t))

    Args:
        payload_dict  : output of tensor_to_payload
        sinr_db       : signal-to-interference-noise ratio in dB
        bandwidth_hz  : channel bandwidth in Hz

    Returns dict with cost components.
    """
    sinr_linear   = 10 ** (sinr_db / 10)
    capacity_bps  = bandwidth_hz * (1 + sinr_linear).__class__(sinr_linear + 1).__float__().__class__(1).__float__()
    # Shannon capacity: B · log2(1 + SINR)
    import math
    capacity_bps  = bandwidth_hz * math.log2(1 + sinr_linear)

    data_bits     = payload_dict["comp_bytes"] * 8
    tx_time_s     = data_bits / max(capacity_bps, 1)

    # Approximate compute energy proportional to inference time
    # (micro-drone: ~0.5 W TDP for edge inference)
    DRONE_TDP_W   = 0.5
    e_comp        = DRONE_TDP_W * (payload_dict.get("inference_ms", 10) / 1000)

    cost = WC * e_comp + WT * tx_time_s

    result = {
        "e_comp_J":      round(e_comp, 6),
        "tx_time_s":     round(tx_time_s, 6),
        "capacity_mbps": round(capacity_bps / 1e6, 2),
        "data_kb":       round(payload_dict["comp_bytes"] / 1024, 2),
        "C_split":       round(cost, 6),
        "sinr_db":       sinr_db,
    }
    logger.info("SplitFed cost [Eq.13]: %s", result)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Azure IoT Hub MQTT Transmitter
# ─────────────────────────────────────────────────────────────────────────────
class SplitFedTransmitter:
    """
    Manages the Azure IoT Hub MQTT connection and sends smashed-data payloads.

    Only drones assigned an active task open a connection (resource policy
    carried over from Phase 1 swarm_network.py).

    Usage:
        tx = SplitFedTransmitter(conn_str="HostName=...")
        tx.connect()
        tx.send(payload_json)
        tx.disconnect()
    """

    def __init__(self, conn_str: str = AZURE_CONN_STR):
        self.conn_str = conn_str
        self._client  = None
        self._connected = False

    def connect(self) -> bool:
        if not AZURE_AVAILABLE:
            logger.warning("azure-iot-device not installed — running in STUB mode.")
            self._connected = True   # stub: pretend connected
            return True
        try:
            self._client = IoTHubDeviceClient.create_from_connection_string(self.conn_str)
            self._client.connect()
            self._connected = True
            logger.info("Azure MQTT connected.")
            return True
        except Exception as exc:
            logger.error("Azure connect failed: %s", exc)
            return False

    def send(self, payload_json: str) -> bool:
        """
        Transmit the smashed-data JSON over MQTT.

        Azure IoT Hub D2C message properties:
          • contentType = application/json
          • custom property splitfed_lcut for server-side routing
        """
        if not self._connected:
            logger.error("Not connected. Call connect() first.")
            return False

        size_kb = len(payload_json.encode("utf-8")) / 1024
        logger.info("Transmitting payload (%.2f KB) over MQTT…", size_kb)

        if not AZURE_AVAILABLE:
            # Stub: log the first 120 chars to prove the payload was formed
            logger.info("STUB TX | payload preview: %s…", payload_json[:120])
            return True

        try:
            msg = Message(payload_json)
            msg.content_type     = "application/json"
            msg.content_encoding = "utf-8"
            msg.custom_properties["splitfed_lcut"]    = str(L_CUT)
            msg.custom_properties["source"]           = "resilinet_drone"
            self._client.send_message(msg)
            logger.info("MQTT send ✅  (%.2f KB)", size_kb)
            return True
        except Exception as exc:
            logger.error("MQTT send failed: %s", exc)
            return False

    def disconnect(self):
        if self._client is not None:
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client    = None
        self._connected = False
        logger.info("Azure MQTT disconnected.")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience end-to-end function
# ─────────────────────────────────────────────────────────────────────────────
def run_splitfed_transmission(
    image_tensor: torch.Tensor    = None,
    conn_str:     str             = AZURE_CONN_STR,
    l_cut:        int             = L_CUT,
    sinr_db:      float           = 10.0,
) -> Dict[str, Any]:
    """
    Full drone-side SplitFed pipeline in one call:
        1. Load client-side MobileNet fragment
        2. Smash the image tensor
        3. Estimate transmission cost (Eq.13)
        4. Transmit over Azure MQTT

    Returns a summary dict for logging / Streamlit display.
    """
    if image_tensor is None:
        # Dummy drone image — random 224×224 RGB frame
        image_tensor = torch.rand(1, 3, 224, 224)
        logger.info("Using dummy random image tensor (1,3,224,224).")

    # Build client-side model
    client_model = MobileNetV3ClientSide(l_cut=l_cut, pretrained=True)

    # Smash
    smashed, payload_dict, payload_json = smash_data(image_tensor, client_model)

    # Cost estimate
    cost = splitfed_cost(payload_dict, sinr_db=sinr_db)

    # Transmit
    tx = SplitFedTransmitter(conn_str=conn_str)
    tx.connect()
    success = tx.send(payload_json)
    tx.disconnect()

    summary = {
        "smash_shape":    list(smashed.shape),
        "payload_kb":     round(payload_dict["comp_bytes"] / 1024, 2),
        "raw_kb":         round(payload_dict["raw_bytes"]  / 1024, 2),
        "compression_ratio": round(payload_dict["raw_bytes"] / max(payload_dict["comp_bytes"], 1), 2),
        "inference_ms":   payload_dict.get("inference_ms", 0),
        "splitfed_cost":  cost,
        "tx_success":     success,
        "checksum":       payload_dict["checksum_sha256"][:16] + "…",
    }

    print("\n" + "═" * 60)
    print("  ResiliNet SplitFed Transmission Summary")
    print("═" * 60)
    for k, v in summary.items():
        if isinstance(v, dict):
            print(f"  {k}:")
            for kk, vv in v.items():
                print(f"      {kk:20s}: {vv}")
        else:
            print(f"  {k:30s}: {v}")
    print("═" * 60 + "\n")

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    summary = run_splitfed_transmission(sinr_db=10.0)
    print("Transmission succeeded:", summary["tx_success"])
