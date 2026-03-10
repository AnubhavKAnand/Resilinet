"""
swarm_network.py
================
ResiliNet — Swarm Network Backbone
Implements a 100-node Small-World drone topology using the
Watts-Strogatz model, tracks per-node telemetry, computes
graph-level metrics, and provides a lightweight Azure IoT
MQTT shim for nodes that receive active tasks.

Mathematical grounding (from BTP_PS.pdf):
  - Graph  : G(t) = (V, E(t))  [Section II-A]
  - Topology Lyapunov fn: V_top(e) = ½(C_meas-C_target)² + ½(L_meas-L_target)²  [Eq. 6]
  - Adaptive η(t) = η₀(1 + k_η·δ_net(t))  [Eq. 9]
  - Utility score Uk for rewiring  [Eq. 11]
  - Dead-node timeout τ = μ_RTT + 4·σ_RTT  [Eq. 12]
"""

import time
import math
import random
import threading
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

# --------------------------------------------------------------------------- #
# Optional Azure IoT import — graceful fallback when SDK is not installed     #
# --------------------------------------------------------------------------- #
try:
    from azure.iot.device import IoTHubDeviceClient, Message
    AZURE_AVAILABLE = True
except ImportError:
    AZURE_AVAILABLE = False
    logging.warning(
        "azure-iot-device not installed. Azure telemetry will be simulated locally."
    )

# --------------------------------------------------------------------------- #
# Logging                                                                      #
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("ResiliNet.SwarmNetwork")

# --------------------------------------------------------------------------- #
# Constants — tunable without touching algorithm logic                        #
# --------------------------------------------------------------------------- #
NUM_NODES        = 100      # Swarm size
SW_K             = 4        # Each node connected to k nearest neighbours
SW_P             = 0.3      # Watts-Strogatz rewiring probability
SEED             = 42       # Reproducibility

# Lyapunov / topology targets (Section IV-A)
C_TARGET         = 0.5      # Target clustering coefficient
L_TARGET         = 3.0      # Target average path length (hops)
ETA_0            = 0.1      # Base Lyapunov decay rate η₀
K_ETA            = 2.0      # Sensitivity k_η to jamming error

# Reward weights (Section III-B, Eq. 3)
W1               = 0.6      # Latency weight
W2               = 0.4      # Energy weight

# Jamming parameters
JAMMING_SIGNAL_CAP = 0.18   # Signal quality ceiling when jammed

# Dead-node detection (Eq. 12) — simulated RTT stats
RTT_MEAN_MS      = 50.0
RTT_STD_MS       = 10.0

# Azure IoT — replace with real connection string for live deployment
AZURE_CONN_STR   = "HostName=resili-net.azure-devices.net;DeviceId={node_id};SharedAccessKey=DEMO_KEY"


# --------------------------------------------------------------------------- #
# Data Classes                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class DroneNode:
    """
    Represents a single micro-drone in the swarm.

    Tracks the three key telemetry fields referenced throughout the paper:
      battery_level  — remaining energy (%)
      cpu_load       — onboard compute utilisation (%)
      signal_quality — channel quality h_channel ∈ [0, 1]  [Eq. 1]
    """
    node_id:        int
    battery_level:  float = field(default_factory=lambda: random.uniform(60, 100))
    cpu_load:       float = field(default_factory=lambda: random.uniform(5, 40))
    signal_quality: float = field(default_factory=lambda: random.uniform(0.5, 1.0))

    # Derived / runtime state
    is_active:      bool  = True          # False → straggler / dead node
    task_assigned:  bool  = False         # True → eligible for Azure MQTT
    lcut:           int   = 2             # Current split-layer index  [Eq. 2]
    rtt_ms:         float = RTT_MEAN_MS   # Simulated round-trip time

    # Azure IoT client (instantiated only when task_assigned = True)
    _iot_client:    Optional[object] = field(default=None, repr=False)

    # ------------------------------------------------------------------ #
    def telemetry_payload(self) -> dict:
        """Returns a JSON-serialisable snapshot of node state."""
        return {
            "node_id":        self.node_id,
            "battery_level":  round(self.battery_level, 2),
            "cpu_load":       round(self.cpu_load, 2),
            "signal_quality": round(self.signal_quality, 3),
            "lcut":           self.lcut,
            "is_active":      self.is_active,
            "timestamp_ms":   int(time.time() * 1000),
        }

    def connect_azure(self) -> bool:
        """
        Establish an MQTT connection to Azure IoT Hub.
        Called *only* when this drone is assigned a task, conserving
        local resources on idle nodes (per system design).
        """
        if not AZURE_AVAILABLE:
            logger.debug("Node %d: Azure SDK absent — using local stub.", self.node_id)
            return False
        try:
            conn_str = AZURE_CONN_STR.format(node_id=f"drone-{self.node_id:03d}")
            self._iot_client = IoTHubDeviceClient.create_from_connection_string(conn_str)
            self._iot_client.connect()
            logger.info("Node %d: Azure MQTT connected.", self.node_id)
            return True
        except Exception as exc:
            logger.warning("Node %d: Azure connect failed — %s", self.node_id, exc)
            return False

    def send_telemetry(self) -> bool:
        """Send one telemetry message to Azure IoT Hub (if connected)."""
        import json
        payload = json.dumps(self.telemetry_payload())
        if self._iot_client is not None:
            try:
                self._iot_client.send_message(Message(payload))
                return True
            except Exception as exc:
                logger.warning("Node %d: send failed — %s", self.node_id, exc)
                return False
        # Stub: just log locally
        logger.debug("Node %d telemetry (stub): %s", self.node_id, payload)
        return True

    def disconnect_azure(self):
        """Gracefully close the MQTT connection."""
        if self._iot_client is not None:
            try:
                self._iot_client.disconnect()
            except Exception:
                pass
            self._iot_client = None


# --------------------------------------------------------------------------- #
# SwarmManager                                                                 #
# --------------------------------------------------------------------------- #
class SwarmManager:
    """
    Central controller for the ResiliNet drone swarm.

    Responsibilities
    ----------------
    1. Build a Watts-Strogatz small-world topology (100 nodes).
    2. Initialise DroneNode objects and attach them to graph nodes.
    3. Compute and expose graph-level metrics (path length, clustering).
    4. Expose jamming simulation: drops signal quality across all nodes.
    5. Provide Lyapunov stability check (V_top and V̇_top).
    6. Manage Azure MQTT lifecycle — connect only task-assigned nodes.
    7. Run a lightweight background tick to evolve node telemetry.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._tick_thread: Optional[threading.Thread] = None
        self._running = False

        # ------------------------------------------------------------------ #
        # 1. Build Small-World graph                                          #
        # ------------------------------------------------------------------ #
        logger.info(
            "Building Watts-Strogatz graph: n=%d, k=%d, p=%.2f",
            NUM_NODES, SW_K, SW_P,
        )
        self.graph: nx.Graph = nx.watts_strogatz_graph(
            n=NUM_NODES, k=SW_K, p=SW_P, seed=SEED
        )

        # ------------------------------------------------------------------ #
        # 2. Initialise drone nodes                                           #
        # ------------------------------------------------------------------ #
        self.drones: Dict[int, DroneNode] = {
            nid: DroneNode(node_id=nid) for nid in self.graph.nodes()
        }
        # Attach drone objects to graph node attributes for easy nx access
        for nid, drone in self.drones.items():
            self.graph.nodes[nid]["drone"] = drone

        # ------------------------------------------------------------------ #
        # 3. Compute initial graph metrics                                    #
        # ------------------------------------------------------------------ #
        self._update_graph_metrics()

        # Lyapunov state
        self.eta_t: float = ETA_0          # Adaptive η(t)  [Eq. 9]
        self.delta_net: float = 0.0        # Network prediction error  [Eq. 8]

        # Jamming state
        self.jamming_active: bool = False

        logger.info(
            "SwarmManager ready | L=%.3f (target %.1f) | C=%.3f (target %.1f)",
            self.avg_path_length, L_TARGET,
            self.clustering_coeff, C_TARGET,
        )

    # ------------------------------------------------------------------ #
    # Graph Metrics                                                        #
    # ------------------------------------------------------------------ #
    def _update_graph_metrics(self):
        """
        Recompute clustering coefficient and average path length.
        Only considers the largest connected component to handle
        fragmented topologies (straggler nodes).
        """
        # Largest connected component
        lcc_nodes = max(nx.connected_components(self.graph), key=len)
        lcc: nx.Graph = self.graph.subgraph(lcc_nodes)

        self.clustering_coeff: float = nx.average_clustering(lcc)

        if len(lcc) > 1:
            self.avg_path_length: float = nx.average_shortest_path_length(lcc)
        else:
            self.avg_path_length = 0.0

        self.lcc_fraction: float = len(lcc_nodes) / NUM_NODES

    @property
    def graph_metrics(self) -> dict:
        """Public snapshot of graph-level topology metrics."""
        return {
            "avg_path_length":    round(self.avg_path_length, 4),
            "clustering_coeff":   round(self.clustering_coeff, 4),
            "lcc_fraction":       round(self.lcc_fraction, 4),
            "lyapunov_vtop":      round(self.lyapunov_vtop(), 6),
            "eta_t":              round(self.eta_t, 4),
            "jamming_active":     self.jamming_active,
            "num_active_nodes":   sum(1 for d in self.drones.values() if d.is_active),
        }

    # ------------------------------------------------------------------ #
    # Lyapunov Stability (Section IV-A, Eq. 6-9)                         #
    # ------------------------------------------------------------------ #
    def lyapunov_vtop(self) -> float:
        """
        V_top(e) = ½(C_meas - C_target)² + ½(L_meas - L_target)²   [Eq. 6]
        """
        dc = self.clustering_coeff - C_TARGET
        dl = self.avg_path_length  - L_TARGET
        return 0.5 * dc**2 + 0.5 * dl**2

    def lyapunov_derivative(self, prev_vtop: float, dt: float = 1.0) -> float:
        """
        Numerical approximation of V̇_top ≈ (V_top(t) - V_top(t-1)) / dt  [Eq. 7]
        """
        return (self.lyapunov_vtop() - prev_vtop) / max(dt, 1e-6)

    def update_adaptive_eta(self, latency_expected: float, latency_actual: float):
        """
        δ_net(t) = |L_expected - L_actual|                [Eq. 8]
        η(t)     = η₀ · (1 + k_η · δ_net(t))             [Eq. 9]
        """
        self.delta_net = abs(latency_expected - latency_actual)
        self.eta_t     = ETA_0 * (1 + K_ETA * self.delta_net)

    def is_lyapunov_stable(self, prev_vtop: float, dt: float = 1.0) -> bool:
        """
        Returns True if V̇_top ≤ -η(t)·V_top  [Eq. 7] — safe to proceed.
        """
        vdot = self.lyapunov_derivative(prev_vtop, dt)
        threshold = -self.eta_t * self.lyapunov_vtop()
        return vdot <= threshold

    # ------------------------------------------------------------------ #
    # Dead-Node Detection (Eq. 12)                                        #
    # ------------------------------------------------------------------ #
    @staticmethod
    def timeout_threshold(rtt_samples: List[float]) -> float:
        """
        τ_timeout(t) = μ_RTT(t) + 4·σ_RTT(t)            [Eq. 12]
        Uses provided RTT sample list; falls back to constants if empty.
        """
        if not rtt_samples:
            return RTT_MEAN_MS + 4 * RTT_STD_MS
        mu  = float(np.mean(rtt_samples))
        sig = float(np.std(rtt_samples))
        return mu + 4 * sig

    # ------------------------------------------------------------------ #
    # Utility Score for Rewiring (Eq. 11)                                 #
    # ------------------------------------------------------------------ #
    def utility_score(
        self,
        src_id:   int,
        cand_id:  int,
        alpha:    float = 0.4,
        beta:     float = 0.4,
        gamma:    float = 0.2,
    ) -> float:
        """
        U_k = α·|N_i ∩ N_k| / |N_i ∪ N_k|
              + β / Hops(k, Server)
              - γ·E_tx(i, k)                              [Eq. 11]

        Server is approximated as node 0 (HQ / base station).
        E_tx is modelled as proportional to 1 / signal_quality.
        """
        ni  = set(self.graph.neighbors(src_id))
        nk  = set(self.graph.neighbors(cand_id))

        jaccard = len(ni & nk) / max(len(ni | nk), 1)

        try:
            hops = nx.shortest_path_length(self.graph, cand_id, 0)
        except nx.NetworkXNoPath:
            hops = NUM_NODES  # very far

        sig = max(self.drones[cand_id].signal_quality, 1e-3)
        etx = 1.0 / sig       # Inverse signal quality ≈ transmission cost

        return alpha * jaccard + beta / max(hops, 1) - gamma * etx

    # ------------------------------------------------------------------ #
    # Jamming Simulation                                                   #
    # ------------------------------------------------------------------ #
    def simulate_jamming(self, enable: bool):
        """
        Toggle network jamming.
        When enabled: all node signal_quality values drop below 0.2,
        triggering the adaptive Lyapunov constraint tightening (Eq. 9).
        """
        with self._lock:
            self.jamming_active = enable
            for drone in self.drones.values():
                if enable:
                    drone.signal_quality = random.uniform(0.05, JAMMING_SIGNAL_CAP)
                    drone.cpu_load = min(drone.cpu_load + random.uniform(10, 25), 100)
                else:
                    drone.signal_quality = random.uniform(0.5, 1.0)
            logger.info("Jamming %s.", "ENABLED" if enable else "DISABLED")

    # ------------------------------------------------------------------ #
    # Task Assignment & Azure MQTT                                         #
    # ------------------------------------------------------------------ #
    def assign_task(self, node_ids: List[int]) -> List[int]:
        """
        Mark specified nodes as task-assigned and open their Azure
        MQTT connections.  Returns list of successfully connected node IDs.
        Resource-efficient: idle nodes never open a connection.
        """
        connected = []
        for nid in node_ids:
            drone = self.drones.get(nid)
            if drone is None or not drone.is_active:
                continue
            drone.task_assigned = True
            ok = drone.connect_azure()
            if ok or not AZURE_AVAILABLE:
                connected.append(nid)
        return connected

    def send_telemetry_burst(self, node_ids: Optional[List[int]] = None):
        """
        Send telemetry from task-assigned nodes.
        If node_ids is None, sends from all currently task-assigned drones.
        """
        targets = node_ids or [
            nid for nid, d in self.drones.items() if d.task_assigned
        ]
        for nid in targets:
            self.drones[nid].send_telemetry()

    def release_task(self, node_ids: List[int]):
        """Disconnect Azure MQTT and clear task flag for given nodes."""
        for nid in node_ids:
            drone = self.drones.get(nid)
            if drone:
                drone.task_assigned = False
                drone.disconnect_azure()

    # ------------------------------------------------------------------ #
    # Dynamic Split-Layer Selection (Algorithm 1, lines 14-18)           #
    # ------------------------------------------------------------------ #
    def update_lcut(self, node_id: int, l_max: int = 6):
        """
        Increase L_cut when channel is weak (compute more locally).
        Decrease L_cut when channel is strong (transmit more, save battery).
        """
        drone = self.drones[node_id]
        if drone.signal_quality < 0.3:
            drone.lcut = min(drone.lcut + 1, l_max)
        elif drone.signal_quality > 0.7:
            drone.lcut = max(drone.lcut - 1, 1)

    # ------------------------------------------------------------------ #
    # Background Telemetry Tick                                           #
    # ------------------------------------------------------------------ #
    def _tick(self, interval: float = 2.0):
        """
        Lightweight background loop that evolves node telemetry.
        Battery drains slowly; CPU fluctuates; signal drifts (unless jammed).
        Kept intentionally cheap so a laptop CPU is never saturated.
        """
        while self._running:
            with self._lock:
                for drone in self.drones.values():
                    if not drone.is_active:
                        continue
                    # Battery drain  [0.02–0.08 % per tick]
                    drone.battery_level = max(
                        0.0, drone.battery_level - random.uniform(0.02, 0.08)
                    )
                    # Mark dead if battery depleted
                    if drone.battery_level < 1.0:
                        drone.is_active = False
                        continue
                    # CPU fluctuation
                    drone.cpu_load = float(
                        np.clip(drone.cpu_load + random.gauss(0, 2), 0, 100)
                    )
                    # Signal drift (only when not jammed)
                    if not self.jamming_active:
                        drone.signal_quality = float(
                            np.clip(
                                drone.signal_quality + random.gauss(0, 0.02), 0.1, 1.0
                            )
                        )
                    # Update split layer
                    self.update_lcut(drone.node_id)

            time.sleep(interval)

    def start(self, tick_interval: float = 2.0):
        """Start background simulation tick."""
        if self._running:
            return
        self._running = True
        self._tick_thread = threading.Thread(
            target=self._tick, args=(tick_interval,), daemon=True
        )
        self._tick_thread.start()
        logger.info("SwarmManager background tick started (%.1fs interval).", tick_interval)

    def stop(self):
        """Stop background tick and disconnect all Azure clients."""
        self._running = False
        for drone in self.drones.values():
            drone.disconnect_azure()
        logger.info("SwarmManager stopped.")

    # ------------------------------------------------------------------ #
    # Snapshot helpers for UI                                             #
    # ------------------------------------------------------------------ #
    def node_dataframe_rows(self) -> List[dict]:
        """Returns a list of dicts suitable for pd.DataFrame construction."""
        rows = []
        with self._lock:
            for nid, drone in self.drones.items():
                rows.append({
                    "Node":    nid,
                    "Battery": round(drone.battery_level, 1),
                    "CPU":     round(drone.cpu_load, 1),
                    "Signal":  round(drone.signal_quality, 3),
                    "L_cut":   drone.lcut,
                    "Active":  drone.is_active,
                    "Task":    drone.task_assigned,
                })
        return rows

    def node_positions(self) -> Dict[int, Tuple[float, float]]:
        """Compute 2-D spring layout positions for rendering."""
        return nx.spring_layout(self.graph, seed=SEED, k=0.3)


# --------------------------------------------------------------------------- #
# Quick self-test                                                              #
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    mgr = SwarmManager()
    mgr.start(tick_interval=1.0)

    print("\n=== Graph Metrics ===")
    for k, v in mgr.graph_metrics.items():
        print(f"  {k:25s}: {v}")

    print("\n=== Lyapunov V_top ===")
    print(f"  V_top = {mgr.lyapunov_vtop():.6f}")

    print("\n=== Assigning task to nodes 0-4 ===")
    mgr.assign_task([0, 1, 2, 3, 4])
    mgr.send_telemetry_burst()

    print("\n=== Simulating jamming ===")
    mgr.simulate_jamming(True)
    print(f"  Node 10 signal after jamming: {mgr.drones[10].signal_quality:.3f}")

    time.sleep(3)
    mgr.stop()
    print("\nDone.")
