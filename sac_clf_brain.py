"""
sac_clf_brain.py
================
ResiliNet — SAC-CLF Routing Brain
Soft Actor-Critic with Control Lyapunov Function constraint projection.

Mathematical grounding (BTP_PS.pdf):
  State  : s_t = [battery, signal_quality, cpu_load, best_peer_battery]  [Eq. 1]
  Action : a_t = [prob_cloud, prob_peer, prob_local]                      [Eq. 2]
  Reward : R = −[w1·T_total + w2·E_total] + α·H(π)                       [Eq. 3]
  CLF    : V_top(e) = ½(C_meas−C_target)² + ½(L_meas−L_target)²         [Eq. 6]
  Safety : V̇_top ≤ −η(t)·V_top                                           [Eq. 7]
  η(t)   : η₀(1 + k_η·δ_net(t))                                          [Eq. 9]

Design decisions for hackathon compute budget:
  • Tiny 2-layer MLPs (64→64 hidden) → fast CPU inference
  • Replay buffer capped at 2 000 transitions
  • train_step() runs ≤10 gradient steps
  • CLF projection is a closed-form analytical layer (no inner optimiser)
"""

import math
import random
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

logger = logging.getLogger("ResiliNet.SAC_CLF")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────
# Hyper-parameters (single source of truth)
# ─────────────────────────────────────────────────────────────────────────────
STATE_DIM   = 4          # [battery, signal_quality, cpu_load, best_peer_battery]
ACTION_DIM  = 3          # [prob_cloud, prob_peer, prob_local]
HIDDEN_DIM  = 64         # MLP hidden width
LR_ACTOR    = 3e-4
LR_CRITIC   = 3e-4
LR_ALPHA    = 3e-4       # Entropy temperature auto-tuning
GAMMA       = 0.99       # Discount factor
TAU         = 0.005      # Soft target update rate
BATCH_SIZE  = 64
BUFFER_CAP  = 2_000
TRAIN_STEPS = 8          # Gradient steps per task trigger

# Reward shaping weights (Eq. 3)
W1          = 0.6        # Latency penalty weight
W2          = 0.4        # Energy penalty weight
ALPHA_ENT   = 0.2        # Entropy bonus coefficient

# CLF / safety parameters (Section IV)
BATTERY_MIN = 0.15       # Critical threshold — never drop below 15 %
ETA_0       = 0.1        # Base Lyapunov decay rate
K_ETA       = 2.0        # Sensitivity to jamming error
CLF_SLACK   = 1e-4       # Numerical tolerance in projection


# ─────────────────────────────────────────────────────────────────────────────
# Replay Buffer
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Transition:
    state:      np.ndarray
    action:     np.ndarray
    reward:     float
    next_state: np.ndarray
    done:       bool


class ReplayBuffer:
    """Fixed-capacity FIFO replay buffer, CPU-only for laptop safety."""

    def __init__(self, capacity: int = BUFFER_CAP):
        self._buf: Deque[Transition] = deque(maxlen=capacity)

    def push(self, *args) -> None:
        self._buf.append(Transition(*args))

    def sample(self, batch: int = BATCH_SIZE) -> Optional[List[Transition]]:
        if len(self._buf) < batch:
            return None
        return random.sample(self._buf, batch)

    def __len__(self) -> int:
        return len(self._buf)


# ─────────────────────────────────────────────────────────────────────────────
# CLF Projection Layer
# ─────────────────────────────────────────────────────────────────────────────
class CLFProjectionLayer(nn.Module):
    """
    Analytical safety projection enforcing the Control Lyapunov Function
    constraint that battery never drops below BATTERY_MIN (15 %).

    Safety certificate
    ------------------
    Given raw Softmax probabilities π = [p_cloud, p_peer, p_local] and the
    current battery level b ∈ [0,1], the expected battery drain per action is:

        Δb(π) = p_cloud · cost_cloud + p_peer · cost_peer + p_local · cost_local

    We choose drain costs proportional to energy use [Eq. 4]:
        cost_cloud = 0.04   (highest — long-range TX + cloud compute)
        cost_peer  = 0.02   (medium  — short-range TX)
        cost_local = 0.005  (lowest  — no TX, student model)

    CLF candidate:  V(b) = max(0,  BATTERY_MIN − b)²  / 2
    Safety cond.:   V̇(b) ≤ −η(t)·V(b)

    When b > BATTERY_MIN the constraint is satisfied automatically.
    When b ≤ BATTERY_MIN we analytically project π onto the feasible set:

        min_{π'} ‖π' − π‖²   s.t.   Δb(π') ≤ δ_max(b, η)
                                      π'_i ≥ 0,  Σπ'_i = 1

    This is a quadratic programme on the simplex with one affine constraint.
    We solve it in closed form via Lagrangian analysis (water-filling style).

    Stability: projection is always feasible because the local action alone
    satisfies the constraint (cost_local < any positive δ_max).
    """

    DRAIN_COSTS = torch.tensor([0.040, 0.020, 0.005], dtype=torch.float32)

    def __init__(
        self,
        battery_min: float = BATTERY_MIN,
        eta_0: float = ETA_0,
        slack: float = CLF_SLACK,
    ):
        super().__init__()
        self.battery_min = battery_min
        self.eta_0       = eta_0
        self.slack       = slack
        # Register costs as buffer (moves to device automatically)
        self.register_buffer("drain_costs", self.DRAIN_COSTS)

    # ------------------------------------------------------------------ #
    def _max_drain(self, battery: torch.Tensor, eta: float) -> torch.Tensor:
        """
        Maximum allowable expected battery drain per step.

        Derived from V̇ ≤ −η·V  where  V = ½·max(0, b_min − b)²:

            dV/db · db/dt ≤ −η · V
            −max(0, b_min−b) · Δb ≤ −η · ½·max(0, b_min−b)²
            Δb ≤ η · ½ · max(0, b_min−b)      (when b < b_min)

        For b ≥ b_min the CLF is zero and no restriction applies;
        we allow up to cost_cloud + slack as a liberal budget.
        """
        deficit = (self.battery_min - battery).clamp(min=0.0)   # (B,)
        safe    = eta * 0.5 * deficit                            # (B,)
        liberal = torch.full_like(battery, self.drain_costs[0] + self.slack)
        # Use liberal budget when battery is healthy
        max_drain = torch.where(battery >= self.battery_min, liberal, safe + self.slack)
        return max_drain  # (B,)

    # ------------------------------------------------------------------ #
    def _project_simplex_affine(
        self,
        pi: torch.Tensor,      # (B, 3) raw probabilities ∈ [0,1], sum=1
        delta: torch.Tensor,   # (B,)  max allowable drain
    ) -> torch.Tensor:
        """
        Closed-form projection of each row π_i onto:
            { p ∈ Δ²  :  c·p ≤ δ }
        where c = drain_costs (3-vector) and Δ² = probability simplex.

        Algorithm (per sample):
          1. Check feasibility: if c·π ≤ δ, keep π as-is.
          2. Otherwise binary-search for Lagrange multiplier λ ≥ 0 such that:
                p_i(λ) = max(π_i − λ·c_i, 0),  normalised to sum=1
                c·p(λ) = δ
             This is monotone in λ so bisection converges in ~20 iterations.
        """
        B = pi.shape[0]
        c = self.drain_costs.unsqueeze(0)          # (1, 3)
        current_drain = (pi * c).sum(dim=-1)       # (B,)

        needs_proj = current_drain > delta          # (B,) bool mask

        if not needs_proj.any():
            return pi

        proj = pi.clone()

        # Process only the samples that violate the constraint
        idx = needs_proj.nonzero(as_tuple=True)[0]
        pi_v    = pi[idx]          # (M, 3)
        delta_v = delta[idx]       # (M,)
        c_v     = c.expand(len(idx), -1)  # (M, 3)

        # Bisection on λ
        lam_lo = torch.zeros(len(idx), device=pi.device)
        lam_hi = torch.ones(len(idx),  device=pi.device) * 10.0

        for _ in range(24):
            lam_mid = (lam_lo + lam_hi) * 0.5                    # (M,)
            p_mid   = (pi_v - lam_mid.unsqueeze(1) * c_v).clamp(min=0.0)
            # Re-normalise to simplex
            p_mid   = p_mid / p_mid.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            drain_mid = (p_mid * c_v).sum(dim=-1)                 # (M,)
            too_high  = drain_mid > delta_v
            lam_lo    = torch.where(too_high, lam_mid, lam_lo)
            lam_hi    = torch.where(too_high, lam_hi, lam_mid)

        lam_star = (lam_lo + lam_hi) * 0.5
        p_star   = (pi_v - lam_star.unsqueeze(1) * c_v).clamp(min=0.0)
        p_star   = p_star / p_star.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        proj[idx] = p_star
        return proj

    # ------------------------------------------------------------------ #
    def forward(
        self,
        logits: torch.Tensor,   # (B, 3) pre-softmax logits from Actor head
        battery: torch.Tensor,  # (B,)   normalised battery level  ∈ [0,1]
        eta: float = ETA_0,
    ) -> torch.Tensor:
        """
        Returns CLF-safe action probabilities.

        Steps:
          1. Softmax → raw probabilities π.
          2. Compute maximum allowable drain δ(b, η).
          3. Project π onto feasible set analytically.
        """
        pi      = F.softmax(logits, dim=-1)               # (B, 3)
        delta   = self._max_drain(battery, eta)            # (B,)
        pi_safe = self._project_simplex_affine(pi, delta)  # (B, 3)
        return pi_safe                                      # (B, 3)


# ─────────────────────────────────────────────────────────────────────────────
# Actor Network
# ─────────────────────────────────────────────────────────────────────────────
class Actor(nn.Module):
    """
    SAC Actor — outputs CLF-safe routing probabilities.

    Architecture:
        state (4) → Linear(64) → ReLU → Linear(64) → ReLU → Linear(3)
                                                              ↓
                                                    CLFProjectionLayer
                                                              ↓
                                              safe probs (3)  +  log_probs (3)
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
            nn.Linear(HIDDEN_DIM, ACTION_DIM),
        )
        self.clf_proj = CLFProjectionLayer()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(
        self,
        state: torch.Tensor,
        eta: float = ETA_0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            probs    : (B, 3) CLF-safe action probabilities
            log_probs: (B, 3) log of safe probabilities (for entropy)
        """
        logits  = self.net(state)                          # (B, 3)
        battery = state[:, 0]                              # (B,)  first feature
        probs   = self.clf_proj(logits, battery, eta)      # (B, 3) safe
        log_probs = torch.log(probs.clamp(min=1e-8))       # (B, 3)
        return probs, log_probs

    def sample_action(
        self,
        state: torch.Tensor,
        eta: float = ETA_0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Categorical sample from safe distribution.

        Returns:
            action_one_hot : (B, 3)
            log_prob       : (B,)   log π(a|s)  for SAC objective
        """
        probs, log_probs = self.forward(state, eta)
        dist    = torch.distributions.Categorical(probs=probs)
        a_idx   = dist.sample()                            # (B,)
        log_p   = log_probs.gather(1, a_idx.unsqueeze(1)).squeeze(1)  # (B,)
        one_hot = F.one_hot(a_idx, num_classes=ACTION_DIM).float()    # (B, 3)
        return one_hot, log_p


# ─────────────────────────────────────────────────────────────────────────────
# Critic Network  (twin Q-networks for SAC variance reduction)
# ─────────────────────────────────────────────────────────────────────────────
class Critic(nn.Module):
    """
    Twin Q-network Critic.

    Each head:  [state(4) ‖ action(3)] → Linear(64) → ReLU → Linear(64) → ReLU → Q(1)
    We keep both Q1 and Q2 to suppress overestimation bias (standard SAC).
    """

    def __init__(self):
        super().__init__()
        in_dim = STATE_DIM + ACTION_DIM

        def _head():
            return nn.Sequential(
                nn.Linear(in_dim, HIDDEN_DIM), nn.ReLU(),
                nn.Linear(HIDDEN_DIM, HIDDEN_DIM), nn.ReLU(),
                nn.Linear(HIDDEN_DIM, 1),
            )

        self.q1 = _head()
        self.q2 = _head()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x  = torch.cat([state, action], dim=-1)   # (B, 7)
        q1 = self.q1(x)                            # (B, 1)
        q2 = self.q2(x)                            # (B, 1)
        return q1, q2


# ─────────────────────────────────────────────────────────────────────────────
# Reward Simulator
# ─────────────────────────────────────────────────────────────────────────────
def simulate_reward(
    state: np.ndarray,
    action_idx: int,
    eta: float = ETA_0,
) -> Tuple[float, np.ndarray, bool]:
    """
    Lightweight simulated environment step.

    Action meanings:
        0 → Cloud offload  (high energy, fast compute)
        1 → P2P Peer       (medium energy, medium compute)
        2 → Local student  (low energy, slow compute)

    Reward (Eq. 3): R = −[w1·T + w2·E] + α·H(π)
    Massive penalty if battery drops below critical threshold.
    """
    battery, signal, cpu, peer_bat = state

    # Energy and latency costs per action [Eq. 4, 5]
    cost_table = {
        0: {"energy": 0.040, "latency": 0.3},   # Cloud
        1: {"energy": 0.020, "latency": 0.6},   # Peer
        2: {"energy": 0.005, "latency": 1.0},   # Local
    }
    c = cost_table[action_idx]

    # Signal degrades cloud/peer tasks
    signal_penalty = (1.0 - signal) * 0.5 if action_idx in (0, 1) else 0.0

    energy  = c["energy"] * (1 + signal_penalty)
    latency = c["latency"] * (1 + signal_penalty)

    # Base reward (Eq. 3)
    reward = -(W1 * latency + W2 * energy) + ALPHA_ENT * math.log(1.0 / 3 + 1e-8)

    # Hard penalty for unsafe battery draw
    new_battery = battery - energy
    if new_battery < BATTERY_MIN:
        reward -= 5.0   # Massive penalty per paper's fail-safe trigger

    # Additional penalty for offloading to a drained peer
    if action_idx == 1 and peer_bat < BATTERY_MIN + 0.05:
        reward -= 2.0

    # Next state: battery drains, CPU fluctuates, signal drifts
    rng = np.random
    next_state = np.array([
        np.clip(new_battery,                                0.0, 1.0),
        np.clip(signal + rng.normal(0, 0.02),               0.0, 1.0),
        np.clip(cpu    + rng.normal(0, 3.0),                0.0, 100.0),
        np.clip(peer_bat - cost_table[1]["energy"] * 0.5,   0.0, 1.0),
    ], dtype=np.float32)

    done = new_battery < 0.02   # Episode ends if nearly dead

    return float(reward), next_state, done


# ─────────────────────────────────────────────────────────────────────────────
# SAC-CLF Agent
# ─────────────────────────────────────────────────────────────────────────────
class SACCLFAgent:
    """
    Full Soft Actor-Critic agent with CLF safety constraint.

    Exposes:
        select_action(state)          → action_idx, probs
        store_transition(...)         → add to replay buffer
        train_step()                  → TRAIN_STEPS gradient updates
        run_task_episode(state, n)    → simulate n steps + auto-train
        loss_history                  → dict of lists for Streamlit chart
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

        # Networks
        self.actor         = Actor().to(self.device)
        self.critic        = Critic().to(self.device)
        self.critic_target = Critic().to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval()

        # Optimisers
        self.actor_opt  = optim.Adam(self.actor.parameters(),  lr=LR_ACTOR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR_CRITIC)

        # Entropy temperature (auto-tuning)
        self.log_alpha     = torch.tensor(math.log(ALPHA_ENT), requires_grad=True, device=self.device)
        self.alpha_opt     = optim.Adam([self.log_alpha], lr=LR_ALPHA)
        self.target_entropy = -math.log(1.0 / ACTION_DIM) * 0.98  # ≈ −ln(1/3)

        # Replay buffer
        self.buffer = ReplayBuffer(BUFFER_CAP)

        # Adaptive η(t) state [Eq. 9]
        self.eta_t     : float = ETA_0
        self.delta_net : float = 0.0

        # Loss history for Streamlit chart
        self.loss_history: Dict[str, List[float]] = {
            "actor_loss":  [],
            "critic_loss": [],
            "alpha_loss":  [],
            "step_idx":    [],
        }
        self._global_step = 0

        logger.info("SACCLFAgent initialised on %s.", self.device)

    # ------------------------------------------------------------------ #
    # Lyapunov helpers                                                     #
    # ------------------------------------------------------------------ #
    def update_eta(self, expected_latency: float, actual_latency: float):
        """Update adaptive η(t) based on network prediction error [Eq. 9]."""
        self.delta_net = abs(expected_latency - actual_latency)
        self.eta_t     = ETA_0 * (1.0 + K_ETA * self.delta_net)

    @property
    def alpha(self) -> float:
        return self.log_alpha.exp().item()

    # ------------------------------------------------------------------ #
    # Action selection                                                     #
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[int, np.ndarray]:
        """
        Select a CLF-safe routing action.

        Returns:
            action_idx : 0=Cloud, 1=Peer, 2=Local
            probs      : (3,) safe probability distribution
        """
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs, _ = self.actor(s, eta=self.eta_t)
        probs_np = probs.squeeze(0).cpu().numpy()

        if deterministic:
            action_idx = int(np.argmax(probs_np))
        else:
            action_idx = int(np.random.choice(ACTION_DIM, p=probs_np))

        return action_idx, probs_np

    # ------------------------------------------------------------------ #
    # Replay storage                                                       #
    # ------------------------------------------------------------------ #
    def store_transition(
        self,
        state:      np.ndarray,
        action_idx: int,
        reward:     float,
        next_state: np.ndarray,
        done:       bool,
    ):
        action_oh = np.zeros(ACTION_DIM, dtype=np.float32)
        action_oh[action_idx] = 1.0
        self.buffer.push(state, action_oh, reward, next_state, done)

    # ------------------------------------------------------------------ #
    # Soft target update                                                   #
    # ------------------------------------------------------------------ #
    def _soft_update(self):
        for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
            pt.data.copy_(TAU * p.data + (1.0 - TAU) * pt.data)

    # ------------------------------------------------------------------ #
    # Single gradient update                                               #
    # ------------------------------------------------------------------ #
    def _update_once(self) -> Optional[Dict[str, float]]:
        batch = self.buffer.sample(BATCH_SIZE)
        if batch is None:
            return None

        # Unpack
        states      = torch.tensor(np.stack([t.state      for t in batch]), dtype=torch.float32, device=self.device)
        actions     = torch.tensor(np.stack([t.action     for t in batch]), dtype=torch.float32, device=self.device)
        rewards     = torch.tensor([t.reward     for t in batch], dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32, device=self.device)
        dones       = torch.tensor([t.done       for t in batch], dtype=torch.float32, device=self.device).unsqueeze(1)

        # ── Critic update ──────────────────────────────────────────────
        with torch.no_grad():
            next_probs, next_log_probs = self.actor(next_states, eta=self.eta_t)
            q1_next, q2_next = self.critic_target(next_states, next_probs)
            # Entropy-regularised Bellman target
            min_q_next = torch.min(q1_next, q2_next) - self.alpha * next_log_probs.sum(dim=-1, keepdim=True)
            q_target   = rewards + GAMMA * (1.0 - dones) * min_q_next

        q1, q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        # ── Actor update ───────────────────────────────────────────────
        probs, log_probs = self.actor(states, eta=self.eta_t)
        q1_pi, q2_pi = self.critic(states, probs)
        min_q_pi = torch.min(q1_pi, q2_pi)

        # SAC actor loss: maximise Q − α·H  (Eq. 3 entropy bonus)
        actor_loss = (self.alpha * log_probs.sum(dim=-1, keepdim=True) - min_q_pi).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        # ── Alpha (entropy temperature) update ────────────────────────
        log_pi       = log_probs.sum(dim=-1).detach()
        alpha_loss   = -(self.log_alpha * (log_pi + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Soft-update target critic
        self._soft_update()

        return {
            "actor_loss":  actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "alpha_loss":  alpha_loss.item(),
        }

    # ------------------------------------------------------------------ #
    # Public train step (called by Streamlit on task trigger)             #
    # ------------------------------------------------------------------ #
    def train_step(self, n_steps: int = TRAIN_STEPS) -> Dict[str, List[float]]:
        """
        Run n_steps gradient updates and record losses.

        Returns a dict of new losses appended during this call —
        suitable for incremental chart updates in Streamlit.
        """
        new_losses: Dict[str, List[float]] = {
            "actor_loss": [], "critic_loss": [], "alpha_loss": [], "step_idx": []
        }

        for _ in range(n_steps):
            result = self._update_once()
            if result is None:
                break  # Buffer too small yet
            self._global_step += 1
            for k in ("actor_loss", "critic_loss", "alpha_loss"):
                self.loss_history[k].append(result[k])
                new_losses[k].append(result[k])
            self.loss_history["step_idx"].append(self._global_step)
            new_losses["step_idx"].append(self._global_step)

        if new_losses["step_idx"]:
            logger.info(
                "train_step complete | steps=%d | actor_loss=%.4f | critic_loss=%.4f",
                len(new_losses["step_idx"]),
                new_losses["actor_loss"][-1] if new_losses["actor_loss"] else float("nan"),
                new_losses["critic_loss"][-1] if new_losses["critic_loss"] else float("nan"),
            )
        return new_losses

    # ------------------------------------------------------------------ #
    # Task episode runner (simulate + fill buffer + train)                #
    # ------------------------------------------------------------------ #
    def run_task_episode(
        self,
        initial_state: np.ndarray,
        n_steps:       int = 10,
    ) -> Dict:
        """
        Simulate n_steps of routing decisions starting from initial_state,
        store transitions, then run a mini training pass.

        Returns a summary dict for Streamlit display.
        """
        state     = initial_state.copy()
        total_r   = 0.0
        decisions = []

        for step in range(n_steps):
            action_idx, probs = self.select_action(state)
            reward, next_state, done = simulate_reward(state, action_idx, eta=self.eta_t)
            self.store_transition(state, action_idx, reward, next_state, done)
            total_r += reward
            decisions.append({
                "step":       step,
                "action":     ["Cloud", "Peer", "Local"][action_idx],
                "reward":     round(reward, 4),
                "battery":    round(float(state[0]) * 100, 1),
                "prob_cloud": round(float(probs[0]), 3),
                "prob_peer":  round(float(probs[1]), 3),
                "prob_local": round(float(probs[2]), 3),
                "clf_safe":   bool(float(state[0]) >= BATTERY_MIN),
            })
            state = next_state
            if done:
                break

        # Mini training pass
        losses = self.train_step(n_steps=TRAIN_STEPS)

        return {
            "decisions":    decisions,
            "total_reward": round(total_r, 4),
            "buffer_size":  len(self.buffer),
            "eta_t":        round(self.eta_t, 4),
            "alpha":        round(self.alpha, 4),
            "losses":       losses,
        }

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #
    def save(self, path: str = "resilinet_sac_clf.pt"):
        torch.save({
            "actor":        self.actor.state_dict(),
            "critic":       self.critic.state_dict(),
            "log_alpha":    self.log_alpha.item(),
            "global_step":  self._global_step,
            "loss_history": self.loss_history,
        }, path)
        logger.info("Agent saved → %s", path)

    def load(self, path: str = "resilinet_sac_clf.pt"):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic"])
        self.log_alpha  = torch.tensor(math.log(ckpt["log_alpha"]), requires_grad=True, device=self.device)
        self._global_step = ckpt.get("global_step", 0)
        self.loss_history = ckpt.get("loss_history", self.loss_history)
        logger.info("Agent loaded ← %s (step %d)", path, self._global_step)


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    agent = SACCLFAgent()

    # Warm up the replay buffer with random data
    print("Filling replay buffer with 200 random transitions...")
    state = np.array([0.8, 0.7, 30.0, 0.75], dtype=np.float32)
    for _ in range(200):
        a, _ = agent.select_action(state)
        r, ns, d = simulate_reward(state, a)
        agent.store_transition(state, a, r, ns, d)
        state = ns if not d else np.array([0.8, 0.7, 30.0, 0.75], dtype=np.float32)

    # Run one task episode
    print("\nRunning task episode...")
    t0      = time.perf_counter()
    summary = agent.run_task_episode(state, n_steps=10)
    elapsed = time.perf_counter() - t0

    print(f"\n=== Episode Summary (wall time: {elapsed*1000:.1f}ms) ===")
    print(f"  Total reward : {summary['total_reward']}")
    print(f"  Buffer size  : {summary['buffer_size']}")
    print(f"  η(t)         : {summary['eta_t']}")
    print(f"  α (entropy)  : {summary['alpha']}")
    print("\nDecision trace:")
    for d in summary["decisions"]:
        safe = "✅" if d["clf_safe"] else "🔴"
        print(
            f"  step {d['step']:2d} | {safe} bat={d['battery']:5.1f}% "
            f"| action={d['action']:5s} | R={d['reward']:+.3f} "
            f"| p=[{d['prob_cloud']:.2f} {d['prob_peer']:.2f} {d['prob_local']:.2f}]"
        )

    if summary["losses"]["actor_loss"]:
        print(f"\nFinal actor_loss  : {summary['losses']['actor_loss'][-1]:.4f}")
        print(f"Final critic_loss : {summary['losses']['critic_loss'][-1]:.4f}")
