"""
app.py
======
ResiliNet — Streamlit Mission Dashboard
Dark-themed military/tech UI for monitoring the 100-node UAV swarm.

Run with:
    streamlit run app.py

Dependencies (install once):
    pip install streamlit networkx numpy pandas plotly
    pip install azure-iot-device          # optional — for live Azure telemetry
"""

import time
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sac_clf_brain import SACCLFAgent, ACTION_DIM, BATTERY_MIN
# Local module
from swarm_network import SwarmManager, NUM_NODES, C_TARGET, L_TARGET
import random
import torch
# --------------------------------------------------------------------------- #
# Page config — must be FIRST Streamlit call                                  #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="ResiliNet | Mission Dashboard",
    page_icon="🛸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Global CSS — dark military palette                                          #
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    /* ── Background & base text ── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0a0e14;
        color: #c9d1d9;
        font-family: 'Courier New', monospace;
    }
    [data-testid="stSidebar"] {
        background-color: #0d1117;
        border-right: 1px solid #21262d;
    }

    /* ── Metric cards ── */
    [data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
    }
    [data-testid="stMetricValue"]  { color: #58a6ff; font-size: 1.5rem; }
    [data-testid="stMetricLabel"]  { color: #8b949e; font-size: 0.75rem; }
    [data-testid="stMetricDelta"]  { font-size: 0.8rem; }

    /* ── Section headings ── */
    h1 { color: #58a6ff !important; letter-spacing: 2px; }
    h2, h3 { color: #79c0ff !important; }

    /* ── Buttons ── */
    .stButton > button {
        background: #21262d;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 6px;
        font-family: 'Courier New', monospace;
    }
    .stButton > button:hover {
        background: #388bfd;
        color: #ffffff;
        border-color: #388bfd;
    }

    /* ── Toggle (checkbox) ── */
    .stCheckbox label { color: #f85149 !important; font-weight: bold; }

    /* ── Divider ── */
    hr { border-color: #21262d; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Session state — initialise SwarmManager once per session                   #
# --------------------------------------------------------------------------- #
@st.cache_resource
def get_swarm() -> SwarmManager:
    """Singleton SwarmManager — cached across Streamlit reruns."""
    mgr = SwarmManager()
    mgr.start(tick_interval=2.0)
    return mgr


swarm = get_swarm()
@st.cache_resource

def get_agent() -> SACCLFAgent:
    return SACCLFAgent()
agent = get_agent()
# --------------------------------------------------------------------------- #
# Sidebar — controls                                                          #
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## ⚙️ MISSION CONTROLS")
    st.markdown("---")

    # Jamming toggle
    jam_enabled = st.checkbox(
        "🔴  SIMULATE NETWORK JAMMING",
        value=swarm.jamming_active,
        help="Drops signal quality of ALL nodes below 0.2, triggering "
             "adaptive Lyapunov constraint tightening (η(t) ↑).",
    )
    if jam_enabled != swarm.jamming_active:
        swarm.simulate_jamming(jam_enabled)

    st.markdown("---")

    # Task assignment
    st.markdown("### 📡 Assign Active Task")
    task_nodes = st.multiselect(
        "Select drone node IDs",
        options=list(range(NUM_NODES)),
        default=[0, 1, 2],
        help="Only task-assigned nodes open an Azure MQTT connection.",
    )
    if st.button("▶  ASSIGN & CONNECT"):
        swarm.release_task(list(range(NUM_NODES)))   # clear old assignments
        connected = swarm.assign_task(task_nodes)
        st.success(f"Nodes connected: {connected or task_nodes}")

    st.markdown("---")

    # Auto-refresh
    refresh_rate = st.slider(
        "Auto-refresh (seconds)", min_value=1, max_value=10, value=3
    )
    auto_refresh = st.checkbox("Enable auto-refresh", value=True)

    st.markdown("---")
    st.markdown(
        "<small style='color:#484f58'>ResiliNet v0.1 · IIT (BHU) Varanasi<br>"
        "Hackathon: AI for India — Track 2</small>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------- #
# Header                                                                      #
# --------------------------------------------------------------------------- #
st.markdown(
    "<h1 style='text-align:center;letter-spacing:4px'>🛸 RESILINET MISSION DASHBOARD</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;color:#8b949e;margin-top:-12px'>"
    "Hierarchical Small-World SplitFed · 100-Node UAV Swarm · SAC-CLF Controller"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# --------------------------------------------------------------------------- #
# Refresh trigger                                                              #
# --------------------------------------------------------------------------- #
# Gather live data
metrics   = swarm.graph_metrics
df_nodes  = pd.DataFrame(swarm.node_dataframe_rows())

# --------------------------------------------------------------------------- #
# Row 1 — Topology KPIs                                                       #
# --------------------------------------------------------------------------- #
st.markdown("### 📊 TOPOLOGY METRICS")
c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Avg Path Length L",
    f"{metrics['avg_path_length']:.3f}",
    delta=f"target {L_TARGET}",
)
c2.metric(
    "Clustering Coeff C",
    f"{metrics['clustering_coeff']:.3f}",
    delta=f"target {C_TARGET}",
)
c3.metric(
    "LCC Coverage",
    f"{metrics['lcc_fraction']*100:.1f}%",
    delta="connected fraction",
)
c4.metric(
    "Lyapunov V_top",
    f"{metrics['lyapunov_vtop']:.5f}",
    delta=f"η(t)={metrics['eta_t']:.3f}",
)
c5.metric(
    "Active Nodes",
    f"{metrics['num_active_nodes']} / {NUM_NODES}",
    delta="⚠ JAMMED" if metrics["jamming_active"] else "✅ NOMINAL",
    delta_color="inverse",
)

st.markdown("---")

# --------------------------------------------------------------------------- #
# Row 2 — Network graph + Node table                                          #
# --------------------------------------------------------------------------- #
col_graph, col_table = st.columns([3, 2])

with col_graph:
    st.markdown("### 🕸️ SWARM TOPOLOGY (Small-World Graph)")

    # Use cached positions (expensive to recompute every tick)
    if "node_pos" not in st.session_state:
        st.session_state["node_pos"] = swarm.node_positions()
    pos = st.session_state["node_pos"]

    # Build Plotly scatter for edges
    edge_x, edge_y = [], []
    for u, v in swarm.graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        mode="lines",
        line=dict(color="#21262d", width=0.6),
        hoverinfo="none",
    )

    # Node colours: green=active/good, orange=weak-signal, red=dead/jammed
    node_x  = [pos[n][0] for n in swarm.graph.nodes()]
    node_y  = [pos[n][1] for n in swarm.graph.nodes()]
    colors  = []
    sizes   = []
    texts   = []
    for nid in swarm.graph.nodes():
        d = swarm.drones[nid]
        if not d.is_active:
            colors.append("#f85149")   # dead — red
            sizes.append(6)
        elif d.signal_quality < 0.2:
            colors.append("#d29922")   # weak — amber
            sizes.append(7)
        elif d.task_assigned:
            colors.append("#388bfd")   # task-active — blue
            sizes.append(10)
        else:
            colors.append("#3fb950")   # healthy — green
            sizes.append(7)
        texts.append(
            f"Node {nid}<br>"
            f"Battery: {d.battery_level:.1f}%<br>"
            f"CPU: {d.cpu_load:.1f}%<br>"
            f"Signal: {d.signal_quality:.3f}<br>"
            f"L_cut: {d.lcut}"
        )

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers",
        marker=dict(size=sizes, color=colors, line=dict(width=0.5, color="#0a0e14")),
        text=texts,
        hoverinfo="text",
    )

    fig_graph = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            paper_bgcolor="#0a0e14",
            plot_bgcolor="#0a0e14",
            showlegend=False,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=420,
        ),
    )
    st.plotly_chart(fig_graph, use_container_width=True)

    # Legend
    lcols = st.columns(4)
    lcols[0].markdown("🟢 Healthy")
    lcols[1].markdown("🔵 Task-Active")
    lcols[2].markdown("🟡 Weak Signal")
    lcols[3].markdown("🔴 Dead / Jammed")

with col_table:
    st.markdown("### 📋 NODE TELEMETRY")

    # Colour-coded status column
    def status_label(row):
        if not row["Active"]:
            return "💀 DEAD"
        if row["Signal"] < 0.2:
            return "⚠ JAMMED"
        if row["Task"]:
            return "📡 ACTIVE"
        return "✅ OK"

    display_df = df_nodes.copy()
    display_df["Status"] = display_df.apply(status_label, axis=1)
    display_df = display_df[["Node", "Battery", "CPU", "Signal", "L_cut", "Status"]]
    display_df.columns = ["ID", "Bat%", "CPU%", "Signal", "Lcut", "Status"]

    st.dataframe(
        display_df.style
            .background_gradient(subset=["Bat%"], cmap="RdYlGn")
            .background_gradient(subset=["Signal"], cmap="RdYlGn")
            .background_gradient(subset=["CPU%"], cmap="RdYlGn_r"),
        height=400,
        use_container_width=True,
    )

st.markdown("---")

# --------------------------------------------------------------------------- #
# Row 3 — Distribution charts                                                 #
# --------------------------------------------------------------------------- #
st.markdown("### 📈 SWARM HEALTH DISTRIBUTIONS")
ch1, ch2, ch3 = st.columns(3)

def dark_hist(values, title, color, xaxis_title):
    fig = go.Figure(go.Histogram(
        x=values,
        nbinsx=20,
        marker_color=color,
        opacity=0.85,
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(color="#c9d1d9", size=13)),
        paper_bgcolor="#161b22",
        plot_bgcolor="#161b22",
        font=dict(color="#8b949e"),
        margin=dict(l=10, r=10, t=40, b=10),
        height=240,
        xaxis_title=xaxis_title,
        yaxis_title="Count",
        bargap=0.05,
    )
    return fig

with ch1:
    st.plotly_chart(
        dark_hist(df_nodes["Battery"].tolist(), "Battery Level", "#3fb950", "Battery (%)"),
        use_container_width=True,
    )
with ch2:
    st.plotly_chart(
        dark_hist(df_nodes["CPU"].tolist(), "CPU Load", "#388bfd", "CPU (%)"),
        use_container_width=True,
    )
with ch3:
    st.plotly_chart(
        dark_hist(df_nodes["Signal"].tolist(), "Signal Quality", "#d29922", "Signal (0-1)"),
        use_container_width=True,
    )

st.markdown("---")

# --------------------------------------------------------------------------- #
# Row 4 — Lyapunov stability indicator                                       #
# --------------------------------------------------------------------------- #
st.markdown("### 🔒 LYAPUNOV STABILITY MONITOR")
lc1, lc2 = st.columns([1, 3])

vtop = metrics["lyapunov_vtop"]
eta  = metrics["eta_t"]

with lc1:
    # Gauge chart for V_top
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=vtop,
        title={"text": "V_top (deviation)", "font": {"color": "#c9d1d9"}},
        gauge={
            "axis":  {"range": [0, 0.5], "tickcolor": "#8b949e"},
            "bar":   {"color": "#388bfd"},
            "bgcolor": "#161b22",
            "steps": [
                {"range": [0.00, 0.05], "color": "#0d4429"},
                {"range": [0.05, 0.15], "color": "#5a3e00"},
                {"range": [0.15, 0.50], "color": "#5e1818"},
            ],
            "threshold": {
                "line": {"color": "#f85149", "width": 3},
                "thickness": 0.8,
                "value": 0.15,
            },
        },
        number={"font": {"color": "#58a6ff"}},
    ))
    fig_gauge.update_layout(
        paper_bgcolor="#0a0e14",
        font=dict(color="#c9d1d9"),
        height=240,
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with lc2:
    stability_status = "🟢 STABLE" if vtop < 0.05 else ("🟡 MARGINAL" if vtop < 0.15 else "🔴 UNSTABLE")
    st.markdown(f"**Topology Status:** `{stability_status}`")
    st.markdown(f"- **V_top(e)** = `{vtop:.6f}` &nbsp;&nbsp; *(target → 0)*")
    st.markdown(f"- **η(t)** = `{eta:.4f}` &nbsp;&nbsp; *(adaptive decay rate, Eq. 9)*")
    st.markdown(f"- **Jamming Error δ_net** = `{swarm.delta_net:.4f}`")
    st.markdown(
        "> **Stability condition:** V̇_top ≤ −η(t)·V_top &nbsp; [Eq. 7]  \n"
        "> Higher η(t) forces drones to choose safer, closer neighbours during jamming."
    )

st.markdown("---")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# These are already imported/defined in app.py:
#   from sac_clf_brain import SACCLFAgent, BATTERY_MIN
#   agent = get_agent()   (cached resource)
#   swarm = get_swarm()   (cached resource)

# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — SAC-CLF Brain Panel
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🧠 SAC-CLF ROUTING BRAIN")

brain_col, chart_col = st.columns([1, 2])

with brain_col:
    st.markdown("#### ⚡ Trigger Task Episode")

    # Pick a live drone as the starting node
    live_ids = [
        nid for nid, d in swarm.drones.items()
        if d.is_active and d.battery_level > BATTERY_MIN * 100
    ]
    selected_node = st.selectbox(
        "Source drone node",
        options=live_ids[:20] if live_ids else [0],
        help="Drone whose telemetry feeds the SAC state vector.",
    )
    sim_steps = st.slider("Episode length (steps)", 5, 20, 10)
    jam_factor = st.slider(
        "Latency prediction error δ_net",
        0.0, 1.0, 0.0 if not swarm.jamming_active else 0.6,
        step=0.05,
        help="Simulates jamming-induced network prediction error → raises η(t).",
    )

    if st.button("▶  RUN EPISODE + TRAIN", use_container_width=True):
        # Build state from live drone telemetry
        drone = swarm.drones[selected_node]

        # Find the best neighbouring peer battery
        neighbours = list(swarm.graph.neighbors(selected_node))
        peer_bat = max(
            (swarm.drones[n].battery_level / 100.0 for n in neighbours if swarm.drones[n].is_active),
            default=0.5,
        )

        state = np.array([
            drone.battery_level / 100.0,   # normalise to [0,1]
            drone.signal_quality,
            drone.cpu_load / 100.0,        # normalise to [0,1]
            peer_bat,
        ], dtype=np.float32)

        # Update adaptive η from sidebar jam factor
        agent.update_eta(expected_latency=0.3, actual_latency=0.3 + jam_factor)

        with st.spinner("Running episode + training…"):
            summary = agent.run_task_episode(state, n_steps=sim_steps)

        # Store in session state so chart persists across reruns
        st.session_state["last_episode"] = summary
        st.success(
            f"✅  Done! Total reward: **{summary['total_reward']}** | "
            f"Buffer: {summary['buffer_size']} | η(t): {summary['eta_t']}"
        )

        # ── Live SplitFed Cloud Training Demo ────────────────────────
        import requests as _requests
        import time as _time
        from splitfed_payload import MobileNetV3ClientSide, smash_data

        st.markdown("#### 🚀 Live Cloud Training (SplitFed)")
        terminal = st.empty()
        log_lines = []

        _client_model = MobileNetV3ClientSide(l_cut=2, pretrained=True)

        for epoch in range(1, 11):
            # Generate dummy drone image and smash it
            dummy_img = torch.rand(1, 3, 224, 224)
            _, payload_dict, _ = smash_data(dummy_img, _client_model)

            # Attach a random navigation label (0=FORWARD 1=LEFT 2=RIGHT 3=STOP)
            _label = random.randint(0, 3)
            payload_dict["dummy_label"] = _label
            _label_names = ["FORWARD", "LEFT", "RIGHT", "STOP"]

            # POST to local Flask cloud API
            try:
                resp = _requests.post(
                    "http://localhost:5001/train_demo",
                    json=payload_dict,
                    timeout=10,
                )
                loss_val = resp.json().get("loss", float("nan")) if resp.ok else float("nan")
                status_icon = "✅" if resp.ok else "❌"
            except Exception:
                loss_val = float("nan")
                status_icon = "🔌"   # connection refused — Flask not running

            log_lines.append(
                f"`{status_icon} Epoch {epoch:02d}/10 "
                f"| label={_label_names[_label]:7s} "
                f"| Backprop over P2P network "
                f"| Loss: {loss_val:.4f}`"
            )
            terminal.markdown("\n\n".join(log_lines))
            _time.sleep(0.5)

        log_lines.append("`🏁 Training complete — gradients ready for distillation.`")
        terminal.markdown("\n\n".join(log_lines))

    # ── Current agent stats ─────────────────────────────────────────────
    st.markdown("#### 📊 Agent State")
    total_steps = agent._global_step
    buf_size    = len(agent.buffer)
    st.metric("Training Steps", total_steps)
    st.metric("Replay Buffer", f"{buf_size} / 2000")
    st.metric("Entropy α",     f"{agent.alpha:.4f}")
    st.metric("η(t)",          f"{agent.eta_t:.4f}")

with chart_col:
    st.markdown("#### 📉 Live Training Loss")

    # ── Loss curves ─────────────────────────────────────────────────────
    loss_hist = agent.loss_history

    if loss_hist["step_idx"]:
        df_loss = pd.DataFrame({
            "Step":        loss_hist["step_idx"],
            "Actor Loss":  loss_hist["actor_loss"],
            "Critic Loss": loss_hist["critic_loss"],
            "Alpha Loss":  loss_hist["alpha_loss"],
        })

        fig_loss = go.Figure()
        for col, color in [
            ("Actor Loss",  "#388bfd"),
            ("Critic Loss", "#3fb950"),
            ("Alpha Loss",  "#d29922"),
        ]:
            fig_loss.add_trace(go.Scatter(
                x=df_loss["Step"],
                y=df_loss[col],
                mode="lines",
                name=col,
                line=dict(color=color, width=2),
                hovertemplate=f"<b>{col}</b><br>Step: %{{x}}<br>Loss: %{{y:.4f}}<extra></extra>",
            ))

        fig_loss.update_layout(
            paper_bgcolor="#0a0e14",
            plot_bgcolor="#161b22",
            legend=dict(
                bgcolor="#0d1117", bordercolor="#30363d", borderwidth=1,
                font=dict(color="#c9d1d9"),
            ),
            font=dict(color="#8b949e"),
            xaxis=dict(
                title="Training Step", gridcolor="#21262d",
                zerolinecolor="#21262d", color="#8b949e",
            ),
            yaxis=dict(
                title="Loss", gridcolor="#21262d",
                zerolinecolor="#21262d", color="#8b949e",
            ),
            margin=dict(l=10, r=10, t=10, b=10),
            height=280,
            hovermode="x unified",
        )
        st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.info("Run an episode to populate the training loss chart.")

    # ── Decision trace table ─────────────────────────────────────────────
    st.markdown("#### 🛸 Last Episode Decision Trace")
    episode = st.session_state.get("last_episode")

    if episode:
        df_dec = pd.DataFrame(episode["decisions"])
        df_dec["clf_safe"] = df_dec["clf_safe"].map({True: "✅", False: "🔴"})
        df_dec.rename(columns={
            "step": "Step", "action": "Action", "reward": "Reward",
            "battery": "Bat%", "prob_cloud": "P(Cloud)",
            "prob_peer": "P(Peer)", "prob_local": "P(Local)",
            "clf_safe": "CLF Safe",
        }, inplace=True)

        st.dataframe(
            df_dec.style
                .background_gradient(subset=["Bat%"],   cmap="RdYlGn")
                .background_gradient(subset=["Reward"],  cmap="RdYlGn")
                .background_gradient(subset=["P(Cloud)","P(Peer)","P(Local)"], cmap="Blues"),
            height=250,
            use_container_width=True,
        )

        # ── Action distribution pie ──────────────────────────────────────
        if len(df_dec) > 0:
            action_counts = df_dec["Action"].value_counts()
            fig_pie = go.Figure(go.Pie(
                labels=action_counts.index.tolist(),
                values=action_counts.values.tolist(),
                hole=0.55,
                marker=dict(colors=["#388bfd", "#3fb950", "#d29922"]),
                textfont=dict(color="#c9d1d9"),
            ))
            fig_pie.update_layout(
                paper_bgcolor="#0a0e14",
                font=dict(color="#c9d1d9"),
                legend=dict(bgcolor="#0d1117", font=dict(color="#c9d1d9")),
                margin=dict(l=0, r=0, t=10, b=0),
                height=200,
                title=dict(text="Action Distribution", font=dict(color="#79c0ff", size=13)),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Run an episode above to see the routing decision trace.")

# ─── END OF PASTE BLOCK ─────────────────────────────────────────────────────

# --------------------------------------------------------------------------- #
# Auto-refresh                                                                #
# --------------------------------------------------------------------------- #
if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()
