# 🛸 ResiliNet: Hierarchical Small-World SplitFed Swarm Intelligence

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-RL%20%26%20Vision-ee4c2c.svg)](https://pytorch.org/)
[![Azure](https://img.shields.io/badge/Microsoft-Azure_ML_%26_IoT-0089D6.svg)](https://azure.microsoft.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)

**Built for the Microsoft AI Unlocked Hackathon (AI for India)**

ResiliNet is an edge-to-cloud computing framework designed for massive drone swarms operating in hostile, jammed, or disaster-stricken environments. It solves the two fatal bottlenecks of drone surveillance—battery depletion and network degradation—using a novel combination of **Reinforcement Learning**, **Control Theory**, and **Split Federated Learning**.

---

## 🧠 Core Innovations

### 1. SAC-CLF Routing Brain
Centralized systems fail when the network drops. We decentralized the routing logic using a **Soft Actor-Critic (SAC)** agent deployed on each node. To ensure the drones never drain their batteries mid-flight, we implemented a custom **Control Lyapunov Function (CLF)** projection layer in PyTorch. This mathematically guarantees that routing probabilities strictly adhere to safe battery thresholds (≥15%).

### 2. SplitFed Learning & Bandwidth Hacking
Sending 4K video feeds over jammed networks is impossible. We use **Split Federated Learning** to slice a pre-trained `MobileNet-V3-Small` vision model. The drone computes the first two feature extraction layers locally (`L_cut=2`), compressing the intermediate tensor using zlib and base64 encoding. 
* **Result:** Payload size is reduced to under 256 KB, allowing seamless transmission via lightweight Azure IoT MQTT messages.

### 3. Adaptive Small-World Topology
The swarm of 100 micro-drones is modeled as a Watts-Strogatz small-world graph. When network jamming occurs, the topology dynamically tightens its Lyapunov decay rate ($\eta(t)$), forcing the swarm to favor local peer-to-peer (P2P) offloading rather than fighting for long-range cloud connectivity.

---

## ⚙️ The Tech Stack

* **Edge AI:** PyTorch (MobileNet-V3, SAC-CLF custom layers)
* **Swarm Simulation:** NetworkX, NumPy, Streamlit
* **Cloud Infrastructure (Microsoft Azure):**
  * **Azure IoT Hub:** Handles high-throughput, lightweight MQTT D2C telemetry.
  * **Azure Functions:** Serverless event bridge for payload routing.
  * **Azure Machine Learning:** Managed Online Endpoint for heavy server-side PyTorch inference.

---

## 🚀 How to Run Locally

### 1. Install Dependencies
```bash
git clone [https://github.com/yourusername/ResiliNet.git](https://github.com/yourusername/ResiliNet.git)
cd ResiliNet
pip install -r requirements.txt