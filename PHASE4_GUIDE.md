# ResiliNet — Phase 4: Azure Cloud Backend
## Execution Guide

### Prerequisites (run once)
```bash
# 1. Azure CLI
brew install azure-cli          # macOS
# OR: https://learn.microsoft.com/en-us/cli/azure/install-azure-cli

# 2. Azure ML extension
az extension add --name ml

# 3. Azure Functions Core Tools
npm install -g azure-functions-core-tools@4 --unsafe-perm true

# 4. Python packages
pip install azure-ai-ml azure-identity azure-iot-hub azure-eventhub requests

# 5. Login
az login
az account set --subscription "YOUR_SUBSCRIPTION_ID"
```

---

### Step 1 — Provision Infrastructure (~5 min)
```bash
# Edit SUBSCRIPTION_ID in setup_azure.sh first, then:
chmod +x setup_azure.sh
./setup_azure.sh

# Load all connection strings into your shell
source .env.resilinet
echo "IoT Hub: $AZURE_IOTHUB_NAME"
```

---

### Step 2 — Deploy the AML Endpoint (~12 min for Docker build)
```bash
python deploy_endpoint.py

# When complete, update your .env.resilinet with the printed values:
#   export AML_ENDPOINT_URL="https://resilinet-splitfed-ep.eastus.inference.ml.azure.com/score"
#   export AML_ENDPOINT_KEY="your-primary-key"

source .env.resilinet
```

---

### Step 3 — Deploy the Azure Function Bridge (~3 min)
```bash
cd azure_function_bridge

# Update Function App with real AML endpoint values
az functionapp config appsettings set \
  --name resilinet-bridge \
  --resource-group resilinet-rg \
  --settings \
    "AML_ENDPOINT_URL=$AML_ENDPOINT_URL" \
    "AML_ENDPOINT_KEY=$AML_ENDPOINT_KEY"

# Deploy the function code
func azure functionapp publish resilinet-bridge --python

cd ..
```

---

### Step 4 — Verify End-to-End (~2 min)
```bash
# 4a. Health check
curl https://resilinet-bridge.azurewebsites.net/api/health

# 4b. Smoke test — send a real smashed tensor directly to AML endpoint
python deploy_endpoint.py --smoke-only

# 4c. Full pipeline test — drone → IoT Hub → Function → AML
python - << 'EOF'
from splitfed_payload import run_splitfed_transmission
import os
run_splitfed_transmission(
    conn_str=os.environ["DRONE_000_CONN_STR"],
    sinr_db=10.0
)
EOF

# 4d. Run the self-test receiver to confirm deserialization
python cloud_receiver.py --mode selftest
```

---

### Cost Estimate (Hackathon Budget)
| Resource            | Tier          | Est. Cost          |
|---------------------|---------------|--------------------|
| IoT Hub             | F1 Free       | $0.00              |
| AML Workspace       | Basic         | $0.00 (compute sep)|
| AML Endpoint        | DS2_v2 x1     | ~$0.10/hr          |
| Azure Function      | Consumption   | ~$0.00 (free tier) |
| Storage (2 accts)   | Standard LRS  | ~$0.05/day         |
| **8hr demo day**    |               | **~$0.85**         |
| **Full $100 budget**|               | **~117 demo hours**|

**Teardown when not demoing:**
```bash
python deploy_endpoint.py --delete    # stops AML billing immediately
# OR tear down everything:
az group delete --name resilinet-rg --yes --no-wait
```

---

### Architecture Diagram
```
[Drone Swarm]                [Azure Cloud]
     │                            │
     │  MQTT D2C                  │
     ├──────────────────► IoT Hub (F1)
     │  smashed tensor            │
     │  (base64+zlib JSON)        │  Event Hub trigger
     │                            ▼
     │                    Azure Function
     │                    (resilinet-bridge)
     │                            │
     │                            │  HTTP POST
     │                            ▼
     │                    AML Managed Online Endpoint
     │                    (resilinet-splitfed-ep)
     │                            │
     │                    MobileNet-V3 features[2:]
     │                    + classifier head
     │                            │
     │                            │  JSON response
     │  C2D soft labels           ▼
     ◄───────────────────  { prediction, soft_labels,
                             confidence, inference_ms }
```
