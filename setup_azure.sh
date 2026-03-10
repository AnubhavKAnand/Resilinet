#!/usr/bin/env bash
# =============================================================================
# setup_azure.sh
# ResiliNet — Azure Infrastructure Bootstrap
# Microsoft AI Unlocked Hackathon (AI for India, Track 2)
#
# What this script provisions (all within $100 hackathon credit budget):
#   1. Resource Group                    — logical container for all resources
#   2. Azure IoT Hub (F1 Free tier)      — MQTT broker for drone telemetry
#      └─ 3 drone device identities      — connection strings for Phase 1 SDK
#   3. Azure Storage Account             — required by IoT Hub + ML workspace
#   4. Azure Container Registry (Basic)  — stores the ML inference Docker image
#   5. Azure Machine Learning Workspace  — hosts the SplitFed Online Endpoint
#   6. Azure Function App (Consumption)  — IoT Hub → ML Endpoint bridge
#
# Estimated monthly cost at hackathon scale:
#   IoT Hub F1     : FREE  (500 msgs/day)
#   AML Workspace  : FREE  (compute billed separately when endpoint is live)
#   AML Endpoint   : ~$0.05–0.10/hr for Standard_DS2_v2 (1 instance)
#   Function App   : FREE  (Consumption plan, 1M free executions/month)
#   Storage        : ~$0.02/GB/month
#   Total estimate : < $5/day running the endpoint 8 hrs/day
#
# Prerequisites:
#   brew install azure-cli   OR   pip install azure-cli
#   az login
#   az account set --subscription "<YOUR_SUBSCRIPTION_ID>"
#
# Usage:
#   chmod +x setup_azure.sh
#   ./setup_azure.sh
#   source .env.resilinet      # load exported env vars into your shell
# =============================================================================

set -euo pipefail   # exit on error, undefined var, pipe failure
IFS=$'\n\t'

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these before running
# ─────────────────────────────────────────────────────────────────────────────
SUBSCRIPTION_ID="779c8eee-514a-4ff5-8196-add1b1f2987c"   # az account show --query id -o tsv
LOCATION="centralindia"                              # cheapest region for AML in India track
BASE_NAME="resilinetc128v4"                          # all resources share this prefix

# Derived names (kept unique via base name — change if names are taken)
RG_NAME="${BASE_NAME}-rg"
IOTHUB_NAME="${BASE_NAME}-hub"
STORAGE_NAME="${BASE_NAME}storage"             # must be lowercase, 3-24 chars
ACR_NAME="${BASE_NAME}acr"                     # must be lowercase alphanumeric
AML_WORKSPACE="${BASE_NAME}-aml"
FUNCTION_APP="${BASE_NAME}-bridge"
FUNCTION_STORAGE="${BASE_NAME}fnstore"         # separate storage for functions
APP_SERVICE_PLAN="${BASE_NAME}-plan"

# IoT Hub drone device IDs (matches swarm_network.py naming convention)
DRONE_IDS=("drone-000" "drone-001" "drone-002")

# Output file — source this to get all connection strings in your shell
ENV_FILE=".env.resilinet"

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
log()  { echo -e "\n\033[1;34m[RESILINET]\033[0m $*"; }
ok()   { echo -e "\033[1;32m  ✅ $*\033[0m"; }
warn() { echo -e "\033[1;33m  ⚠  $*\033[0m"; }

# ─────────────────────────────────────────────────────────────────────────────
# 0. Preflight
# ─────────────────────────────────────────────────────────────────────────────
log "Checking Azure CLI login status…"
az account show --query "user.name" -o tsv || {
    echo "Not logged in. Run: az login"; exit 1
}
az account set --subscription "${SUBSCRIPTION_ID}"
ok "Subscription set: ${SUBSCRIPTION_ID}"

# Register required resource providers (idempotent)
log "Registering resource providers…"
for provider in \
    Microsoft.MachineLearningServices \
    Microsoft.ContainerRegistry \
    Microsoft.Insights \
    Microsoft.Web \
    Microsoft.Storage \
    Microsoft.Devices; do
    az provider register --namespace "${provider}" --wait --only-show-errors
done
ok "Resource providers registered."

# ─────────────────────────────────────────────────────────────────────────────
# 1. Resource Group
# ─────────────────────────────────────────────────────────────────────────────
log "Creating Resource Group: ${RG_NAME} in ${LOCATION}…"
az group create \
    --name     "${RG_NAME}" \
    --location "${LOCATION}" \
    --tags     project=resilinet hackathon=microsoft-ai-unlocked \
    --output   table
ok "Resource group created."

# ─────────────────────────────────────────────────────────────────────────────
# 2. Azure IoT Hub (Free tier — 500 D2C messages/day, plenty for hackathon)
# ─────────────────────────────────────────────────────────────────────────────
log "Creating IoT Hub: ${IOTHUB_NAME} (F1 Free tier)…"
az iot hub create \
    --name              "${IOTHUB_NAME}" \
    --resource-group    "${RG_NAME}" \
    --location          "${LOCATION}" \
    --sku               F1 \
    --partition-count   2 \
    --output            table

ok "IoT Hub created."

# Retrieve the IoT Hub connection string (for Function App + swarm_network.py)
IOTHUB_CONN_STR=$(az iot hub connection-string show \
    --hub-name       "${IOTHUB_NAME}" \
    --resource-group "${RG_NAME}" \
    --policy-name    iothubowner \
    --query          "connectionString" \
    --output         tsv)

# ── 2a. Register 3 drone device identities ───────────────────────────────────
log "Registering drone device identities…"

# Ensure IoT extension is installed
az extension add --name azure-iot --only-show-errors 2>/dev/null || true

log "  Registering device: drone-000"
az iot hub device-identity create --hub-name "${IOTHUB_NAME}" --device-id "drone-000" --output none 2>/dev/null || true
CONN_000=$(az iot hub device-identity connection-string show --hub-name "${IOTHUB_NAME}" --device-id "drone-000" --query "connectionString" --output tsv)
ok "  drone-000 → ${CONN_000:0:60}…"

log "  Registering device: drone-001"
az iot hub device-identity create --hub-name "${IOTHUB_NAME}" --device-id "drone-001" --output none 2>/dev/null || true
CONN_001=$(az iot hub device-identity connection-string show --hub-name "${IOTHUB_NAME}" --device-id "drone-001" --query "connectionString" --output tsv)
ok "  drone-001 → ${CONN_001:0:60}…"

log "  Registering device: drone-002"
az iot hub device-identity create --hub-name "${IOTHUB_NAME}" --device-id "drone-002" --output none 2>/dev/null || true
CONN_002=$(az iot hub device-identity connection-string show --hub-name "${IOTHUB_NAME}" --device-id "drone-002" --query "connectionString" --output tsv)
ok "  drone-002 → ${CONN_002:0:60}…"

# ─────────────────────────────────────────────────────────────────────────────
# 3. Storage Account (required by AML workspace and Function App)
# ─────────────────────────────────────────────────────────────────────────────
log "Creating Storage Account: ${STORAGE_NAME}…"
az storage account create \
    --name              "${STORAGE_NAME}" \
    --resource-group    "${RG_NAME}" \
    --location          "${LOCATION}" \
    --sku               Standard_LRS \
    --kind              StorageV2 \
    --output            table
ok "Storage account created."

STORAGE_CONN_STR=$(az storage account show-connection-string \
    --name           "${STORAGE_NAME}" \
    --resource-group "${RG_NAME}" \
    --query          "connectionString" \
    --output         tsv)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Azure Container Registry (stores the ML inference Docker image)
# ─────────────────────────────────────────────────────────────────────────────
log "Creating Container Registry: ${ACR_NAME} (Basic SKU)…"
az acr create \
    --name           "${ACR_NAME}" \
    --resource-group "${RG_NAME}" \
    --location       "${LOCATION}" \
    --sku            Basic \
    --admin-enabled  true \
    --output         table
ok "Container Registry created."

# ─────────────────────────────────────────────────────────────────────────────
# 5. Azure Machine Learning Workspace
# ─────────────────────────────────────────────────────────────────────────────
log "Creating AML Workspace: ${AML_WORKSPACE}…"
az ml workspace create \
    --name              "${AML_WORKSPACE}" \
    --resource-group    "${RG_NAME}" \
    --location          "${LOCATION}" \
    --storage-account   "/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RG_NAME}/providers/Microsoft.Storage/storageAccounts/${STORAGE_NAME}" \
    --container-registry "/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RG_NAME}/providers/Microsoft.ContainerRegistry/registries/${ACR_NAME}" \
    --display-name      "ResiliNet SplitFed Workspace" \
    --description       "UAV Swarm AI - Microsoft AI Unlocked Hackathon" \
    --output            table

ok "AML Workspace created."

# Retrieve AML workspace details for deploy_endpoint.py
AML_RESOURCE_ID=$(az ml workspace show \
    --name           "${AML_WORKSPACE}" \
    --resource-group "${RG_NAME}" \
    --query          "id" \
    --output         tsv)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Azure Function App (Consumption plan — pay-per-execution, ~free at scale)
# ─────────────────────────────────────────────────────────────────────────────
log "Creating Function App storage: ${FUNCTION_STORAGE}…"
az storage account create \
    --name              "${FUNCTION_STORAGE}" \
    --resource-group    "${RG_NAME}" \
    --location          "${LOCATION}" \
    --sku               Standard_LRS \
    --output            none

FUNCTION_STORAGE_CONN=$(az storage account show-connection-string \
    --name           "${FUNCTION_STORAGE}" \
    --resource-group "${RG_NAME}" \
    --query          "connectionString" \
    --output         tsv)

log "Creating Function App: ${FUNCTION_APP} (Python 3.10, Consumption)…"
az functionapp create \
    --name                    "${FUNCTION_APP}" \
    --resource-group          "${RG_NAME}" \
    --storage-account         "${FUNCTION_STORAGE}" \
    --consumption-plan-location "${LOCATION}" \
    --runtime                 python \
    --runtime-version         3.10 \
    --functions-version       4 \
    --os-type                 Linux \
    --output                  table

ok "Function App created."

# ─────────────────────────────────────────────────────────────────────────────
# 7. Wire up IoT Hub → Function App (Event Hub trigger connection string)
# ─────────────────────────────────────────────────────────────────────────────
log "Fetching IoT Hub built-in Event Hub endpoint for Function trigger…"
EVENTHUB_ENDPOINT=$(az iot hub connection-string show \
    --hub-name       "${IOTHUB_NAME}" \
    --resource-group "${RG_NAME}" \
    --policy-name    service \
    --query          "connectionString" \
    --output         tsv)

# The AML endpoint URL will be set after deploy_endpoint.py runs
# We pre-set the app settings now with a placeholder
log "Configuring Function App environment variables…"
az functionapp config appsettings set \
    --name           "${FUNCTION_APP}" \
    --resource-group "${RG_NAME}" \
    --settings \
        "IOTHUB_EVENTHUB_CONN_STR=${EVENTHUB_ENDPOINT}" \
        "IOTHUB_EVENTHUB_NAME=messages/events" \
        "AML_ENDPOINT_URL=PLACEHOLDER_SET_AFTER_DEPLOY" \
        "AML_ENDPOINT_KEY=PLACEHOLDER_SET_AFTER_DEPLOY" \
        "AzureWebJobsStorage=${FUNCTION_STORAGE_CONN}" \
    --output none

ok "Function App environment variables set."

# ─────────────────────────────────────────────────────────────────────────────
# 8. Write .env.resilinet — source this in your shell
# ─────────────────────────────────────────────────────────────────────────────
log "Writing environment file: ${ENV_FILE}…"
cat > "${ENV_FILE}" << ENVEOF
# ResiliNet Azure Environment — generated by setup_azure.sh
# source this file:  source .env.resilinet

export AZURE_SUBSCRIPTION_ID="${SUBSCRIPTION_ID}"
export AZURE_RESOURCE_GROUP="${RG_NAME}"
export AZURE_LOCATION="${LOCATION}"

# IoT Hub
export AZURE_IOTHUB_NAME="${IOTHUB_NAME}"
export AZURE_IOTHUB_CONN_STR="${IOTHUB_CONN_STR}"
export AZURE_EVENTHUB_CONN_STR="${EVENTHUB_ENDPOINT}"

# Device connection strings (copy into swarm_network.py AZURE_CONN_STR)
export DRONE_000_CONN_STR="${CONN_000}"
export DRONE_001_CONN_STR="${CONN_001}"
export DRONE_002_CONN_STR="${CONN_002}"

# Storage
export AZURE_STORAGE_CONN_STR="${STORAGE_CONN_STR}"

# Container Registry
export AZURE_ACR_NAME="${ACR_NAME}"

# Azure ML
export AZURE_AML_WORKSPACE="${AML_WORKSPACE}"
export AZURE_AML_RESOURCE_ID="${AML_RESOURCE_ID}"

# Function App
export AZURE_FUNCTION_APP="${FUNCTION_APP}"

# Set after running deploy_endpoint.py:
export AML_ENDPOINT_URL=""
export AML_ENDPOINT_KEY=""
ENVEOF

chmod 600 "${ENV_FILE}"   # restrict permissions — contains secrets
ok "Environment file written: ${ENV_FILE}"

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════════════"
echo "  ResiliNet Azure Infrastructure: READY"
echo "════════════════════════════════════════════════════════════════"
echo "  Resource Group  : ${RG_NAME}"
echo "  IoT Hub         : ${IOTHUB_NAME}  (F1 Free)"
echo "  Registered drones: ${DRONE_IDS[*]}"
echo "  AML Workspace   : ${AML_WORKSPACE}"
echo "  Function App    : ${FUNCTION_APP}"
echo ""
echo "  Next steps:"
echo "    1. source ${ENV_FILE}"
echo "    2. python deploy_endpoint.py     # deploy server-side ML model"
echo "    3. func azure functionapp publish ${FUNCTION_APP}   # deploy bridge"
echo "════════════════════════════════════════════════════════════════"
