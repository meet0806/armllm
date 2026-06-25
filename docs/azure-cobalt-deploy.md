# Deploying ArmLLM on Azure Cobalt 100 (Arm64)

This guide stands the project up on an **Azure Cobalt 100** Arm-based VM so the
benchmarks reflect real Arm CPU + KleidiAI performance.

## 1. Create the VM

In the Azure Portal (or `az` CLI), create a VM with:

- **Size:** a Cobalt 100 series, e.g. `Standard_D8ps_v6` (8 vCPU, Arm64) or larger.
  More vCPUs = more inference threads = higher throughput.
- **Image:** Ubuntu 24.04 LTS **Arm64**.
- **Inbound port:** open TCP `8000` (or put it behind a reverse proxy).

CLI example:

```bash
az group create --name armllm-rg --location eastus

az vm create \
  --resource-group armllm-rg \
  --name armllm-cobalt \
  --image Canonical:ubuntu-24_04-lts:server-arm64:latest \
  --size Standard_D8ps_v6 \
  --admin-username azureuser \
  --generate-ssh-keys

az vm open-port --resource-group armllm-rg --name armllm-cobalt --port 8000
```

> Tip: check current pricing for your region and set `ARMLLM_INSTANCE_USD_PER_HOUR`
> in `.env` accordingly so the cost-per-token numbers are accurate.

## 2. Clone and build

```bash
ssh azureuser@<vm-public-ip>
git clone https://github.com/<you>/armllm.git
cd armllm
bash scripts/build_llama_cpp_arm.sh      # builds llama-cpp-python with KleidiAI
source .venv/bin/activate
```

## 3. Prepare model variants

```bash
# Requires a Hugging Face token for gated models (huggingface-cli login).
bash scripts/prepare_models.sh meta-llama/Llama-3.2-3B-Instruct
```

This produces `models/model-f16.gguf`, `model-q8_0.gguf`, and `model-q4_k_m.gguf`.

## 4. Configure

```bash
cp .env.example .env
# Edit .env:
#   ARMLLM_MODEL_PATH=models/model-q4_k_m.gguf
#   ARMLLM_THREADS=8                 # match vCPU count
#   ARMLLM_INSTANCE_USD_PER_HOUR=... # your VM's hourly price
#   ARMLLM_HARDWARE_LABEL=Azure Cobalt 100 (Arm64)
```

## 5. Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://<vm-public-ip>:8000` for the dashboard, then click **Run benchmark**
to generate real F16 vs INT8 vs INT4 numbers on Arm.

## 6. (Optional) Run as a service

```bash
sudo cp deploy/armllm.service /etc/systemd/system/armllm.service
sudo systemctl daemon-reload
sudo systemctl enable --now armllm
```

## Capturing results for Devpost

```bash
python scripts/run_benchmark.py --runs 5 --max-tokens 128
```

Saves a JSON file under `benchmarks/results/` and prints a summary table you can
screenshot for your submission.
