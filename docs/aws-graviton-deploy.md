# Deploying ArmLLM on AWS Graviton (free t4g.small)

Run ArmLLM on a real **Arm (AWS Graviton)** instance for **$0** using the
**t4g.small free trial** (750 hrs/month, valid through Dec 31, 2026).

> **RAM note:** t4g.small has **2 GB RAM**. We use a tiny model
> (**Qwen2.5-0.5B-Instruct**) so all three variants (F16/INT8/INT4) fit and you
> get *real* Arm benchmark numbers. For larger models, use `t4g.medium` (4 GB,
> a few cents/hr) or `c7g.large` and pass the model name to `prepare_models.sh`.

## 1. Launch the instance (EC2 console)

1. EC2 → **Launch instance**.
2. **Name:** `armllm-graviton`
3. **AMI:** Ubuntu Server 24.04 LTS → switch **Architecture** to **64-bit (Arm)**.
4. **Instance type:** `t4g.small` (look for "Free trial eligible").
5. **Key pair:** Create new → RSA → `.pem` → **download it** (e.g. `armllm-graviton.pem`).
6. **Network settings → Edit:**
   - Allow **SSH (22)** from *My IP*.
   - **Add security group rule:** Type *Custom TCP*, Port **8000**, Source *My IP*
     (or Anywhere for the demo). This exposes the dashboard.
7. **Storage:** 20–30 GB gp3 (within free tier).
8. **Launch instance.**
9. Copy the instance's **Public IPv4 address**.

## 2. Connect

```bash
# From the folder where you saved the key:
chmod 400 armllm-graviton.pem            # macOS/Linux
ssh -i armllm-graviton.pem ubuntu@<PUBLIC_IP>
```

On **Windows PowerShell**:

```powershell
icacls .\armllm-graviton.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
ssh -i .\armllm-graviton.pem ubuntu@<PUBLIC_IP>
```

## 3. Add swap (important on 2 GB RAM)

Compiling llama.cpp can exhaust 2 GB. Add 4 GB swap first:

```bash
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

## 4. Build + prepare

```bash
git clone https://github.com/meet0806/armllm.git
cd armllm
bash scripts/build_llama_cpp_arm.sh        # llama-cpp-python + KleidiAI
source .venv/bin/activate
bash scripts/prepare_models.sh             # defaults to Qwen2.5-0.5B-Instruct
```

## 5. Configure `.env`

```bash
cp .env.example .env
# Edit:
#   ARMLLM_MODEL_PATH=models/model-q4_k_m.gguf
#   ARMLLM_THREADS=2                         # t4g.small has 2 vCPU
#   ARMLLM_INSTANCE_USD_PER_HOUR=0.0168      # t4g.small on-demand (for cost math)
#   ARMLLM_HARDWARE_LABEL=AWS Graviton2 (t4g.small, Arm64)
```

## 6. Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://<PUBLIC_IP>:8000` and click **Run benchmark** for real F16/INT8/INT4
numbers on Arm.

```bash
# Or capture results to JSON for Devpost:
python scripts/run_benchmark.py --runs 5 --max-tokens 128
```

## Cost guardrails

- The **instance** is free under the t4g trial (≤750 hrs/month).
- t4g is **burstable**: long, sustained 100% CPU can consume CPU credits and incur
  a small "unlimited mode" surcharge. Keep benchmark runs short (seconds–minutes)
  and you'll stay at ~$0.
- **Stop** the instance when not in use (EBS storage is the only idle cost, tiny).
- Cost-per-token in the dashboard uses on-demand price so the comparison is
  realistic even though your trial usage is free.
