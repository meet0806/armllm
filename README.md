# ArmLLM — CPU-Only LLM Serving + Quantization Dashboard

> Run LLM **chat** and **agents** with **zero GPU** on Arm CPUs (Azure Cobalt 100),
> using **llama.cpp + KleidiAI** and INT4/INT8 quantization — with a live dashboard
> that proves the speed, memory, and cost wins.

Built for the **Arm hackathon — Track 2: Cloud AI**.

---

## Why

Everyone assumes you need a GPU to serve LLMs. Arm-based cloud CPUs are cheap,
plentiful, and — with quantization and Arm-optimized kernels (KleidiAI) — genuinely
capable. ArmLLM serves a real chat/agent workload on CPU **and** measures exactly
how much quantization buys you, so the optimization story is backed by numbers.

## Features

- **OpenAI-compatible API** (`/v1/chat/completions`) — drop-in for existing clients.
- **Tool-using agent** (`/api/agent`) — the agentic-workload angle on CPU.
- **Benchmark engine** (`/api/benchmark`) — compares F16 vs INT8 vs INT4 on:
  - throughput (tokens/sec)
  - time-to-first-token & latency
  - memory footprint
  - **cost per 1M tokens** (derived from your instance's hourly price)
- **Live dashboard** — charts + summary stats (speedup, memory & cost reduction).
- **Mock mode** — runs with no model and no GPU so you can develop the UI locally,
  then get real numbers on the Arm VM.

## Architecture

```
dashboard/        Static web UI (Chart.js) — chat, agent, benchmark charts
app/
  main.py         FastAPI app (OpenAI-compatible + agent + benchmark routes)
  llm.py          Inference backend: llama-cpp-python, with mock fallback
  benchmark.py    Loads each quantization variant, measures tok/s, mem, cost
  agent.py        Minimal safe tool-using agent (calc, time)
  config.py       Env-based settings (.env)
scripts/          Arm build, model prep/quantize, CLI benchmark
deploy/           systemd unit
docs/             Azure Cobalt deployment guide
```

## Quick start (local, mock mode — works on any laptop, no GPU)

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate
pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000>, click **Run benchmark**. You'll see simulated
F16/INT8/INT4 numbers (clearly labelled) so the whole UI is demoable instantly.

> Note: on x86/Windows, `llama-cpp-python` install may use a prebuilt CPU wheel.
> If a model is present it serves for real (without KleidiAI). The real Arm +
> KleidiAI numbers come from the Azure Cobalt deployment.

## Real inference on Arm

Pick whichever Arm machine you can get:

- **AWS Graviton (free)** → **[docs/aws-graviton-deploy.md](docs/aws-graviton-deploy.md)**
  — `t4g.small` is free through 2026; uses a tiny model that fits 2 GB RAM.
- **Azure Cobalt 100** → **[docs/azure-cobalt-deploy.md](docs/azure-cobalt-deploy.md)**

Common flow on the VM:

1. `bash scripts/build_llama_cpp_arm.sh` — builds llama-cpp-python with KleidiAI.
2. `bash scripts/prepare_models.sh [hf-model]` — makes F16/INT8/INT4 GGUFs.
3. Set `.env`, then `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

## Configuration (`.env`)

Copy `.env.example` → `.env`. Key vars:

| Variable | Meaning |
|---|---|
| `ARMLLM_MODEL_PATH` | Path to a `.gguf` model. Unset/missing → mock mode. |
| `ARMLLM_THREADS` | Inference threads (match vCPU count). |
| `ARMLLM_INSTANCE_USD_PER_HOUR` | Hourly VM price → cost-per-token math. |
| `ARMLLM_HARDWARE_LABEL` | Label shown in the dashboard. |

## CLI benchmark

```bash
python scripts/run_benchmark.py --runs 5 --max-tokens 128
```

Prints a summary table and saves JSON under `benchmarks/results/`.

## License

MIT
