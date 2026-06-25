#!/usr/bin/env bash
# Build llama-cpp-python with KleidiAI kernels on an Arm (Azure Cobalt) Linux VM.
# Run this ON the Arm VM, not on your local x86 machine.
set -euo pipefail

echo "==> Installing build prerequisites"
sudo apt-get update -y
sudo apt-get install -y build-essential cmake git python3-venv python3-pip libopenblas-dev

echo "==> Verifying we are on Arm64"
ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" && "$ARCH" != "arm64" ]]; then
  echo "WARNING: expected aarch64, got '$ARCH'. KleidiAI is Arm-only." >&2
fi

echo "==> Creating virtualenv"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip

echo "==> Building llama-cpp-python from source with KleidiAI enabled"
# GGML_CPU_KLEIDIAI=ON pulls in Arm-optimized matmul kernels.
CMAKE_ARGS="-DGGML_CPU_KLEIDIAI=ON -DGGML_NATIVE=ON" \
  pip install --no-binary :all: --force-reinstall llama-cpp-python==0.3.5

echo "==> Installing the rest of the requirements"
pip install -r requirements.txt

echo "==> Done. Activate with: source .venv/bin/activate"
echo "    Then run: uvicorn app.main:app --host 0.0.0.0 --port 8000"
