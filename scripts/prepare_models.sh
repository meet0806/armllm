#!/usr/bin/env bash
# Download a base model and produce F16 / INT8 / INT4 GGUF variants for the
# benchmark. Run on the Arm VM after build_llama_cpp_arm.sh.
#
# Requires the llama.cpp repo for the conversion + quantize tools.
set -euo pipefail

# Default is a tiny, ungated model that fits all 3 variants on a 2GB t4g.small.
# Override with a bigger model on a larger instance, e.g.:
#   bash scripts/prepare_models.sh meta-llama/Llama-3.2-3B-Instruct
MODEL_REPO="${1:-Qwen/Qwen2.5-0.5B-Instruct}"
MODELS_DIR="models"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-third_party/llama.cpp}"

mkdir -p "$MODELS_DIR"

echo "==> Cloning + building llama.cpp tools (for convert + quantize)"
if [[ ! -d "$LLAMA_CPP_DIR" ]]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DGGML_CPU_KLEIDIAI=ON
cmake --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j

echo "==> Downloading base model: $MODEL_REPO"
pip install -q "huggingface_hub[cli]"
huggingface-cli download "$MODEL_REPO" --local-dir "$MODELS_DIR/base" --exclude "*.pth"

echo "==> Converting to F16 GGUF"
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MODELS_DIR/base" \
  --outfile "$MODELS_DIR/model-f16.gguf" --outtype f16

QUANT_BIN="$LLAMA_CPP_DIR/build/bin/llama-quantize"

echo "==> Quantizing to INT8 (Q8_0)"
"$QUANT_BIN" "$MODELS_DIR/model-f16.gguf" "$MODELS_DIR/model-q8_0.gguf" Q8_0

echo "==> Quantizing to INT4 (Q4_K_M)"
"$QUANT_BIN" "$MODELS_DIR/model-f16.gguf" "$MODELS_DIR/model-q4_k_m.gguf" Q4_K_M

echo "==> Done. Variants in $MODELS_DIR/:"
ls -lh "$MODELS_DIR"/*.gguf
echo "Set ARMLLM_MODEL_PATH=$MODELS_DIR/model-q4_k_m.gguf in your .env to serve INT4."
