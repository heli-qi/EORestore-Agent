#!/usr/bin/env bash
# Serve the perception VLM (Qwen3.5-9B with the perception LoRA merged in, see
# scripts/merge_lora.yaml) as an OpenAI-compatible sglang server, with the settings of the paper's
# runs. The server shares one GPU with the restoration tools, so its static share of GPU memory is
# sized to about 28,750 MiB whatever the card (0.30 of an H100 94 GB); the weights take 18.8 GB and
# the rest holds the KV cache.
#
#   conda activate eorestore-vlm
#   scripts/serve_perception.sh [MODEL_DIR] [PORT]
#
# MODEL_DIR defaults to weights/perception_merged and PORT to 30000, which is what
# scripts/run_agent.py expects (--vlm-url http://127.0.0.1:30000/v1, --vlm-model
# eorestore-perception). If EORESTORE_VLM_API_KEY is set, the server requires that key and
# run_agent.py sends it.
#
# sglang compiles some CUDA kernels when it starts and when it answers its first requests, with nvcc
# from the CUDA toolkit in CUDA_HOME and the C++ compiler of this environment (GCC 13.4 from
# conda-forge, see envs/eorestore-vlm.txt). We ran it with CUDA 12.8 on H100 GPUs
# (TORCH_CUDA_ARCH_LIST=9.0); set both for your machine if its defaults differ.
set -euo pipefail

MODEL_DIR="${1:-weights/perception_merged}"
PORT="${2:-30000}"
MEM_MIB="${EORESTORE_VLM_MEM_MIB:-28750}"

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo "no merged model in $MODEL_DIR; run: llamafactory-cli export scripts/merge_lora.yaml" >&2
  exit 1
fi

total_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
fraction=$(python -c "print(round(min(0.5, $MEM_MIB / $total_mib), 3))")
echo "sglang on 127.0.0.1:$PORT, mem-fraction-static $fraction of $total_mib MiB"

api_key_args=()
if [ -n "${EORESTORE_VLM_API_KEY:-}" ]; then
  api_key_args=(--api-key "$EORESTORE_VLM_API_KEY")
fi

exec python -m sglang.launch_server \
  --model-path "$MODEL_DIR" --served-model-name eorestore-perception \
  --host 127.0.0.1 --port "$PORT" --tp-size 1 \
  --context-length 65536 --mem-fraction-static "$fraction" \
  --max-running-requests 16 --cuda-graph-max-bs 16 \
  --reasoning-parser qwen3 ${api_key_args[@]+"${api_key_args[@]}"}
