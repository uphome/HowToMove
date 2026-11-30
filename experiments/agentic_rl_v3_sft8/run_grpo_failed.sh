#!/usr/bin/env bash
# V3.8 GRPO on the 95 failed maps from the 8-step SFT greedy screen.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/data/hjt1/anaconda3/envs/minimind/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/opencode/triton_cache_grpo_v3}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-/tmp/opencode/triton_dump_v3}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/opencode/cache_v3}"
export TORCH_HOME="${TORCH_HOME:-/tmp/opencode/torch_v3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

OUT="${OUT:-/tmp/opencode/agentic_rl_v3_sft8/grpo}"
mkdir -p "$OUT"

"$PYTHON" scripts/train_grpo_agent.py \
  --init-adapter /tmp/opencode/agentic_rl_v3_sft8/sft8/sft_agent.pt \
  --pool /tmp/opencode/agentic_rl_v3_sft8/grpo/failed_pool.json \
  --offset 0 \
  --updates 95 \
  --repeats-per-map 1 \
  --g 8 \
  --temperature 0.8 \
  --top-p 0.95 \
  --lr 1e-5 \
  --history-window 12 \
  --max-seq-len 4096 \
  --max-group-size 8 \
  --eval-every 20 \
  --eval-pool experiments/agentic_rl_v2/eval_pool_val_100.json \
  --eval-batch-size 8 \
  --smooth-window 20 \
  --resume-optimizer \
  --no-eval \
  --save-dir "$OUT/final" \
  --json "$OUT/progress.json"

echo "v3 failed-pool GRPO complete"
