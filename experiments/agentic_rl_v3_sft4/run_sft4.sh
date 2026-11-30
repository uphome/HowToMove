#!/usr/bin/env bash
# V3: continue from V2 SFT L4 with teacher-forced 4-step windows.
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

OUT="${OUT:-/tmp/opencode/agentic_rl_v3_sft4}"
SFT_OUT="$OUT/sft4"
mkdir -p "$SFT_OUT/curves"

"$PYTHON" scripts/sft_agent.py \
  --levels L0,L1,L2,L3,L4 \
  --maps 800 \
  --epochs 1 \
  --batch-size 4 \
  --lr 2e-5 \
  --history-window 12 \
  --max-seq-len 4096 \
  --sft-mode window \
  --window-turns 4 \
  --window-stride 4 \
  --batch-order shuffled \
  --val-limit 100 \
  --test-limit 100 \
  --eval-batch-size 8 \
  --seed 7 \
  --init-adapter /tmp/opencode/agentic_rl_v2/sft/l4/sft_agent.pt \
  --save-dir "$SFT_OUT" \
  --plot-dir "$SFT_OUT/curves" \
  --json "$SFT_OUT/sft4.json"

echo "v3 4-step SFT complete: $SFT_OUT/sft_agent.pt"
