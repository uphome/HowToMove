#!/usr/bin/env bash
# New v2 SFT run. This does NOT reuse v1 checkpoints or metrics.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/data/hjt1/anaconda3/envs/minimind/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/opencode/triton_cache_grpo_v2}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-/tmp/opencode/triton_dump_v2}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/opencode/cache_v2}"
export TORCH_HOME="${TORCH_HOME:-/tmp/opencode/torch_v2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

OUT_ROOT="${OUT_ROOT:-/tmp/opencode/agentic_rl_v2/sft}"
mkdir -p "$OUT_ROOT"

run_stage() {
  local level="$1"
  local epochs="$2"
  local recovery="$3"
  local init="$4"
  local tag
  tag="$(echo "$level" | tr '[:upper:]' '[:lower:]')"
  local out="$OUT_ROOT/$tag"
  mkdir -p "$out" "$out/curves"

  local init_args=()
  if [[ -n "$init" ]]; then
    init_args=(--init-adapter "$init")
  fi

  echo "============================================================"
  echo "SFT ${level}: epochs=${epochs} recovery=${recovery} init=${init:-base}"
  echo "out: $out"
  echo "============================================================"

  "$PYTHON" scripts/sft_agent.py \
    --levels "$level" \
    --maps 800 \
    --epochs "$epochs" \
    --batch-size 8 \
    --lr 5e-5 \
    --history-window 12 \
    --max-seq-len 4096 \
    --recovery-per-task "$recovery" \
    --recovery-depth 1 \
    --batch-order shuffled \
    --val-limit 100 \
    --test-limit 100 \
    --eval-batch-size 8 \
    --seed 7 \
    --save-dir "$out" \
    --plot-dir "$out/curves" \
    --json "$out/sft.json" \
    "${init_args[@]}"
}

run_stage L0 2 0 ""
run_stage L1 1 2 "$OUT_ROOT/l0/sft_agent.pt"
run_stage L2 2 2 "$OUT_ROOT/l1/sft_agent.pt"
run_stage L3 2 2 "$OUT_ROOT/l2/sft_agent.pt"
run_stage L4 2 2 "$OUT_ROOT/l3/sft_agent.pt"

echo
echo "v2 SFT complete: $OUT_ROOT/l4/sft_agent.pt"
