#!/usr/bin/env bash
# New v2 GRPO run: same hard maps, two fresh G=8 updates per map.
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

SFT_CKPT="${SFT_CKPT:-/tmp/opencode/agentic_rl_v2/sft/l4/sft_agent.pt}"
OUT_ROOT="${OUT_ROOT:-/tmp/opencode/agentic_rl_v2/grpo}"
POOL="${POOL:-data/grpo/l1_l4_pool.json}"
EVAL_POOL="${EVAL_POOL:-experiments/agentic_rl_v2/eval_pool_val_100.json}"
CHUNK_MAPS="${CHUNK_MAPS:-20}"
POOL_SIZE="${POOL_SIZE:-324}"
EVAL_EVERY="${EVAL_EVERY:-50}"

METRICS="$OUT_ROOT/progress.json"
mkdir -p "$OUT_ROOT"

if [[ ! -f "$SFT_CKPT" ]]; then
  echo "missing SFT checkpoint: $SFT_CKPT" >&2
  exit 1
fi

PREV="$SFT_CKPT"

for ((offset = 0; offset < POOL_SIZE; offset += CHUNK_MAPS)); do
  chunk=$((offset / CHUNK_MAPS + 1))
  remain=$((POOL_SIZE - offset))
  maps=$((remain < CHUNK_MAPS ? remain : CHUNK_MAPS))
  out="$OUT_ROOT/chunk${chunk}"
  mkdir -p "$out"

  resume_args=()
  if [[ -f "$METRICS" ]]; then
    resume_args=(--resume-metrics)
  fi

  echo "============================================================"
  echo "v2 GRPO chunk ${chunk}: offset=${offset} maps=${maps} "
  echo "  init=${PREV}"
  echo "  out=${out}"
  echo "  repeats=2  updates=$((maps * 2))"
  echo "============================================================"

  "$PYTHON" scripts/train_grpo_agent.py \
    --init-adapter "$PREV" \
    --pool "$POOL" \
    --offset "$offset" \
    --updates "$maps" \
    --repeats-per-map 2 \
    --g 8 \
    --temperature 0.8 \
    --top-p 0.95 \
    --lr 1e-5 \
    --history-window 12 \
    --max-seq-len 4096 \
    --max-group-size 8 \
    --eval-every "$EVAL_EVERY" \
    --eval-pool "$EVAL_POOL" \
    --eval-batch-size 8 \
    --smooth-window 20 \
    --resume-optimizer \
    --no-eval \
    --save-dir "$out" \
    --json "$METRICS" \
    "${resume_args[@]}" \
    2>&1 | tee "$out/train.log"

  PREV="$out/grpo_agent.pt"
done

echo
echo "v2 GRPO complete"
echo "  final adapter: $PREV"
echo "  metrics:       $METRICS"
echo
echo "Run final test separately:"
echo "  $PYTHON scripts/sft_agent.py --eval-only \\"
echo "    --init-adapter $PREV --levels L0,L1,L2,L3,L4 \\"
echo "    --val-limit 100 --test-limit 100 --eval-batch-size 8 \\"
echo "    --json /tmp/opencode/agentic_rl_v2/final_eval.json"
