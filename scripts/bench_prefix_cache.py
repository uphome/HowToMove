"""Benchmark prefix KV cache on realistic multi-turn chat prompts.

对比三种模式：
  off    : 关闭前缀缓存（每轮全量 prefill）
  on0    : 开启缓存，prefix_partial_min=0（短前缀也走部分命中）
  on1024 : 开启缓存，prefix_partial_min=1024（上游默认，短前缀回退全量）

用法：
    CUDA_VISIBLE_DEVICES=1 python scripts/bench_prefix_cache.py \
        --level L4 --turns 12 --max-tokens 8

输出：每模式平均延迟、prefill token 总数、命中块数，以及 greedy 输出
与关闭缓存时的一致比例。只做性能对比，不做训练。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import paths  # noqa: E402,F401

import torch  # noqa: E402

from agent.runtime import build_agent_system  # noqa: E402
from engine_rl import RolloutEngine, Sampling, load_model  # noqa: E402
from env.maze import generate  # noqa: E402
from prompts import TOOLS  # noqa: E402


def build_prompts(tokenizer, level: str, seed: int, turns: int,
                  suffix_tokens: int) -> list[list[int]]:
    """构造逐轮增长的合法 chat prompt（system + user + assistant/tool）。"""
    maze = generate(level=level, seed=seed)
    messages = [
        {"role": "system", "content": build_agent_system(maze)},
        {"role": "user", "content": "Begin the maze."},
    ]
    # 每轮模拟一次合法 move + tool result；内容只影响 token 数，不影响
    # benchmark 结论（真实 rollout 的增量约 80-100 token/轮）。
    assistant = ('<tool_call>\n'
                 '{"name": "move", "arguments": {"direction": "down"}}\n'
                 '</tool_call>')
    tool = json.dumps({
        "moved": "down", "ok": True, "pos": [2, 4],
        "blocked": False, "blocked_by": None, "done": False,
        "goal_delta": [3, 1], "reason": "You moved down.",
    })
    prompts: list[list[int]] = []
    for _ in range(turns):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            tools=TOOLS, enable_thinking=False)
        prompts.append(tokenizer.encode(text))
        messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "tool", "name": "move", "content": tool})
    # 如果增量比真实 rollout 短，用重复的 tool 消息把最后一轮拉长。
    while len(prompts[-1]) < len(prompts[0]) + suffix_tokens * (turns - 1):
        messages.insert(-1, {"role": "assistant", "content": assistant})
        messages.insert(-1, {"role": "tool", "name": "move", "content": tool})
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            tools=TOOLS, enable_thinking=False)
        prompts[-1] = tokenizer.encode(text)
    return prompts


def bench_mode(model, tokenizer, device, prompts, *, name: str,
               prefix_cache: bool, prefix_partial_min: int,
               max_tokens: int, compare: dict | None) -> dict:
    engine = RolloutEngine(
        model, tokenizer, max_batch=1, max_seq_len=4096,
        prefix_cache=prefix_cache, prefix_partial_min=prefix_partial_min,
        chunk_size=0, device=device,
    )
    sampling = Sampling(max_tokens=max_tokens, temperature=0.0)
    try:
        # 第一轮预热（编译/显存池），测量从第二轮开始。
        for ids in prompts:
            engine.generate(ids, sampling)

        latencies = []
        outputs = []
        for ids in prompts:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sample = engine.generate(ids, sampling)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)
            outputs.append(sample.token_ids)

        stats = engine.pool_stats
        runtime = engine.runtime_stats
        result = {
            "mode": name,
            "mean_ms": sum(latencies) / len(latencies),
            "p50_ms": sorted(latencies)[len(latencies) // 2],
            "prefill_tokens": runtime["prefill_tokens"],
            "prefix_hits": stats["prefix_hits"],
            "prefix_partial_hits": stats["prefix_partial_hits"],
            "hit_blocks": (stats["prefix_hit_blocks"]
                           + stats["prefix_partial_hit_blocks"]),
            "cached_blocks": stats["cached"],
            "evictions": stats["cache_evictions"],
        }
        if compare is not None:
            same = sum(1 for a, b in zip(outputs, compare) if a == b)
            result["same_output"] = f"{same}/{len(outputs)}"
        print(f"[{name:7s}] mean={result['mean_ms']:7.1f}ms "
              f"p50={result['p50_ms']:7.1f}ms "
              f"prefill={result['prefill_tokens']:6d} "
              f"partial={result['prefix_partial_hits']:2d} "
              f"full={result['prefix_hits']:2d} "
              f"hit_blocks={result['hit_blocks']:4d} "
              f"evict={result['evictions']:4d}"
              + (f"  same={result['same_output']}" if compare is not None
                 else ""))
        return {"result": result, "outputs": outputs}
    finally:
        engine.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.MODEL_PATH))
    ap.add_argument("--adapter", default="")
    ap.add_argument("--level", default="L4")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--suffix-tokens", type=int, default=80,
                    help="每轮期望新增 token 数（不足时自动补 tool 消息）")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA 不可用；该 benchmark 需要 GPU")
        return 2

    model, tokenizer, device = load_model(args.model, args.device)
    if args.adapter:
        from grpo.adapter import LoRAAdapter, tie_embeddings
        tie_embeddings(model)
        adapter = LoRAAdapter(model, r=16, alpha=32)
        blob = torch.load(args.adapter, map_location=device)
        adapter.load_state_dict(blob.get("adapter", blob))
        model.eval()
        print(f"adapter ← {args.adapter}")

    prompts = build_prompts(tokenizer, args.level, args.seed,
                            args.turns, args.suffix_tokens)
    print(f"prompts: {len(prompts)} 轮  "
          f"长度 {len(prompts[0])} → {len(prompts[-1])} tokens")

    off = bench_mode(
        model, tokenizer, device, prompts,
        name="off", prefix_cache=False, prefix_partial_min=0,
        max_tokens=args.max_tokens, compare=None)
    bench_mode(
        model, tokenizer, device, prompts,
        name="on0", prefix_cache=True, prefix_partial_min=0,
        max_tokens=args.max_tokens, compare=off["outputs"])
    bench_mode(
        model, tokenizer, device, prompts,
        name="on1024", prefix_cache=True, prefix_partial_min=1024,
        max_tokens=args.max_tokens, compare=off["outputs"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
