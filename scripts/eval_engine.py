"""Evaluate an adapter with fixed maps and record RolloutEngine snapshots.

This is an evaluation-only tool.  It does not update the model.  It is useful
for measuring the hand-written Qwen3 engine while running the final agent
protocol:

    system: static map
    user:   Begin the maze.
    assistant: tool_call(move) + EOS
    tool: compact JSON

The evaluation is performed per level so the JSONL contains level-level
engine measurements (TTFT, tokens/s, KV usage, GPU memory, etc.).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paths  # noqa: E402,F401
import torch  # noqa: E402

from agent import ChatPolicy  # noqa: E402
from dataset import load_records  # noqa: E402
from engine_rl import RolloutEngine, Sampling, load_model  # noqa: E402
from grpo.adapter import LoRAAdapter, tie_embeddings  # noqa: E402
from sft_agent import evaluate_agent, pick_maps  # noqa: E402


def combine(results: list[dict]) -> dict:
    by_level = {}
    for result in results:
        for level, row in result.get("by_level", {}).items():
            by_level[level] = {**row, "level": level}
    rows = list(by_level.values())
    n = sum(r["n"] for r in rows)
    success = sum(r["success"] for r in rows)
    return {
        "n": n,
        "success": success,
        "success_rate": round(success / n, 4) if n else 0.0,
        "mean_steps": round(
            sum(r["mean_steps"] * r["n"] for r in rows) / n, 1
        ) if n else 0.0,
        "collisions": sum(r["collisions"] for r in rows),
        "format_errors": sum(r["format_errors"] for r in rows),
        "by_level": by_level,
    }


def plot_engine(rows: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [r for r in rows if r.get("event") == "level_end"]
    if not points:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [f'{r["split"]}-{r["level"]}' for r in points]
    xs = list(range(len(points)))

    series = {
        "engine_tokens_per_s": [r.get("tokens_per_s", 0) for r in points],
        "engine_ttft_p50_ms": [
            1000.0 * r.get("ttft_s", {}).get("p50", 0) for r in points
        ],
        "engine_ttft_p95_ms": [
            1000.0 * r.get("ttft_s", {}).get("p95", 0) for r in points
        ],
        "engine_kv_used_ratio": [
            r.get("kv", {}).get("used_ratio", 0) for r in points
        ],
        "engine_gpu_memory_mb": [
            (r.get("gpu") or {}).get("memory_reserved_mb", 0) for r in points
        ],
    }
    for name, values in series.items():
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(xs, values, marker="o", color="#2b6cb0", linewidth=1.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(name.replace("engine_", "").replace("_", " "))
        ax.set_title(name.replace("_", " "))
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}.png", dpi=150)
        plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.MODEL_PATH))
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--levels", default="L0,L1,L2,L3,L4")
    ap.add_argument("--val-limit", type=int, default=100)
    ap.add_argument("--test-limit", type=int, default=100)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--history-window", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--engine-jsonl", default="/tmp/opencode/engine_eval.jsonl")
    ap.add_argument("--json", default="/tmp/opencode/engine_eval.json")
    ap.add_argument("--plot-dir", default="")
    args = ap.parse_args()

    levels = tuple(x.strip().upper() for x in args.levels.split(",")
                   if x.strip())
    model, tokenizer, device = load_model(args.model)
    tie_embeddings(model)
    blob = torch.load(args.init_adapter, map_location=device)
    adapter = LoRAAdapter(model, r=16, alpha=32)
    adapter.load_state_dict(blob.get("adapter", blob))
    model.eval()

    engine = RolloutEngine(
        model, tokenizer, max_batch=args.eval_batch_size,
        max_seq_len=args.max_seq_len, kv_ratio=0.5, device=device,
    )
    policy = ChatPolicy(
        engine, tokenizer,
        Sampling(max_tokens=48, temperature=0.0),
    )

    val_records = load_records(Path(args.data) / "maps" / "val.jsonl")
    test_records = load_records(Path(args.data) / "maps" / "test.jsonl")
    engine_path = Path(args.engine_jsonl)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    def snapshot(**extra):
        runtime = engine.runtime_stats
        engine.append_snapshot(
            str(engine_path), model_id=args.model,
            prefill_calls=runtime.get("prefill_calls", 0),
            prefill_tokens=runtime.get("prefill_tokens", 0),
            decode_calls=runtime.get("decode_calls", 0),
            decode_tokens=runtime.get("decode_tokens", 0),
            **extra,
        )

    snapshot(event="start", split="all", level="all")
    summary = {"adapter": args.init_adapter, "val": {}, "test": {}}

    for split, records, limit in (
        ("val", val_records, args.val_limit),
        ("test", test_records, args.test_limit),
    ):
        results = []
        for level in levels:
            selected = pick_maps(records, (level,), limit)
            t0 = time.perf_counter()
            result = evaluate_agent(
                policy, selected,
                history_window=args.history_window,
                split=f"{split}-{level}",
                batch_size=args.eval_batch_size,
            )
            elapsed = time.perf_counter() - t0
            results.append(result)
            # Cumulative snapshot.  The delta from the previous snapshot is
            # enough to compute per-level tokens/s and request rate.
            snapshot(
                event="level_end", split=split, level=level,
                elapsed_s=round(elapsed, 4),
                n=result["n"], success=result["success"],
                collisions=result["collisions"],
                format_errors=result["format_errors"],
                mean_steps=result["mean_steps"],
            )
        summary[split] = combine(results)

    # Derive deltas from consecutive level_end snapshots for a compact summary.
    raw = [json.loads(x) for x in engine_path.read_text().splitlines() if x]
    level_rows = [r for r in raw if r.get("event") == "level_end"]
    prev = raw[0] if raw else None
    for row in level_rows:
        if prev is not None:
            dt = max(row["timestamp"] - prev["timestamp"], 1e-9)
            tokens = row["requests"]["tokens"] - prev["requests"]["tokens"]
            requests = row["requests"]["total"] - prev["requests"]["total"]
            row["tokens_per_s"] = round(tokens / dt, 2)
            row["requests_per_s"] = round(requests / dt, 3)
        prev = row

    summary["engine"] = level_rows
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")

    if args.plot_dir:
        plot_engine(level_rows, Path(args.plot_dir))

    print(f"engine jsonl -> {engine_path}")
    print(f"summary      -> {json_path}")
    print(f"val:  {summary['val']}")
    print(f"test: {summary['test']}")
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
