"""Minimal Agent GRPO for the static-map tool-calling maze task.

Rollout protocol is the same as SFT/evaluation:

    system: static map
    user:   Begin the maze.
    assistant: move(...)
    tool: compact JSON

For each training map, sample G complete trajectories, compute group-relative
advantages from total reward, flatten every turn into a GRPO Sample, and update
the same LoRA adapter used by the rollout policy.

训练流程
    1. 从 pool 按 level round-robin 选出训练 map；
    2. 每张 map 用当前 policy 采样 G 条完整轨迹；
    3. 用组内总奖励计算 relative advantage；
    4. 把每条轨迹的每个 turn 展平成 Sample；
    5. MultiStepGRPOTrainer 更新 LoRA adapter。

注意：轨迹不落盘；第 k 步的 prompt 来自当前 rollout 的前 k-1 步，
前缀由 policy 自己生成，这正是 on-policy 训练需要的分布。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paths  # noqa: E402,F401
import torch  # noqa: E402

from agent import AgentGroup, ChatPolicy  # noqa: E402
from dataset import load_records  # noqa: E402
from engine_rl import RolloutEngine, Sampling, load_model  # noqa: E402
from grpo.adapter import LoRAAdapter, tie_embeddings  # noqa: E402
from grpo.multistep import MultiStepGRPOTrainer  # noqa: E402
from grpo.train import Sample, TrainConfig, group_advantages  # noqa: E402
from sft_agent import evaluate_agent, pick_maps  # noqa: E402


def pool_sequence(rows: list[dict]) -> list[dict]:
    """Round-robin levels so the unified pool is not L4-dominated.

    先按 level 分组、组内按 map_id 排序，然后每轮从每个 level 各取
    一条，直到所有组耗尽。这样训练顺序不会因为 L4 样本多而集中在
    高难度地图上。
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["level"], []).append(row)
    # 组内排序保证同一份 pool 每次得到相同的 round-robin 顺序。
    for values in groups.values():
        values.sort(key=lambda r: r["map_id"])
    levels = sorted(groups)
    out = []
    while True:
        added = False
        for level in levels:
            if groups[level]:
                # 小规模 pool 下 pop(0) 的 O(n) 成本可接受。
                out.append(groups[level].pop(0))
                added = True
        if not added:
            return out


def load_eval_pool(path: Path, data_dir: Path) -> list:
    """Load a fixed map-ID evaluation pool and resolve records from val.

    支持两种 JSON 形式：
        {"ids": {"L1": [...], "L2": [...]}}
        {"ids": [...]}
    也兼容把 ids 直接放在顶层。所有 id 必须能在 val.jsonl 中找到，
    缺失时直接报错，避免评估集静默变小。
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload.get("ids", payload)
    wanted = []
    if isinstance(ids, dict):
        # dict 形式按 level 排序展开，保证评估顺序稳定。
        for level in sorted(ids):
            wanted.extend(ids[level])
    elif isinstance(ids, list):
        wanted = ids
    else:
        raise ValueError(f"invalid eval pool format: {path}")
    # 用 id → record 映射解析完整地图；val 是固定评估集的唯一来源。
    records = load_records(data_dir / "maps" / "val.jsonl")
    by_id = {r.id: r for r in records}
    missing = [x for x in wanted if x not in by_id]
    if missing:
        raise ValueError(f"eval pool maps missing from val: {missing[:3]}")
    return [by_id[x] for x in wanted]


def metric_points(history: list[dict], key: str) -> tuple[list[int],
                                                          list[float]]:
    """从 history 中提取 (update, value) 序列。

    缺少该字段或值为 None 的记录会被跳过；返回的两个列表等长，
    可直接传给 matplotlib。
    """
    xs, ys = [], []
    for row in history:
        value = row.get(key)
        if value is None:
            continue
        xs.append(int(row["update"]))
        ys.append(float(value))
    return xs, ys


def moving_average(values: list[float], window: int) -> list[float]:
    """Centered moving average，边界处自动缩短窗口。

    与 SFT loss 的平滑方式一致；GRPO 默认 window=20，便于和 V1/V2 对比。
    """
    window = max(1, int(window))
    n = len(values)
    if window == 1 or n < 2:
        return list(values)
    half = window // 2
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append((prefix[hi] - prefix[lo]) / (hi - lo))
    return out


def plot_metrics(history: list[dict], out_dir: str,
                 smooth_window: int = 20) -> None:
    """画训练指标：raw + centered MA，以及 reward 的 group min/max 带。"""
    # 无显示环境用 Agg 后端，避免 import pyplot 时依赖 X server。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def one(key: str, title: str, filename: str) -> None:
        """画单个指标；history 中没有该字段时直接跳过。"""
        xs, ys = metric_points(history, key)
        if not xs:
            return
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if smooth_window > 1:
            ax.plot(xs, ys, color="#9ecae1", linewidth=0.8, alpha=0.45,
                    label="raw")
            ax.plot(xs, moving_average(ys, smooth_window),
                    color="#2b6cb0", linewidth=1.9,
                    label=f"MA {smooth_window}")
            ax.set_title(f"{title} (MA {smooth_window})")
            ax.legend(fontsize=8)
        else:
            ax.plot(xs, ys, color="#2b6cb0", linewidth=1.8)
            ax.set_title(title)
        ax.set_xlabel("update")
        ax.set_ylabel(key)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)

    one("mean_reward", "GRPO mean trajectory reward", "grpo_reward.png")
    one("kl", "GRPO KL", "grpo_kl.png")
    one("loss", "GRPO loss", "grpo_loss.png")
    one("success_rate", "GRPO success rate", "grpo_success.png")

    # Reward curve with group min/max band：原始范围 + 平滑后的趋势。
    xs = [int(r["update"]) for r in history if "reward_min" in r]
    means = [float(r["mean_reward"]) for r in history
             if "reward_min" in r]
    lows = [float(r["reward_min"]) for r in history
            if "reward_min" in r]
    highs = [float(r["reward_max"]) for r in history
             if "reward_min" in r]
    if xs:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.fill_between(xs, lows, highs, color="#2b6cb0", alpha=0.12,
                        label="group min/max")
        ax.plot(xs, means, color="#9ecae1", linewidth=0.8, alpha=0.45,
                label="raw")
        if smooth_window > 1:
            ax.plot(xs, moving_average(means, smooth_window),
                    color="#2b6cb0", linewidth=1.9,
                    label=f"MA {smooth_window}")
            ax.set_title(f"GRPO reward (group range) (MA {smooth_window})")
        else:
            ax.plot(xs, means, color="#2b6cb0", linewidth=1.8,
                    label="mean reward")
            ax.set_title("GRPO reward (group range)")
        ax.set_xlabel("update")
        ax.set_ylabel("trajectory reward")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "grpo_reward_range.png", dpi=150)
        plt.close(fig)


def plot_evals(evals: list[dict], out_dir: str) -> None:
    """画固定 eval 的 success / steps / collisions 曲线。"""
    # 没有 eval 记录时（--eval-every=0）不生成图。
    if not evals:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    xs = [int(e["update"]) for e in evals]
    # success_rate 在 JSON 中是 0~1，画图时转换成百分比。
    series = {
        "success": [100.0 * float(e["result"]["success_rate"])
                    for e in evals],
        "steps": [float(e["result"]["mean_steps"]) for e in evals],
        "collisions": [float(e["result"]["collisions"]) for e in evals],
    }
    for key, values in series.items():
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(xs, values, marker="o", color="#2b6cb0", linewidth=1.8)
        ax.set_xlabel("update")
        ax.set_ylabel(key)
        ax.set_title(f"Fixed val eval: {key}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out / f"eval_{key}.png", dpi=150)
        plt.close(fig)


def save_metrics(path: Path, history: list[dict], *, pool: str,
                 init_adapter: str, evals: list[dict] | None = None) -> None:
    """把训练历史、eval 记录和来源信息写入 metrics JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "pool": str(pool),
        "init_adapter": str(init_adapter),
        "history": history,
        "evals": evals or [],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_group(records, policy, *, g: int, history_window: int,
              index: int):
    """在单张 map 上采样 G 条轨迹，返回 (record, runs)。"""
    rec = records[index]
    # 同一张 map 的 G 条轨迹共享 BFS 距离场；每条轨迹有独立的 env/history。
    group = AgentGroup(
        rec.to_maze(), policy, g=g,
        history_window=history_window,
        # GRPO 直接用环境总奖励做组内比较，训练时关闭 revisit 惩罚。
        revisit_penalty=0.0,
        episode_prefix=f"grpo-train/{rec.id}",
    )
    runs = group.run()
    return rec, runs


def samples_from_run(run, advantage: float) -> list[Sample]:
    """把一条 rollout 的所有 turn 展平成 GRPO Sample。

    每个 turn 的 completion 是该步的 tool call；同一轨迹的所有 turn
    共享同一个 group-relative advantage。缺少 prompt、completion 或
    logprob 的 turn（日志不完整）会被跳过。
    """
    samples = []
    for turn in run.turns:
        prompt_ids = turn.get("prompt_ids")
        completion = turn.get("completion_tokens")
        logps = turn.get("token_logprobs")
        # 训练需要 prompt、completion、旧策略 logprob 三者齐全。
        if not prompt_ids or not completion or not logps:
            continue
        # token 与 logprob 必须一一对应，否则无法计算 importance ratio。
        if len(completion) != len(logps):
            continue
        samples.append(Sample(
            prompt_ids=list(prompt_ids),
            completion_ids=list(completion),
            old_logps=[float(x) for x in logps],
            advantage=float(advantage),
            meta={
                "episode": run.episode_id,
                "turn": turn.get("turn", 0),
            },
        ))
    return samples


def main() -> int:
    """GRPO 训练入口：加载 pool → 采样 rollout → 更新 adapter → 评估/保存。"""
    ap = argparse.ArgumentParser()
    # ---- 模型与数据 ----
    ap.add_argument("--model", default=str(paths.MODEL_PATH))
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--pool", default="data/grpo/l1_l4_pool.json",
                    help="unified GRPO pool JSON")
    ap.add_argument("--offset", type=int, default=0,
                    help="start index in the round-robin pool")
    ap.add_argument("--level", default="L1",
                    help="legacy fallback when pool is not used")
    # ---- 训练规模与 resume ----
    ap.add_argument("--updates", type=int, default=10)
    ap.add_argument("--start-update", type=int, default=0,
                    help="global update number; 0 means after existing metrics")
    ap.add_argument("--resume-metrics", action="store_true",
                    help="append to an existing --json history")
    # ---- 固定 eval ----
    ap.add_argument("--no-eval", action="store_true",
                    help="skip final val/test evaluation (run it separately)")
    ap.add_argument("--eval-pool", default="",
                    help="fixed eval pool JSON with map IDs; eval uses val")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="run fixed greedy eval every N optimizer updates")
    ap.add_argument("--eval-per-level", type=int, default=20,
                    help="fallback val maps per level when --eval-pool is empty")
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--eval-levels", default="L1,L2,L3,L4")
    # ---- rollout 与优化器 ----
    ap.add_argument("--repeats-per-map", type=int, default=1,
                    help="sample/update each map this many times")
    ap.add_argument("--resume-optimizer", action="store_true",
                    help="restore AdamW state from --init-adapter if present")
    ap.add_argument("--g", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--history-window", type=int, default=12)
    ap.add_argument("--max-group-size", type=int, default=8)
    ap.add_argument("--val-limit", type=int, default=100)
    ap.add_argument("--test-limit", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    # ---- 输出 ----
    ap.add_argument("--save-dir", default="/tmp/opencode/grpo_agent_l1")
    ap.add_argument("--json", default="/tmp/opencode/grpo_agent_l1.json")
    ap.add_argument("--engine-jsonl", default="",
                    help="append per-update engine snapshots (JSONL); "
                         "empty disables monitoring")
    ap.add_argument("--smooth-window", type=int, default=20,
                    help="centered moving-average window for GRPO "
                         "training curves")
    args = ap.parse_args()

    # 基础参数校验；固定 Python/Torch 随机种子，保证 rollout 可复现。
    if args.updates < 1:
        ap.error("updates must be positive")
    if args.repeats_per_map < 1:
        ap.error("repeats-per-map must be positive")
    if args.eval_every < 0:
        ap.error("eval-every must be >= 0")
    if args.smooth_window < 1:
        ap.error("smooth-window must be >= 1")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 加载 base model 和初始 LoRA adapter；rollout 与训练共用同一份权重。
    model, tokenizer, device = load_model(args.model)
    tie_embeddings(model)
    blob = torch.load(args.init_adapter, map_location=device)
    adapter = LoRAAdapter(model, r=16, alpha=32)
    adapter.load_state_dict(blob.get("adapter", blob))
    model.eval()

    # pool 来自离线筛选；先 round-robin 重排，再按 offset 取本次训练地图。
    pool_path = Path(args.pool)
    if not pool_path.exists():
        raise RuntimeError(f"missing GRPO pool: {pool_path}")
    pool_payload = json.loads(pool_path.read_text(encoding="utf-8"))
    pool_rows = pool_sequence(pool_payload["rows"])
    if args.offset < 0:
        ap.error("offset must be >= 0")
    selected_rows = pool_rows[args.offset:args.offset + args.updates]
    if not selected_rows:
        raise RuntimeError(
            f"pool exhausted at offset={args.offset}: "
            f"pool size={len(pool_rows)}")

    # 把 pool 中的 map_id 解析成完整 MapRecord；缺失直接报错，避免静默少训。
    all_train = load_records(Path(args.data) / "maps" / "train.jsonl")
    by_id = {r.id: r for r in all_train}
    train_records = [by_id[row["map_id"]] for row in selected_rows]
    if len(train_records) != len(selected_rows):
        raise RuntimeError("pool references missing train maps")
    updates = len(train_records)
    total_steps = updates * args.repeats_per_map

    # 当前配置不做 KL 正则（beta=0.0），用 PPO clip 限制策略更新幅度。
    trainer = MultiStepGRPOTrainer(
        adapter,
        TrainConfig(lr=args.lr, clip_eps=0.2, beta=0.0,
                    max_grad_norm=1.0, grad_checkpoint=True),
        device=device,
    )
    if args.resume_optimizer:
        if trainer.load_optimizer(args.init_adapter):
            print(f"resume optimizer ← {args.init_adapter}")
        else:
            print(f"no optimizer state in {args.init_adapter}; "
                  "starting fresh optimizer")

    # 训练 rollout 使用带温度的采样；最终 eval 会换成 greedy。
    engine = RolloutEngine(
        model, tokenizer, max_batch=args.g,
        max_seq_len=args.max_seq_len, kv_ratio=0.5, device=device,
    )
    rollout_policy = ChatPolicy(
        engine, tokenizer,
        Sampling(max_tokens=48, temperature=args.temperature,
                 top_p=args.top_p),
    )

    # 固定 eval 只在 --eval-every > 0 时启用；默认从 val 按 level 选。
    eval_levels = tuple(x.strip().upper() for x in args.eval_levels.split(",")
                        if x.strip())
    eval_records = None
    eval_engine = None
    eval_policy = None
    if args.eval_every > 0:
        if args.eval_pool:
            # 优先使用显式的固定 pool（所有 id 必须存在于 val）。
            eval_records = load_eval_pool(
                Path(args.eval_pool), Path(args.data))
            eval_source = args.eval_pool
        else:
            # 否则每个 level 取固定数量，保证每次 eval 是同一批地图。
            val_records = load_records(
                Path(args.data) / "maps" / "val.jsonl")
            eval_records = pick_maps(
                val_records, eval_levels, args.eval_per_level)
            eval_source = f"val/{args.eval_per_level} per level"
        if not eval_records:
            raise RuntimeError("fixed eval pool is empty")
        # 独立 eval engine + greedy Sampling（temperature=0）。
        eval_engine = RolloutEngine(
            model, tokenizer, max_batch=args.eval_batch_size,
            max_seq_len=args.max_seq_len, kv_ratio=0.5, device=device)
        eval_policy = ChatPolicy(
            eval_engine, tokenizer,
            Sampling(max_tokens=48, temperature=0.0),
        )
        print(f"fixed eval: {len(eval_records)} maps from {eval_source}")

    # 可选地接续已有 metrics；next_update 从历史最大 update + 1 开始。
    metrics_path = Path(args.json)
    history = []
    evals = []
    if args.resume_metrics and metrics_path.exists():
        prior = json.loads(metrics_path.read_text(encoding="utf-8"))
        history = prior.get("history", [])
        evals = prior.get("evals", [])
        print(f"resume metrics: {len(history)} updates from {metrics_path}")
    next_update = (args.start_update
                   or (max((r["update"] for r in history), default=0) + 1))

    def persist() -> None:
        """把当前 history/evals 写回 metrics JSON。"""
        save_metrics(metrics_path, history, pool=pool_path,
                     init_adapter=args.init_adapter, evals=evals)

    def maybe_eval(update: int) -> None:
        """每 eval_every 个 update 跑一次固定 greedy eval。"""
        # eval 未启用、或当前 update 不在周期上，直接返回。
        if (eval_policy is None or args.eval_every <= 0
                or update % args.eval_every != 0):
            return
        result = evaluate_agent(
            eval_policy, eval_records,
            history_window=args.history_window, split="val_eval",
            batch_size=args.eval_batch_size,
        )
        evals.append({"update": update, "result": result})
        persist()
        print(f"[eval {update}] success={result['success']}/{result['n']} "
              f"steps={result['mean_steps']} "
              f"coll={result['collisions']} fmt={result['format_errors']}")

    def maybe_monitor(update: int, row: dict) -> None:
        """把当前 rollout engine 状态追加到 JSONL（监控失败不影响训练）。"""
        if not args.engine_jsonl:
            return
        try:
            engine.append_snapshot(
                args.engine_jsonl, model_id=args.model, step=update,
                map_id=row.get("map_id"), level=row.get("level"),
                success_rate=row.get("success_rate"),
                mean_reward=row.get("mean_reward"),
                loss=row.get("loss"), kl=row.get("kl"),
                samples=row.get("samples"), skipped=row.get("skipped"),
            )
        except Exception as exc:  # 监控是旁路，不能中断训练
            print(f"engine monitor write failed: {exc}")

    t0 = time.time()
    step_index = 0
    # 外层遍历 map，内层 repeats_per_map 控制同一张 map 的重复采样次数。
    for local_map, rec in enumerate(train_records, 1):
        for repeat in range(args.repeats_per_map):
            # update 是全局编号；step_index 跨 map/repeat 累加。
            update = next_update + step_index
            step_index += 1
            # 采样 G 条轨迹，用组内总奖励计算 relative advantage。
            rec, runs = run_group(
                train_records, rollout_policy,
                g=args.g, history_window=args.history_window,
                index=local_map - 1,
            )
            rewards = [float(run.total_reward) for run in runs]
            advantages, degenerate = group_advantages(rewards)
            success = [bool(run.success) for run in runs]
            # 记录本组统计；reward_range/advantage_std 反映组内信号强弱。
            row = {
                "update": update,
                "map_id": rec.id,
                "level": rec.level,
                "repeat": repeat,
                "successes": sum(success),
                "success_rate": round(sum(success) / args.g, 4),
                "rewards": [round(x, 4) for x in rewards],
                "mean_reward": round(sum(rewards) / len(rewards), 4),
                "reward_min": round(min(rewards), 4),
                "reward_max": round(max(rewards), 4),
                "reward_range": round(max(rewards) - min(rewards), 4),
                "advantage_std": round(
                    math.sqrt(sum((r - sum(rewards) / len(rewards)) ** 2
                                  for r in rewards) / len(rewards)), 4
                ),
                "degenerate": degenerate,
            }
            if degenerate:
                # 组内奖励全相同 → advantage 全 0，没有梯度信号，跳过更新。
                print(f"[{update}/{next_update + total_steps - 1}] "
                      f"{rec.id[:12]} skip degenerate "
                      f"success={sum(success)}/{args.g}")
                history.append(row)
                persist()
                maybe_eval(update)
                maybe_monitor(update, row)
                continue

            # 把每条轨迹的每个 turn 展平成训练样本，共享该轨迹的 advantage。
            samples = []
            for run, adv in zip(runs, advantages):
                samples.extend(samples_from_run(run, adv))
            if not samples:
                # rollout 没有可训练 token（例如全是格式错误）时跳过。
                print(f"[{update}/{next_update + total_steps - 1}] "
                      "no samples, skip")
                row = {**row, "skipped": "no_samples"}
                history.append(row)
                persist()
                maybe_eval(update)
                maybe_monitor(update, row)
                continue

            # 一次 update 可包含多条轨迹的多个 turn；max_group_size 控制分组。
            stats = trainer.update(samples, max_group_size=args.max_group_size)
            # 把训练侧指标合并进同一条 history 记录。
            row.update({
                "samples": len(samples),
                "tokens": stats.tokens,
                "loss": stats.loss,
                "pg": stats.pg,
                "kl": stats.kl,
                "ratio_mean": stats.ratio_mean,
                "clip_frac": stats.clip_frac,
                "drop_frac": stats.drop_frac,
                "grad_norm": stats.grad_norm,
            })
            # 指标落盘，并按周期触发固定 eval。
            history.append(row)
            persist()
            print(f"[{update}/{next_update + total_steps - 1}] "
                  f"{rec.id[:12]} repeat={repeat} "
                  f"success={sum(success)}/{args.g} "
                  f"mean_reward={row['mean_reward']:.2f} "
                  f"tokens={stats.tokens} loss={stats.loss:.4f} "
                  f"kl={stats.kl:.4f} clip={stats.clip_frac:.3f} "
                  f"drop={stats.drop_frac:.3f} grad={stats.grad_norm:.3f}")
            maybe_eval(update)
            maybe_monitor(update, row)

    # 训练结束：保存 adapter、训练曲线和最终 metrics。
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "grpo_agent.pt"
    trainer.save(str(save_path))
    print(f"adapter -> {save_path}")
    plot_metrics(history, str(save_dir / "curves"),
                 smooth_window=args.smooth_window)
    plot_evals(evals, str(save_dir / "curves"))
    persist()

    if args.no_eval:
        # 跳过最终 val/test，但先释放 eval/rollout engine。
        if eval_engine is not None:
            eval_engine.close()
        engine.close()
        return 0

    # 最终评估换成新的 greedy engine；先释放训练用的 engine。
    if eval_engine is not None:
        eval_engine.close()
    engine.close()
    engine = RolloutEngine(
        model, tokenizer, max_batch=args.g,
        max_seq_len=args.max_seq_len, kv_ratio=0.5, device=device,
    )
    eval_policy = ChatPolicy(
        engine, tokenizer,
        Sampling(max_tokens=48, temperature=0.0),
    )
    # val/test 使用固定 limit；结果会和训练历史写进同一个 JSON。
    val_records = load_records(Path(args.data) / "maps" / "val.jsonl")
    test_records = load_records(Path(args.data) / "maps" / "test.jsonl")
    val = evaluate_agent(
        eval_policy, pick_maps(val_records, eval_levels, args.val_limit),
        history_window=args.history_window, split="val",
        batch_size=args.g,
    )
    test = evaluate_agent(
        eval_policy, pick_maps(test_records, eval_levels, args.test_limit),
        history_window=args.history_window, split="test",
        batch_size=args.g,
    )
    print(f"val: {val}")
    print(f"test: {test}")

    # 最终指标 JSON：训练历史 + 周期 eval + 最终 val/test。
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "init_adapter": args.init_adapter,
        "pool": str(pool_path),
        "pool_offset": args.offset,
        "maps": updates,
        "updates": total_steps,
        "repeats_per_map": args.repeats_per_map,
        "g": args.g,
        "temperature": args.temperature,
        "lr": args.lr,
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "history": history,
        "evals": evals,
        "val": val,
        "test": test,
        "adapter": str(save_path),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 关闭最终 eval engine。
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
