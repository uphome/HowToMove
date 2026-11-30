"""SFT for the static-map tool-calling agent.

Maps are loaded from data/maps/{train,val,test}.jsonl. Trajectories are
generated from a map on the fly; no trajectory dataset is stored.

    python scripts/sft_agent.py --levels L0 --maps 100 --epochs 1

Use ``--eval-only --init-adapter ...`` to evaluate an existing adapter
without rebuilding or training again. ``--plot-dir`` saves the loss curve.

训练流程
    1. 读 map-only 数据（jsonl 中只有地图，没有轨迹）；
    2. build_agent_sft_items 用 BFS 最短路现场展开轨迹，生成逐步 item；
    3. 按 prompt 长度分桶，LoRA 微调，loss 只算 assistant 的 tool-call 部分；
    4. 用同一套 agent/tool 协议在 val/test 上 greedy 评估；
    5. 保存 adapter 和 JSON 指标。

注意：每个 SFT item 的 prompt 已经包含前 k 步历史。第 13 步的样本
不是单独存的，而是在 build_agent_sft_items 里回放前 12 步构造出来的。
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# 让脚本可以直接从仓库根目录导入 agent/env/grpo 等包。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# paths 模块负责模型/数据路径配置，导入时即完成初始化。
import paths  # noqa: E402,F401

import torch  # noqa: E402

from agent import ChatPolicy, MazeAgent  # noqa: E402
from agent.sft_data import (  # noqa: E402
    build_agent_sft_items,
    build_agent_sft_windows,
)
from dataset import load_records  # noqa: E402
from engine_rl import RolloutEngine, Sampling, load_model  # noqa: E402
from env.maze import LEVELS  # noqa: E402
from grpo.adapter import LoRAAdapter, tie_embeddings  # noqa: E402
from grpo.forward import (  # noqa: E402
    PAD_ID,
    completion_mask,
    gather_logprobs,
    hidden_states,
    token_logprobs,
)


def pick_maps(records, levels, per_level: int):
    """按 level 从 records 中取固定数量的地图。

    每个 level 内先按 content hash 排序，再取前 per_level 张。这样
    同一份数据和同一个 per_level 下，选出的地图完全可复现，不受文件
    行序或记录插入顺序影响。
    """
    out = []
    for level in levels:
        # 只保留指定 level；用 hash 排序保证选择稳定。
        pool = sorted((r for r in records if r.level == level),
                      key=lambda r: r.hash)
        out.extend(pool[:per_level])
    return out


def evaluate_agent(policy, records, *, history_window: int,
                   split: str, batch_size: int = 1) -> dict:
    """Evaluate task records, batching independent agents when possible.

    用 greedy policy 在给定地图上跑完整 episode；batch_size > 1 时，
    同时推进多张互不相关的地图，只共享一次策略前向，不共享环境状态。
    返回总体指标和按 level 拆分的指标。
    """
    rows = []
    # batch_size 至少为 1；chunk 是一批并行评估的地图。
    batch_size = max(1, batch_size)
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        # 每张地图一个独立 MazeAgent；策略和 tokenizer 由外部共享。
        agents = [
            MazeAgent(
                rec.to_maze(),
                history_window=history_window,
                episode_id=f"{split}-{start + j + 1}",
            )
            for j, rec in enumerate(chunk)
        ]
        # 只让未结束的 agent 继续参与下一轮策略调用。
        active = list(agents)
        while active:
            messages = [agent.messages() for agent in active]
            # 与 AgentGroup 相同的批量协议：优先 act_batch，否则逐条 act。
            batch_fn = getattr(policy, "act_batch", None)
            if batch_fn is None:
                steps = [policy.act(m) for m in messages]
            else:
                steps = batch_fn(messages)
            # 数量不一致会让 zip 静默错位，直接报错。
            if len(steps) != len(active):
                raise RuntimeError(
                    f"policy returned {len(steps)} steps for "
                    f"{len(active)} active agents")
            for agent, step in zip(active, steps):
                agent.apply(step)
            # 到达终点、截断或格式错误的轨迹在本轮结束后移除。
            active = [agent for agent in active if not agent.done]

        # 汇总每条轨迹；actions 只统计合法动作。
        for j, (rec, agent) in enumerate(zip(chunk, agents), start + 1):
            run = agent.to_run()
            actions = Counter(t["action"] for t in run.turns
                              if t["action"] is not None)
            # 单条轨迹的指标：成功、步数、奖励、碰撞、格式错误。
            rows.append({
                "id": rec.id,
                "level": rec.level,
                "shortest": rec.shortest,
                "steps": run.steps,
                "success": bool(run.success),
                "truncated": bool(run.truncated),
                "reward": round(run.total_reward, 4),
                # blocked=True 包含撞墙和越界；action=None 表示格式错误。
                "collisions": sum(1 for t in run.turns
                                  if t["tool_result"]["blocked"]),
                "format_errors": sum(1 for t in run.turns
                                     if t["action"] is None),
                "actions": dict(actions),
            })
            r = rows[-1]
            print(f"  [{split} {j}/{len(records)}] {rec.id:16s} "
                  f"steps={r['steps']:2d} success={str(r['success']):5s} "
                  f"coll={r['collisions']:2d} fmt={r['format_errors']} "
                  f"actions={dict(actions)}")
    def aggregate(selected):
        """把一批轨迹汇总成 success_rate / mean_steps 等指标。"""
        n = len(selected)
        ok = sum(r["success"] for r in selected)
        actions = Counter()
        for r in selected:
            actions.update(r["actions"])
        return {
            "n": n,
            "success": ok,
            "success_rate": round(ok / n, 4) if n else 0.0,
            "mean_steps": round(
                statistics.mean(r["steps"] for r in selected), 1
            ) if selected else 0.0,
            "collisions": sum(r["collisions"] for r in selected),
            "format_errors": sum(r["format_errors"] for r in selected),
            "actions": dict(actions),
        }

    result = aggregate(rows)
    # 额外按 level 拆分，便于观察各难度等级的表现。
    result["by_level"] = {
        level: aggregate([r for r in rows if r["level"] == level])
        for level in sorted({r["level"] for r in rows})
    }
    return result


def _pad_batch(chunk, device):
    """把同 prompt 长度的一组 item 拼成训练 batch。

    分桶已经保证 prompt 长度一致；completion 长度可能不同，右侧用
    PAD_ID 补齐。返回值：
        ids:  [B, p + t] 的 token id；
        p:    prompt 长度；
        lens: 每条样本真实 completion 长度（供 completion_mask 使用）。
    """
    p = len(chunk[0].prompt_ids)
    t = max(len(x.completion_ids) for x in chunk)
    # 先整体填 PAD，再把真实 prompt/completion 覆盖到左侧。
    ids = torch.full((len(chunk), p + t), PAD_ID,
                     dtype=torch.long, device=device)
    lens = []
    for i, item in enumerate(chunk):
        if len(item.prompt_ids) != p:
            raise RuntimeError("prompt length bucket mismatch")
        n = len(item.completion_ids)
        lens.append(n)
        # prompt 在左，completion 紧随其后；右侧剩余位置保持 PAD。
        ids[i, :p] = torch.tensor(item.prompt_ids, dtype=torch.long,
                                  device=device)
        ids[i, p:p + n] = torch.tensor(item.completion_ids, dtype=torch.long,
                                       device=device)
    return ids, p, lens


def moving_average(values: list[float], window: int) -> list[float]:
    """Centered moving average for a noisy per-step training loss.

    用前缀和实现 O(n)；窗口在序列两端会自动收缩。只用于 loss 曲线
    平滑，不参与训练。
    """
    window = max(1, int(window))
    n = len(values)
    if window == 1 or n < 2:
        return list(values)
    half = window // 2
    # prefix[i] = sum(values[:i])，区间和 = prefix[hi] - prefix[lo]。
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    out = []
    for i in range(n):
        # 边界处不越界，实际窗口可能小于 window。
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append((prefix[hi] - prefix[lo]) / (hi - lo))
    return out


def plot_loss(history: list[dict], out_dir: str, *,
              smooth_window: int = 50,
              filename: str = "sft_loss.png") -> None:
    """把训练 loss 画成原始曲线 + 平滑曲线，并保存到 out_dir/filename。"""
    # 无显示环境用 Agg 后端，避免 import pyplot 时依赖 X server。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    steps = [x["step"] for x in history]
    losses = [x["loss"] for x in history]
    smooth = moving_average(losses, smooth_window)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # 平滑窗口 > 1 时保留原始曲线作对比。
    if smooth_window > 1:
        ax.plot(steps, losses, color="#9ecae1", linewidth=0.7,
                alpha=0.55, label="per-step loss")
    ax.plot(steps, smooth, color="#1f77b4", linewidth=1.9,
            label=f"moving average (w={smooth_window})")
    ax.set_xlabel("step")
    ax.set_ylabel("cross entropy loss")
    ax.set_title("Agent SFT loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=150)
    plt.close(fig)


def train_sft(items, model, tokenizer, device, *, epochs: int,
              batch_size: int, lr: float, seed: int,
              init_state: dict | None = None,
              batch_order: str = "shuffled"
              ) -> tuple[LoRAAdapter, int, list[dict]]:
    """LoRA SFT 主循环。

    items 已经由 build_agent_sft_items 展开成“每一步一个样本”。
    为了减少 padding，按 prompt 的精确 token 长度分桶；每个 epoch
    重新切 batch，默认打乱不同长度 batch 的顺序。loss 只在
    completion（tool call）上计算。

    返回 (adapter, optimizer_steps, loss_history)。
    """
    # rng 只用于切 batch/打乱顺序，固定 seed 可复现。
    rng = random.Random(seed)
    adapter = LoRAAdapter(model, r=16, alpha=32)
    if init_state is not None:
        # 支持从已有 adapter 热启动/继续训练。
        adapter.load_state_dict(init_state)
    optimizer = torch.optim.AdamW(adapter.param_groups(lr))
    # 梯度检查点降低显存占用；训练结束后会关闭。
    model.model.grad_checkpoint = True
    model.train()

    # prompt 长度一致的样本放在同一个 bucket，prompt 部分无需 padding。
    buckets = defaultdict(list)
    for item in items:
        buckets[len(item.prompt_ids)].append(item)
    print(f"SFT prompt buckets={len(buckets)} "
          f"range={min(buckets)}..{max(buckets)}")

    step = 0
    t0 = time.time()
    loss_history = []
    for epoch in range(1, epochs + 1):
        losses = []  # 当前 epoch 的 per-step loss，用于打印均值
        # Rebuild exact-length batches each epoch.  Shuffling batches rather
        # than walking buckets in sorted order removes the systematic
        # long-prompt -> short-prompt loss discontinuity at epoch boundaries.
        batches = []
        for plen in sorted(buckets):
            # bucket 内先打乱，再按 batch_size 切分。
            bucket = list(buckets[plen])
            rng.shuffle(bucket)
            for i in range(0, len(bucket), batch_size):
                batches.append(bucket[i:i + batch_size])
        # shuffled: 打乱不同长度 batch 的顺序；sorted: 保留短→长顺序。
        if batch_order == "shuffled":
            rng.shuffle(batches)
        elif batch_order != "sorted":
            raise ValueError(f"unknown batch_order: {batch_order}")

        for chunk in batches:
            plen = len(chunk[0].prompt_ids)
            # ids: [B, p+t]；lens: 每条 completion 的真实长度。
            ids, p, lens = _pad_batch(chunk, device)
            # lp[i, j] = 第 i 条样本第 j 个 completion token 的 logprob。
            lp = token_logprobs(model, ids, p, lens)
            # mask 掉 prompt 和 padding，只对 assistant 的 tool-call 计 loss。
            mask = completion_mask(lens, device=device)
            loss = -(lp * mask).sum() / mask.sum().clamp_min(1)
            # 常规优化步骤：清零 → 反传 → 梯度裁剪 → 更新。
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                adapter.trainable_parameters(), 1.0)
            optimizer.step()
            step += 1
            value = float(loss.detach())
            losses.append(value)
            # 记录每个 optimizer step 的指标，供画图和排查。
            loss_history.append({
                "epoch": epoch,
                "step": step,
                "prompt_len": plen,
                "completion_tokens": sum(lens),
                "loss": value,
            })
            if step % 20 == 0:
                print(f"epoch={epoch} step={step} "
                      f"loss={statistics.mean(losses[-20:]):.4f}")
        print(f"epoch {epoch} done loss={statistics.mean(losses):.4f} "
              f"elapsed={(time.time()-t0)/60:.1f} min")
    # 恢复模型设置，切回 eval 模式供后续评估使用。
    model.model.grad_checkpoint = False
    model.eval()
    return adapter, step, loss_history


def _pad_sequence_batch(chunk, device):
    max_len = max(len(x.input_ids) for x in chunk)
    b = len(chunk)
    ids = torch.full((b, max_len), PAD_ID, dtype=torch.long, device=device)
    labels = torch.full((b, max_len), -100, dtype=torch.long, device=device)
    lens = []
    for i, item in enumerate(chunk):
        n = len(item.input_ids)
        lens.append(n)
        ids[i, :n] = torch.tensor(item.input_ids, dtype=torch.long,
                                  device=device)
        labels[i, :n] = torch.tensor(item.labels, dtype=torch.long,
                                      device=device)
    return ids, labels, lens


def train_sft_windows(items, model, tokenizer, device, *, epochs: int,
                      batch_size: int, lr: float, seed: int,
                      init_state: dict | None = None,
                      batch_order: str = "shuffled"
                      ) -> tuple[LoRAAdapter, int, list[dict]]:
    """Teacher-forced multi-turn SFT with labels only on assistant tokens."""
    rng = random.Random(seed)
    adapter = LoRAAdapter(model, r=16, alpha=32)
    if init_state is not None:
        adapter.load_state_dict(init_state)
    optimizer = torch.optim.AdamW(adapter.param_groups(lr))
    model.model.grad_checkpoint = True
    model.train()

    step = 0
    t0 = time.time()
    loss_history = []
    for epoch in range(1, epochs + 1):
        losses = []
        # Sort by sequence length to reduce padding, then shuffle the batch
        # list so epoch boundaries do not reintroduce a length curriculum.
        ordered = sorted(items, key=lambda x: len(x.input_ids))
        batches = [ordered[i:i + batch_size]
                   for i in range(0, len(ordered), batch_size)]
        if batch_order == "shuffled":
            rng.shuffle(batches)
        elif batch_order != "sorted":
            raise ValueError(f"unknown batch_order: {batch_order}")

        for chunk in batches:
            ids, labels, lens = _pad_sequence_batch(chunk, device)
            hidden = hidden_states(model, ids, input_lens=lens)
            positions = torch.arange(ids.shape[1] - 1,
                                     device=device).unsqueeze(0).expand(
                                         ids.shape[0], -1)
            logps = gather_logprobs(model, hidden, positions, ids[:, 1:])
            mask = (labels[:, 1:] != -100).float()
            loss = -(logps * mask).sum() / mask.sum().clamp_min(1.0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                adapter.trainable_parameters(), 1.0)
            optimizer.step()
            step += 1
            value = float(loss.detach())
            losses.append(value)
            loss_history.append({
                "epoch": epoch,
                "step": step,
                "seq_len": int(ids.shape[1]),
                "target_tokens": int(mask.sum().item()),
                "loss": value,
            })
            if step % 20 == 0:
                print(f"epoch={epoch} step={step} "
                      f"loss={statistics.mean(losses[-20:]):.4f}")
        print(f"epoch {epoch} done loss={statistics.mean(losses):.4f} "
              f"elapsed={(time.time()-t0)/60:.1f} min")
    model.model.grad_checkpoint = False
    model.eval()
    return adapter, step, loss_history


def main() -> int:
    """命令行入口：解析参数，训练/加载 adapter，评估 val/test 并写 JSON。"""
    ap = argparse.ArgumentParser()
    # ---- 数据与模型 ----
    ap.add_argument("--model", default=str(paths.MODEL_PATH))
    ap.add_argument("--data", default="data")
    ap.add_argument("--levels", default="L0")
    ap.add_argument("--maps", type=int, default=800,
                    help="每级使用的 map 数")
    # ---- 训练超参数与 SFT 轨迹构造 ----
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--history-window", type=int, default=12)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--recovery-per-task", type=int, default=0,
                    help="每个 task 额外注入的撞墙恢复样本数")
    ap.add_argument("--recovery-depth", type=int, default=1,
                    help="每个恢复状态沿最优路径继续训练的步数")
    # ---- 评估、恢复与输出 ----
    ap.add_argument("--val-limit", type=int, default=10)
    ap.add_argument("--test-limit", type=int, default=10)
    ap.add_argument("--eval-batch-size", type=int, default=1,
                    help="并行评估的独立 agent 数")
    ap.add_argument("--eval-only", action="store_true",
                    help="只加载 --init-adapter 并评估，不训练")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--plot-dir", default=None,
                    help="可选：保存 sft_loss.png 的目录")
    ap.add_argument("--smooth-window", type=int, default=50,
                    help="loss 曲线移动平均窗口")
    ap.add_argument("--batch-order", choices=("shuffled", "sorted"),
                    default="shuffled",
                    help="shuffled: 每个 epoch 打乱长度 batch 顺序；"
                         "sorted: 保留旧的短→长顺序")
    ap.add_argument("--sft-mode", choices=("turn", "window"),
                    default="turn",
                    help="turn: 当前单步 target；window: 多步 teacher-forced SFT")
    ap.add_argument("--window-turns", type=int, default=4,
                    help="window 模式每条样本包含的连续步数")
    ap.add_argument("--window-stride", type=int, default=4,
                    help="window 模式窗口起点间隔")
    ap.add_argument("--save-dir", default="/tmp/opencode/sft_agent")
    ap.add_argument("--json", default="/tmp/opencode/sft_agent.json")
    args = ap.parse_args()

    # levels 支持 "L0,L1" 形式；统一转大写并校验合法性。
    levels = tuple(x.strip().upper() for x in args.levels.split(",")
                   if x.strip())
    bad = [x for x in levels if x not in LEVELS]
    if bad:
        ap.error(f"unknown levels: {bad}")

    print(f"levels={levels} maps_per_level={args.maps} "
          f"history_window={args.history_window}")
    # 模型/tokenizer/device 只加载一次，训练和评估共用。
    model, tokenizer, device = load_model(args.model)
    tie_embeddings(model)

    if args.eval_only:
        # eval-only：不构造训练数据，只加载 adapter（或 base）并评估。
        if args.init_adapter:
            blob = torch.load(args.init_adapter, map_location=device)
            # 兼容两种 checkpoint：{"adapter": state} 或直接存 state。
            adapter = LoRAAdapter(model, r=16, alpha=32)
            adapter.load_state_dict(blob.get("adapter", blob))
            save_path = Path(args.init_adapter)
            print(f"评估 adapter ← {save_path}")
        else:
            adapter = None
            save_path = None
            print("评估 base model（无 adapter）")
        model.eval()
        # 占位变量，保证后面的汇总 JSON 代码在两个分支下都能工作。
        items: list = []
        actions: Counter = Counter()
        n_maps = 0
        loss_history: list[dict] = []
    else:
        # 训练分支：只读 map，轨迹由 build_agent_sft_items 现场生成。
        train_tasks = load_records(
            Path(args.data) / "maps" / "train.jsonl")
        # 每个 level 取固定 maps_per_level 张，并展开成逐步 SFT item/window。
        if args.sft_mode == "window":
            items, actions, n_maps = build_agent_sft_windows(
                train_tasks, tokenizer,
                levels=levels,
                maps_per_level=args.maps,
                window_turns=args.window_turns,
                window_stride=args.window_stride,
                history_window=args.history_window,
                max_seq_len=args.max_seq_len,
                seed=args.seed,
            )
            print(f"maps={n_maps} sft_windows={len(items)} "
                  f"window_turns={args.window_turns} "
                  f"stride={args.window_stride} "
                  f"actions={dict(actions)}")
        else:
            items, actions, n_maps = build_agent_sft_items(
                train_tasks, tokenizer,
                levels=levels,
                maps_per_level=args.maps,
                history_window=args.history_window,
                max_seq_len=args.max_seq_len,
                seed=args.seed,
                recovery_per_task=args.recovery_per_task,
                recovery_depth=args.recovery_depth,
            )
            print(f"maps={n_maps} sft_items={len(items)} "
                  f"actions={dict(actions)}")
        if not items:
            raise RuntimeError("no SFT items generated")

        # 可选：从已有 adapter 热启动。
        init_state = None
        if args.init_adapter:
            blob = torch.load(args.init_adapter, map_location=device)
            init_state = blob.get("adapter", blob)
            print(f"初始化 adapter ← {args.init_adapter}")
        if args.sft_mode == "window":
            adapter, steps, loss_history = train_sft_windows(
                items, model, tokenizer, device,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, seed=args.seed, init_state=init_state,
                batch_order=args.batch_order,
            )
        else:
            adapter, steps, loss_history = train_sft(
                items, model, tokenizer, device,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, seed=args.seed, init_state=init_state,
                batch_order=args.batch_order,
            )
        # 可选：保存 raw + 平滑后的 loss 曲线。
        if args.plot_dir:
            plot_loss(loss_history, args.plot_dir,
                      smooth_window=args.smooth_window)
            print(f"loss plot → {Path(args.plot_dir) / 'sft_loss.png'}")

        # 保存 adapter 和完整配置，便于复现或继续训练。
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / "sft_agent.pt"
        torch.save({
            "adapter": adapter.state_dict(),
            "updates": steps,
            "config": {
                "levels": list(levels),
                "maps_per_level": args.maps,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "history_window": args.history_window,
                "max_seq_len": args.max_seq_len,
                "recovery_per_task": args.recovery_per_task,
                "recovery_depth": args.recovery_depth,
                "smooth_window": args.smooth_window,
                "batch_order": args.batch_order,
                "sft_mode": args.sft_mode,
                "window_turns": args.window_turns,
                "window_stride": args.window_stride,
                "seed": args.seed,
            },
        }, save_path)
        print(f"adapter → {save_path}")

    # Evaluate the exact agent/tool protocol, greedy.
    # 评估阶段统一使用 greedy（temperature=0）和与训练一致的 agent/tool 协议。
    eval_batch = max(1, args.eval_batch_size)
    engine = RolloutEngine(
        model, tokenizer, max_batch=eval_batch,
        max_seq_len=args.max_seq_len, kv_ratio=0.5, device=device)
    policy = ChatPolicy(
        engine, tokenizer,
        Sampling(max_tokens=48, temperature=0.0),
    )
    # val/test 先按 level 选固定数量地图，保证每次评估使用同一批任务。
    val_tasks = load_records(Path(args.data) / "maps" / "val.jsonl")
    test_tasks = load_records(Path(args.data) / "maps" / "test.jsonl")
    # 评估只做推理，不更新参数。
    val = evaluate_agent(
        policy, pick_maps(val_tasks, levels, args.val_limit),
        history_window=args.history_window, split="val",
        batch_size=eval_batch)
    test = evaluate_agent(
        policy, pick_maps(test_tasks, levels, args.test_limit),
        history_window=args.history_window, split="test",
        batch_size=eval_batch)
    print(f"val: {val}")
    print(f"test: {test}")

    # 汇总指标写入 JSON；eval-only 时训练相关字段为空。
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps({
        "maps": n_maps,
        "items": len(items),
        "train_actions": dict(actions),
        "loss_history": loss_history,
        "val": val,
        "test": test,
        "eval_batch_size": eval_batch,
        "adapter": str(save_path) if save_path is not None else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    # 释放 RolloutEngine 占用的显存/KV cache。
    engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
