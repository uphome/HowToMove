<div align="center">

<h1>HowToMove</h1>

<p><strong>A Practical Study of Agentic Reinforcement Learning</strong></p>

<p>
  <code>Qwen3-0.6B</code> ·
  <code>Tool Calling</code> ·
  <code>SFT</code> ·
  <code>GRPO</code> ·
  <code>Custom Qwen3 Inference Engine</code>
</p>

<a href="reports/curves/rollouts/grpo_final_L4.gif">
  <img src="reports/curves/rollouts/grpo_final_L4.gif"
       alt="L4 success case" width="520">
</a>

<p><sub>GRPO final policy · L4 hard map · 12 steps · 0 collisions</sub></p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#key-results">Results</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="reports/INDEX.md">Reports</a> ·
  <a href="docs/PLAYGROUND.md">Playground</a>
</p>

</div>

---

## Overview

HowToMove 是一个面向 **Agentic Reinforcement Learning** 的实践项目。

项目在确定性迷宫环境中，把 Qwen3-0.6B 作为 Agent：模型每一步生成
`move(direction)` tool call，环境返回紧凑的 JSON 结果；模型需要根据静态地图、
历史动作和环境反馈调整后续决策，并在撞墙或走错后恢复。

与单轮问答不同，这里优化的是**一条完整的多步交互轨迹**，而不是一次性的
文本回答。项目围绕三个问题展开：

1. **Tool-use Learning**：如何通过 SFT 让小模型学会可靠的 tool protocol
   和基本导航策略？
2. **Policy Optimization**：如何利用环境奖励和 GRPO 改善多步决策、
   减少撞墙循环？
3. **Generalization**：学到的策略能否迁移到未见过的地图尺寸、障碍布局和
   起终点配置？

| 维度 | 设计 |
|---|---|
| Environment | 训练默认 12×12 确定性迷宫，`max_steps=30`，完整地图放在 system prompt |
| Agent | Qwen3-0.6B + LoRA，单工具 `move(direction)` |
| Training | BFS 轨迹 SFT 冷启动 → hard/failure map mining → GRPO |
| Reward | 步数惩罚 + BFS 距离塑形 + 碰撞惩罚 + 到达奖励 |
| Evaluation | held-out maps、level、地图尺寸、start/goal |
| Engineering | 自定义 Qwen3 推理引擎、批量 rollout、paged/prefix KV cache |

> 这是一个**受控、单工具、确定性环境**下的 Agentic RL 实践，不是通用自主
> 智能体，也不是 RLHF。完整定位见 [`docs/POSITIONING.md`](docs/POSITIONING.md)。

---

## Key Results

V3 final GRPO 在 held-out test 上达到 **488/500 (97.6%)**，validation
**486/500 (97.2%)**，L4 test **95/100 (95.0%)**。

| Metric | V3 Final GRPO |
|---|---:|
| Validation | **486 / 500 (97.2%)** |
| Test | **488 / 500 (97.6%)** |
| L4 Test | **95 / 100 (95.0%)** |
| Format errors | 0 val / 0 test |
| vs V3 8-step SFT | test **+11** |
| vs V2 final | test 持平，val **+4** |

三轮实验的最终结果：

| Version | Main changes | SFT Test | Final GRPO val / test |
|---|---|---:|---:|
| V1 | 单步 SFT + 324 hard maps | 454/500 | 478 / 478 |
| V2 | batch shuffle、固定 val、optimizer resume、同图 2×8 | 447/500 | 482 / 488 |
| V3 | 4/8-step SFT + 95 张 failure maps | 477/500 (8-step) | **486 / 488** |

V3 的关键变化：

- 从单步监督扩展到 **4-step / 8-step teacher-forced SFT window**；
- 对 3200 张 train maps 做 greedy screening，保留 **95 张失败地图**；
- 在失败池上做 GRPO（95 maps × G=8 × 1 次）；
- 相对 V3 8-step SFT，test **477 → 488**，L4 test **90 → 95**。

需要强调：V3 的 test 488 与 V2 持平，提升主要体现在 val、L4 和
“8-step SFT → GRPO”这一阶段。详细结果见
[`reports/AGENTIC_RL_V3/SUMMARY.md`](reports/AGENTIC_RL_V3/SUMMARY.md)。

---

## System Architecture

系统有两个相互嵌套的循环：

- **Agent loop（每个 turn）**：Agent 生成 tool call → 环境执行 → 返回 tool
  result → Agent 继续决策；
- **Training loop（每个 update）**：SFT → hard/failure map mining → GRPO
  rollout → 轨迹奖励/优势 → LoRA 更新。

```mermaid
flowchart LR
    subgraph Train["Training loop"]
        M["Map-only dataset"] --> B["BFS trajectory builder"]
        B --> S["SFT cold start"]
        S --> H["Hard / failure map mining"]
        H --> G["GRPO rollouts"]
        G --> A["Group-relative advantage"]
        A --> U["LoRA update"]
        U -.-> G
    end

    subgraph Run["Agent loop"]
        AG["Agent runtime"] -->|"move(direction)"| ENV["Maze environment"]
        ENV -->|"tool result JSON"| AG
    end

    G --- AG
    AG --- E["Qwen3 inference engine"]
```

| Module | Responsibility | Entry |
|---|---|---|
| Maze Environment | 状态转移、碰撞检测、距离场、奖励 | [`env/maze.py`](env/maze.py) |
| Agent Runtime | 多轮消息、tool call 执行、history 管理 | [`agent/runtime.py`](agent/runtime.py) |
| Training Pipeline | SFT、GRPO、multi-step trainer | [`scripts/`](scripts/)、[`grpo/`](grpo/) |
| Inference Engine | 批量生成、logprob、KV cache、调度 | [`engine/`](engine/)、[`engine/FORK.md`](engine/FORK.md) |

一次 turn 的协议：

```text
system: static map + tool contract
user:   Begin the maze.

assistant: <tool_call>move(up)</tool_call>
tool:      {"moved":"up","ok":true,"pos":[2,1],"blocked":false,...}

assistant: ...
```

---

## Training Pipeline

### Stage 1 — SFT Cold Start

用 BFS 从 goal 反向计算距离场，沿距离场下降生成最短路径轨迹。轨迹展开时
每一步都构造成一个 SFT item：

```text
prompt: system(map) + "Begin the maze." + 前 k 步 assistant/tool 历史
target: 第 k+1 步的 move tool call
```

- 最短路径会在多个最优邻居之间随机选择，避免固定方向偏置；
- 可选注入撞墙 recovery 样本，训练模型读取 `blocked` 反馈并恢复；
- loss 只计算 assistant tool call 和 EOS，system/user/tool result 全部 mask；
- V1/V2 使用单步 item；V3 把连续 4/8 步 teacher-forced 交互打包成一个
  window，但 loss 仍然只算 assistant tool call。

### Stage 2 — GRPO

从 SFT adapter 初始化，在同一张 map 上采样 G 条完整轨迹（默认 G=8）：

```text
R_i = sum(step_rewards in trajectory i)
A_i = (R_i - group_mean) / group_std
```

每条轨迹的所有 turn、每个 turn 的所有 completion token 共享同一个
trajectory-level advantage。训练使用 PPO-style ratio clipping，当前
`beta=0`，KL 只作为诊断量。hard/failure map mining 用于把训练集中在
仍有失败信号的 map 上。

```text
Map-only data → BFS trajectories → SFT → hard/failure mining → GRPO → evaluation
```

代码入口：

```text
scripts/sft_agent.py             SFT + evaluation
scripts/train_grpo_agent.py      multi-step GRPO
agent/sft_data.py                SFT trajectory/item construction
grpo/multistep.py                multi-step GRPO trainer
```

---

## Core Components

### Dataset

当前只保存 **Map**，不保存轨迹：

```text
Map = width + height + sorted absolute walls + start + goal
```

- 规模：train 4000 / val 500 / test 500，L0–L4 每级均衡；
- 唯一性由内容哈希决定，L1–L4 按具体 wall set 隔离，L0 按 map 划分；
- BFS 距离场在加载时重算，不写入文件。

详见 [`reports/DATASET.md`](reports/DATASET.md) 和
[`docs/GRID.md`](docs/GRID.md)。

### Reward

| Event | Reward |
|---|---:|
| 每一步 | `-0.1` |
| BFS 距离减少 / 增加 | `+1.0 / -1.0` per cell |
| 撞墙或越界 | `-2.0` |
| 到达 goal | `+50.0` |
| 非法 tool call | `-10.0` |

当前重复访问惩罚关闭；轨迹奖励是各步 reward 之和。

### Agent Runtime

- system prompt 包含完整静态地图、坐标约定和 tool contract；
- 后续 turn 只追加 compact tool result，不重复地图；
- 默认保留最近 `history_window=12` 轮 assistant/tool 消息；
- 同时支持单轨迹 `MazeAgent` 和批量 `AgentGroup`。

详见 [`docs/AGENT.md`](docs/AGENT.md)。

### Inference Engine

项目使用基于 Qwen3 的自定义推理引擎，服务于 SFT 评估、GRPO rollout 和
Playground：

- paged KV cache 与 block-level prefix cache；
- 多轮 tool call 的 prompt 是逐步增长的前缀，可复用前一轮 prefill KV；
- chunked prefill + scheduler，支持批量生成与 logprob 返回；
- Triton kernel 实验路径与 PyTorch 参考实现。

训练更新权重后会清理/失效 prefix cache，避免复用旧策略的 KV。
详见 [`engine/FORK.md`](engine/FORK.md)。

---

## Experiments

### V1 — Single-step SFT + Hard-map GRPO

单步 SFT 冷启动，再用 324 张 hard maps 做统一 GRPO。最终 val/test 均为
478/500，L4 从 80/79 提升到 89/89。

### V2 — Training Pipeline Fixes

不改变数据，重点修复训练流程：

- SFT batch order 每个 epoch 整体 shuffle；
- GRPO 增加固定 val 100 greedy 评估；
- 分 chunk 续跑时恢复 AdamW optimizer state；
- 同一张 hard map 连续采样 2 × G=8。

最终 val **482/500**，test **488/500**。

### V3 — Multi-step SFT + Failure Pool

4-step SFT → 8-step SFT → 3200 张 train maps greedy screening → 95 张 failure
maps → failure-pool GRPO。4-step SFT val/test 为 485/475，8-step 为 484/477；
最终 GRPO val **486/500**，test **488/500**，L4 test **95/100**。

### Generalization

V1 final GRPO checkpoint 的零样本尺寸测试（固定 `max_steps=30`；V3 尚未重跑该组实验）：

| size | L0 | L4 | total |
|---|---:|---:|---:|
| 8×8 | 100/100 | 86/100 | 186/200 |
| 10×10 | 100/100 | 87/100 | 187/200 |
| 12×12 | 99/100 | 84/100 | 183/200 |
| 16×16 | 97/100 | 84/100 | 181/200 |
| 20×20 | 93/100 | 77/100 | 170/200 |

延长步数预算后 16×16 和 20×20 的 L4 都能恢复到 93/100。同墙换 start/goal
的 L4 结果为 68/75 (90.7%)。全新的障碍物形状、密度和复杂连通墙尚未测试。

详见 [`reports/GENERALIZATION.md`](reports/GENERALIZATION.md)。

---

## Quick Start

需要可用的 PyTorch 环境和 Qwen3-0.6B 权重；模型路径可通过
`AGENTICRL_MODEL` 或 `paths.py` 配置。

```bash
# 1) 指定 base model（也可直接修改 paths.py）
export AGENTICRL_MODEL=/path/to/Qwen3-0.6B

# 2) 评估已有 adapter（greedy）
python scripts/sft_agent.py \
  --eval-only \
  --init-adapter /path/to/grpo_agent.pt \
  --levels L0,L1,L2,L3,L4 \
  --val-limit 100 --test-limit 100 \
  --eval-batch-size 8 \
  --json /tmp/opencode/final_eval.json

# 3) SFT
python scripts/sft_agent.py \
  --levels L0 --maps 100 --epochs 1 \
  --batch-size 8 --lr 5e-5

# 4) GRPO
python scripts/train_grpo_agent.py \
  --init-adapter /path/to/sft_agent.pt \
  --pool data/grpo/l1_l4_pool.json \
  --updates 10 --g 8

# 5) Playground
python -m env.ui --open
```

完整 V3 流程的脚本在 [`experiments/`](experiments/)：

```bash
./experiments/agentic_rl_v3_sft4/run_sft4.sh
./experiments/agentic_rl_v3_sft8/run_sft8.sh
./experiments/agentic_rl_v3_sft8/run_grpo_failed.sh
```

实验脚本默认使用本地 checkpoint 路径，运行前请按 `experiments/*/README.md`
和 `paths.py` 调整。

---

## Maze Playground

Playground 提供浏览器内的地图编辑和实时 Agent 执行：

```bash
python -m env.ui --open
```

```text
http://127.0.0.1:7861/playground
```

![Maze Playground UI](reports/curves/ui/maze_playground.jpg)

支持自由画墙、设置 start/goal、导入/导出地图、调整模型与采样参数，并实时
查看 tool call、位置、reward、碰撞和轨迹。详见
[`docs/PLAYGROUND.md`](docs/PLAYGROUND.md)。

---

## Project Structure

```text
agent/                 Agent runtime / policy / group rollout
env/                   Maze environment + Playground UI
engine/
├── engine_rl.py       RolloutEngine: batch generation + logprobs
├── qwen3/             Qwen3 model, paged KV / prefix cache, scheduler, kernels
└── FORK.md            Engine import and local changes
grpo/                  LoRA adapter, GRPO loss, multi-step trainer
scripts/               Data build, SFT, GRPO, evaluation, rendering
experiments/           V2/V3 configs and run scripts
data/
├── maps/              map-only v3: train/val/test jsonl
├── manifest.json
└── grpo/              hard-map pool
docs/                  positioning, agent, grid, playground
reports/               experiment reports and curves
test_*.py              unit tests
```

---

## Documentation

| Document | Description |
|---|---|
| [`reports/INDEX.md`](reports/INDEX.md) | 全部实验报告索引 |
| [`reports/AGENTIC_RL_V3/SUMMARY.md`](reports/AGENTIC_RL_V3/SUMMARY.md) | V3：8-step SFT + failure-pool GRPO |
| [`reports/AGENTIC_RL_V2/SUMMARY.md`](reports/AGENTIC_RL_V2/SUMMARY.md) | V2：训练流程修复 |
| [`reports/SFT/SUMMARY.md`](reports/SFT/SUMMARY.md) | V1 单步 SFT 各级结果与 loss |
| [`reports/GRPO/UNIFIED_FINAL.md`](reports/GRPO/UNIFIED_FINAL.md) | V1 统一 GRPO 结果 |
| [`reports/DATASET.md`](reports/DATASET.md) | 地图生成、split、唯一性与校验 |
| [`reports/GENERALIZATION.md`](reports/GENERALIZATION.md) | 尺寸、start/goal 泛化测试 |
| [`docs/POSITIONING.md`](docs/POSITIONING.md) | Agentic RL 定位与形式化描述 |
| [`docs/AGENT.md`](docs/AGENT.md) | Agent runtime 与 tool protocol |
| [`docs/GRID.md`](docs/GRID.md) | 四邻域、曼哈顿距离与 detour |
| [`docs/PLAYGROUND.md`](docs/PLAYGROUND.md) | Maze Playground 使用说明 |
| [`engine/FORK.md`](engine/FORK.md) | 推理引擎结构与本地改动 |

---

## Limitations & Future Work

- **Environment diversity**：当前墙体由竖墙、L 型墙、U 型墙随机组合；还需要
  复杂连通墙、窄走廊、房间、不同障碍密度和更大尺寸。
- **Model capacity**：Qwen3-0.6B 的长轨迹规划和 OOD 能力有限，更大模型、
  更多 multi-step 数据和更大规模训练仍是后续方向。
- **Observation design**：当前是完整静态地图 + tool result，没有局部邻域/
  射线观测；需要研究局部观测和显式地图表示的影响。
- **Reasoning**：`enable_thinking=False`，模型直接生成 tool call；显式规划、
  反思和 thinking 训练尚未系统评估。
- **Credit assignment**：当前是 trajectory-level GRPO，所有 turn 共享一个
  advantage；turn-level return-to-go、process reward 或 GSIPO 仍是后续工作。
- **Generalization**：新障碍物形状、密度和复杂连通结构尚未做完整测试。

---

## References & Acknowledgements

- [Qwen3](https://github.com/QwenLM/Qwen3) — base language model.
- [Qwen3-engine-from-scratch](https://github.com/uphome/Qwen3-engine-from-scratch)
  — inference engine foundation; `engine/` keeps the core and local RL changes.
- [DeepSeekMath](https://arxiv.org/abs/2402.03300) — GRPO.
- [DAPO](https://arxiv.org/abs/2503.14476) — token-level normalization used in
  the GRPO loss.
- 项目内的 Agent runtime、SFT/GRPO 训练、评估、可视化和 Playground 代码均
  围绕该推理引擎构建。
