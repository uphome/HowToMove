# Reports Index

> 项目：静态地图 tool-calling Agent
> 最后更新：2026-12-01

---

## 当前状态

```text
数据：map-only v3，5000 maps
SFT：V3 8-step SFT，val 484/500 / test 477/500
GRPO：V3 failure-pool GRPO（95 maps）
最终 GRPO：val 486/500 (97.2%) / test 488/500 (97.6%)
泛化性：大小零样本 + 同墙新 start/goal 已测；新障碍物形状未测
```

泛化性报告：

```text
reports/GENERALIZATION.md
```

当前主要问题：

```text
L4 test 95/100；V3 final format errors 0 val / 0 test
turn-level credit assignment 仍为轨迹级 advantage
泛化：新障碍物形状/密度尚未测试
```

---

## 1. 数据集

| 文档 | 说明 |
|---|---|
| [`DATASET.md`](DATASET.md) | map-only v3：生成、split、map 唯一性、校验、可视化 |
| [`docs/GRID.md`](../docs/GRID.md) | 四邻域、曼哈顿距离与 detour 的奇偶性 |

核心数据：

```text
data/maps/{train,val,test}.jsonl
data/manifest.json
data/grpo/l1_l4_pool.json
```

---

## 2. Baseline

| 文档 | 说明 |
|---|---|
| [`BASELINE.md`](BASELINE.md) | base Qwen3 在 L0/L1 的完整指标 |

结论：

```text
base L0/L1 success = 0
format errors = 100%
```

---

## 3. SFT（V1 单步）

总览：

| 文档 | 说明 |
|---|---|
| [`SFT/SUMMARY.md`](SFT/SUMMARY.md) | 最终 L4 checkpoint 对 L0–L4 的汇总 |

单级：

```text
SFT/L0.md
SFT/L1.md
SFT/L2.md
SFT/L3.md
SFT/L4.md
SFT/L4_RECOVERY_DEPTH3.md
```

最终 L4 checkpoint：

| level | val | test |
|---|---:|---:|
| L0 | 100/100 | 100/100 |
| L1 | 97/100 | 98/100 |
| L2 | 91/100 | 92/100 |
| L3 | 90/100 | 85/100 |
| L4 | 80/100 | 79/100 |

> 上表是 V1 单步 SFT 的结果；V3 的 4-step / 8-step SFT 见第 8 节。

---

## 4. GRPO（V1 统一）

| 文档 | 说明 |
|---|---|
| [`GRPO/SCREENING.md`](GRPO/SCREENING.md) | L1–L4 greedy 筛选：3200 → 324 hard maps |
| [`GRPO/SIGNAL_L1.md`](GRPO/SIGNAL_L1.md) | L1 SFT 的 G=8 rollout 信号探测 |
| [`GRPO/PILOT_L1.md`](GRPO/PILOT_L1.md) | 早期 L1 GRPO pilot |
| [`GRPO/UNIFIED_CHUNK1.md`](GRPO/UNIFIED_CHUNK1.md) | 统一 GRPO chunk1：训练、reward/KL/loss、失败案例 |
| [`GRPO/UNIFIED_FINAL.md`](GRPO/UNIFIED_FINAL.md) | 统一 GRPO 最终结果：324/324、最终 L0–L4 评估、曲线 |

当前 pool：

```text
L1: 29
L2: 45
L3: 125
L4: 125
total: 324
```

训练覆盖：

```text
324 / 324
```

最终 checkpoint：

```text
/tmp/opencode/grpo_unified_chunk17/grpo_agent.pt
```

---

## 5. 图表

```text
curves/
├── maps/       数据集地图样例
├── sft/        L0–L4 SFT loss
├── grpo/       GRPO reward / KL / loss / success（chunk1 + final, raw + MA20）
└── rollouts/   GRPO chunk1 推理轨迹和 GIF

AGENTIC_RL_V2/curves/    V2 SFT / GRPO 曲线和成功案例
AGENTIC_RL_V3/curves/    V3 4-step / 8-step SFT 与 failure-pool GRPO 曲线
```

---

## 6. 相关代码

```text
scripts/build_maps_v3.py
scripts/check_maps_v3.py
scripts/sft_agent.py
scripts/screen_grpo_maps.py
scripts/build_grpo_pool.py
scripts/train_grpo_agent.py
scripts/render_agent_rollouts.py
experiments/agentic_rl_v2/
experiments/agentic_rl_v3_sft4/
experiments/agentic_rl_v3_sft8/
```

---

## 7. Agentic RL V2

| 文档 | 说明 |
|---|---|
| [`AGENTIC_RL_V2/SUMMARY.md`](AGENTIC_RL_V2/SUMMARY.md) | V2 与 V1 的改动、SFT/GRPO 曲线、成功案例和最终结果 |

## 8. Agentic RL V3

| 文档 | 说明 |
|---|---|
| [`AGENTIC_RL_V3/SUMMARY.md`](AGENTIC_RL_V3/SUMMARY.md) | 4-step / 8-step SFT、失败池筛选和失败池 GRPO 最终结果（含 raw + MA20 曲线） |
