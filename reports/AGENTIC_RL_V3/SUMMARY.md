# Agentic RL V3：4-step → 8-step SFT → 失败池 GRPO

> 日期：2026-11-30
> 数据：`data/maps/{train,val,test}.jsonl`
> 模型：Qwen3-0.6B + LoRA
> 起点：V2 SFT L4
> 最终 adapter：`/tmp/opencode/agentic_rl_v3_sft8/grpo/final/grpo_agent.pt`

---

## 1. 实验流程

```text
V2 SFT L4
  ↓
V3 4-step SFT
  ↓
V3 8-step SFT
  ↓
8-step SFT 对 3200 张 train maps 做 greedy screening
  ↓
95 张 failure maps
  ↓
失败池 GRPO（95 maps × G=8 × 1 次）
```

这次不记录引擎运行状态。

---

## 2. 4-step 与 8-step SFT

### 4-step SFT

```text
init:        V2 SFT L4
window:      4 turns
stride:      4
maps:        4000
epochs:      1
batch size:  4
lr:          2e-5
```

结果：

| level | val | test |
|---|---:|---:|
| L0 | 100/100 | 100/100 |
| L1 | 100/100 | 98/100 |
| L2 | 95/100 | 99/100 |
| L3 | 97/100 | 93/100 |
| L4 | 93/100 | 85/100 |
| **总计** | **485/500** | **475/500** |

checkpoint：

```text
/tmp/opencode/agentic_rl_v3_sft4/sft4/sft_agent.pt
```

loss 曲线：浅色为 per-step loss，深色为 **50-step moving average**。

![V3 4-step SFT loss](curves/sft4/sft_loss.png)

### 8-step SFT

```text
init:        4-step SFT
window:      8 turns
stride:      8
maps:        4000
sft windows: 4509
epochs:      1
batch size:  4
lr:          1e-5
```

结果：

| level | val | test |
|---|---:|---:|
| L0 | 100/100 | 100/100 |
| L1 | 100/100 | 99/100 |
| L2 | 94/100 | 95/100 |
| L3 | 98/100 | 93/100 |
| L4 | 92/100 | 90/100 |
| **总计** | **484/500** | **477/500** |

checkpoint：

```text
/tmp/opencode/agentic_rl_v3_sft8/sft8/sft_agent.pt
```

loss 曲线：同样为 per-step loss + **50-step moving average**。

![V3 8-step SFT loss](curves/sft8/sft_loss.png)

相对 4-step：

```text
val:  -1
test: +2
L4 test: 85 -> 90
```

---

## 3. 8-step SFT 失败地图筛选

对 3200 张 train maps（L1–L4）做 greedy screening：

```text
screened: 3200
easy:     3105
hard:       95
```

按 level：

| level | easy | hard |
|---|---:|---:|
| L1 | 796 | 4 |
| L2 | 779 | 21 |
| L3 | 772 | 28 |
| L4 | 758 | 42 |
| **总计** | **3105** | **95** |

格式错误：

```text
1 个
```

失败池：

```text
/tmp/opencode/agentic_rl_v3_sft8/grpo/failed_pool.json
```

---

## 4. 失败池 GRPO

配置：

```text
init adapter:  V3 8-step SFT
maps:          95 failure maps
G:             8
repeats/map:   1
updates:       95
temperature:   0.8
top_p:         0.95
lr:            1e-5
beta:          0
eval every:    20 updates
```

固定 val 100 greedy 评估：

| update | success | mean steps | collisions |
|---:|---:|---:|---:|
| 20 | 95/100 | 13.3 | 113 |
| 40 | 95/100 | 13.3 | 90 |
| 60 | 95/100 | 13.3 | 80 |
| 80 | 95/100 | 13.3 | 76 |

训练过程中 success 稳定在 95/100，碰撞数持续下降。

GRPO 训练曲线使用与 V1/V2 一致的 **raw + centered MA20**：浅色为逐 update
原始值，深色为窗口 20 的 centered moving average。固定 val 只有 4 个评估点，
因此保留原始点，不做平滑。

Mean reward：

![V3 failed-pool GRPO reward](curves/grpo/grpo_reward.png)

Success：

![V3 failed-pool GRPO success](curves/grpo/grpo_success.png)

Loss：

![V3 failed-pool GRPO loss](curves/grpo/grpo_loss.png)

KL：

![V3 failed-pool GRPO KL](curves/grpo/grpo_kl.png)

固定 val 曲线（原始点，不平滑）：

![V3 failed-pool eval success](curves/grpo/eval_success.png)

![V3 failed-pool eval collisions](curves/grpo/eval_collisions.png)

---

## 5. 最终结果

| level | 8-step SFT val/test | failed-pool GRPO val/test |
|---|---:|---:|
| L0 | 100/100 | **100/100** |
| L1 | 100/99 | **99/98** |
| L2 | 94/95 | **97/98** |
| L3 | 98/93 | **98/97** |
| L4 | 92/90 | **92/95** |
| **总计** | **484/477** | **486/488** |

最终：

```text
val:  486/500 = 97.2%
test: 488/500 = 97.6%
```

相对 8-step SFT：

```text
val:  +2
test: +11
```

提升主要来自：

```text
L4 test: 90 -> 95
L3 test: 93 -> 97
L2 test: 95 -> 98
```

碰撞数：

```text
8-step SFT:  val 401, test 537
GRPO:        val 240, test 231
```

格式错误：

```text
val:  0
test: 0
```

---

## 6. 与 V2 对比

| 模型 | val | test |
|---|---:|---:|
| V2 final GRPO | 482/500 | 488/500 |
| V3 failed-pool GRPO | **486/500** | **488/500** |

V3 与 V2 的 test 相同，val 提升 4 个任务。V3 的 L4 test 为 95/100，V3 的 L2/L3 也高于 V2。

---

## 7. 复现

4-step SFT：

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v3_sft4/run_sft4.sh
```

8-step SFT：

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v3_sft8/run_sft8.sh
```

失败池 GRPO：

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v3_sft8/run_grpo_failed.sh
```

最终评估：

```bash
CUDA_VISIBLE_DEVICES=2 \
/data/hjt1/anaconda3/envs/minimind/bin/python scripts/sft_agent.py \
  --eval-only \
  --init-adapter /tmp/opencode/agentic_rl_v3_sft8/grpo/final/grpo_agent.pt \
  --levels L0,L1,L2,L3,L4 \
  --val-limit 100 --test-limit 100 \
  --eval-batch-size 8 \
  --json /tmp/opencode/agentic_rl_v3_sft8/grpo/final_eval.json
```
