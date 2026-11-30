# Agentic RL V2 实验报告

> 日期：2026-11-27
> 数据：`data/maps/{train,val,test}.jsonl`
> 模型：Qwen3-0.6B + LoRA
> 初始化：v2 SFT L4 checkpoint
> 最终 adapter：`/tmp/opencode/agentic_rl_v2/grpo/chunk17/grpo_agent.pt`

---

## 1. 实验目标

V2 在相同数据集上重新训练，重点不是改数据，而是改训练流程：

```text
1. 修复 SFT 长度分桶造成的 epoch 边界 loss 阶梯
2. 为 GRPO 增加固定 greedy val 评估
3. 分 chunk 时恢复 optimizer state
4. 同一张 hard map 连续采样两次
```

V1 和 V2 的目录、checkpoint、metrics 完全隔离。

---

## 2. 与 V1 的改动

| 改动 | 解决的问题 | V2 做法 |
|---|---|---|
| SFT batch 顺序 | epoch 结束时长 prompt → 短 prompt 导致 loss 阶梯 | 每个 epoch 对 batch 列表整体 shuffle |
| 固定验证 | 训练中只有训练 map 指标，无法判断策略变化 | 固定 100 张 val maps，每 50 update 做 greedy eval |
| Optimizer resume | 分 chunk 后 AdamW 状态重置 | 从 GRPO checkpoint 恢复 optimizer state |
| 同图重复采样 | 每张 map 只出现一次，无法观察同图适应 | 每张 map 连续 2 次 × G=8 |
| 独立目录 | V1/V2 输出容易混淆 | `experiments/agentic_rl_v2/` 和 `/tmp/opencode/agentic_rl_v2/` |

### 2.1 SFT batch shuffle

V1：

```text
每个 epoch:
短 prompt bucket → ... → 长 prompt bucket
```

下一个 epoch 又从短 bucket 开始，导致 epoch 边界 loss 突然抬升。

V2：

```text
每个 epoch:
按长度分桶
→ bucket 内 shuffle
→ 切成 batch
→ batch 列表整体 shuffle
```

这样保留精确长度分桶，同时消除固定的长→短边界。

### 2.2 固定验证池

V2 使用：

```text
100 张 val maps
每级 20 张
greedy temperature=0
每 50 optimizer updates 评估一次
```

训练结束后才在 test 100 上做最终评估，避免测试集泄漏。

### 2.3 Optimizer resume

V2 GRPO checkpoint 保存：

```text
adapter
optimizer.state_dict()
updates
```

续跑时恢复 optimizer，不再每个 chunk 重新初始化 AdamW。

### 2.4 Same-map 2 × 8

V2 对每张 hard map 连续执行：

```text
repeat 0: G=8 → update
repeat 1: G=8 → update
```

总计：

```text
324 maps × 2 = 648 updates
```

---

## 3. SFT 结果

### 3.1 配置

```text
model:          Qwen3-0.6B + LoRA
batch_order:    shuffled
batch_size:     8
lr:             5e-5
history_window: 12
max_seq_len:    4096
```

课程：

```text
L0 → L1 → L2 → L3 → L4
```

### 3.2 SFT 最终评估

| level | V2 val | V2 test | V1 val/test |
|---|---:|---:|---:|
| L0 | 100/100 | 100/100 | 100/100 |
| L1 | 90/100 | 91/100 | 97/98 |
| L2 | 83/100 | 89/100 | 91/92 |
| L3 | 91/100 | 89/100 | 90/85 |
| L4 | 75/100 | 78/100 | 80/79 |
| **总计** | **439/500** | **447/500** | **458/454** |

V2 SFT 的 L1/L2 比 V1 低。  
batch shuffle 解决了 loss 曲线问题，但单独看 SFT，训练顺序变化带来了质量回退。
这并不代表最终 V2 一定更差，后面 GRPO 会重新优化策略。

### 3.3 SFT loss 曲线

浅色为 per-step loss，深色为 **50-step moving average**（`sft_agent.py` 默认值）。

L0：

![V2 L0 SFT loss](curves/sft/l0_loss.png)

L1：

![V2 L1 SFT loss](curves/sft/l1_loss.png)

L2：

![V2 L2 SFT loss](curves/sft/l2_loss.png)

L3：

![V2 L3 SFT loss](curves/sft/l3_loss.png)

L4：

![V2 L4 SFT loss](curves/sft/l4_loss.png)

L0 的 epoch 1 → epoch 2 边界不再出现 V1 那种固定的长→短阶梯；仍然有局部波动，但不再是固定周期。

---

## 4. GRPO 结果

### 4.1 配置

```text
init adapter:     v2 SFT L4
pool:             data/grpo/l1_l4_pool.json
maps:             324
repeats per map:  2
G:                8
temperature:      0.8
top_p:            0.95
lr:               1e-5
beta:             0
eval every:       50 updates
```

### 4.2 固定 val 100 评估

| update | success | mean steps | collisions |
|---:|---:|---:|---:|
| 50 | 96/100 | 13.8 | 84 |
| 100 | 96/100 | 13.7 | 44 |
| 150 | 96/100 | 13.8 | 52 |
| 200 | 96/100 | 14.1 | 39 |
| 250 | 95/100 | 13.9 | 44 |
| 300 | 95/100 | 14.3 | 45 |
| 350 | 95/100 | 14.1 | 40 |
| 400 | 96/100 | 13.7 | 23 |
| 450 | 97/100 | 13.6 | 28 |
| 500 | 96/100 | 13.8 | 33 |
| 550 | 96/100 | 14.0 | 37 |
| 600 | 96/100 | 13.9 | 34 |

固定 val 的成功率稳定在 95–97%，碰撞数从 84 降到 30 左右。

### 4.3 GRPO 训练曲线

曲线中浅色为原始逐 update 数据，深色为 window=20 的 centered moving average，与 V1 保持一致。
每个 update 使用不同 map（同图 repeat 两次），因此 raw 曲线保留地图级波动。

Mean reward：

![V2 GRPO reward](curves/grpo/grpo_reward.png)

Success：

![V2 GRPO success](curves/grpo/grpo_success.png)

Loss：

![V2 GRPO loss](curves/grpo/grpo_loss.png)

KL：

![V2 GRPO KL](curves/grpo/grpo_kl.png)

固定 val 评估曲线：

![V2 eval success](curves/grpo/eval_success.png)

![V2 eval collisions](curves/grpo/eval_collisions.png)

![V2 eval steps](curves/grpo/eval_steps.png)

### 4.4 最终 L0–L4 结果

| level | V2 val | V2 test | V1 final val/test |
|---|---:|---:|---:|
| L0 | 100/100 | 100/100 | 100/100 |
| L1 | 99/100 | 98/100 | 98/97 |
| L2 | 99/100 | 100/100 | 95/97 |
| L3 | 92/100 | 95/100 | 97/95 |
| L4 | 92/100 | 95/100 | 89/89 |
| **总计** | **482/500** | **488/500** | **478/478** |

相对 V1：

```text
val:  +4
test: +10
```

格式错误：

```text
val:  0
test: 0
```

碰撞：

```text
V2 val:  255
V2 test: 221
```

### 4.5 Same-map repeat 观察

对 324 张 map 比较 repeat 0 和 repeat 1：

| 指标 | repeat 0 | repeat 1 |
|---|---:|---:|
| mean success | 0.742 | 0.760 |
| mean reward | 39.46 | 40.97 |

逐图比较：

```text
repeat 1 更好: 98 张
repeat 1 更差: 73 张
保持不变:     153 张
```

说明同一张图第二次 8 采样有轻微提升，但幅度不大，地图难度和采样噪声仍然占主导。

---

## 5. 成功案例

以下案例均来自 V2 最终 GRPO 模型和 test split。

### L2 success

```text
map:  L2-002510c20e
steps: 16
collisions: 0
```

![V2 L2 success](rollouts/v2_success_L2.gif)

### L3 success

```text
map:  L3-01282703cc
steps: 14
collisions: 0
```

![V2 L3 success](rollouts/v2_success_L3.gif)

### L4 success

```text
map:  L4-02debe65c1
steps: 17
collisions: 0
```

![V2 L4 success](rollouts/v2_success_L4.gif)

---

## 6. 结论

V2 的主要变化不是数据，而是训练过程：

```text
SFT:
  batch shuffle 修复了固定 epoch loss 阶梯；
  但单独 SFT 的 L1/L2 低于 V1。

GRPO:
  固定 val 评估让训练过程可观测；
  optimizer resume 保持 chunk 间连续；
  同图重复采样提供了同图适应信号；
  最终 val/test 都超过 V1。
```

最终结果：

```text
V1: val 478/500, test 478/500
V2: val 482/500, test 488/500
```

需要注意：

- V2 SFT 本身没有全面优于 V1；
- V2 的最终收益来自新的 GRPO 训练流程；
- 同图 repeat 的平均提升较小，不能把它单独解释为大幅策略提升；
- 新障碍物形状、尺寸泛化和 turn-level credit assignment 仍不在本次范围。

---

## 7. 复现

SFT：

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v2/run_sft.sh
```

GRPO：

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v2/run_grpo.sh
```

最终评估：

```bash
CUDA_VISIBLE_DEVICES=2 \
/data/hjt1/anaconda3/envs/minimind/bin/python scripts/sft_agent.py \
  --eval-only \
  --init-adapter /tmp/opencode/agentic_rl_v2/grpo/chunk17/grpo_agent.pt \
  --levels L0,L1,L2,L3,L4 \
  --val-limit 100 --test-limit 100 \
  --eval-batch-size 8 \
  --json /tmp/opencode/agentic_rl_v2/final_eval.json
```
