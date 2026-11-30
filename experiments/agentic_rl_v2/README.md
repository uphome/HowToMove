# Agentic RL v2

> 独立于第一轮 SFT/GRPO 的新训练实验。
> 数据仍使用 `data/maps/{train,val,test}.jsonl` 和
> `data/grpo/l1_l4_pool.json`。

## 与 v1 的区别

```text
1. SFT batch 顺序：
   不再每个 epoch 固定按 prompt 长度从短到长；
   每个 epoch 对 batch 列表整体 shuffle。

2. GRPO 固定评估：
   使用 100 张固定 val maps，每 50 个 optimizer update
   做一次 greedy 评估；
   test 100 只在训练结束后评估一次。

3. GRPO optimizer resume：
   分 chunk 训练时恢复 AdamW optimizer state。

4. same-map repeat：
   每张 hard map 连续采样两次，每次 G=8；
   即每张 map 产生两个 optimizer update。
```

第 5 项 turn-level credit assignment / GSIPO 不在本次范围。

## 目录

```text
experiments/agentic_rl_v2/
├── config.json
├── eval_pool_val_100.json
├── run_sft.sh
├── run_grpo.sh
└── README.md
```

模型输出：

```text
/tmp/opencode/agentic_rl_v2/
├── sft/
│   ├── l0/
│   ├── l1/
│   ├── l2/
│   ├── l3/
│   └── l4/
├── smoke_sft/
├── smoke_grpo/
├── grpo/
│   ├── progress.json
│   ├── chunk1/
│   ├── chunk2/
│   └── ...
└── final_eval.json
```

## 运行 SFT

```bash
cd /data/hjt1/HowToMove
CUDA_VISIBLE_DEVICES=1 ./experiments/agentic_rl_v2/run_sft.sh
```

SFT 是顺序课程：

```text
L0 -> L1 -> L2 -> L3 -> L4
```

每级配置：

| level | epochs | recovery_per_task | init |
|---|---:|---:|---|
| L0 | 2 | 0 | base |
| L1 | 1 | 2 | L0 |
| L2 | 2 | 2 | L1 |
| L3 | 2 | 2 | L2 |
| L4 | 2 | 2 | L3 |

SFT 使用：

```text
batch_order = shuffled
```

## 运行 GRPO

SFT L4 完成后再启动：

```bash
cd /data/hjt1/HowToMove
CUDA_VISIBLE_DEVICES=1 ./experiments/agentic_rl_v2/run_grpo.sh
```

GRPO 配置：

```text
init:             v2 SFT L4
pool:             data/grpo/l1_l4_pool.json
maps:             324
repeats per map:  2
updates:          648
G:                8
temperature:      0.8
top_p:            0.95
lr:               1e-5
eval every:       50 updates
eval pool:        100 val maps
optimizer resume: yes
```

最终评估单独运行：

```bash
CUDA_VISIBLE_DEVICES=1 \
/data/hjt1/anaconda3/envs/minimind/bin/python scripts/sft_agent.py \
  --eval-only \
  --init-adapter /tmp/opencode/agentic_rl_v2/grpo/chunk17/grpo_agent.pt \
  --levels L0,L1,L2,L3,L4 \
  --val-limit 100 --test-limit 100 \
  --eval-batch-size 8 \
  --json /tmp/opencode/agentic_rl_v2/final_eval.json
```

## 评估口径

周期评估使用：

```text
固定 val 100
每级 20 张
greedy temperature=0
```

训练结束后：

```text
val 100 + test 100
```

test 不在训练过程中用于选模。
