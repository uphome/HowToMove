# Agentic RL V3.8：8-step SFT

> 从 V3 4-step SFT checkpoint 继续训练。
> 目标：把连续 8 步 teacher-forced tool-call 作为一个 SFT 样本。

## 配置

```text
init adapter: /tmp/opencode/agentic_rl_v3_sft4/sft4/sft_agent.pt
levels:       L0,L1,L2,L3,L4
maps:         800 / level
window:       8 turns
stride:       8
epochs:       1
batch size:   4
lr:           1e-5
history:      12
max seq len:  4096
```

## 输出

```text
/tmp/opencode/agentic_rl_v3_sft8/sft8/sft_agent.pt
/tmp/opencode/agentic_rl_v3_sft8/sft8/sft8.json
/tmp/opencode/agentic_rl_v3_sft8/sft8/curves/sft_loss.png
```

## 运行

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v3_sft8/run_sft8.sh
```

## 后续

8-step SFT 完成后，对 train maps 做 greedy screening，保留 failure maps 作为
下一轮 GRPO 的 hard pool。
