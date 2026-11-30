# Agentic RL V3：4-step SFT

> 从 V2 SFT L4 checkpoint 继续训练，不从头训练。
> 目标：把连续 4 步 teacher-forced tool-call 作为一个 SFT 样本。

## 配置

```text
init adapter: /tmp/opencode/agentic_rl_v2/sft/l4/sft_agent.pt
levels:       L0,L1,L2,L3,L4
maps:         800 / level
window:       4 turns
stride:       4
epochs:       1
batch size:   4
lr:           2e-5
history:      12
max seq len:  4096
```

## 样本形态

```text
system + user
+ 之前的 assistant/tool 历史
+ 连续 4 组 assistant/tool 交互
```

只有 4 个 target assistant tool call 和 EOS 计算 loss；
system、user、tool result 全部 mask。

## 输出

```text
/tmp/opencode/agentic_rl_v3_sft4/sft4/sft_agent.pt
/tmp/opencode/agentic_rl_v3_sft4/sft4/sft4.json
/tmp/opencode/agentic_rl_v3_sft4/sft4/curves/sft_loss.png
```

## 运行

```bash
CUDA_VISIBLE_DEVICES=2 ./experiments/agentic_rl_v3_sft4/run_sft4.sh
```
