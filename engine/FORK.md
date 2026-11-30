# FORK.md — 引擎核心导入说明

本目录是 `/data/hjt1/cppproject/LLMcpp` **main 分支的核心部分**，
只保留推理/训练真正需要的 `qwen3/` 包，不带 `server.py`、`main.py`、
`bench*.py`、`generate.py`、`test/` 等外围脚本。

| | |
|---|---|
| 上游仓库 | `/data/hjt1/cppproject/LLMcpp` |
| 上游分支 | `main` |
| 上游 commit | `0cdd222`（`feat: 容量不足时强制淘汰缓存（可用性优先）`） |
| 导入时间 | 2026-11-27 |
| 导入方式 | `git archive HEAD qwen3`，只取已提交内容 |

导入后 `paths.py` 把本目录插入 `sys.path`，因此引擎内部
`from qwen3 import ...` 不用改；项目侧通过 `engine_rl.py` 使用。

---

## 目录内容

```
engine/
├── qwen3/               上游核心（模型 / PagedKV / PrefixCache / Scheduler / sampling / Triton kernels）
├── engine_rl.py         项目新增：RL 批量推理接口 RolloutEngine
├── FORK.md              本文件
└── .gitignore           上游自带
```

未导入的上游外围：`server.py`、`main.py`、`generate.py`、
`batched_generate.py`、`bench*.py`、`chat_template.py`、
`README.md`、`API.md`、`PERFORMANCE.md`、`tests/`。
训练侧不需要 HTTP 服务或基准脚本；`qwen3/monitoring.py` 已导入，
用于同进程训练/推理的 JSONL 状态快照。

---

## 上游新增能力（21dae42 → 0cdd222）

### Prefix KV cache（prefill KV 复用）

- `qwen3/prefix_cache.py`：块级链式哈希
  `h_i = blake2b(h_{i-1}, tokens[i*B:(i+1)*B])`，只缓存完整块。
- `KVCachePool`：
  - 块引用计数 `block_refs`；
  - `_prefix_index` / `_cached_lru` / `_children`；
  - 完全命中 / 部分命中 / COW / 链感知 LRU；
  - `evict_cache_for(n)`：容量不足时按需淘汰 `ref=0` 缓存块。
- `Scheduler`：
  - 完全命中且块对齐 → COW 最后一个块，跳过 prefill 直接 decode；
  - 部分命中 → 绑定前缀块，只 prefill 未命中后缀；
  - chunked prefill（`chunk_size`，默认 512）；
  - 容量不足时先淘汰缓存再决定是否拒绝（`evict_on_demand`）。
- `Batch` / `model` / `attention`：
  - `prefill_offset` / `prefill_end`；
  - 显式 `mode`（部分命中的 1-token 后缀不能误判 decode）；
  - position_ids 带前缀偏移；
  - `paged_attention_prefill_from_history`：q=后缀，KV=历史+后缀。
- Triton `flash_attention_prefill_with_history`（已数值测试，当前主路径仍用 PyTorch 参考实现）。

### 其他

- 链感知 LRU：优先淘汰叶节点，避免切断可复用前缀链。
- chunked prefill：长 prompt 切片，与 decode 交替。
- `KVCachePool.cache_evictions` 指标。

---

## 对核心做的本地改动

### 1. `qwen3/model.py`

- **`last_positions`**：`Qwen3ForCausalLM.forward()` 支持只对每个请求的
  指定位置做 `lm_head`。推理只需要最后一个位置，prefill 的
  `(B,S,V)` 降到 `(B,1,V)`（S=256 / V=151936 / bf16 时 622MB → 2.4MB）。
- **`grad_checkpoint`**：`Qwen3Model` 增加训练开关，逐层
  `torch.utils.checkpoint(use_reentrant=False)`，把 B=8 的激活从 GB 级
  压到百 MB 级；推理默认关闭。
- 合并上游 `mode` 参数：`grad_checkpoint` 的 checkpoint 调用也会透传
  `mode`，训练路径 `mode=None`。

### 2. `qwen3/request.py`

- `eos_token_id` 支持 `int | tuple[int, ...]`，同时识别
  `<|im_end|>`（151645）和 `<|endoftext|>`（151643）。
- 新增 `output_logprobs`，`append(token, logprob)` 逐 token 记录
  **采样变换之前**的原始分布 logprob。
- `PREFILLING -> FINISHED` 合法：prefill 采样出的首 token 可能直接 EOS。

### 3. `qwen3/scheduler.py`

- `on_step_done(batch, next_tokens, next_logprobs=None)` 把每步 logprob
  透传到 `Request.append()`，供 GRPO 的 `old_logps` 使用。
- prefill 阶段（含 chunked prefill 最后一段）采样出 EOS 时直接收尾。
- 新增构造参数 `prefix_cache` / `prefix_partial_min` / `evict_on_demand`，
  默认仍兼容上游环境变量，但 `RolloutEngine` 显式传入，避免多个 engine
  共用全局环境变量。
- 新增 `prefix_partial_hits` / `prefix_partial_hit_blocks` 计数。

### 4. `qwen3/attention.py`

- **批 prefill 历史路径的右 pad 修复**：各请求后缀长度不同时，
  `paged_attention_prefill_from_history` 返回 `(1, li, H*D)`，直接
  `torch.cat(dim=0)` 会因 `li` 不一致报错；现在先 `F.pad` 到批内 `S`。
- **只写有效 token**：`c.update()` 只写 `k/v[:, :li]`，不把右 pad 写进
  页表，避免长度不齐的 batch 多占物理页、超出容量预留。

### 5. `qwen3/kernels/paged_attention.py`

- 保留本地 `update_kv_batch` 的 **fused qkv stride 修复**：
  `qkv_proj` 的 `k`/`v` 是融合张量切片，batch 维 stride 不等于
  `num_kv_heads * head_dim`；kernel 显式接收 `k_new/v_new` 的 stride。
  上游后续用另一个等价修复；本地版本已验证，继续保留。

### 6. `engine_rl.py`（项目新增）

- 不经过 HTTP，直接用 `Scheduler` + `KVCachePool` 连续批处理；
- `generate_batch()` 同步等待整组完成，返回 `token_ids + logprobs`；
- `_forward_logits()` 必须传 `mode=batch.mode`，并只算最后位置；
- 前缀缓存开关：`prefix_cache` / `prefix_partial_min` / `chunk_size`；
- 入队时逐个 `Scheduler.add(req, reserved_blocks=...)`，按命中块扣减需求，
  防止 batch 内超卖；
- **权重变更自动失效**：参数 `id/data_ptr/_version` 指纹变化时清空
  prefix cache（`optimizer.step()`、`load_state_dict()` 都会触发），
  避免 GRPO 复用旧策略 KV；
- `clear_prefix_cache()` 手动清空；
- `pool_stats` / `runtime_stats` 暴露命中、淘汰、prefill token 计数。

### 7. `qwen3/monitoring.py`（上游导入 + 适配）

- `snapshot(engine, model_id)`：纯 dict，可直接 `json.dumps`；
- `append_snapshot(path, engine, model_id, **extra)`：训练每个 step 追加
  一行 JSONL；
- `write_snapshot(path, engine, ...)`：覆盖写单个 JSON；
- `RolloutEngine.snapshot()` / `.append_snapshot()` / `.write_snapshot()`
  是实例方法包装，方便训练循环直接调用。

快照字段：

```text
requests:      total / finished / failed / tokens
scheduler:     running / waiting / steps / last_batch_size
kv:            used_ratio / free_blocks / total_blocks / cached_blocks /
               active_blocks / cache_capacity
ttft_s:        p50 / p95 / p99 / count / sum
prefix_cache:  hits / hit_blocks / partial_hits / partial_hit_blocks /
               evictions
gpu:           同进程训练+推理的 allocated / reserved 显存
```

与上游的差异：`prefix_cache` 优先读 `KVCachePool` 的实时计数，并额外
暴露 partial hits；`kv.active_blocks` 单独区分“活跃请求占用”和
“可复用缓存”。

训练循环示例：

```python
engine.append_snapshot(
    "logs/engine.jsonl", model_id="qwen3-0.6b",
    step=update, map_id=rec.id, mean_reward=row["mean_reward"],
)
```

---

## 设计约束（不要改回去）

1. **logprob 必须取原始分布**：训练侧重算的是 `log_softmax(raw_logits)`。
   如果记录温度/top-k 之后的分布，GRPO 第 0 步 ratio 就不等于 1。
2. **推理必须 `no_grad`**：上游已在 `Engine`/图捕获路径补齐；本项目的
   `RolloutEngine.generate_batch` 也整体包了 `torch.no_grad()`。
3. **prefill 只算最后位置**：这是 4GB 卡能跑长 prompt 的关键；
   训练侧走 `grpo/forward.py` 的分块 `lm_head`，不依赖这个参数。
4. **多 EOS**：漏掉 `<|endoftext|>` 会让请求空转到 `max_tokens`，
   生成垃圾 token 直接进入 loss。
5. **`mode` 必须显式传**：前缀缓存部分命中的后缀可能 `S=1` 且
   `seq_len>0`，只靠形状自动判断会误走 decode。
6. **权重更新必须清缓存**：`RolloutEngine` 已做自动指纹检测；如果绕过
   它直接改模型，请手动 `clear_prefix_cache()`。
7. **缓存容量是可用性优先**：`evict_cache_for()` 只淘汰 `ref=0` 的块，
   活跃请求持有的块（包括当前命中的前缀）不会被淘汰。

---

## 训练侧适配

上游 main 把 q/k/v 融合成 `qkv_proj`、gate/up 融合成 `gate_up_proj`，
因此 `grpo/adapter.py` 的 LoRA 目标为：

```python
DEFAULT_TARGETS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")
```

`FullFTAdapter.tie_embeddings()` 不受影响（Qwen3-0.6B 仍是 tied embedding）。

### 前缀缓存默认值

`RolloutEngine` 默认：

```text
prefix_cache      = True
prefix_partial_min = 1024
chunk_size         = 0
evict_on_demand    = True
auto_invalidate_cache = True
```

- `prefix_partial_min=1024` 与上游一致：短前缀回退全量 prefill，避免负优化；
- 想强制短前缀也走部分命中（实验/长历史）可传 `prefix_partial_min=0`；
- `chunk_size=0` 保持原有整段 prefill 行为，需要时再开 chunked prefill。

---

## 已验证

- CPU：`python -m pytest -q` → **115 passed**
  （新增 `test_engine_prefix_cache.py`：完全/部分命中、1-token 后缀、
  权重变更失效、手动清空、容量淘汰、chunked prefill 组合；
  `test_engine_monitoring.py`：快照字段、JSONL 追加、覆盖写）。
- GPU：`scripts/calibrate_logprob.py --level L4 --seed 114` → PASS
  （max|Δ| < 1e-2）。
- GPU：真实 Qwen3-0.6B + `ChatPolicy` 多轮 rollout，prefix cache 部分命中
  正常，输出与 cache off 在 greedy 下一致（短序列）。
- `scripts/bench_prefix_cache.py`（L4 12 轮，max_tokens=8）：

```text
off     mean 281.8ms  prefill 21336  hit_blocks    0
on0     mean 278.0ms  prefill  1560  hit_blocks 1234  same 12/12
on1024  mean 273.2ms  prefill 12472  hit_blocks  552  same 12/12
```

> 结论：prefill token 数大幅下降（on0 约 13.7x），但 **wall time 只小幅
> 改善**——当前 eager 引擎在 0.6B/短输出场景下更受 kernel launch /
> Python 开销限制，而不是 FLOPs。prefix cache 的主要价值是长上下文和
> 后续 kernel/fusion 优化；默认 1024 阈值避免短前缀负优化。

> 数值说明：部分命中走 PyTorch 历史拼接 attention，与全量 flash/SDPA
> 不是 bit 级一致；长 prompt 下 engine vs SDPA 的 bf16 差异本身就会增大
> （cache off 也存在），GRPO clip=0.2 可以覆盖。需要严格 T2 时可用
> `prefix_cache=False` 或 `prefix_partial_min` 提高阈值。

> 运行环境：`conda activate minimind`（Python 3.10 / torch 2.2.2+cu118 /
> transformers 4.57.6 / triton 2.2.0）。Triton 需要时设置
> `TRITON_PTXAS_PATH=/data/hjt1/anaconda3/envs/cuda_learn/bin/ptxas`。
