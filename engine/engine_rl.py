"""RolloutEngine — RL 训练用的进程内批量推理接口。

只依赖 ``engine/qwen3`` 核心（模型 / PagedKV / Scheduler / sampling），
不经过 HTTP，也不带 server / bench 等外围脚本：

    engine = RolloutEngine(model, tokenizer, max_batch=8, max_seq_len=768)
    samples = engine.generate_batch(prompt_ids_list, Sampling(max_tokens=48))
    # samples[i].token_ids / .logprobs / .finish_reason

设计要点：
  - 同一个 Scheduler + PagedKVCachePool，一次 generate_batch 内连续批处理；
  - 模型对象由训练侧注入，optimizer.step() 后下一次 rollout 自动是新策略；
  - logprob 取**温度/截断之前**的原始 log_softmax，训练侧直接当 old_logps；
  - top_k=0 / top_p=1 时走 torch.multinomial，避免对 15 万词表做 full topk；
  - prefix KV cache：同一 token 前缀的块级哈希复用；训练侧通过参数版本
    指纹自动失效，避免 optimizer.step() 后复用旧策略的 KV。
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from qwen3 import KVCachePool, Qwen3Config, Qwen3ForCausalLM, Scheduler
from qwen3 import load_weights_from_safetensors
from qwen3.request import Request
from qwen3.sampling import sample_tokens

BLOCK_SIZE = 16
EOS_TOKEN_IDS = (151645, 151643)   # <|im_end|> / <|endoftext|>


@dataclass
class Sampling:
    max_tokens: int = 48
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    eos_token_id: int | tuple[int, ...] = EOS_TOKEN_IDS
    timeout: float = 600.0          # 保留字段；同步接口不做超时中断

    def greedy(self) -> "Sampling":
        return replace(self, temperature=0.0)


@dataclass
class Sample:
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str = "stop"
    request_id: int = -1
    error: str | None = None

    @property
    def mean_logprob(self) -> float:
        return sum(self.logprobs) / len(self.logprobs) if self.logprobs else 0.0


class RolloutMetrics:
    """RolloutEngine 的运行计数（与上游 qwen3.monitoring 的字段对齐）。

    线程安全：Playground 的 worker 线程写、UI/训练线程读；
    整数计数在 GIL 下读写原子，ttfts 用 lock 保护。
    """

    TTFT_WINDOW = 256

    def __init__(self):
        self.lock = threading.Lock()
        self.start_time = time.perf_counter()
        self.requests_total = 0       # 提交的请求数（batch 内逐个计）
        self.finished_total = 0       # 正常结束（stop/length）
        self.failed_total = 0         # 异常/未完成
        self.tokens_total = 0         # 累计生成 token 数
        self.steps_total = 0          # Scheduler 步数（prefill + decode）
        self.last_batch_size = 0
        self.ttfts: deque[float] = deque(maxlen=self.TTFT_WINDOW)
        # 与上游 monitoring.snapshot 的字段兼容；实际值优先读 pool。
        self.prefix_cache_hits_total = 0
        self.prefix_cache_hit_blocks_total = 0
        self.prefill_tokens_total = 0
        self.decode_tokens_total = 0


def _blocks_for(tokens: int) -> int:
    return math.ceil(tokens / BLOCK_SIZE)


def _is_eos(token: int, eos) -> bool:
    eos_ids = eos if isinstance(eos, (tuple, list, set)) else (eos,)
    return token in eos_ids


class RolloutEngine:
    def __init__(
        self,
        model,
        tokenizer,
        *,
        max_batch: int = 8,
        max_seq_len: int = 768,
        kv_ratio: float = 0.55,
        runner=None,
        device: torch.device | None = None,
        prefix_cache: bool = True,
        prefix_partial_min: int = 1024,
        chunk_size: int = 0,
        evict_on_demand: bool = True,
        auto_invalidate_cache: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.device = device or next(model.parameters()).device
        self.runner = runner          # 预留：CUDA Graph runner 暂未接入
        self._next_id = 0

        # 前缀缓存相关：
        # - prefix_cache=False 时退化为旧的整段 prefill；
        # - prefix_partial_min 默认 1024（上游实测短前缀部分命中可能负优化）；
        #   短 prompt 想强制命中可传 0；
        # - chunk_size=0 先保持整段 prefill，避免改变现有 rollout 行为；
        # - auto_invalidate_cache 在参数版本变化时自动清空缓存，防止
        #   optimizer.step() 后复用旧策略的 KV。
        self.prefix_cache = bool(prefix_cache)
        self.auto_invalidate_cache = bool(auto_invalidate_cache)
        self._scheduler_kwargs = dict(
            chunk_size=chunk_size,
            prefix_cache=self.prefix_cache,
            prefix_partial_min=prefix_partial_min,
            evict_on_demand=evict_on_demand,
        )
        self._weight_fingerprint = None
        self.metrics = RolloutMetrics()
        self.stats = {
            "prefill_calls": 0,
            "prefill_tokens": 0,
            "decode_calls": 0,
            "decode_tokens": 0,
        }

        blocks = _blocks_for(max_seq_len) * max_batch
        blocks = _cap_blocks(blocks, model.config, BLOCK_SIZE, self.device,
                             kv_ratio)
        self.pool = KVCachePool(
            num_blocks=blocks,
            num_layers=model.config.num_hidden_layers,
            block_size=BLOCK_SIZE,
            num_kv_heads=model.config.num_key_value_heads,
            head_dim=model.config.head_dim,
            device=self.device,
            dtype=next(model.parameters()).dtype,
            max_seq_len=max_seq_len,
            max_requests=max(8, max_batch),
        )
        self.scheduler = Scheduler(
            self.pool, batch_size=max_batch, **self._scheduler_kwargs)

    # ---- 生命周期 ----

    def close(self) -> None:
        """释放 KV 池 / 调度器引用（模型仍由调用方持有）。"""
        self.scheduler = None
        self.pool = None
        self._weight_fingerprint = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def clear_prefix_cache(self) -> None:
        """清空前缀缓存（权重更新/切换 adapter 后必须调用）。

        只释放 ref=0 的缓存块；生成过程中调用无效且不安全。
        """
        if self.pool is not None:
            self.pool.clear_prefix_cache()

    # ---- 权重变更自动失效（防止复用旧策略 KV） ----

    def _model_fingerprint(self):
        """参数对象 + 版本 + 数据指针的轻量指纹。

        optimizer.step() / load_state_dict() 会 bump Tensor._version；
        替换 Parameter 会改变 id/data_ptr。任一变化都意味着缓存里的
        K/V 不再对应当前权重，必须清空。遍历几百个参数，成本可忽略。
        """
        return tuple(
            (id(p), p.data_ptr(), p._version) for p in self.model.parameters())

    def _maybe_invalidate_cache(self) -> None:
        if not self.auto_invalidate_cache or self.pool is None:
            return
        fp = self._model_fingerprint()
        if self._weight_fingerprint is None:
            self._weight_fingerprint = fp
        elif fp != self._weight_fingerprint:
            self.pool.clear_prefix_cache()
            self._weight_fingerprint = fp

    # ---- 运行状态监控（兼容上游 qwen3.monitoring） ----

    def snapshot(self, model_id: str = "") -> dict:
        """采集一次引擎状态快照（纯 dict，可直接 json.dump）。

        与上游 ``qwen3.monitoring.snapshot(engine)`` 等价；这里提供
        实例方法，方便训练循环/Playground 直接调用。
        """
        from qwen3.monitoring import snapshot as _snapshot
        return _snapshot(self, model_id)

    def append_snapshot(self, path: str, model_id: str = "", **extra) -> dict:
        """采集快照并追加一行 JSONL（训练每个 step 一行）。"""
        from qwen3.monitoring import append_snapshot as _append
        return _append(path, self, model_id, **extra)

    def write_snapshot(self, path: str, model_id: str = "", **extra) -> dict:
        """采集快照并覆盖写单个 JSON（调试/一次性导出）。"""
        from qwen3.monitoring import write_snapshot as _write
        return _write(path, self, model_id, **extra)


    def __enter__(self) -> "RolloutEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- 推理 ----

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids: list[list[int]],
        sampling: Sampling | None = None,
    ) -> list[Sample]:
        """并发提交 N 个 prompt，等全部完成后按输入顺序返回。

        同步接口：调用方（训练循环）本来就串行等待整组 rollout，
        不再需要后台线程 / Job / Event。批内由 Scheduler 连续批处理。
        """
        if not prompt_ids:
            return []
        sampling = sampling or Sampling()
        if len(prompt_ids) > self.max_batch:
            raise ValueError(
                f"batch {len(prompt_ids)} > max_batch {self.max_batch}")
        if sampling.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        for ids in prompt_ids:
            if not ids:
                raise ValueError("empty prompt")
            if len(ids) + sampling.max_tokens > self.max_seq_len:
                raise ValueError(
                    f"prompt {len(ids)} + max_tokens {sampling.max_tokens} "
                    f"> max_seq_len {self.max_seq_len}")

        # 权重变了就丢弃旧策略的 KV；否则 GRPO 的 old_logps 会静默错位。
        self._maybe_invalidate_cache()

        t_start = time.perf_counter()
        self.metrics.requests_total += len(prompt_ids)
        ttft = None        # 本批首个采样 token 的延迟（批内请求共享）
        reqs: list[Request] = []
        finished: dict[int, Request] = {}
        # 已入队请求预留的 free 块数（含 decode 空间）。命中块从需求中
        # 扣除，避免 batch 内多个请求互相超卖；容量不足时 Scheduler 会
        # 先淘汰 ref=0 的缓存块，再决定是否拒绝。
        reserved_blocks = 0
        try:
            for ids in prompt_ids:
                req = Request(
                    request_id=self._next_id,
                    input_ids=torch.tensor([ids], dtype=torch.long,
                                           device=self.device),
                    max_new_tokens=sampling.max_tokens,
                    eos_token_id=sampling.eos_token_id,
                )
                self._next_id += 1
                needed = _blocks_for(len(ids) + sampling.max_tokens)
                hit_blocks = self.scheduler.add(
                    req, reserved_blocks=reserved_blocks)
                reserved_blocks += max(0, needed - hit_blocks)
                reqs.append(req)

            while self.scheduler.has_pending():
                batch = self.scheduler.schedule()
                if batch is None:
                    break
                if batch.mode == "prefill":
                    self.stats["prefill_calls"] += 1
                    self.stats["prefill_tokens"] += sum(batch.input_lens)
                else:
                    self.stats["decode_calls"] += 1
                    self.stats["decode_tokens"] += batch.size
                logits = self._forward_logits(batch)
                next_tokens, next_logprobs = self._sample(logits, sampling)
                if ttft is None:
                    ttft = time.perf_counter() - t_start
                self.metrics.steps_total += 1
                self.metrics.last_batch_size = batch.size
                self.scheduler.on_step_done(batch, next_tokens, next_logprobs)

                for req in batch.requests:
                    if req.state == "finished":
                        finished[req.request_id] = req
                        # 防止 finished 列表长期持有 input_ids/KV 句柄
                        if req in self.scheduler.finished:
                            self.scheduler.finished.remove(req)
        except Exception:
            # 异常时归还本批所有请求的 KV 块与行槽位，保持池可复用
            for req in reqs:
                if req.kv_cache is not None:
                    req.kv_cache.free()
                    req.kv_cache = None
            self.scheduler = Scheduler(
                self.pool, batch_size=self.max_batch, **self._scheduler_kwargs)
            self.metrics.failed_total += len(reqs)
            raise

        results: list[Sample] = []
        for req in reqs:
            done = finished.get(req.request_id)
            if done is None:
                results.append(Sample([], [], "error", req.request_id,
                                      "request did not finish"))
                continue
            reason = ("stop" if done.output_ids
                      and _is_eos(done.output_ids[-1], sampling.eos_token_id)
                      else "length")
            results.append(Sample(
                token_ids=list(done.output_ids),
                logprobs=list(done.output_logprobs),
                finish_reason=reason,
                request_id=done.request_id,
            ))

        # ---- 监控计数 ----
        if ttft is None:
            ttft = time.perf_counter() - t_start
        with self.metrics.lock:
            for _ in prompt_ids:
                self.metrics.ttfts.append(ttft)
        self.metrics.tokens_total += sum(len(s.token_ids) for s in results)
        self.metrics.finished_total += sum(
            1 for s in results if s.finish_reason != "error")
        self.metrics.failed_total += sum(
            1 for s in results if s.finish_reason == "error")
        self.metrics.prefill_tokens_total = self.stats["prefill_tokens"]
        self.metrics.decode_tokens_total = self.stats["decode_tokens"]
        if self.pool is not None:
            self.metrics.prefix_cache_hits_total = self.pool.prefix_hits
            self.metrics.prefix_cache_hit_blocks_total = (
                self.pool.prefix_hit_blocks)
        return results

    def generate(self, prompt_ids: list[int],
                 sampling: Sampling | None = None) -> Sample:
        return self.generate_batch([prompt_ids], sampling)[0]

    # ---- 内部 ----

    @torch.no_grad()
    def _forward_logits(self, batch) -> torch.Tensor:
        """只算每个请求最后一个位置的 logits，返回 (B, vocab)。

        prefill 不物化 (B,S,V)：S=256 / V=151936 / bf16 时 622MB → 2.4MB。
        """
        input_ids = batch.build_input_ids()
        caches = batch.build_kv_caches()
        last = torch.tensor(batch.input_lens, dtype=torch.long,
                            device=input_ids.device) - 1
        logits = self.model(
            input_ids,
            kv_cache=caches,
            input_lens=batch.input_lens,
            mode=batch.mode,
            last_positions=last,
        )
        return logits[:, -1, :]

    @staticmethod
    def _sample(logits: torch.Tensor, sampling: Sampling):
        """返回 (B,1) token 与 (B,) 原始分布 logprob。"""
        raw_logprobs = F.log_softmax(logits.float(), dim=-1)

        if sampling.temperature <= 0:
            tokens = logits.argmax(dim=-1, keepdim=True)
        elif sampling.top_k <= 0 and sampling.top_p >= 1.0:
            # 全词表精确采样；避免 sample_tokens 的 topk=0 回退做 full sort
            probs = F.softmax(logits.float() / float(sampling.temperature),
                              dim=-1)
            tokens = torch.multinomial(probs, num_samples=1)
        else:
            tokens = sample_tokens(
                logits,
                temperature=sampling.temperature,
                top_k=sampling.top_k,
                top_p=sampling.top_p,
            ).long()

        token_logprobs = raw_logprobs.gather(-1, tokens).squeeze(-1)
        return tokens, token_logprobs

    # ---- 统计 ----

    @property
    def pool_stats(self) -> dict:
        if self.pool is None:
            return {"blocks": 0, "free": 0,
                    "tokens_per_block": BLOCK_SIZE, "capacity_tokens": 0}
        return {
            "blocks": self.pool.total_blocks,
            "free": self.pool.free_count,
            "cached": self.pool.cached_count,
            "cache_capacity": self.pool.max_cached_blocks,
            "prefix_hits": self.pool.prefix_hits,
            "prefix_hit_blocks": self.pool.prefix_hit_blocks,
            "prefix_partial_hits": self.pool.prefix_partial_hits,
            "prefix_partial_hit_blocks": self.pool.prefix_partial_hit_blocks,
            "cache_evictions": self.pool.cache_evictions,
            "tokens_per_block": BLOCK_SIZE,
            "capacity_tokens": self.pool.total_blocks * BLOCK_SIZE,
        }

    @property
    def runtime_stats(self) -> dict:
        """prefill/decode 调用与 token 数（benchmark/日志用，累计值）。"""
        return dict(self.stats)


def _cap_blocks(blocks: int, config, block_size: int, device, ratio: float) -> int:
    """按剩余显存裁剪池大小，避免小卡启动即 OOM。"""
    if device.type != "cuda":
        return blocks
    torch.cuda.empty_cache()
    free_bytes = torch.cuda.mem_get_info(device)[0]
    per_block = (config.num_hidden_layers * config.num_key_value_heads
                 * block_size * config.head_dim * 2 * 2)
    capacity = int(free_bytes * ratio / per_block)
    return max(1, min(blocks, capacity))


def load_model(model_path: str, device: str | torch.device | None = None):
    """加载模型 + tokenizer（与引擎核心同一套权重加载路径）。"""
    from transformers import AutoTokenizer

    if device is None:
        device = ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    config = Qwen3Config.from_pretrained(model_path)
    model = Qwen3ForCausalLM(config)
    load_weights_from_safetensors(model, model_path, device, dtype)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return model, tokenizer, device


def build(
    model_path: str,
    *,
    max_batch: int = 8,
    max_seq_len: int = 768,
    kv_ratio: float = 0.55,
    use_graph: bool = False,
    device: str | torch.device | None = None,
    prefix_cache: bool = True,
    prefix_partial_min: int = 1024,
    chunk_size: int = 0,
    evict_on_demand: bool = True,
) -> RolloutEngine:
    """独立使用（不训练）时的完整装配。"""
    model, tokenizer, device = load_model(model_path, device)
    # CUDA Graph 只影响延迟，不影响正确性；RL 先走 eager decode。
    runner = None if not use_graph else None
    return RolloutEngine(
        model, tokenizer,
        max_batch=max_batch, max_seq_len=max_seq_len,
        kv_ratio=kv_ratio, runner=runner, device=device,
        prefix_cache=prefix_cache,
        prefix_partial_min=prefix_partial_min,
        chunk_size=chunk_size,
        evict_on_demand=evict_on_demand,
    )


__all__ = [
    "RolloutEngine",
    "Sample",
    "Sampling",
    "build",
    "load_model",
]
