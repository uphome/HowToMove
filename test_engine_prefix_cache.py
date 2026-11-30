"""Prefix KV cache（prefill KV 复用）的 CPU 正确性与生命周期测试。

不加载真实 Qwen3-0.6B：用微型随机模型覆盖
  - 完全命中 / 部分命中 / 1-token 后缀（mode 判定陷阱）
  - cache on/off 的 greedy 输出与 logprob 等价
  - 权重变更后自动失效、手动 clear
  - 容量不足时按需淘汰缓存块

真实 GPU 数值一致性由 scripts/calibrate_logprob.py / benchmark 覆盖。
"""

from __future__ import annotations

import pytest
import torch

import paths  # noqa: F401  (把 engine/ 注入 sys.path)

from engine_rl import RolloutEngine, Sampling  # noqa: E402
from qwen3 import (  # noqa: E402
    KVCachePool,
    Qwen3Config,
    Qwen3ForCausalLM,
    Scheduler,
)
from qwen3.prefix_cache import compute_prefix_hashes  # noqa: E402
from qwen3.request import Request  # noqa: E402

BLOCK = 16


def _config() -> Qwen3Config:
    return Qwen3Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=512,
        intermediate_size=256,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=256,
    )


def _model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(_config()).eval()


def _engine(model, *, prefix_cache: bool, max_batch: int = 2,
            max_seq_len: int = 160, chunk_size: int = 0) -> RolloutEngine:
    return RolloutEngine(
        model, None,
        max_batch=max_batch,
        max_seq_len=max_seq_len,
        prefix_cache=prefix_cache,
        prefix_partial_min=0,
        chunk_size=chunk_size,
        device=torch.device("cpu"),
    )


def _sampling() -> Sampling:
    return Sampling(max_tokens=4, temperature=0.0, eos_token_id=99999)


def _assert_same(a, b, atol: float = 1e-4) -> None:
    assert a.token_ids == b.token_ids, (a.token_ids, b.token_ids)
    torch.testing.assert_close(
        torch.tensor(a.logprobs, dtype=torch.float32),
        torch.tensor(b.logprobs, dtype=torch.float32),
        atol=atol, rtol=1e-5,
    )


def test_partial_and_full_hit_match_full_prefill():
    """缓存命中的 greedy token / logprob 必须与关闭缓存一致。"""
    model = _model()
    on = _engine(model, prefix_cache=True)
    off = _engine(model, prefix_cache=False)
    samp = _sampling()

    p1 = list(range(1, 33))                  # 32 token = 2 个完整块
    p1_other = list(range(100, 132))
    a = off.generate(p1, samp)
    b = on.generate(p1, samp)
    _assert_same(a, b)
    a = off.generate(p1_other, samp)
    b = on.generate(p1_other, samp)
    _assert_same(a, b)

    # 一个 batch 内两个不同长度的后缀：验证右 pad + 历史 KV 的批路径。
    p2 = [p1 + [400], p1_other + [401, 402]]
    a = off.generate_batch(p2, samp)
    b = on.generate_batch(p2, samp)
    for x, y in zip(a, b):
        _assert_same(x, y)
    stats = on.pool_stats
    assert stats["prefix_partial_hits"] == 2
    assert stats["prefix_partial_hit_blocks"] == 4

    # 完全命中：同一个块对齐 prompt 再跑一次，应该跳过 prefill。
    before_prefill = on.runtime_stats["prefill_tokens"]
    before_hits = stats["prefix_hits"]
    a = off.generate(p1, samp)
    b = on.generate(p1, samp)
    _assert_same(a, b)
    after = on.pool_stats
    assert after["prefix_hits"] == before_hits + 1
    assert on.runtime_stats["prefill_tokens"] == before_prefill


def test_one_token_suffix_uses_prefill_not_decode():
    """前缀命中后后缀只有 1 个 token：必须传 mode=prefill。

    如果 model 仍按 S==1 自动判定，这里会误走 decode 并产生错误输出。
    """
    model = _model()
    on = _engine(model, prefix_cache=True)
    off = _engine(model, prefix_cache=False)
    samp = _sampling()

    p1 = list(range(1, 33))
    on.generate(p1, samp)
    before_prefill = on.runtime_stats["prefill_tokens"]
    p3 = p1 + [400]                          # 命中 32 token，后缀 1 token
    a = off.generate(p3, samp)
    b = on.generate(p3, samp)
    _assert_same(a, b)
    assert on.pool_stats["prefix_partial_hits"] == 1
    # 只 prefill 1 个后缀 token，而不是整个 33-token prompt。
    assert on.runtime_stats["prefill_tokens"] == before_prefill + 1


def test_weight_change_invalidates_cache():
    """optimizer.step / load_state_dict 后不能复用旧策略的 KV。"""
    model = _model()
    engine = _engine(model, prefix_cache=True)
    samp = _sampling()
    p = list(range(1, 33))

    engine.generate(p, samp)
    engine.generate(p, samp)
    hits = engine.pool_stats["prefix_hits"]
    assert hits == 1                         # 第二次完全命中
    prefill = engine.runtime_stats["prefill_tokens"]
    assert prefill == len(p)                 # 第二次没有 prefill

    with torch.no_grad():
        model.lm_head.weight.add_(0.05)

    engine.generate(p, samp)
    # 缓存被清空 → 本次重新完整 prefill，命中去重不会增加。
    assert engine.pool_stats["prefix_hits"] == hits
    assert engine.runtime_stats["prefill_tokens"] == prefill + len(p)


def test_manual_clear_prefix_cache():
    model = _model()
    engine = _engine(model, prefix_cache=True)
    samp = _sampling()
    p = list(range(1, 33))

    engine.generate(p, samp)
    engine.generate(p, samp)
    assert engine.pool_stats["cached"] > 0
    hits = engine.pool_stats["prefix_hits"]

    engine.clear_prefix_cache()
    assert engine.pool_stats["cached"] == 0

    prefill = engine.runtime_stats["prefill_tokens"]
    engine.generate(p, samp)
    assert engine.pool_stats["prefix_hits"] == hits
    assert engine.runtime_stats["prefill_tokens"] == prefill + len(p)


def _tiny_pool(num_blocks: int = 8) -> KVCachePool:
    return KVCachePool(
        num_blocks=num_blocks,
        num_layers=2,
        block_size=BLOCK,
        num_kv_heads=2,
        head_dim=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_seq_len=256,
    )


def _seed_cache(pool: KVCachePool, n_chains: int = 4):
    """直接登记若干条单块缓存链，返回哈希列表。"""
    ids = pool.alloc(n_chains)
    hashes = []
    for c in range(n_chains):
        h = compute_prefix_hashes([c * 10000 + i for i in range(BLOCK)], BLOCK)
        pool.release_block(ids[c], h[0], 0)
        hashes.append(h)
    return hashes


def test_capacity_shortage_evicts_cached_blocks():
    pool = _tiny_pool(num_blocks=8)
    pool.max_cached_blocks = 4
    _seed_cache(pool, n_chains=4)
    assert pool.cached_count == 4
    assert pool.free_count == 4

    sched = Scheduler(pool, batch_size=1)
    req = Request(
        request_id=0,
        input_ids=torch.arange(96).unsqueeze(0) + 1,
        max_new_tokens=8,
        eos_token_id=99999,
    )
    # 96 + 8 → 7 块；free 只有 4，需要淘汰 3 个 ref=0 缓存块。
    assert sched.add(req) == 0
    assert pool.cache_evictions >= 3
    assert pool.free_count >= 7
    assert pool.free_count + pool.cached_count == pool.total_blocks


def test_active_prefix_blocks_survive_eviction():
    """被请求命中的块 ref>0，不在 LRU；容量压力不能淘汰它们。"""
    pool = _tiny_pool(num_blocks=16)
    hashes = compute_prefix_hashes(list(range(1, BLOCK * 2 + 1)), BLOCK)
    ids = pool.alloc(2)
    for i, h in enumerate(hashes):
        pool.release_block(ids[i], h, hashes[i - 1] if i > 0 else 0)

    held = pool.match_prefix_partial(hashes)
    assert len(held) == 2
    assert all(pool.block_refs[b] == 1 for b in held)

    # 再放两个无关缓存块，然后强制淘汰所有缓存。
    for base in (20000, 30000):
        h = compute_prefix_hashes([base + i for i in range(BLOCK)], BLOCK)
        blk = pool.alloc(1)[0]
        pool.release_block(blk, h[0], 0)
    freed = pool.evict_cache_for(999)
    assert freed == 2
    assert all(pool.block_refs[b] == 1 for b in held)


def test_chunked_prefill_with_cache_matches_full_prefill():
    """chunked prefill 与 prefix cache 组合仍要与 cache off 一致。"""
    model = _model()
    on = _engine(model, prefix_cache=True, chunk_size=16)
    off = _engine(model, prefix_cache=False, chunk_size=16)
    samp = _sampling()

    p1 = [list(range(1, 49)), list(range(100, 148))]
    a = off.generate_batch(p1, samp)
    b = on.generate_batch(p1, samp)
    for x, y in zip(a, b):
        _assert_same(x, y)

    p2 = [p1[0] + list(range(400, 410)), p1[1] + list(range(500, 507))]
    a = off.generate_batch(p2, samp)
    b = on.generate_batch(p2, samp)
    for x, y in zip(a, b):
        _assert_same(x, y)
    assert on.pool_stats["prefix_partial_hits"] == 2
