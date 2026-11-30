"""RolloutEngine 运行状态监控：快照 / JSONL / 覆盖写。"""

from __future__ import annotations

import json

import torch

import paths  # noqa: F401

from engine_rl import RolloutEngine, Sampling  # noqa: E402
from qwen3 import Qwen3Config, Qwen3ForCausalLM  # noqa: E402
from qwen3.monitoring import snapshot as module_snapshot  # noqa: E402


def _engine() -> RolloutEngine:
    torch.manual_seed(0)
    cfg = Qwen3Config(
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
    model = Qwen3ForCausalLM(cfg).eval()
    return RolloutEngine(
        model, None, max_batch=1, max_seq_len=160,
        prefix_cache=True, prefix_partial_min=0, chunk_size=0,
        device=torch.device("cpu"),
    )


def test_snapshot_structure_and_counters():
    engine = _engine()
    sample = engine.generate(
        list(range(1, 33)),
        Sampling(max_tokens=2, temperature=0.0, eos_token_id=99999))
    snap = engine.snapshot("tiny-qwen3")

    assert snap["model"] == "tiny-qwen3"
    assert snap["requests"]["total"] == 1
    assert snap["requests"]["finished"] == 1
    assert snap["requests"]["failed"] == 0
    assert snap["requests"]["tokens"] == len(sample.token_ids)
    assert snap["scheduler"]["steps"] >= 1
    assert snap["scheduler"]["running"] == 0
    assert snap["scheduler"]["waiting"] == 0
    assert snap["kv"]["total_blocks"] == engine.pool.total_blocks
    assert snap["kv"]["free_blocks"] == engine.pool.free_count
    assert snap["kv"]["cached_blocks"] == engine.pool.cached_count
    assert snap["kv"]["active_blocks"] == 0
    assert snap["prefix_cache"]["hits"] == 0
    assert snap["gpu"] is None
    assert snap["ttft_s"]["count"] == 1
    json.dumps(snap)

    # 模块级接口与实例方法返回同一套字段。
    assert module_snapshot(engine, "tiny-qwen3")["requests"] == snap["requests"]


def test_snapshot_reports_prefix_cache_hits():
    engine = _engine()
    samp = Sampling(max_tokens=2, temperature=0.0, eos_token_id=99999)
    prompt = list(range(1, 33))
    engine.generate(prompt, samp)
    engine.generate(prompt, samp)                 # 第二次完全命中

    snap = engine.snapshot("tiny-qwen3")
    assert snap["prefix_cache"]["hits"] == 1
    assert snap["prefix_cache"]["hit_blocks"] >= 1
    assert snap["kv"]["cached_blocks"] > 0
    assert snap["ttft_s"]["count"] == 2


def test_append_snapshot_jsonl(tmp_path):
    engine = _engine()
    path = tmp_path / "monitor" / "engine.jsonl"

    s1 = engine.append_snapshot(str(path), "tiny-qwen3", step=0, reward=0.5)
    s2 = engine.append_snapshot(str(path), "tiny-qwen3", step=1, reward=0.7)

    assert s1["step"] == 0 and s1["reward"] == 0.5
    assert s2["step"] == 1 and s2["reward"] == 0.7
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rows = [json.loads(line) for line in lines]
    assert rows[0]["model"] == "tiny-qwen3"
    assert rows[0]["requests"]["total"] == 0
    assert rows[1]["step"] == 1


def test_write_snapshot_overwrite(tmp_path):
    engine = _engine()
    path = tmp_path / "snap.json"
    engine.write_snapshot(str(path), "tiny-qwen3", step=9)
    engine.write_snapshot(str(path), "tiny-qwen3", step=10)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["step"] == 10
    assert path.read_text(encoding="utf-8").count('"requests"') == 1
