#!/usr/bin/env python3
"""Regression tests for prefix-aware KV block accounting in vllm_cb_scheduler."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/hbf/engine"))

from prefix_cache import PrefixKeyChain
from vllm_cb_scheduler import blocks_for_tokens, run_vllm_cb_pool


class _StubLib:
    def __init__(self, kv_per_tok: int, kv_cap: int):
        self.variant = "test_kv_accounting"
        self.kv_per_token = {0: kv_per_tok}
        self.kv_capacity = {0: kv_cap}
        self.phase_anchors = {"prefill": [256, 4096], "decode": [1, 64, 512]}
        self.anchors = [1, 64, 512, 4096]
        self.hbm_configs = {0: {"peak_Bps": 8.0e12, "eff_read": 0.88}}


class _StubPassCache:
    def pass_duration(self, phase: str, tokens: int, batch_count: int = 1):
        dur_ns = 30e6 if phase == "prefill" else 20e6
        return dur_ns, {"stage:r0": 1}, {"hbf": 0}


def _prefixed_row(idx: int, prefix_id: str, *, input_toks: int = 1024,
                  cached_toks: int = 768, output_toks: int = 2) -> dict:
    prompt_blocks = blocks_for_tokens(input_toks, 16)
    return {
        "input_toks": input_toks,
        "cached_toks": cached_toks,
        "output_toks": output_toks,
        "prefix_id": prefix_id,
        "prefix_keys": PrefixKeyChain(prefix_id, prompt_blocks),
        "prefix_source": "session_chain",
        "prefix_provenance": "test",
    }


def test_shared_prefix_blocks_accounted_once_and_number_preserved() -> None:
    block_size = 16
    kv_per_tok = 2545
    total_blocks = 1000
    kv_cap = total_blocks * block_size * kv_per_tok
    lib = _StubLib(kv_per_tok, kv_cap)
    pc = _StubPassCache()

    trace = [_prefixed_row(0, "session:shared", input_toks=1024, cached_toks=768, output_toks=2)]
    trace.extend(
        _prefixed_row(i, "session:shared", input_toks=1024, cached_toks=768, output_toks=2)
        for i in range(1, 40)
    )
    arrivals = [0.0] + [60e6] * 39

    res = run_vllm_cb_pool(
        lib, trace, arrivals,
        limits={"prefill_max_requests": 64, "prefill_max_tokens": 65536},
        pass_cache=pc,
        scheduler_config={
            "kv_admission_mode": "vllm_recompute",
            "block_size": block_size,
            "max_running_requests": 4096,
            "admission_watermark": 0.90,
            "resume_watermark": 0.85,
        },
        prefill_config={"prefill_mode": "monolithic"},
    )
    assert res["preemption_count"] == 0
    assert res["max_decode_batch"] >= 39
    # First request misses (cache initially empty) and populates the shared prefix;
    # the 39 later requests share those blocks instead of duplicating them.
    assert res["prefix_hit_tokens_requested"] == 40 * 768
    assert res["prefix_hit_tokens_realized"] == 39 * 768
    assert res["prefix_recompute_tokens"] == 768
    assert res["prefix_resident_blocks"] <= blocks_for_tokens(1024, block_size)
    assert all(r["prompt_tokens"] == 1024 for r in res["requests"])
    assert all(r["uncached_prompt_tokens"] <= 256 for r in res["requests"][1:])


def test_distinct_prefixes_are_not_free_hits_and_full_context_is_kept() -> None:
    block_size = 16
    kv_per_tok = 2545
    total_blocks = 1000
    kv_cap = total_blocks * block_size * kv_per_tok
    lib = _StubLib(kv_per_tok, kv_cap)
    pc = _StubPassCache()
    trace = [
        _prefixed_row(i, f"session:unique-{i}", input_toks=1024, cached_toks=768, output_toks=2)
        for i in range(5)
    ]
    arrivals = [0.0, 60e6, 120e6, 180e6, 240e6]
    res = run_vllm_cb_pool(
        lib, trace, arrivals,
        limits={"prefill_max_requests": 16, "prefill_max_tokens": 8192},
        pass_cache=pc,
        scheduler_config={
            "kv_admission_mode": "vllm_recompute",
            "block_size": block_size,
            "max_running_requests": 64,
        },
        prefill_config={"prefill_mode": "monolithic"},
    )
    # Every prefix is a first occurrence; requested hits are not realized.
    assert res["prefix_hit_tokens_requested"] == 5 * 768
    assert res["prefix_hit_tokens_realized"] == 0
    assert res["prefix_recompute_tokens"] == 5 * 768
    assert all(r["prompt_tokens"] == 1024 for r in res["requests"])
    assert all(r["prefix_hit_tokens"] == 0 for r in res["requests"])
    assert res["max_decode_batch"] == 1  # output=2 performs one decode step per spaced request
    assert res["batch_count"] > 0


def test_strict_prefix_identity_rejects_free_effective_prompt_discount() -> None:
    block_size = 16
    kv_per_tok = 2545
    lib = _StubLib(kv_per_tok, 1_000_000 * block_size * kv_per_tok)
    pc = _StubPassCache()
    trace = [{"input_toks": 71105, "effective_prompt_toks": 9578, "output_toks": 2}]
    with pytest.raises(ValueError, match="prefix"):
        run_vllm_cb_pool(
            lib, trace, [0.0],
            limits={"prefill_max_requests": 16, "prefill_max_tokens": 4096},
            pass_cache=pc,
        )
    # Explicit exploratory opt-in still preserves full prompt length and cannot
    # turn the missing identity into a free hit.
    res = run_vllm_cb_pool(
        lib, trace, [0.0],
        limits={"prefill_max_requests": 16, "prefill_max_tokens": 4096},
        pass_cache=pc,
        scheduler_config={
            "allow_derived_prefix": True,
            "kv_admission_mode": "vllm_recompute",
            "max_running_requests": 8,
        },
    )
    assert res["prefix_hit_tokens_requested"] > 0
    assert res["prefix_hit_tokens_realized"] == 0
    assert res["prefix_recompute_tokens"] == res["prefix_hit_tokens_requested"]


def test_preemption_preserves_residency_and_capacity_invariants() -> None:
    block_size = 16
    kv_per_tok = 2545
    total_blocks = 100
    kv_cap = total_blocks * block_size * kv_per_tok
    lib = _StubLib(kv_per_tok, kv_cap)
    pc = _StubPassCache()
    trace = [
        _prefixed_row(i, "session:tight", input_toks=512, cached_toks=256, output_toks=32)
        for i in range(8)
    ]
    arrivals = [float(i * 1e6) for i in range(8)]
    res = run_vllm_cb_pool(
        lib, trace, arrivals,
        limits={"prefill_max_requests": 8, "prefill_max_tokens": 4096},
        pass_cache=pc,
        scheduler_config={
            "kv_admission_mode": "vllm_recompute",
            "block_size": block_size,
            "max_running_requests": 100,
            "admission_watermark": 0.90,
            "resume_watermark": 0.85,
        },
        prefill_config={"prefill_mode": "interleaved_chunk", "prefill_chunk_tokens": 128},
    )
    done = [r for r in res["requests"] if not r["oom_aborted"]]
    assert len(done) == 8
    assert all(len(r["token_ns"]) == 32 for r in done)
    assert res["prefix_resident_blocks"] <= total_blocks
    assert res["prefix_hit_tokens_realized"] <= res["prefix_hit_tokens_requested"]
    assert res["preemption_count"] > 0


if __name__ == "__main__":
    test_shared_prefix_blocks_accounted_once_and_number_preserved()
    test_distinct_prefixes_are_not_free_hits_and_full_context_is_kept()
    test_strict_prefix_identity_rejects_free_effective_prompt_discount()
    test_preemption_preserves_residency_and_capacity_invariants()
    print("[PASS] test_vllm_cb_kv_accounting")
