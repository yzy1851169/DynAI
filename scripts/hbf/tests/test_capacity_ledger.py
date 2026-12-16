#!/usr/bin/env python3
"""Self-checks for the v2 HBM capacity ledger.

Every expected value is a hand formula, not a snapshot of the code, so the
test fails if the accounting drifts. Run from the repository root:

    python3 scripts/hbf/test_capacity_ledger.py
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import capacity_ledger as ledger  # noqa: E402
import gpu_stack_model as stack_model  # noqa: E402

ASSETS = HERE.parent / "dse" / "generate_experiment_assets.py"

CHECKS = []
GB = 1024.0 ** 3


def check(name, fn):
    try:
        fn()
    except AssertionError as error:
        raise SystemExit("[FAIL] %s: %s" % (name, error))
    except Exception as error:  # noqa: BLE001 - surface the original message
        raise SystemExit("[FAIL] %s: %s: %s" % (name, type(error).__name__, error))
    CHECKS.append(name)


def load_assets():
    spec = importlib.util.spec_from_file_location("gea_for_ledger_test", ASSETS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_for(mode, gpus_per_node=8):
    return stack_model.resolve_stack_split("h20_96g", mode,
                                           gpus_per_node=gpus_per_node)


def moe_ledger(mode, batch, ep=4, prompt_tokens=2048, buffers=None):
    assets = load_assets()
    model = assets.MODELS["qwen3-moe-235b-a22b"]
    split = split_for(mode)
    kv_bytes = assets.moe_kv_bytes_per_gpu(model, batch, sequence=2560)
    weight_bytes = assets.moe_weight_bytes_per_gpu(model, ep)
    activation = ledger.activation_bytes_per_gpu(
        model, batch, ep, prompt_tokens, buffers=buffers)
    return ledger.hbm_ledger(
        mode, split.hbm_capacity_bytes_per_gpu, kv_bytes, weight_bytes,
        activation, activation_buffers=(
            ledger.ACTIVATION_BUFFERS_IN_FLIGHT if buffers is None else buffers))


def test_mode_residency():
    """Only HBM_ONLY charges weights; HYBRID charges the cache; HBF_ONLY none."""
    only = moe_ledger("HBM_ONLY", 1)
    assert only["hbm_resident_weight_bytes_per_gpu"] == only["model_weight_bytes_per_gpu"], only
    assert only["staging_bytes_per_gpu"] == 0, only
    hybrid = moe_ledger("HBM_HBF_HYBRID", 1)
    assert hybrid["hbm_resident_weight_bytes_per_gpu"] == hybrid["hbm_cache_capacity_bytes_per_gpu"], hybrid
    assert hybrid["staging_bytes_per_gpu"] == ledger.STAGING_BYTES_PER_GPU, hybrid
    backed = moe_ledger("HBF_ONLY", 1)
    assert backed["hbm_resident_weight_bytes_per_gpu"] == 0, backed
    assert backed["hbm_cache_capacity_bytes_per_gpu"] == 0, backed


def test_activation_formula():
    """Peak = tokens x widest intermediate x dtype x buffers."""
    assets = load_assets()
    moe = assets.MODELS["qwen3-moe-235b-a22b"]
    # ep=4: dispatch 4096*8/4 = 8192 > moe_intermediate 1536.
    assert ledger.peak_activation_elems(moe, 4) == 8192
    # ep=16: dispatch 4096*8/16 = 2048 > 1536.
    assert ledger.peak_activation_elems(moe, 16) == 2048
    assert ledger.peak_activation_elems(moe, 8) == 4096
    hand = 64 * 2048 * 8192 * 2 * 2
    assert ledger.activation_bytes_per_gpu(moe, 64, 4, 2048) == hand, hand
    dense = assets.MODELS["llama3-70b"]
    assert ledger.peak_activation_elems(dense, 1) == 28672
    hand_dense = 64 * 2048 * 28672 * 2 * 2
    assert ledger.activation_bytes_per_gpu(dense, 64, 1, 2048) == hand_dense
    assert 15.0e9 < hand_dense < 15.1e9, hand_dense


def test_hbf_only_b64_flips():
    """HBF_ONLY h=2 is 32 GB: KV + reserve + staging + activation overshoots."""
    row = moe_ledger("HBF_ONLY", 64, ep=4)
    hand = (15770583040 + ledger.STAGING_BYTES_PER_GPU + 4294967296)
    assert row["resident_bytes_per_gpu"] == hand, row
    assert row["budget_bytes_per_gpu"] == 32000000000 - ledger.RESERVE_BYTES_PER_GPU, row
    assert row["headroom_bytes_per_gpu"] == -950452224, row["headroom_bytes_per_gpu"]
    assert row["verdict"] == ledger.VERDICT_INFEASIBLE, row
    # No single term exceeds the 23.4 GB budget on its own, so the verdict
    # names the aggregate and the dominant contributor instead of blaming KV.
    assert row["overflow_items"] == [], row
    assert row["dominant_item"] == "kv_bytes", row
    assert ledger.ledger_reason_codes(row) == [ledger.BUDGET_OVERFLOW_CODE], row


def test_hbf_only_b64_ep8_is_tight():
    """Same batch with ep=8 halves the dispatch buffer and only gets tight."""
    row = moe_ledger("HBF_ONLY", 64, ep=8)
    assert row["verdict"] == ledger.VERDICT_TIGHT, row
    assert row["headroom_bytes_per_gpu"] == 1197031424, row["headroom_bytes_per_gpu"]


def test_hybrid_cache_shrinks():
    """Staging and activation now come out of the cache budget."""
    b1 = moe_ledger("HBM_HBF_HYBRID", 1)
    assert b1["hbm_cache_capacity_bytes_per_gpu"] == 16700393472, b1
    b64 = moe_ledger("HBM_HBF_HYBRID", 64)
    assert b64["hbm_cache_capacity_bytes_per_gpu"] == 11762386944, b64
    # v1 formula for b1, kept here so the delta is visible in the test itself.
    v1 = int((80000000000 - 246415360 - ledger.RESERVE_BYTES_PER_GPU) * 0.25)
    assert v1 == 17790912512, v1
    assert b1["hbm_cache_capacity_bytes_per_gpu"] < v1


def test_hbm_only_small_ep_rejected():
    """The todo's hole 1: HBM_ONLY with ep=2 never fit, but v1 said FEASIBLE."""
    assets = load_assets()
    model = assets.MODELS["qwen3-moe-235b-a22b"]
    weights = assets.moe_weight_bytes_per_gpu(model, 2)
    assert weights > split_for("HBM_ONLY").hbm_capacity_bytes_per_gpu, weights
    row = moe_ledger("HBM_ONLY", 1, ep=2)
    assert row["verdict"] == ledger.VERDICT_INFEASIBLE, row
    assert "HBM_WEIGHT_CAPACITY" in row["overflow_items"], row


def test_reserve_excluded_from_budget():
    """Budget is capacity minus reserve, in both verdict and utilization."""
    row = moe_ledger("HBM_ONLY", 1)
    assert row["budget_bytes_per_gpu"] == (
        row["hbm_capacity_bytes_per_gpu"] - row["reserve_bytes_per_gpu"])
    assert row["resident_bytes_per_gpu"] == (
        row["hbm_resident_weight_bytes_per_gpu"] + row["kv_bytes_per_gpu"]
        + row["staging_bytes_per_gpu"] + row["activation_bytes_per_gpu"])


def test_buffers_knob():
    """The in-flight buffer count is the only free knob and must be honoured."""
    one = moe_ledger("HBF_ONLY", 64, ep=4, buffers=1)
    two = moe_ledger("HBF_ONLY", 64, ep=4, buffers=2)
    assert two["activation_bytes_per_gpu"] == 2 * one["activation_bytes_per_gpu"]
    assert one["activation_buffers_in_flight"] == 1
    assert two["activation_buffers_in_flight"] == 2


def test_runner_gate():
    """CAPACITY_INFEASIBLE rows are dropped unless explicitly allowed."""
    core = {
        "a": {"feasibility": "FEASIBLE"},
        "b": {"feasibility": "CAPACITY_INFEASIBLE"},
        "c": {"feasibility": "FEASIBLE_TIGHT"},
    }
    rows = [{"run_id": name, "phase": "prefill"} for name in ("a", "b", "c")]
    kept, skipped, tight = ledger.select_runnable_rows(rows, core)
    assert [row["run_id"] for row in kept] == ["a", "c"], kept
    assert skipped == ["b"], skipped
    assert tight == ["c"], tight
    forced, forced_skipped, _ = ledger.select_runnable_rows(
        rows, core, allow_infeasible=True)
    assert [row["run_id"] for row in forced] == ["a", "b", "c"], forced
    assert forced_skipped == [], forced_skipped


def main():
    check("mode_residency", test_mode_residency)
    check("activation_formula", test_activation_formula)
    check("hbf_only_b64_flips", test_hbf_only_b64_flips)
    check("hbf_only_b64_ep8_is_tight", test_hbf_only_b64_ep8_is_tight)
    check("hybrid_cache_shrinks", test_hybrid_cache_shrinks)
    check("hbm_only_small_ep_rejected", test_hbm_only_small_ep_rejected)
    check("reserve_excluded_from_budget", test_reserve_excluded_from_budget)
    check("buffers_knob", test_buffers_knob)
    check("runner_gate", test_runner_gate)
    print("ALL PASS (%d checks)" % len(CHECKS))
    for name in CHECKS:
        print("  - %s" % name)


if __name__ == "__main__":
    main()