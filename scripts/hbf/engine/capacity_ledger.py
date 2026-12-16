#!/usr/bin/env python3
"""Single source of truth for the per-GPU HBM capacity budget (model v2).

v1 only priced KV against the HBM capacity, so a config could pass the
precheck while the weights, the staging buffer and the activations had no
line item at all. This module turns every resident byte into an explicit
ledger entry and answers one question per config:

    budget   = hbm_capacity_bytes_per_gpu - reserve_bytes_per_gpu
    resident = hbm_resident_weight_bytes + kv_bytes + staging_bytes
               + activation_bytes
    verdict  = resident <= budget

`reserve_bytes_per_gpu` covers what is never modelled as a line item (CUDA
context, NCCL buffers, allocator fragmentation). The staging buffer and the
activation peak used to be folded into that slack; they are now priced, so
`cache_capacity_bytes` subtracts them before applying the hybrid fraction.

The mode-dependent choice of `hbm_resident_weight_bytes` is decided here and
nowhere else: HBM_ONLY keeps the whole rank-local weight set in HBM, HYBRID
keeps only the weight cache, HBF_ONLY keeps none of it. The C++ runtime only
adds the numbers up, which is what keeps the four landings (precheck,
resolved config, manifest, runtime warning) arithmetically identical.
"""

RESERVE_BYTES_PER_GPU = 8 * 1024**3
STAGING_BYTES_PER_GPU = 4 * 1024**3
HYBRID_CACHE_FRACTION = 0.25
# Tensors kept alive at the same time inside one layer: the residual stream
# plus the widest intermediate (MLP/up-projection or expert dispatch buffer).
# Prefill materialises the whole batch, so this is a peak, not an average.
ACTIVATION_BUFFERS_IN_FLIGHT = 2
TIGHT_HEADROOM_FRACTION = 0.10
CAPACITY_MODEL_VERSION = 2

VERDICT_FEASIBLE = "FEASIBLE"
VERDICT_TIGHT = "FEASIBLE_TIGHT"
VERDICT_INFEASIBLE = "CAPACITY_INFEASIBLE"

# Reason codes, one per line item that cannot fit on its own, so a manifest row
# names the byte that broke instead of a single opaque HBM_CAPACITY. A budget
# that only overflows in aggregate reports BUDGET_OVERFLOW plus the dominant
# item, because blaming a single term that fits on its own would be wrong.
OVERFLOW_CODES = {
    "hbm_resident_weight_bytes": "HBM_WEIGHT_CAPACITY",
    "kv_bytes": "HBM_KV_CAPACITY",
    "staging_bytes": "HBM_STAGING_CAPACITY",
    "activation_bytes": "HBM_ACTIVATION_CAPACITY",
}
BUDGET_OVERFLOW_CODE = "HBM_BUDGET_OVERFLOW"


def staging_bytes_per_gpu(mode):
    """Staging holds one HBF weight block on its way to the GPU; HBM_ONLY
    never stages anything because nothing lives on HBF."""
    return STAGING_BYTES_PER_GPU if mode != "HBM_ONLY" else 0


def peak_activation_elems(model, ep):
    """Largest single-layer intermediate tensor on one rank, in elements.

    dense: the widest MLP intermediate dominates the residual stream.
    moe: the dispatch buffer (tokens x hidden x top_k spread over the expert
    parallel group) competes with one expert's intermediate.
    """
    hidden = model["hidden"]
    if model["family"] == "dense":
        return max(model["intermediate"], hidden)
    dispatch = hidden * model["top_k"] // max(1, int(ep))
    return max(dispatch, model["moe_intermediate"])


def activation_bytes_per_gpu(model, batch, ep, prompt_tokens,
                             buffers=None):
    """Peak activation footprint of one prefill step on one rank."""
    count = ACTIVATION_BUFFERS_IN_FLIGHT if buffers is None else int(buffers)
    tokens = int(batch) * int(prompt_tokens)
    return (tokens * peak_activation_elems(model, ep)
            * model["dtype_bytes"] * count)


def cache_capacity_bytes(hbm_capacity_bytes, kv_bytes, staging_bytes,
                         activation_bytes,
                         reserve_bytes=RESERVE_BYTES_PER_GPU,
                         cache_fraction=HYBRID_CACHE_FRACTION):
    """HBM weight-cache budget left after every other resident term.

    v1 subtracted only KV and the reserve, which handed the cache slack that
    the staging buffer and the activations actually consume.
    """
    budget = max(0, int(hbm_capacity_bytes) - int(reserve_bytes))
    slack = budget - int(kv_bytes) - int(staging_bytes) - int(activation_bytes)
    return int(max(0, slack) * cache_fraction)


def hbm_resident_weight_bytes(mode, weight_bytes, cache_capacity):
    """Where the weights live, per mode. Defined once, used by every caller."""
    if mode == "HBM_ONLY":
        return int(weight_bytes)
    if mode == "HBM_HBF_HYBRID":
        return int(cache_capacity)
    return 0


def hbm_ledger(mode, hbm_capacity_bytes, kv_bytes, weight_bytes,
               activation_bytes,
               reserve_bytes=RESERVE_BYTES_PER_GPU,
               staging_bytes=None,
               cache_fraction=HYBRID_CACHE_FRACTION,
               tight_fraction=TIGHT_HEADROOM_FRACTION,
               activation_buffers=ACTIVATION_BUFFERS_IN_FLIGHT):
    """Full ledger for one (config, batch) pair.

    `weight_bytes` is the rank-local model weight footprint; the ledger then
    decides how much of it is HBM-resident for this mode.
    """
    capacity = int(hbm_capacity_bytes)
    reserve = int(reserve_bytes)
    staging = (staging_bytes_per_gpu(mode) if staging_bytes is None
               else int(staging_bytes))
    kv = int(kv_bytes)
    activation = int(activation_bytes)
    # Only HYBRID keeps a weight cache in HBM; the other modes must not
    # inherit a fraction of the slack they never spend on weights.
    cache = (cache_capacity_bytes(capacity, kv, staging, activation, reserve,
                                  cache_fraction)
             if mode == "HBM_HBF_HYBRID" else 0)
    resident_weight = hbm_resident_weight_bytes(mode, weight_bytes, cache)
    resident = resident_weight + kv + staging + activation
    budget = max(0, capacity - reserve)
    headroom = budget - resident
    tight_limit = int(budget * tight_fraction)
    items = [
        ("hbm_resident_weight_bytes", resident_weight),
        ("kv_bytes", kv),
        ("staging_bytes", staging),
        ("activation_bytes", activation),
    ]
    dominant = max(items, key=lambda entry: entry[1])[0]
    overflow_items = []
    if resident > budget:
        # Only an item that cannot fit on its own is named as the cause; an
        # aggregate overflow names the budget and the largest contributor.
        overflow_items = [OVERFLOW_CODES[field] for field, value in items
                          if value > budget]
        verdict = VERDICT_INFEASIBLE
    elif headroom < tight_limit:
        verdict = VERDICT_TIGHT
    else:
        verdict = VERDICT_FEASIBLE
    return {
        "capacity_model_version": CAPACITY_MODEL_VERSION,
        "mode": mode,
        "hbm_capacity_bytes_per_gpu": capacity,
        "reserve_bytes_per_gpu": reserve,
        "budget_bytes_per_gpu": budget,
        "model_weight_bytes_per_gpu": int(weight_bytes),
        "hbm_resident_weight_bytes_per_gpu": resident_weight,
        "hbm_cache_capacity_bytes_per_gpu": cache,
        "kv_bytes_per_gpu": kv,
        "staging_bytes_per_gpu": staging,
        "activation_bytes_per_gpu": activation,
        "activation_buffers_in_flight": int(activation_buffers),
        "resident_bytes_per_gpu": resident,
        "headroom_bytes_per_gpu": headroom,
        "utilization": (float(resident) / float(budget)) if budget else 0.0,
        "tight_fraction": tight_fraction,
        "dominant_item": dominant,
        "verdict": verdict,
        "tight": verdict == VERDICT_TIGHT,
        "overflow_items": overflow_items,
    }


def ledger_reason_codes(ledger):
    """Reason codes a manifest row should carry for this ledger."""
    if ledger["verdict"] != VERDICT_INFEASIBLE:
        return []
    return list(ledger["overflow_items"]) or [BUDGET_OVERFLOW_CODE]


def ledger_comment_fields(ledger):
    """`(comment_prefix, value)` pairs for a resolved config.

    Both config writers (the core generator and the stack-ratio sweep) render
    the same block, so the human-readable sidecar cannot drift from the keys.
    """
    return [
        ("# capacity_model_version", str(ledger["capacity_model_version"])),
        ("# capacity_verdict", ledger["verdict"]),
        ("# capacity_ledger",
         "budget=%d resident=%d headroom=%d utilization=%.4f"
         % (ledger["budget_bytes_per_gpu"], ledger["resident_bytes_per_gpu"],
            ledger["headroom_bytes_per_gpu"], ledger["utilization"])),
        ("# capacity_ledger_items",
         "weight=%d kv=%d staging=%d activation=%d"
         % (ledger["hbm_resident_weight_bytes_per_gpu"],
            ledger["kv_bytes_per_gpu"], ledger["staging_bytes_per_gpu"],
            ledger["activation_bytes_per_gpu"])),
        ("# activation_buffers_in_flight",
         str(ledger["activation_buffers_in_flight"])),
    ]


def select_runnable_rows(exec_rows, core_by_id, allow_infeasible=False):
    """Split queued (run_id, phase) rows by the core manifest's verdict.

    Returns `(kept, skipped_run_ids, tight_run_ids)`. A `CAPACITY_INFEASIBLE`
    row is dropped unless the caller explicitly asks for it, because a timing
    number from a budget that does not close looks like a result; a
    `FEASIBLE_TIGHT` row runs but is reported so the caller can flag it.
    """
    kept = []
    skipped = []
    tight = []
    for row in exec_rows:
        core = core_by_id.get(row["run_id"], {})
        verdict = core.get("feasibility")
        if verdict == VERDICT_INFEASIBLE:
            if allow_infeasible:
                kept.append(row)
            else:
                skipped.append(row["run_id"])
            continue
        kept.append(row)
        if verdict == VERDICT_TIGHT:
            tight.append(row["run_id"])
    return kept, skipped, tight


def describe_gib(value):
    """Human-readable GiB, used by reports and warning strings."""
    return "%.2f GiB" % (float(value) / float(1024**3))