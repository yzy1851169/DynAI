"""Unified Workload & Model 4-D Dynamicity Registry Loader for SimAI HBF DataFlow.

Design:
  - Data layer: Full-corpus, text-stripped 42-column standard Parquets under
    results/hbf/workload_v4/normalized/requests/*.parquet (~90 MB total, ~1.44M rows).
  - Fallback layer: Lightweight 2048-row smoke JSONL files under trace_replay/ for
    unit tests or environments without duckdb/pyarrow.
  - Slicing layer: On-demand projection & predicate pushdown via SliceConfig
    (contiguous, session_block, random, tail_focus + min/max ctx/out/prefix filters).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

try:
    from prefix_cache import PrefixKeyChain
except ImportError:  # pragma: no cover - package-style import
    from .prefix_cache import PrefixKeyChain

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "results/hbf/configs/workload_registry.yaml"

_PARQUET_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_JSONL_CACHE: Dict[str, List[Dict[str, Any]]] = {}

_NEEDED_PARQUET_COLS = (
    "input_tokens_total",
    "input_tokens_cached",
    "input_tokens_uncached",
    "output_tokens_total",
    "arrival_time_s",
    "session_id",
    "client_id",
    "request_id",
    "prefix_id",
    "prefix_keys",
    "prefix_hashes",
    "prefix_source",
    "prefix_provenance",
    "task_class",
)

PREFIX_BLOCK_SIZE = 16


def _blocks_for_tokens(tokens: int, block_size: int) -> int:
    if tokens <= 0:
        return 0
    return (int(tokens) + int(block_size) - 1) // int(block_size)


@dataclass(frozen=True)
class SliceConfig:
    """On-demand slicing & filtering policy for full-corpus Parquet workloads."""

    slice_mode: str = "contiguous"  # "contiguous" | "session_block" | "random" | "tail_focus"
    min_ctx: Optional[int] = None
    max_ctx: Optional[int] = None
    min_out: Optional[int] = None
    max_out: Optional[int] = None
    min_prefix_hit: Optional[float] = None
    max_prefix_hit: Optional[float] = None
    prefer_parquet: bool = True

    def merged_with(self, defaults: Dict[str, Any]) -> "SliceConfig":
        """Apply workload default_filters where explicit CLI overrides are unset."""
        if not defaults:
            return self
        return SliceConfig(
            slice_mode=self.slice_mode,
            min_ctx=self.min_ctx if self.min_ctx is not None else defaults.get("min_ctx"),
            max_ctx=self.max_ctx if self.max_ctx is not None else defaults.get("max_ctx"),
            min_out=self.min_out if self.min_out is not None else defaults.get("min_out"),
            max_out=self.max_out if self.max_out is not None else defaults.get("max_out"),
            min_prefix_hit=self.min_prefix_hit if self.min_prefix_hit is not None else defaults.get("min_prefix_hit"),
            max_prefix_hit=self.max_prefix_hit if self.max_prefix_hit is not None else defaults.get("max_prefix_hit"),
            prefer_parquet=self.prefer_parquet,
        )


@dataclass(frozen=True)
class ModelCapability:
    model_id: str
    display_name: str
    model_config: str
    surrogate_profile_dir: str
    max_context: int
    moe_layers: int
    sparse_layers: int
    num_experts: int
    top_k: int
    page_size: int
    calibrated_domains: Tuple[str, ...]
    supports_4d: Dict[str, bool]
    specdec_method: str
    default_draft_k: Tuple[int, ...]

    def profile_path(self, repo_root: Path = REPO_ROOT) -> Path:
        return repo_root / self.surrogate_profile_dir

    def config_path(self, repo_root: Path = REPO_ROOT) -> Path:
        return repo_root / self.model_config


def _read_parquet_columns(path: Path) -> Optional[List[Dict[str, Any]]]:
    """Read full-corpus Parquet with column projection via duckdb or pyarrow (zero row cap)."""
    key = str(path.resolve())
    if key in _PARQUET_CACHE:
        return _PARQUET_CACHE[key]

    # Prefer pyarrow (fast, zero SQL overhead) then duckdb
    try:
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in _NEEDED_PARQUET_COLS if c in avail]
        tbl = pf.read(columns=cols)
        pydict = tbl.to_pydict()
        n = tbl.num_rows
        recs = [{c: pydict[c][i] for c in cols} for i in range(n)]
        _PARQUET_CACHE[key] = recs
        return recs
    except Exception:
        pass

    try:
        import duckdb  # type: ignore

        desc = duckdb.sql(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
        avail = {r[0] for r in desc}
        cols = [c for c in _NEEDED_PARQUET_COLS if c in avail]
        col_sql = ", ".join(cols)
        rows = duckdb.sql(f"SELECT {col_sql} FROM read_parquet('{path}')").fetchall()
        recs = [{c: row[j] for j, c in enumerate(cols)} for row in rows]
        _PARQUET_CACHE[key] = recs
        return recs
    except Exception:
        return None


def _read_jsonl_records(path: Path) -> Optional[List[Dict[str, Any]]]:
    key = str(path.resolve())
    if key in _JSONL_CACHE:
        return _JSONL_CACHE[key]
    if not path.exists():
        return None
    recs: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                recs.append(json.loads(ln))
    _JSONL_CACHE[key] = recs
    return recs


@dataclass(frozen=True)
class WorkloadSpec:
    workload_id: str
    label: str
    tier: str
    baseline_only: bool
    provenance: str
    description: str
    trace_jsonl: Optional[str]
    trace_parquet: Optional[str]
    arrival_mode: str
    ctx_mean: int
    ctx_p50: int
    ctx_p99: int
    ctx_capacity: int
    out_mean: int
    out_p50: int
    out_p99: int
    prefix_hit_mean: float
    prefix_hit_median: float
    shared_tok_est: int
    domain_weights: Dict[str, float]
    qps_grid: Tuple[float, ...]
    ttft_slo_ms: float
    tpot_slo_ms: float
    w_hot_sensitivity: bool = False
    default_filters: Dict[str, Any] = field(default_factory=dict)

    def _load_records(
        self,
        *,
        prefer_parquet: bool = True,
        repo_root: Path = REPO_ROOT,
    ) -> Tuple[Optional[List[Dict[str, Any]]], str]:
        """Load empirical records: Full Parquet first (when prefer_parquet=True), JSONL fallback."""
        if prefer_parquet and self.trace_parquet:
            pq_path = repo_root / self.trace_parquet
            if pq_path.exists():
                recs = _read_parquet_columns(pq_path)
                if recs:
                    return recs, "empirical_parquet"

        if self.trace_jsonl:
            jl_path = repo_root / self.trace_jsonl
            recs = _read_jsonl_records(jl_path)
            if recs:
                mode = "empirical_jsonl_fallback" if (prefer_parquet and self.trace_parquet) else "empirical_jsonl"
                return recs, mode

        return None, "parametric"

    def _filter_records(self, recs: List[Dict[str, Any]], sc: SliceConfig) -> List[Dict[str, Any]]:
        if not any(
            v is not None
            for v in (sc.min_ctx, sc.max_ctx, sc.min_out, sc.max_out, sc.min_prefix_hit, sc.max_prefix_hit)
        ):
            return recs
        out: List[Dict[str, Any]] = []
        for r in recs:
            inp_raw = r.get("input_tokens_total")
            if inp_raw is None or inp_raw <= 0:
                continue
            inp = int(inp_raw)
            out_raw = r.get("output_tokens_total")
            out_t = int(out_raw) if out_raw is not None else self.out_mean
            if sc.min_ctx is not None and inp < sc.min_ctx:
                continue
            if sc.max_ctx is not None and inp > sc.max_ctx:
                continue
            if sc.min_out is not None and out_t < sc.min_out:
                continue
            if sc.max_out is not None and out_t > sc.max_out:
                continue
            cached = r.get("input_tokens_cached")
            hit = float(cached) / float(inp) if cached is not None else self.prefix_hit_mean
            if sc.min_prefix_hit is not None and hit < sc.min_prefix_hit:
                continue
            if sc.max_prefix_hit is not None and hit > sc.max_prefix_hit:
                continue
            out.append(r)
        return out if out else recs

    @staticmethod
    def _select_slice(
        pool: List[Dict[str, Any]],
        n: int,
        slice_mode: str,
        rng: np.random.Generator,
    ) -> List[Dict[str, Any]]:
        m = len(pool)
        if m == 0:
            return []
        mode = (slice_mode or "contiguous").lower()

        if mode == "contiguous":
            if m >= n:
                start = int(rng.integers(0, m - n + 1)) if m > n else 0
                return pool[start : start + n]
            # Wrap around cleanly if n exceeds full pool
            start = int(rng.integers(0, m))
            return [pool[(start + i) % m] for i in range(n)]

        if mode == "session_block":
            # Group contiguous/same-session records so multi-turn prefix chains stay intact
            by_sess: Dict[str, List[Dict[str, Any]]] = {}
            sess_order: List[str] = []
            for idx, r in enumerate(pool):
                sid = r.get("session_id")
                key = str(sid) if sid is not None else f"__nosess_{idx // 16}"
                if key not in by_sess:
                    by_sess[key] = []
                    sess_order.append(key)
                by_sess[key].append(r)
            perm = rng.permutation(len(sess_order))
            chosen: List[Dict[str, Any]] = []
            for pi in perm:
                chosen.extend(by_sess[sess_order[int(pi)]])
                if len(chosen) >= n:
                    break
            if len(chosen) < n:
                # Cycle remaining if n > total pool
                base = list(chosen)
                while len(chosen) < n:
                    chosen.extend(base[: n - len(chosen)])
            return chosen[:n]

        if mode == "tail_focus":
            # Rank by combined context + 4*output tail pressure, sample from top 15%
            scores = np.asarray(
                [
                    float(r.get("input_tokens_total") or 0) + 4.0 * float(r.get("output_tokens_total") or 0)
                    for r in pool
                ],
                dtype=np.float64,
            )
            cut = float(np.percentile(scores, 85))
            tail_pool = [pool[i] for i in range(m) if scores[i] >= cut]
            if not tail_pool:
                tail_pool = pool
            replace = len(tail_pool) < n
            idxs = rng.choice(len(tail_pool), size=n, replace=replace)
            return [tail_pool[int(i)] for i in idxs]

        # Default: "random" (without replacement when pool >= n)
        replace = m < n
        idxs = rng.choice(m, size=n, replace=replace)
        return [pool[int(i)] for i in idxs]

    def _sample_domains(
        self, n: int, rng: np.random.Generator, allowed_domains: Optional[Sequence[str]] = None
    ) -> List[str]:
        weights = dict(self.domain_weights)
        if allowed_domains is not None:
            allowed_set = set(allowed_domains)
            filtered = {k: v for k, v in weights.items() if k in allowed_set and v > 0}
            weights = filtered if filtered else {d: 1.0 for d in allowed_domains}
        keys = list(weights.keys())
        probs = np.asarray([float(weights[k]) for k in keys], dtype=np.float64)
        probs = probs / max(1e-12, probs.sum())
        idx = rng.choice(len(keys), size=n, p=probs)
        return [keys[int(i)] for i in idx]

    def sample_dyntrace_params(
        self,
        batch_size: int,
        seed: int = 42,
        *,
        allowed_domains: Optional[Sequence[str]] = None,
        slice_config: Optional[SliceConfig] = None,
        repo_root: Path = REPO_ROOT,
    ) -> Tuple[List[str], List[float]]:
        """Sample per-request (domains, prefix_hits) for CoupledSurrogateGenerator & DynamicTraceProvider."""
        n = max(1, int(batch_size))
        rng = np.random.default_rng(seed)
        domains = self._sample_domains(n, rng, allowed_domains=allowed_domains)
        sc = (slice_config or SliceConfig()).merged_with(self.default_filters)

        recs, _ = self._load_records(prefer_parquet=sc.prefer_parquet, repo_root=repo_root)
        if recs:
            pool = self._filter_records(recs, sc)
            picked = self._select_slice(pool, n, sc.slice_mode, rng)
            hits: List[float] = []
            for rec in picked:
                inp = max(1, int(rec.get("input_tokens_total") or self.ctx_mean))
                cached = rec.get("input_tokens_cached")
                if cached is None:
                    h = self.prefix_hit_mean
                else:
                    h = float(np.clip(float(cached) / float(inp), 0.0, 0.995))
                hits.append(h)
            return domains, hits

        if self.prefix_hit_mean <= 0.0:
            return domains, [0.0] * n
        if abs(self.prefix_hit_mean - self.prefix_hit_median) < 1e-6 and self.ctx_p50 == self.ctx_p99:
            return domains, [float(self.prefix_hit_mean)] * n

        mu = float(np.clip(self.prefix_hit_mean, 0.02, 0.98))
        kappa = 16.0
        hits = np.clip(rng.beta(max(0.5, mu * kappa), max(0.5, (1.0 - mu) * kappa), size=n), 0.0, 0.995).tolist()
        return domains, [float(h) for h in hits]

    def _prefix_metadata(
        self,
        rec: Optional[Dict[str, Any]],
        idx: int,
        inp: int,
        cached_i: int,
        cached_missing: bool,
        block_size: int,
        allow_derived_prefix: bool,
    ) -> Dict[str, Any]:
        """Construct block-aligned prefix identity/provenance for one request."""
        rec = rec or {}
        session_id = rec.get("session_id")
        if session_id is not None:
            session_id = str(session_id)
        explicit_keys = rec.get("prefix_keys") or rec.get("prefix_hashes")
        explicit_source = rec.get("prefix_source")
        explicit_pid = rec.get("prefix_id")

        if cached_missing:
            if not allow_derived_prefix:
                raise ValueError(
                    f"workload {self.workload_id}: input_tokens_cached is missing; "
                    "fixed prefix_hit_mean is a derived fallback. Pass "
                    "allow_derived_prefix=True only for exploratory runs."
                )
            prefix_id = str(explicit_pid) if explicit_pid is not None else (
                f"{self.workload_id}:session:{session_id}" if session_id
                else f"{self.workload_id}:derived:{idx}"
            )
            prompt_blocks = _blocks_for_tokens(inp, block_size)
            prefix_keys = explicit_keys if explicit_keys is not None else PrefixKeyChain(prefix_id, prompt_blocks)
            return {
                "session_id": session_id,
                "prefix_id": prefix_id,
                "prefix_keys": prefix_keys,
                "prefix_source": "derived",
                "prefix_provenance": "registry_fixed_prefix_hit_mean",
            }

        if explicit_keys is not None:
            prefix_id = str(explicit_pid) if explicit_pid is not None else (
                f"{self.workload_id}:session:{session_id}" if session_id
                else f"{self.workload_id}:hash"
            )
            return {
                "session_id": session_id,
                "prefix_id": prefix_id,
                "prefix_keys": explicit_keys,
                "prefix_source": explicit_source or "block_hash",
                "prefix_provenance": rec.get("prefix_provenance") or "measured_trace_block_hash",
            }

        if session_id:
            prefix_id = str(explicit_pid) if explicit_pid is not None else f"{self.workload_id}:session:{session_id}"
            prompt_blocks = _blocks_for_tokens(inp, block_size)
            return {
                "session_id": session_id,
                "prefix_id": prefix_id,
                "prefix_keys": PrefixKeyChain(prefix_id, prompt_blocks),
                "prefix_source": explicit_source or "session_chain",
                "prefix_provenance": rec.get("prefix_provenance") or "measured_trace_session_chain",
            }

        if cached_i > 0:
            if not allow_derived_prefix:
                raise ValueError(
                    f"workload {self.workload_id}: cached_toks={cached_i} has no session_id "
                    "or prefix_keys; cannot preserve prefix identity. Pass "
                    "allow_derived_prefix=True only for exploratory runs."
                )
            prefix_id = f"{self.workload_id}:derived:{idx}"
            return {
                "session_id": None,
                "prefix_id": prefix_id,
                "prefix_keys": PrefixKeyChain(prefix_id, _blocks_for_tokens(inp, block_size)),
                "prefix_source": "derived",
                "prefix_provenance": "missing_prefix_identity",
            }

        return {
            "session_id": None,
            "prefix_id": None,
            "prefix_keys": None,
            "prefix_source": "none",
            "prefix_provenance": "no_prefix_hit",
        }

    def sample_cb_requests(
        self,
        n_reqs: int,
        qps_inst: float,
        seed: int = 42,
        *,
        max_context: Optional[int] = None,
        allowed_domains: Optional[Sequence[str]] = None,
        slice_config: Optional[SliceConfig] = None,
        repo_root: Path = REPO_ROOT,
        prefix_block_size: int = PREFIX_BLOCK_SIZE,
        allow_derived_prefix: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[float], Dict[str, Any]]:
        """Sample a continuous-batching request stream compatible with vllm_cb_scheduler.run_vllm_cb_pool()."""
        n = max(1, int(n_reqs))
        block_size = max(1, int(prefix_block_size))
        rng = np.random.default_rng(seed)
        inter_s = rng.exponential(1.0 / max(1e-6, float(qps_inst)), size=n)
        arrivals_ns = (np.cumsum(inter_s) * 1e9).tolist()
        domains = self._sample_domains(n, rng, allowed_domains=allowed_domains)
        sc = (slice_config or SliceConfig()).merged_with(self.default_filters)

        recs, used_source = self._load_records(prefer_parquet=sc.prefer_parquet, repo_root=repo_root)
        trace: List[Dict[str, Any]] = []
        pool_total_rows = 0

        if recs:
            pool = self._filter_records(recs, sc)
            pool_total_rows = len(pool)
            picked = self._select_slice(pool, n, sc.slice_mode, rng)
            for i, rec in enumerate(picked):
                inp = max(64, int(rec.get("input_tokens_total") or self.ctx_mean))
                if max_context is not None and inp > max_context:
                    inp = int(max_context)
                cached = rec.get("input_tokens_cached")
                if cached is None:
                    cached_i = int(round(inp * self.prefix_hit_mean))
                    cached_missing = True
                else:
                    cached_i = max(0, min(inp, int(cached)))
                    cached_missing = False
                # Block-align the requested prefix hit; remainder is uncached prefill.
                cached_i = (cached_i // block_size) * block_size
                uncached_i = max(0, inp - cached_i)
                out_i = max(8, int(rec.get("output_tokens_total") or self.out_mean))
                if max_context is not None:
                    out_i = min(out_i, max(64, max_context // 4))
                pmeta = self._prefix_metadata(
                    rec, i, inp, cached_i, cached_missing, block_size, allow_derived_prefix)
                trace.append(
                    {
                        "input_toks": inp,
                        "effective_prompt_toks": uncached_i,
                        "cached_toks": cached_i,
                        "output_toks": out_i,
                        "prefix_hit": round(cached_i / float(max(1, inp)), 4),
                        "prefix_block_size": block_size,
                        "domain": domains[i],
                        **pmeta,
                    }
                )
        else:
            if self.prefix_hit_mean > 0.0 and not allow_derived_prefix:
                raise ValueError(
                    f"workload {self.workload_id}: parametric prefix_hit_mean is derived; "
                    "pass allow_derived_prefix=True only for exploratory runs"
                )
            is_fixed = (self.ctx_p50 == self.ctx_p99) and (self.out_p50 == self.out_p99)
            if is_fixed:
                inps = np.full(n, self.ctx_mean, dtype=np.int64)
                outs = np.full(n, self.out_mean, dtype=np.int64)
                hits = np.full(n, self.prefix_hit_mean, dtype=np.float64)
            else:
                def _sample_lognorm(p50: int, p99: int, lo: int, hi: int) -> np.ndarray:
                    p50_f = max(float(lo), float(p50))
                    p99_f = max(p50_f * 1.05, float(p99))
                    sigma = max(0.05, min(1.5, math.log(p99_f / p50_f) / 2.3263))
                    vals = rng.lognormal(mean=math.log(p50_f), sigma=sigma, size=n)
                    return np.clip(np.round(vals), lo, hi).astype(np.int64)

                ctx_hi = int(max_context) if max_context is not None else max(self.ctx_p99 * 2, self.ctx_capacity)
                inps = _sample_lognorm(self.ctx_p50, self.ctx_p99, 128, ctx_hi)
                outs = _sample_lognorm(self.out_p50, self.out_p99, 16, max(self.out_p99 * 2, 8192))
                if self.prefix_hit_mean <= 0.0:
                    hits = np.zeros(n, dtype=np.float64)
                else:
                    mu = float(np.clip(self.prefix_hit_mean, 0.02, 0.98))
                    kappa = 16.0
                    hits = np.clip(rng.beta(max(0.5, mu * kappa), max(0.5, (1.0 - mu) * kappa), size=n), 0.0, 0.995)

            for i in range(n):
                inp = int(inps[i])
                if max_context is not None and inp > max_context:
                    inp = int(max_context)
                h = float(hits[i])
                cached_i = int(round(inp * h))
                cached_i = (cached_i // block_size) * block_size
                uncached_i = max(0, inp - cached_i)
                out_i = max(8, int(outs[i]))
                if cached_i > 0:
                    prefix_id = f"{self.workload_id}:derived:{i}"
                    pmeta = {
                        "session_id": None,
                        "prefix_id": prefix_id,
                        "prefix_keys": PrefixKeyChain(prefix_id, _blocks_for_tokens(inp, block_size)),
                        "prefix_source": "derived",
                        "prefix_provenance": "parametric_prefix_hit_mean",
                    }
                else:
                    pmeta = {
                        "session_id": None,
                        "prefix_id": None,
                        "prefix_keys": None,
                        "prefix_source": "none",
                        "prefix_provenance": "no_prefix_hit",
                    }
                trace.append(
                    {
                        "input_toks": inp,
                        "effective_prompt_toks": uncached_i,
                        "cached_toks": cached_i,
                        "output_toks": out_i,
                        "prefix_hit": round(cached_i / float(max(1, inp)), 4),
                        "prefix_block_size": block_size,
                        "domain": domains[i],
                        **pmeta,
                    }
                )

        source_counts: Dict[str, int] = {}
        for r in trace:
            src = str(r.get("prefix_source", "none"))
            source_counts[src] = source_counts.get(src, 0) + 1
        stats = {
            "source_mode": used_source,
            "slice_mode": sc.slice_mode,
            "pool_total_rows": pool_total_rows,
            "n_reqs": n,
            "mean_input_toks": round(float(np.mean([r["input_toks"] for r in trace])), 1),
            "mean_uncached_toks": round(float(np.mean([r["effective_prompt_toks"] for r in trace])), 1),
            "mean_output_toks": round(float(np.mean([r["output_toks"] for r in trace])), 1),
            "mean_prefix_hit": round(float(np.mean([r["prefix_hit"] for r in trace])), 4),
            "prefix_sources": source_counts,
        }
        return trace, arrivals_ns, stats

    def prepare_cb_bundle(
        self,
        *,
        n_reqs: int,
        qps_grid: Sequence[float],
        seed: int = 42,
        max_context: Optional[int] = None,
        allowed_domains: Optional[Sequence[str]] = None,
        slice_config: Optional[SliceConfig] = None,
        repo_root: Path = REPO_ROOT,
        prefix_block_size: int = PREFIX_BLOCK_SIZE,
        allow_derived_prefix: bool = False,
    ) -> Dict[str, Any]:
        """Pre-slice Parquet once in the master process for zero-I/O dispatch to multi-core workers."""
        dyn_domains, dyn_hits = self.sample_dyntrace_params(
            128,
            seed=seed,
            allowed_domains=allowed_domains,
            slice_config=slice_config,
            repo_root=repo_root,
        )
        qps_streams: Dict[float, Dict[str, Any]] = {}
        for q_idx, qps in enumerate(qps_grid):
            trace, arrivals_ns, stats = self.sample_cb_requests(
                n_reqs=n_reqs,
                qps_inst=float(qps),
                seed=seed + 100 + q_idx * 17,
                max_context=max_context,
                allowed_domains=allowed_domains,
                slice_config=slice_config,
                repo_root=repo_root,
                prefix_block_size=prefix_block_size,
                allow_derived_prefix=allow_derived_prefix,
            )
            qps_streams[float(qps)] = {
                "trace": trace,
                "arrivals_ns": arrivals_ns,
                "stats": stats,
            }
        return {
            "workload_id": self.workload_id,
            "dyn_domains": dyn_domains,
            "dyn_hits": dyn_hits,
            "qps_streams": qps_streams,
        }


class WorkloadRegistry:
    """Central registry for model-agnostic workloads and model-specific 4-D profiles."""

    def __init__(
        self,
        models: Dict[str, ModelCapability],
        workloads: Dict[str, WorkloadSpec],
        presets: Dict[str, List[str]],
        path: Path,
    ):
        self.models = models
        self.workloads = workloads
        self.presets = presets
        self.path = path

    @classmethod
    def load(cls, path: Path = DEFAULT_REGISTRY_PATH) -> "WorkloadRegistry":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        models: Dict[str, ModelCapability] = {}
        for mid, md in (raw.get("models") or {}).items():
            models[mid] = ModelCapability(
                model_id=mid,
                display_name=str(md["display_name"]),
                model_config=str(md["model_config"]),
                surrogate_profile_dir=str(md["surrogate_profile_dir"]),
                max_context=int(md["max_context"]),
                moe_layers=int(md["moe_layers"]),
                sparse_layers=int(md["sparse_layers"]),
                num_experts=int(md["num_experts"]),
                top_k=int(md["top_k"]),
                page_size=int(md.get("page_size", 16)),
                calibrated_domains=tuple(md.get("calibrated_domains") or ()),
                supports_4d=dict(md.get("supports_4d") or {}),
                specdec_method=str(md.get("specdec_method", "none")),
                default_draft_k=tuple(int(x) for x in (md.get("default_draft_k") or [0])),
            )

        workloads: Dict[str, WorkloadSpec] = {}
        for wid, wd in (raw.get("workloads") or {}).items():
            workloads[wid] = WorkloadSpec(
                workload_id=wid,
                label=str(wd["label"]),
                tier=str(wd["tier"]),
                baseline_only=bool(wd.get("baseline_only", False)),
                provenance=str(wd["provenance"]),
                description=str(wd.get("description", "")),
                trace_jsonl=wd.get("trace_jsonl"),
                trace_parquet=wd.get("trace_parquet"),
                arrival_mode=str(wd.get("arrival_mode", "poisson")),
                ctx_mean=int(wd["ctx_mean"]),
                ctx_p50=int(wd.get("ctx_p50", wd["ctx_mean"])),
                ctx_p99=int(wd.get("ctx_p99", wd["ctx_mean"])),
                ctx_capacity=int(wd.get("ctx_capacity", wd["ctx_mean"])),
                out_mean=int(wd["out_mean"]),
                out_p50=int(wd.get("out_p50", wd["out_mean"])),
                out_p99=int(wd.get("out_p99", wd["out_mean"])),
                prefix_hit_mean=float(wd["prefix_hit_mean"]),
                prefix_hit_median=float(wd.get("prefix_hit_median", wd["prefix_hit_mean"])),
                shared_tok_est=int(wd.get("shared_tok_est", int(wd["ctx_mean"] * wd["prefix_hit_mean"]))),
                domain_weights={str(k): float(v) for k, v in (wd.get("domain_weights") or {}).items()},
                qps_grid=tuple(float(x) for x in wd["qps_grid"]),
                ttft_slo_ms=float(wd.get("ttft_slo_ms", 2000.0)),
                tpot_slo_ms=float(wd.get("tpot_slo_ms", 50.0)),
                w_hot_sensitivity=bool(wd.get("w_hot_sensitivity", False)),
                default_filters=dict(wd.get("default_filters") or {}),
            )

        presets: Dict[str, List[str]] = {}
        for pid, pd in (raw.get("presets") or {}).items():
            presets[pid] = list(pd.get("workloads") or [])
        presets["all"] = list(workloads.keys())
        return cls(models=models, workloads=workloads, presets=presets, path=Path(path))

    def get_model(self, model_id: str) -> ModelCapability:
        if model_id not in self.models:
            raise KeyError(f"Unknown model_id '{model_id}'. Available: {sorted(self.models)}")
        return self.models[model_id]

    def get_workload(self, workload_id: str) -> WorkloadSpec:
        if workload_id not in self.workloads:
            raise KeyError(f"Unknown workload_id '{workload_id}'. Available: {sorted(self.workloads)}")
        return self.workloads[workload_id]

    def resolve_workloads(
        self,
        *,
        preset: Optional[str] = None,
        workload_ids: Optional[Sequence[str]] = None,
        model_id: Optional[str] = None,
    ) -> List[WorkloadSpec]:
        if workload_ids:
            ids = list(workload_ids)
        elif preset:
            if preset not in self.presets:
                raise KeyError(f"Unknown preset '{preset}'. Available: {sorted(self.presets)}")
            ids = list(self.presets[preset])
        else:
            ids = list(self.workloads.keys())

        specs = [self.get_workload(wid) for wid in ids]
        if model_id is not None:
            model = self.get_model(model_id)
            for wl in specs:
                self.check_compatibility(model, wl)
        return specs

    @staticmethod
    def check_compatibility(model: ModelCapability, wl: WorkloadSpec) -> Dict[str, Any]:
        if not all(model.supports_4d.values()):
            raise ValueError(f"Model {model.model_id} does not support full 4-D dynamicity: {model.supports_4d}")
        clipped = wl.ctx_mean > model.max_context
        uncalibrated = [d for d in wl.domain_weights if d not in model.calibrated_domains]
        return {
            "model_id": model.model_id,
            "workload_id": wl.workload_id,
            "compatible": not clipped,
            "needs_context_truncation": wl.ctx_p99 > model.max_context,
            "uncalibrated_domains": uncalibrated,
            "supports_4d": True,
        }
