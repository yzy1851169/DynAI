"""Bounded shared prefix KV block cache for continuous-batching schedulers.

The cache tracks *prefix* blocks only.  Active requests own private suffix
blocks separately; the scheduler must keep the combined occupancy
(``cache.occupancy_blocks + private_blocks``) within the physical KV budget.
Blocks referenced by an in-flight request are pinned and cannot be evicted;
unpinned blocks are managed with an LRU policy.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Any, Iterator, Sequence


class PrefixKeyChain(Sequence[str]):
    """Lazy, block-aligned prefix key chain (avoids materializing 20k+ keys)."""

    __slots__ = ("prefix_id", "n_blocks", "_sep")

    def __init__(self, prefix_id: str, n_blocks: int, sep: str = "#b"):
        self.prefix_id = str(prefix_id)
        self.n_blocks = max(0, int(n_blocks))
        self._sep = sep

    def __len__(self) -> int:
        return self.n_blocks

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self.n_blocks))]
        i = int(idx)
        if i < 0:
            i += self.n_blocks
        if i < 0 or i >= self.n_blocks:
            raise IndexError(i)
        return f"{self.prefix_id}{self._sep}{i}"

    def __iter__(self) -> Iterator[str]:
        for i in range(self.n_blocks):
            yield f"{self.prefix_id}{self._sep}{i}"

    def __repr__(self) -> str:
        return f"PrefixKeyChain({self.prefix_id!r}, {self.n_blocks})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PrefixKeyChain):
            return (self.prefix_id, self.n_blocks, self._sep) == (
                other.prefix_id, other.n_blocks, other._sep)
        return NotImplemented


@dataclass
class _CacheEntry:
    prefix_id: str | None
    refs: int = 0


class PrefixKVCache:
    """LRU cache of shared prefix KV blocks.

    ``capacity_blocks`` is the upper bound for the cache alone.  The scheduler
    generally passes ``total_kv_blocks - private_used`` as the target occupancy
    to :meth:`evict_to` so shared + private never exceed the hardware budget.
    """

    def __init__(self, capacity_blocks: int, policy: str = "lru"):
        capacity = int(capacity_blocks)
        if capacity <= 0:
            raise ValueError("PrefixKVCache capacity_blocks must be positive")
        if str(policy).lower() != "lru":
            raise ValueError(f"unsupported prefix cache policy {policy!r}; only 'lru' is supported")
        self.capacity_blocks = capacity
        self.policy = "lru"
        self._entries: "OrderedDict[Any, _CacheEntry]" = OrderedDict()
        self.eviction_count = 0
        self.commit_count = 0
        self.peak_occupancy = 0

    # ------------------------------------------------------------------
    # Basic accounting
    # ------------------------------------------------------------------
    @property
    def occupancy_blocks(self) -> int:
        return len(self._entries)

    @property
    def free_blocks(self) -> int:
        return self.capacity_blocks - len(self._entries)

    @property
    def pinned_blocks(self) -> int:
        return sum(1 for entry in self._entries.values() if entry.refs > 0)

    @property
    def evictable_blocks(self) -> int:
        return sum(1 for entry in self._entries.values() if entry.refs == 0)

    @property
    def resident_prefix_count(self) -> int:
        return len({entry.prefix_id for entry in self._entries.values() if entry.prefix_id is not None})

    # ------------------------------------------------------------------
    # Lookup / pin / unpin
    # ------------------------------------------------------------------
    @staticmethod
    def _limit(keys: Sequence[Any], limit: int | None) -> int:
        length = len(keys)
        if limit is None:
            return length
        return max(0, min(int(limit), length))

    def lookup(self, keys: Sequence[Any] | None, limit: int | None = None) -> int:
        """Return the number of consecutive leading keys resident in cache."""
        if keys is None:
            return 0
        n = self._limit(keys, limit)
        matched = 0
        for i in range(n):
            if keys[i] not in self._entries:
                break
            matched += 1
        return matched

    def preview_match(self, keys: Sequence[Any] | None, limit: int | None = None) -> int:
        """No-side-effect match count (same semantics as :meth:`lookup`)."""
        return self.lookup(keys, limit)

    def pin(self, keys: Sequence[Any] | None, limit: int | None = None,
            *, prefix_id: str | None = None) -> int:
        if keys is None:
            return 0
        n = self._limit(keys, limit)
        pinned = 0
        for i in range(n):
            key = keys[i]
            entry = self._entries.get(key)
            if entry is None:
                break
            entry.refs += 1
            if prefix_id is not None and entry.prefix_id is None:
                entry.prefix_id = prefix_id
            self._entries.move_to_end(key)
            pinned += 1
        return pinned

    def unpin(self, keys: Sequence[Any] | None, limit: int | None = None) -> int:
        if keys is None:
            return 0
        n = self._limit(keys, limit)
        unpinned = 0
        for i in range(n):
            entry = self._entries.get(keys[i])
            if entry is None:
                continue
            if entry.refs > 0:
                entry.refs -= 1
                unpinned += 1
        return unpinned

    # ------------------------------------------------------------------
    # Commit / eviction
    # ------------------------------------------------------------------
    def commit(self, keys: Sequence[Any] | None, limit: int | None = None,
               *, prefix_id: str | None = None) -> int:
        """Insert missing keys as unpinned resident prefix blocks.

        Existing entries are left in place and touched in LRU order.  The caller
        must ensure the resulting occupancy does not exceed ``capacity_blocks``.
        """
        if keys is None:
            return 0
        n = self._limit(keys, limit)
        inserted = 0
        for i in range(n):
            key = keys[i]
            if key in self._entries:
                self._entries.move_to_end(key)
                if prefix_id is not None and self._entries[key].prefix_id is None:
                    self._entries[key].prefix_id = prefix_id
                continue
            if len(self._entries) >= self.capacity_blocks:
                self.evict_to(self.capacity_blocks - 1)
            if len(self._entries) >= self.capacity_blocks:
                raise ValueError(
                    "prefix cache commit exceeds capacity_blocks "
                    f"({len(self._entries) + 1} > {self.capacity_blocks}) because all blocks are pinned"
                )
            self._entries[key] = _CacheEntry(prefix_id=prefix_id)
            inserted += 1
        self.commit_count += inserted
        if len(self._entries) > self.peak_occupancy:
            self.peak_occupancy = len(self._entries)
        return inserted

    def evict_to(self, target_occupancy: int) -> int:
        """Evict unpinned LRU blocks until occupancy <= target_occupancy."""
        target = max(0, int(target_occupancy))
        if len(self._entries) <= target:
            return 0
        evicted = 0
        while len(self._entries) > target:
            victim = None
            for key, entry in self._entries.items():
                if entry.refs == 0:
                    victim = key
                    break
            if victim is None:
                break
            del self._entries[victim]
            evicted += 1
        self.eviction_count += evicted
        return evicted

    def evict_lru(self, target_free_blocks: int) -> int:
        """Evict unpinned LRU blocks until at least target_free_blocks are free."""
        target = min(self.capacity_blocks, self.capacity_blocks - max(0, int(target_free_blocks)))
        return self.evict_to(target)

    def clear(self) -> int:
        return self.evict_to(0)


def apply_prefix_policy(
    rows: Sequence[dict],
    prefix_hit_rate: float,
    *,
    seed: int = 0,
    workload: str = "policy",
    block_size: int = 16,
) -> list[dict]:
    """Attach deterministic, block-aligned prefix identity to a raw trace.

    ``prefix_hit_rate`` expresses the requested prefix-reuse *shape*, not a free
    KV discount: each request keeps its full context length and gets requested
    ``cached_toks`` plus ``prefix_keys`` for a deterministic prefix group.  The
    scheduler decides the realized hit against the bounded PrefixKVCache.
    """
    rate = max(0.0, min(0.995, float(prefix_hit_rate or 0.0)))
    block_size = max(1, int(block_size))
    group_size = 1
    if rate > 0.0:
        group_size = max(1, int(math.ceil(1.0 / max(0.05, 1.0 - rate))))
    out: list[dict] = []
    for idx, row in enumerate(rows):
        item = dict(row)
        orig = int(item.get("input_toks", item.get("prompt_toks", item.get("orig_prompt_toks", 0))))
        if orig <= 0:
            raise ValueError(f"trace[{idx}]: input length must be positive")
        prompt_blocks = (orig + block_size - 1) // block_size
        if rate > 0.0 and "prefix_keys" not in item:
            cached_blocks = int(math.floor(orig * rate / block_size))
            cached_tokens = min(prompt_blocks * block_size, max(0, cached_blocks * block_size))
            group = idx // group_size
            prefix_id = f"policy:{workload}:seed{int(seed)}:g{group}"
            item.update({
                "input_toks": orig,
                "prompt_toks": orig,
                "orig_prompt_toks": orig,
                "effective_prompt_toks": max(0, orig - cached_tokens),
                "cached_toks": cached_tokens,
                "prefix_hit_toks": cached_tokens,
                "prefix_hit": round(cached_tokens / float(orig), 4),
                "prefix_block_size": block_size,
                "prefix_id": prefix_id,
                "prefix_keys": PrefixKeyChain(prefix_id, prompt_blocks),
                "prefix_source": "session_chain",
                "prefix_provenance": "policy_synthetic_prefix_groups",
            })
        else:
            item.setdefault("input_toks", orig)
            item.setdefault("prompt_toks", orig)
            item.setdefault("orig_prompt_toks", orig)
            item.setdefault("cached_toks", 0)
            item.setdefault("prefix_source", "none")
            item.setdefault("prefix_provenance", "no_prefix_hit")
        out.append(item)
    return out
