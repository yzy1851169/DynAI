"""Compose measured single-request DataFlow event graphs on shared resources."""

from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass, field
import heapq
from itertools import count, repeat
import math
import os
from types import MappingProxyType
from typing import Mapping

from hbm_replay import CalibratedHbm, IDLE, config_values

try:
    import _dataflow_replay_cpp as _cpp_backend
except ImportError:
    _cpp_backend = None


@dataclass
class Event:
    request: int
    spec: Mapping
    id: object
    kind: str
    duration: float
    remaining_deps: int
    ready: float
    dependents: tuple = ()
    blocker: "Event | None" = None
    start: float = 0
    enqueue: float | None = None
    end: float = 0
    remaining_bytes: float = 0
    rate: float = 0
    nominal_rate: float = 0
    resources: tuple = ()
    fixed_latency: float = 0
    merge_key: tuple | None = None
    staging_lease: tuple | None = None
    followers: list = field(default_factory=list)
    merged: bool = False
    bytes: int = 0


@dataclass
class Request:
    id: object
    arrival: float
    kv: dict
    events: list = field(default_factory=list)
    start: float = 0
    finish: Event | None = None
    terminal: Event | None = None
    pending: int = 0
    tokens: list = field(default_factory=list)
    segments: object = None
    traffic: dict = field(default_factory=lambda: defaultdict(int))
    merged_count: int = 0
    completed: dict | None = None


def _nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"{name} must be a nonnegative number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative finite number")
    return value


def _limits(values, name):
    limits = {}
    for key, value in (values or {}).items():
        value = _nonnegative(value, name)
        if value == 0:
            raise ValueError(f"{name} for {key} must be positive")
        limits[key] = value
    return limits


@dataclass(frozen=True)
class EventTemplate:
    spec: Mapping
    id: object
    kind: str
    duration: float
    remaining_deps: int
    release: float
    resources: tuple
    fixed_latency: float
    bytes: int
    merge_key: tuple | None
    dependents: tuple


@dataclass(frozen=True)
class SegmentTemplate:
    events: tuple
    finish: int | None


def _compile_template(rows, *, snapshot=False, request_id=None):
    by_id = {}
    events, edges, outgoing = [], [], []
    finish = None
    for item in rows:
        event_id = item["id"]
        if event_id in by_id:
            raise ValueError(f"duplicate event {event_id} in request {request_id}")
        deps = item.get("deps", {})
        if not isinstance(deps, dict):
            if len(set(deps)) != len(deps):
                raise ValueError(f"duplicate dependency of {event_id}")
            deps = dict.fromkeys(deps, 0)
        kind = item["kind"]
        duration = _nonnegative(item.get("duration_ns", 0), "duration_ns")
        release = _nonnegative(item.get("release_ns", 0), "release_ns")
        amount = _nonnegative(item.get("bytes", 0), "bytes")
        if int(amount) != amount:
            raise ValueError(f"fractional byte count for {event_id}")
        latency = _nonnegative(item.get("fixed_latency_ns", 0), "fixed_latency_ns")
        if latency > duration:
            raise ValueError(f"fixed latency exceeds duration for {event_id}")
        resources = item.get("resources", item.get("resource", ()))
        if isinstance(resources, str):
            resources = (resources,)
        else:
            resources = tuple(resources)
        if len(set(resources)) != len(resources):
            raise ValueError(f"duplicate resources for {event_id}")
        merge_key = None
        if item.get("merge_key") is not None:
            if not amount or not resources:
                raise ValueError(f"mergeable transfer {event_id} requires bytes and resources")
            merge_key = (kind, resources, item["merge_key"], amount)
        if kind == "finish":
            if finish is not None:
                raise ValueError(f"multiple finish markers in request {request_id}")
            finish = len(events)
        metadata = item
        if snapshot:
            metadata = MappingProxyType({key: item[key] for key in
                                         ("rank", "phase", "pass", "group", "peer", "direction",
                                          "slot_key", "share_key", "stage_resource") if key in item})
        by_id[event_id] = len(events)
        events.append((metadata, event_id, kind, duration, len(deps), release,
                       resources, latency, int(amount), merge_key))
        edges.append(deps)
        outgoing.append([])

    if not events:
        raise ValueError(f"request {request_id} has no events")
    for index, deps in enumerate(edges):
        for dep, lag in deps.items():
            if dep not in by_id:
                raise ValueError(f"unknown dependency {dep} of event {events[index][1]}")
            outgoing[by_id[dep]].append((index, _nonnegative(lag, "dependency lag")))
    return SegmentTemplate(tuple(EventTemplate(*args, tuple(deps))
                                 for args, deps in zip(events, outgoing)), finish)


def _start_template(request, index, template):
    request.events = [
        Event(index, event.spec, event.id, event.kind, event.duration,
              event.remaining_deps, event.release, event.dependents,
              resources=event.resources, fixed_latency=event.fixed_latency,
              bytes=event.bytes, merge_key=event.merge_key)
        for event in template.events
    ]
    request.pending = len(request.events)
    request.finish = None if template.finish is None else request.events[template.finish]
    request.terminal = None


def _build_request(spec, index):
    request = Request(spec["id"], _nonnegative(spec["arrival_ns"], "arrival_ns"),
                      {str(rank): _nonnegative(size, "kv_bytes")
                       for rank, size in spec.get("kv_bytes", {}).items()})
    _start_template(request, index, _compile_template(spec["events"], request_id=request.id))
    return request


def _critical_path(request):
    """Account for only the path ending at this request's completion marker."""
    path = defaultdict(float)
    resource_path = defaultdict(float)
    event = request.finish or request.terminal
    while event is not None:
        exposed = event.end - event.ready
        kind = event.spec.get("group", event.kind)
        path[kind] += exposed
        if event.kind == "compute":
            resource_path[f"compute:{event.spec['rank']}"] += exposed
        elif event.resources:
            resource_path[" + ".join(event.resources)] += exposed
        previous = event.blocker
        before = previous.end if previous is not None else request.start
        path["dependency_gap"] += event.ready - before
        event = previous
    return dict(sorted(path.items())), dict(sorted(resource_path.items()))


class Replay:
    def __init__(self, requests, capacities, max_inflight, kv_capacity, staging_slots,
                 *, streaming=False, hbm_configs=None):
        self.streaming = streaming
        self.calibrated = bool(hbm_configs)
        self.hbm = {}
        self.hbm_pending = {}
        self.hbm_wake = {}
        self.hbm_ids = count()
        if streaming:
            self.requests = [
                Request(spec["id"], _nonnegative(spec["arrival_ns"], "arrival_ns"),
                        {str(rank): _nonnegative(size, "kv_bytes")
                         for rank, size in spec["kv_bytes"].items()},
                        segments=iter(spec["segments"]))
                for spec in requests
            ]
        else:
            self.requests = [_build_request(spec, index) for index, spec in enumerate(requests)]
        if not self.requests:
            raise ValueError("expected at least one request")
        if len({request.id for request in self.requests}) != len(self.requests):
            raise ValueError("duplicate request id")
        self.capacities = {}
        for resource, limit in (capacities or {}).items():
            if isinstance(limit, dict):
                if set(limit) != {"read", "write", "mixed"}:
                    raise ValueError(f"directional capacity for {resource} requires read/write/mixed")
                limit = _limits(limit, f"directional capacity of {resource}")
            else:
                limit = _limits({resource: limit}, "resource capacity")[resource]
            self.capacities[resource] = limit
        self.max_inflight = _nonnegative(max_inflight, "max_inflight") or len(self.requests)
        if int(self.max_inflight) != self.max_inflight:
            raise ValueError("max_inflight must be an integer")
        self.kv_capacity = {str(rank): size for rank, size in
                            _limits(kv_capacity, "KV capacity").items()}
        self.staging_slots = _limits(staging_slots, "staging slots")
        if any(int(slots) != slots for slots in self.staging_slots.values()):
            raise ValueError("staging slots must be integers")
        self.kv_used = defaultdict(int)
        self.kv_peak = defaultdict(int)
        self.staging_used = defaultdict(int)
        self.staging_peak = defaultdict(int)
        self.staging_holders = {}
        self.staging_refs = defaultdict(int)
        self.staging_resident_transfers = defaultdict(set)
        self.staging_queues = defaultdict(deque)
        self.admission_queue = deque()
        self.inflight = 0
        self.inflight_peak = 0
        self.admission_queue_peak = 0
        self.compute_queues = defaultdict(deque)
        self.compute_busy = set()
        self.active = {}
        self.shared_transfers = {}
        self.queue = []
        self.now = 0.0
        self.sequence = count()
        for index, request in enumerate(self.requests):
            for rank, size in request.kv.items():
                if rank in self.kv_capacity and size > self.kv_capacity[rank]:
                    raise ValueError(f"request {request.id} exceeds rank {rank} KV capacity")
            self._schedule(request.arrival, "arrival", index)
        try:
            for rank, config in (hbm_configs or {}).items():
                self.hbm[int(rank)] = CalibratedHbm(config)
        except BaseException:
            self.close()
            raise

    def close(self):
        for model in self.hbm.values():
            model.close()

    def _arm_hbm(self, rank, next_tick):
        generation = self.hbm_wake.get(rank, 0) + 1
        self.hbm_wake[rank] = generation
        if next_tick != IDLE:
            self._schedule(next_tick, "hbm", (rank, generation))

    def _step_hbm(self, rank, generation):
        if self.hbm_wake[rank] != generation:
            return
        next_tick, done = self.hbm[rank].step(int(self.now))
        for event_id in done:
            self._done(self.hbm_pending.pop(event_id))
        self._arm_hbm(rank, next_tick)

    def _schedule(self, time, action, value):
        if self.calibrated:
            time = math.ceil(time)
        heapq.heappush(self.queue, (time, next(self.sequence), action, value))

    def _admit(self):
        while self.admission_queue and self.inflight < self.max_inflight:
            index = self.admission_queue[0]
            request = self.requests[index]
            if any(self.kv_used[rank] + size > self.kv_capacity[rank]
                   for rank, size in request.kv.items() if rank in self.kv_capacity):
                return
            self.admission_queue.popleft()
            self.inflight += 1
            self.inflight_peak = max(self.inflight_peak, self.inflight)
            request.start = self.now
            for rank, size in request.kv.items():
                self.kv_used[rank] += size
                self.kv_peak[rank] = max(self.kv_peak[rank], self.kv_used[rank])
            if self.streaming and not self._start_segment(request, index):
                raise ValueError(f"request {request.id} has no segments")
            if not self.streaming:
                self._schedule_roots(request)

    def _schedule_roots(self, request):
        for event in request.events:
            event.ready += self.now
            if event.remaining_deps == 0:
                self._schedule(event.ready, "ready", event)

    def _start_segment(self, request, index):
        rows = next(request.segments, None)
        if rows is None:
            return False
        template = (rows if isinstance(rows, SegmentTemplate)
                    else _compile_template(rows, request_id=request.id))
        _start_template(request, index, template)
        self._schedule_roots(request)
        return True

    def _start_compute(self, rank):
        if rank in self.compute_busy or not self.compute_queues[rank]:
            return
        event = self.compute_queues[rank].popleft()
        self.compute_busy.add(rank)
        event.start = self.now
        self._schedule(self.now + event.duration, "done", event)

    def _admit_staging(self, resource):
        queue = self.staging_queues[resource]
        for _ in range(len(queue)):
            event = queue.popleft()
            slot = event.spec["slot_key"]
            holder = (event.request, resource, slot)
            if holder in self.staging_holders:
                raise ValueError(f"staging slot already held by {holder}")
            share_key = event.spec.get("share_key")
            lease = (resource, "shared", share_key) if share_key is not None else (
                resource, "private", event.request, slot)
            if lease not in self.staging_refs:
                if self.staging_used[resource] >= self.staging_slots[resource]:
                    queue.append(event)
                    continue
                self.staging_used[resource] += 1
                self.staging_peak[resource] = max(
                    self.staging_peak[resource], self.staging_used[resource])
            event.start = self.now
            self.staging_holders[holder] = lease
            self.staging_refs[lease] += 1
            self._schedule(self.now, "done", event)

    def _staging(self, event):
        resource, = event.resources
        if resource not in self.staging_slots:
            raise ValueError(f"missing slot count for staging resource {resource}")
        if event.kind == "stage_acquire":
            self.staging_queues[resource].append(event)
            self._admit_staging(resource)
            return
        key = (event.request, resource, event.spec["slot_key"])
        if key not in self.staging_holders:
            raise ValueError(f"unmatched staging release for {key}")
        lease = self.staging_holders.pop(key)
        self.staging_refs[lease] -= 1
        if not self.staging_refs[lease]:
            del self.staging_refs[lease]
            self.staging_resident_transfers.pop(lease, None)
            self.staging_used[resource] -= 1
        self._schedule(self.now, "done", event)
        self._admit_staging(resource)

    def _issue(self, event):
        event.start = self.now
        if event.kind == "compute":
            rank = event.spec["rank"]
            event.enqueue = self.now
            self.compute_queues[rank].append(event)
            self._start_compute(rank)
            return
        if event.kind in {"stage_acquire", "stage_release"}:
            self._staging(event)
            return
        if event.merge_key is not None:
            if "stage_resource" in event.spec:
                holder = (event.request, event.spec["stage_resource"],
                          event.spec["slot_key"])
                if holder not in self.staging_holders:
                    raise ValueError(f"transfer {event.id} has no staging lease")
                event.staging_lease = self.staging_holders[holder]
                event.merge_key += (event.staging_lease,)
                if event.merge_key in self.staging_resident_transfers[event.staging_lease]:
                    event.merged = True
                    self._schedule(self.now, "done", event)
                    return
            leader = self.shared_transfers.get(event.merge_key)
            if leader is not None:
                event.merged = True
                leader.followers.append(event)
                return
            self.shared_transfers[event.merge_key] = event
        if self.hbm and event.kind in ("hbm_read", "hbm_write") and event.bytes:
            rank = event.spec["rank"]
            event_id = next(self.hbm_ids)
            self.hbm_pending[event_id] = event
            next_tick = self.hbm[rank].submit(int(self.now), event.bytes,
                                              event.kind == "hbm_write", event_id)
            self._arm_hbm(rank, next_tick)
            return
        service = event.duration - event.fixed_latency
        if not event.resources or not self.capacities or not event.bytes or service == 0:
            self._schedule(self.now + event.duration, "done", event)
            return
        for resource in event.resources:
            if resource not in self.capacities:
                raise ValueError(f"missing capacity for resource {resource}")
        event.remaining_bytes = event.bytes
        event.nominal_rate = event.bytes / service
        self.active[(event.request, event.id)] = event

    def _done(self, event):
        event.end = self.now
        request = self.requests[event.request]
        request.pending -= 1
        request.terminal = event
        if event.kind == "compute":
            rank = event.spec["rank"]
            self.compute_busy.remove(rank)
            if not self.hbm:
                self._start_compute(rank)
        if event.kind == "token":
            request.tokens.append((event.spec.get("pass", 0), self.now))
        if event.merge_key is not None and not event.merged:
            del self.shared_transfers[event.merge_key]
            if event.staging_lease is not None:
                self.staging_resident_transfers[event.staging_lease].add(event.merge_key)
            for follower in event.followers:
                self._schedule(self.now, "done", follower)
        for index, lag in event.dependents:
            dependent = request.events[index]
            ready = self.now + lag
            if (ready > dependent.ready or
                    (ready == dependent.ready and
                     (dependent.blocker is None or event.end > dependent.blocker.end))):
                dependent.ready = ready
                dependent.blocker = event
            dependent.remaining_deps -= 1
            if dependent.remaining_deps == 0:
                self._schedule(dependent.ready, "ready", dependent)
        if self.hbm and event.kind == "compute":
            self._start_compute(event.spec["rank"])
        if self.streaming:
            if event.bytes and not event.merged:
                request.traffic[event.spec.get("group", event.kind)] += event.bytes
            request.merged_count += event.merged
            event.blocker = None
            if request.pending == 0 and not self._start_segment(request, event.request):
                request.completed = self._stream_result(request)
                # Break the graph references as tokens finish and requests leave.
                request.events = []
                request.finish = request.terminal = None
                self._release(request)
        elif event is request.finish or (request.finish is None and request.pending == 0):
            self._release(request)

    def _release(self, request):
        self.inflight -= 1
        for rank, size in request.kv.items():
            self.kv_used[rank] -= size
        self._admit()

    def _rates(self):
        """Allocate weighted max-min shares, capped by each measured solo rate.

        Constraints only apply when multiple requests share a resource. One
        request's sampled rates already include its own traffic overlap.
        """
        users = defaultdict(list)
        for event in self.active.values():
            event.rate = event.nominal_rate
            for resource in event.resources:
                users[resource].append(event)
        shared = {}
        for resource, events in users.items():
            if len(events) > 1 and any(event.request != events[0].request for event in events):
                shared[resource] = events
        if not shared:
            return

        constrained = {(event.request, event.id): event
                       for events in shared.values() for event in events}
        fraction = 0.0
        limits = {}
        for resource, events in shared.items():
            limit = self.capacities[resource]
            if isinstance(limit, dict):
                directions = {event.spec.get("direction", "mixed") for event in events}
                direction = next(iter(directions)) if len(directions) == 1 else "mixed"
                limit = limit[direction]
            limits[resource] = limit
        residual = limits.copy()
        while constrained:
            slopes = {
                resource: sum(event.nominal_rate for event in events
                              if (event.request, event.id) in constrained)
                for resource, events in shared.items()
            }
            step = min([1.0 - fraction] +
                       [max(0.0, residual[resource]) / slope
                        for resource, slope in slopes.items() if slope > 0])
            fraction += step
            if fraction >= 1.0:
                break
            saturated = set()
            for resource, slope in slopes.items():
                if slope == 0:
                    continue
                residual[resource] -= step * slope
                if residual[resource] > 1e-12 * limits[resource]:
                    continue
                saturated.update((event.request, event.id) for event in shared[resource])
            if not saturated.intersection(constrained):
                raise RuntimeError("DataFlow resource allocation failed to advance")
            for key in saturated:
                event = constrained.pop(key, None)
                if event is not None:
                    event.rate = event.nominal_rate * fraction

    def _advance(self):
        next_event = self.queue[0][0] if self.queue else math.inf
        self._rates()
        next_transfer = min((event.remaining_bytes / event.rate
                             for event in self.active.values() if event.rate > 0),
                            default=math.inf)
        elapsed = min(next_event - self.now, next_transfer)
        if not math.isfinite(elapsed):
            raise ValueError("DataFlow replay stalled with unfinished transfers")
        if next_event - self.now <= next_transfer:
            self.now = next_event
        else:
            self.now += elapsed
        finished = []
        for key, event in self.active.items():
            event.remaining_bytes -= event.rate * elapsed
            if event.remaining_bytes <= max(1e-9, event.bytes * 1e-12):
                finished.append(key)
        for key in finished:
            event = self.active.pop(key)
            self._schedule(self.now + event.fixed_latency, "done", event)

    def run(self, include_events):
        try:
            return self._run(include_events)
        finally:
            self.close()

    def _break_staging_deadlock(self):
        best = None
        for resource in sorted(self.staging_queues):
            queue = self.staging_queues[resource]
            for pos, event in enumerate(queue):
                if best is None or event.request < best[0]:
                    best = (event.request, resource, pos)
        if best is None:
            return False
        _, resource, pos = best
        queue = self.staging_queues[resource]
        event = queue[pos]
        del queue[pos]
        slot = event.spec["slot_key"]
        holder = (event.request, resource, slot)
        if holder in self.staging_holders:
            raise ValueError(f"staging slot already held by {holder}")
        share_key = event.spec.get("share_key")
        lease = (resource, "shared", share_key) if share_key is not None else (
            resource, "private", event.request, slot)
        if lease not in self.staging_refs:
            self.staging_used[resource] += 1
            self.staging_peak[resource] = max(
                self.staging_peak[resource], self.staging_used[resource])
        event.start = self.now
        self.staging_holders[holder] = lease
        self.staging_refs[lease] += 1
        self._schedule(self.now, "done", event)
        return True

    def _run(self, include_events):
        while True:
            while self.queue or self.active:
                self._advance()
                while self.queue and self.queue[0][0] <= self.now:
                    _, _, action, value = heapq.heappop(self.queue)
                    if action == "arrival":
                        self.admission_queue.append(value)
                        self._admit()
                        self.admission_queue_peak = max(self.admission_queue_peak,
                                                        len(self.admission_queue))
                    elif action == "hbm":
                        self._step_hbm(*value)
                    elif action == "ready":
                        self._issue(value)
                    else:
                        self._done(value)
            if not self._break_staging_deadlock():
                break
        incomplete = [request.id for request in self.requests
                      if request.pending or (self.streaming and request.completed is None)]
        if incomplete:
            raise ValueError(f"unfinished DataFlow requests: {incomplete}; check graph and capacity")
        if self.staging_holders:
            raise ValueError(f"unreleased DataFlow staging leases: {self.staging_holders}")
        requests = [request.completed if self.streaming else self._request_result(request)
                    for request in self.requests]
        result = {
            "requests": requests,
            "makespan_ns": max(row["finish_ns"] for row in requests)
            - min(row["arrival_ns"] for row in requests),
            "drained_tick_ns": self.now,
            "kv_peak_bytes": dict(self.kv_peak),
            "staging_peak_slots": dict(self.staging_peak),
        }
        if self.streaming:
            result.update(inflight_peak=self.inflight_peak,
                          admission_queue_peak=self.admission_queue_peak)
        if include_events:
            result["events"] = [
                {"request_id": request.id, "id": event.id, "kind": event.kind,
                 "rank": event.spec.get("rank"), "phase": event.spec.get("phase"),
                 "pass": event.spec.get("pass"), "resources": event.resources,
                 "group": event.spec.get("group"), "peer": event.spec.get("peer"),
                 "ready_ns": event.ready, "enqueue_ns": event.enqueue, "start_ns": event.start, "finish_ns": event.end,
                 "queue_ns": event.start - event.ready, "baseline_ns": event.duration,
                 "detail": event.spec.get("detail"),
                 "bytes": 0 if event.merged else event.bytes, "merged": event.merged}
                for request in self.requests for event in request.events
            ]
        return result

    def _stream_result(self, request):
        tokens = [tick for _, tick in request.tokens]
        return {
            "id": request.id,
            "arrival_ns": request.arrival,
            "start_ns": request.start,
            "finish_ns": self.now,
            "queue_ns": request.start - request.arrival,
            "service_ns": self.now - request.start,
            "latency_ns": self.now - request.arrival,
            "ttft_ns": tokens[0] - request.arrival if tokens else None,
            "tpot_ns": (tokens[-1] - tokens[0]) / (len(tokens) - 1)
            if len(tokens) > 1 else None,
            "token_ticks_ns": tokens,
            "transfer_bytes": dict(sorted(request.traffic.items())),
            "merged_transfers": request.merged_count,
        }

    @staticmethod
    def _request_result(request):
        finish = (request.finish or request.terminal).end
        tokens = [tick for _, tick in sorted(request.tokens)]
        path, resource_path = _critical_path(request)
        traffic = defaultdict(int)
        for event in request.events:
            if event.bytes and not event.merged:
                traffic[event.spec.get("group", event.kind)] += event.bytes
        return {
            "id": request.id,
            "arrival_ns": request.arrival,
            "start_ns": request.start,
            "finish_ns": finish,
            "queue_ns": request.start - request.arrival,
            "service_ns": finish - request.start,
            "latency_ns": finish - request.arrival,
            "ttft_ns": tokens[0] - request.arrival if tokens else None,
            "tpot_ns": (tokens[-1] - tokens[0]) / (len(tokens) - 1)
            if len(tokens) > 1 else None,
            "token_ticks_ns": tokens,
            "critical_path_ns": path,
            "critical_path_by_resource_set_ns": resource_path,
            "transfer_bytes": dict(sorted(traffic.items())),
            "merged_transfers": sum(event.merged for event in request.events),
        }


def replay(requests, capacities=None, *, max_inflight=0, kv_capacity=None,
           staging_slots=None, include_events=True, backend=None, hbm_configs=None):
    """Return request metrics and optionally the scheduled events.

    All times are in ns and resource capacities are in bytes/ns. Event release
    times are relative to admission. A dependency can carry a nonnegative lag.
    Independent requests keep original durations without resource contention.
    HBM caps may give separate read, write and mixed bandwidths. Stage
    acquire/release events use slot_key to match. Acquirers with a common
    share_key hold one physical slot. Mergeable transfers may identify a held
    slot using stage_resource and slot_key.
    """
    selected = (backend or os.environ.get("SIMAI_DATAFLOW_REPLAY_BACKEND", "auto")).lower()
    if selected not in ("auto", "cpp", "python"):
        raise ValueError(f"unsupported replay backend: {selected}")
    if hbm_configs:
        if backend == "cpp":
            raise ValueError("calibrated HBM uses the shared event scheduler")
        return Replay(requests, capacities, max_inflight, kv_capacity, staging_slots,
                      hbm_configs=hbm_configs).run(include_events)
    if selected == "cpp":
        if _cpp_backend is None:
            raise RuntimeError("C++ replay backend (_dataflow_replay_cpp) is not built")
        return _cpp_backend.replay(
            requests, capacities, max_inflight=max_inflight,
            kv_capacity=kv_capacity, staging_slots=staging_slots,
            include_events=include_events,
        )
    if selected == "auto" and _cpp_backend is not None:
        return _cpp_backend.replay(
            requests, capacities, max_inflight=max_inflight,
            kv_capacity=kv_capacity, staging_slots=staging_slots,
            include_events=include_events,
        )
    return Replay(requests, capacities, max_inflight, kv_capacity, staging_slots).run(include_events)


def replay_segments(requests, capacities, *, kv_capacity, staging_slots, hbm_configs=None):
    """Replay prefill and token-sized segments lazily, retaining request metrics."""
    return Replay(requests, capacities, 0, kv_capacity, staging_slots, streaming=True,
                  hbm_configs=hbm_configs).run(False)


class PreparedSegmentReplay:
    """Reuse templates and capacity configuration across independent replays."""

    def __init__(self, templates, capacities, *, kv_capacity, staging_slots,
                 hbm_configs=None, backend=None):
        selected = (backend or os.environ.get("SIMAI_DATAFLOW_REPLAY_BACKEND", "auto")).lower()
        if selected not in ("auto", "cpp", "python"):
            raise ValueError(f"unsupported replay backend: {selected}")
        prepare_cpp = getattr(_cpp_backend, "prepare_segments", None)
        if selected == "cpp" and prepare_cpp is None:
            raise RuntimeError("build the segmented C++ backend with build_dataflow_replay_cpp.sh")
        self.native = None
        if selected != "python" and prepare_cpp is not None:
            configs = {int(rank): config_values(config)
                       for rank, config in (hbm_configs or {}).items()}
            self.native = prepare_cpp(templates, capacities, kv_capacity, staging_slots, configs)
        else:
            self.templates = tuple(_compile_template(rows, snapshot=True) for rows in templates)
            self.capacities = capacities
            self.kv_capacity = kv_capacity
            self.staging_slots = staging_slots
            self.hbm_configs = hbm_configs

    def run(self, requests):
        if self.native is not None:
            return _cpp_backend.replay_segments(self.native, requests)

        def unpack(request):
            def segments():
                for index, repetitions in request["segments"]:
                    if not 0 <= index < len(self.templates) or not 0 < repetitions < 2**32:
                        raise ValueError("invalid segment template index or repeat count")
                    yield from repeat(self.templates[index], repetitions)
            return dict(request, segments=segments())

        return replay_segments((unpack(request) for request in requests), self.capacities,
                               kv_capacity=self.kv_capacity, staging_slots=self.staging_slots,
                               hbm_configs=self.hbm_configs)
