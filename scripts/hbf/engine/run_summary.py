"""Low-overhead timing and terminal summaries shared by the HBF runners.

End-to-end timing is sampled after result processing, just before writing
the summary that contains the timing.
"""

import time

FIELDS = (
    "status", "backend", "entrypoint", "process_wall_s", "replay_wall_s",
    "end_to_end_wall_s", "sim_time_ns", "returncode", "timeout_s", "termination",
    "finish_marker", "expected_requests", "completed_requests",
    "expected_passes", "passes", "planned_flows", "expected_flows", "flows_created",
    "flows_completed", "flows_incomplete", "fct_rows", "mtu", "trace",
    "throughput_req_s", "admission_max", "overloaded", "error",
)


def elapsed(start):
    return round(time.perf_counter() - start, 6)


def print_summary(case, record):
    fields = " ".join(
        f"{key}={' '.join(str(record[key]).splitlines())}"
        for key in FIELDS if record.get(key) is not None
    )
    print(f"[run] {case} {fields}", flush=True)
