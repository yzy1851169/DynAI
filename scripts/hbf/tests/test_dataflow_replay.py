import unittest

from dataflow_replay import replay


def request(name, events, arrival=0, kv=0):
    return {"id": name, "arrival_ns": arrival, "kv_bytes": {0: kv}, "events": events}


def transfer(name, resource="hbm:0", duration=10, amount=100, **kwargs):
    return {"id": name, "kind": "hbm", "duration_ns": duration,
            "bytes": amount, "resource": resource, **kwargs}


class DataflowReplayTest(unittest.TestCase):
    def test_solo_lags_tokens_and_trailing_drain(self):
        events = [
            transfer("input"),
            {"id": "compute", "kind": "compute", "rank": 0,
             "duration_ns": 3, "deps": {"input": 2}},
            {"id": "token1", "kind": "token", "pass": 0, "deps": ["compute"]},
            {"id": "token2", "kind": "token", "pass": 1, "deps": {"token1": 5}},
            {"id": "finish", "kind": "finish", "deps": ["token2"]},
            {"id": "drain", "kind": "tail", "deps": {"finish": 3}},
        ]
        result = replay([request("a", events, arrival=7)], {"hbm:0": 5})
        row = result["requests"][0]
        self.assertEqual(row["token_ticks_ns"], [22, 27])
        self.assertEqual(row["ttft_ns"], 15)
        self.assertEqual(row["tpot_ns"], 5)
        self.assertEqual(row["finish_ns"], 27)
        self.assertEqual(sum(row["critical_path_ns"].values()), 20)
        self.assertEqual(result["drained_tick_ns"], 30)

    def test_partial_overlap_shares_hbm_and_moves_following_op(self):
        a = request("a", [transfer("hbm"), {
            "id": "compute", "kind": "compute", "rank": 0,
            "deps": ["hbm"], "duration_ns": 2}])
        b = request("b", [transfer("hbm")], arrival=5)
        result = replay([a, b], {"hbm:0": 10})
        self.assertEqual([item["finish_ns"] for item in result["requests"]], [17, 20])
        self.assertEqual(result["events"][1]["start_ns"], 15)

    def test_multi_resource_progressive_sharing(self):
        a = request("a", [transfer("x", ["hbm:0", "link:0"])])
        b = request("b", [transfer("x", "hbm:0")])
        c = request("c", [transfer("x", "link:0")])
        result = replay([a, b, c], {"hbm:0": 10, "link:0": 6})
        ends = [item["finish_ns"] for item in result["requests"]]
        self.assertAlmostEqual(ends[0], 100 / 3)
        self.assertAlmostEqual(ends[1], 100 / 7)
        self.assertAlmostEqual(ends[2], 100 / 3)

    def test_hbm_uses_mixed_bandwidth_for_competing_reads_and_writes(self):
        requests = [request("a", [transfer("x", direction="read")]),
                    request("b", [transfer("x", direction="write")])]
        result = replay(requests, {"hbm:0": {"read": 12, "write": 11, "mixed": 8}})
        self.assertEqual([row["finish_ns"] for row in result["requests"]], [25, 25])

    def test_compute_and_kv_admission(self):
        compute = {"id": "op", "kind": "compute", "rank": 0, "duration_ns": 4}
        requests = [request("a", [compute], kv=3), request("b", [compute], kv=3)]
        result = replay(requests, kv_capacity={0: 6})
        self.assertEqual([row["start_ns"] for row in result["requests"]], [0, 0])
        self.assertEqual([row["finish_ns"] for row in result["requests"]], [4, 8])
        self.assertEqual(result["kv_peak_bytes"], {"0": 6})
        result = replay(requests, kv_capacity={0: 5})
        self.assertEqual([row["start_ns"] for row in result["requests"]], [0, 4])
        self.assertEqual(result["kv_peak_bytes"], {"0": 3})

    def test_inflight_fetch_merge_with_shared_staging(self):
        events = [
            {"id": "acquire", "kind": "stage_acquire",
             "resource": "stage:0", "slot_key": "weight"},
            transfer("fetch", "cpu:0", merge_key="weight", deps=["acquire"]),
            {"id": "release", "kind": "stage_release", "deps": ["fetch"],
             "resource": "stage:0", "slot_key": "weight"},
        ]
        requests = [request("a", events), request("b", events, arrival=2)]
        result = replay(requests, {"cpu:0": 10}, staging_slots={"stage:0": 2})
        self.assertEqual([row["finish_ns"] for row in result["requests"]], [10, 10])
        self.assertEqual([row["merged_transfers"] for row in result["requests"]], [0, 1])
        self.assertEqual(sum(event["bytes"] for event in result["events"]), 100)
        self.assertEqual(result["staging_peak_slots"], {"stage:0": 2})

    def test_hbf_and_cpu_share_two_physical_slots(self):
        def weight_events(block, source, duration):
            prefix = f"{source}/{block}"
            return [
                {"id": prefix + "/acquire", "kind": "stage_acquire",
                 "resource": "stage:0", "slot_key": prefix, "share_key": prefix},
                transfer(prefix + "/fetch", source, duration=duration,
                         merge_key=prefix, stage_resource="stage:0", slot_key=prefix,
                         deps=[prefix + "/acquire"]),
                {"id": prefix + "/release", "kind": "stage_release",
                 "deps": {prefix + "/fetch": 5}, "resource": "stage:0",
                 "slot_key": prefix},
            ]

        hbf = weight_events("a", "hbf:0", 10)
        cpu = weight_events("b", "cpu:0", 15)
        next_cpu = weight_events("c", "cpu:0", 10)
        requests = [request("a", hbf + cpu), request("b", hbf, arrival=2),
                    request("c", next_cpu, arrival=3), request("d", hbf, arrival=11)]
        result = replay(requests, {"cpu:0": 10, "hbf:0": 10},
                        staging_slots={"stage:0": 2})
        self.assertEqual(result["staging_peak_slots"], {"stage:0": 2})
        self.assertEqual([row["finish_ns"] for row in result["requests"]], [20, 15, 31, 16])
        self.assertEqual([row["merged_transfers"] for row in result["requests"]], [0, 1, 0, 1])
        first_c = next(row for row in result["events"] if row["request_id"] == "c")
        self.assertEqual(first_c["queue_ns"], 13)
        self.assertEqual(sum(row["bytes"] for row in result["events"]), 300)

    def test_bad_graph_and_staging_are_rejected(self):
        cycle = [{"id": "x", "kind": "compute", "rank": 0, "deps": ["x"]}]
        with self.assertRaisesRegex(ValueError, "unfinished DataFlow requests"):
            replay([request("a", cycle)])
        unreleased = [{"id": "lease", "kind": "stage_acquire",
                       "resource": "s", "slot_key": 0}]
        with self.assertRaisesRegex(ValueError, "unreleased DataFlow staging"):
            replay([request("a", unreleased)], staging_slots={"s": 1})

    def test_compile_phase_requires_high_fidelity_hbm_and_kv_shape_match(self):
        import json
        from pathlib import Path
        import tempfile
        from run_dataflow import build_request, compile_phase

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pre = root / "pre"
            dec = root / "dec"
            for d, phase, kv_detail, kv_bytes in (
                (pre, "prefill", "kv:write", 1024),
                (dec, "decode", "kv:read", 2048),
            ):
                d.mkdir()
                (d / "capture.json").write_text(json.dumps({
                    "phase": phase, "ratio": "0:6", "ranks": 1, "passes": 1,
                    "flows": 0, "completion_ns": 100, "gpus_per_node": 1,
                    "kv_bytes_per_gpu": 1024, "hbm": ["default", "4e+12", "192"],
                }))
                (d / "network.csv").write_text(
                    "event,tick_ns,src,dst,port,bytes,tag,flow_id,channel,chunk,"
                    "algorithm,protocol,launch_ns,kind,op,wire_bytes,rtt_ns,"
                    "bandwidth_bps,nvls,gpus_per_node,child_flow_ids\n")
                (d / "dataflow.tsv").write_text(
                    "kind\trank\tpass\top\ttick_ns\tend_ns\tbytes\tdetail\n"
                    "hbm_config\t0\t-1\t-1\t0\t0\t0\tpeak_Bps=4e12,eff_read=0.8,eff_write=0.7,eff_rw=0.6,base_lat_read_ns=10,base_lat_write_ns=10,total_pcs=192,burst_bytes=64\n"
                    "op\t0\t0\t0\t0\t100\t0\tattn\n"
                    "compute\t0\t0\t0\t20\t80\t0\t\n"
                    f"hbm\t0\t0\t0\t0\t20\t{kv_bytes}\t{kv_detail}\n"
                    "pass\t0\t0\t0\t100\t100\t0\t\n"
                )
            with self.assertRaisesRegex(ValueError, "initial KV shape"):
                build_request(pre, dec, 0, 0)

            no_hbm = root / "no_hbm"
            no_hbm.mkdir()
            (no_hbm / "capture.json").write_text((pre / "capture.json").read_text())
            (no_hbm / "network.csv").write_text((pre / "network.csv").read_text())
            (no_hbm / "dataflow.tsv").write_text(
                "kind\trank\tpass\top\ttick_ns\tend_ns\tbytes\tdetail\n"
                "op\t0\t0\t0\t0\t100\t0\tattn\n"
                "compute\t0\t0\t0\t20\t80\t0\t\n"
                "pass\t0\t0\t0\t100\t100\t0\t\n"
            )
            with self.assertRaisesRegex(ValueError, "high-fidelity HBM events"):
                compile_phase(no_hbm)

    def test_4nvswitch_topology_capacities_and_misconfig_guard(self):
        from pathlib import Path
        import tempfile
        from run_dataflow import link_capacities

        topo = Path("results/hbf/configs/topologies/B2_H100_4NVSW/network.txt")
        if topo.is_file():
            caps = link_capacities(topo, 16, 8)
            self.assertAlmostEqual(caps["local:out:0"], 450.0)   # 3600 Gbps / 8
            self.assertAlmostEqual(caps["fabric:out:0"], 25.0)   # 200 Gbps / 8
            self.assertAlmostEqual(caps["local:out:0:sw16"], 100.0)  # 800 Gbps
            self.assertAlmostEqual(caps["local:out:0:sw17"], 125.0)  # 1000 Gbps

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.txt"
            bad.write_text(
                "12 8 4 0 4 H100\n"
                "8 9 10 11\n"
                "0 8 2880Gbps 0.000025ms 0\n"
                "0 9 2880Gbps 0.000025ms 0\n"
                "0 10 2880Gbps 0.000025ms 0\n"
                "0 11 2880Gbps 0.000025ms 0\n"
            )
            with self.assertRaisesRegex(ValueError, "exceeds physical limit"):
                link_capacities(bad, 8, 8)


class PrefetchConservationTest(unittest.TestCase):
    """Lookahead accounting invariants on a real prefetch capture.

    Every issued lookahead byte must end up useful, late or wasted; a KV budget
    that is shared with 35 MB weight entries shows up here as a KV coverage
    collapse (the 2026-12 retest found 54/94 layers before the per-class fix).
    """

    ROOTS = (
        "results/hbf/runs/prefetch_retest/captures_v4",
        "results/hbf/runs/prefetch_retest/captures_v3",
    )

    def _stats(self):
        import csv
        from pathlib import Path
        repo = Path(__file__).resolve().parents[3]
        for rel in self.ROOTS:
            root = repo / rel
            if not root.is_dir():
                continue
            for path in sorted(root.glob("*/dp8_tp2-2_4/1162/decode/dataflow_stats.csv")):
                with path.open(newline="") as fh:
                    rows = [r for r in csv.DictReader(fh) if r.get("row_type") == "rank"]
                if rows:
                    return path, rows
        return None, []

    def test_lookahead_bytes_conserve(self):
        path, rows = self._stats()
        if not rows:
            self.skipTest("no prefetch capture available")
        for row in rows:
            for tag, prefix in (("kv", "kv_prefetch_"), ("weight", "weight_prefetch_")):
                issued = int(row[prefix + "issued_bytes"])
                accounted = sum(int(row[prefix + kind + "_bytes"])
                                for kind in ("useful", "late", "wasted"))
                self.assertEqual(issued, accounted, f"{path}: {tag} lookahead not conserved")

    def test_kv_lookahead_covers_streamed_layers(self):
        path, rows = self._stats()
        if not rows:
            self.skipTest("no prefetch capture available")
        for row in rows:
            issued = int(row["kv_prefetch_issued"])
            if not issued:
                continue
            # 94 attention ops: layer 0 has no preceding op, so 93 is the ceiling.
            self.assertGreaterEqual(issued, 90, f"{path}: KV lookahead only {issued}/94")
            self.assertEqual(int(row["kv_prefetch_wasted"]), 0, f"{path}: KV lookahead wasted")


if __name__ == "__main__":
    unittest.main()


def test_segmented_replay_reserves_kv_until_last_token():
    from dataflow_replay import replay_segments

    prefill = [{"id": "compute", "kind": "compute", "rank": 0, "duration_ns": 3}]
    decode = [
        {"id": "compute", "kind": "compute", "rank": 0, "duration_ns": 2},
        {"id": "token", "kind": "token", "deps": {"compute": 0}},
    ]
    requests = [
        {"id": label, "arrival_ns": 0, "kv_bytes": {0: 8},
         "segments": iter([prefill] + [decode] * output)}
        for label, output in (("long", 2), ("short", 1))
    ]
    result = replay_segments(requests, {}, kv_capacity={0: 8}, staging_slots={})
    long, short = result["requests"]
    assert long["token_ticks_ns"] == [5, 7]
    assert long["tpot_ns"] == 2
    assert short["start_ns"] == 7
    assert short["token_ticks_ns"] == [12]
    assert short["tpot_ns"] is None
    assert result["inflight_peak"] == result["admission_queue_peak"] == 1
    assert result["kv_peak_bytes"] == {"0": 8}


def test_calibrated_hbm_uses_full_config_and_contends_within_request():
    from dataflow_replay import replay_segments

    config = dict(peak_Bps=1e9, total_pcs=4, burst_bytes=4, eff_read=1,
                  eff_write=1, eff_rw=.5, base_lat_read_ns=3,
                  base_lat_write_ns=5, small_req_pc_cap=1)
    traffic = [
        transfer("read", kind="hbm_read", rank=0, amount=16, direction="read"),
        transfer("write", kind="hbm_write", rank=0, amount=16, direction="write"),
        transfer("small", kind="hbm_read", rank=0, amount=4, direction="read", release_ns=64),
        {"id": "token", "kind": "token", "deps": ["read", "write", "small"]},
    ]
    result = replay([request("a", traffic)], hbm_configs={0: config})
    ticks = {row["id"]: row["finish_ns"] for row in result["events"]}
    assert ticks == {"read": 67, "write": 69, "small": 83, "token": 83}
    streaming = replay_segments(
        [{"id": "a", "arrival_ns": 0, "kv_bytes": {}, "segments": [traffic]}],
        {}, kv_capacity={}, staging_slots={}, hbm_configs={0: config})
    assert streaming["requests"][0]["token_ticks_ns"] == [83]


def test_calibrated_hbm_same_tick_completions_feed_compute_fifo():
    config = dict(peak_Bps=1e9, total_pcs=1, burst_bytes=4, eff_read=1,
                  eff_write=1, eff_rw=1, base_lat_read_ns=0,
                  base_lat_write_ns=0, small_req_pc_cap=0)
    events = [
        transfer("read", kind="hbm_read", rank=0, amount=4, direction="read"),
        {"id": "compute", "kind": "compute", "rank": 0, "duration_ns": 2, "deps": ["read"]},
    ]
    result = replay([request("first", events), request("second", events)], hbm_configs={0: config})
    computes = [row for row in result["events"] if row["kind"] == "compute"]
    assert [(row["request_id"], row["start_ns"]) for row in computes] == [("first", 8), ("second", 10)]


def test_prepared_segments_preserve_fifo_staging_and_tail_drain():
    import json
    from dataflow_replay import PreparedSegmentReplay, _cpp_backend, replay_segments

    config = dict(peak_Bps=1e9, total_pcs=1, burst_bytes=4, eff_read=1,
                  eff_write=1, eff_rw=1, base_lat_read_ns=0,
                  base_lat_write_ns=0, small_req_pc_cap=0)
    prefill = [
        {"id": "acquire", "kind": "stage_acquire", "resource": "staging:0",
         "slot_key": "weight", "share_key": "weight"},
        transfer("fetch", "hbf:0", amount=4, merge_key="weight",
                 stage_resource="staging:0", slot_key="weight", deps=["acquire"]),
        {"id": "release", "kind": "stage_release", "resource": "staging:0",
         "slot_key": "weight", "deps": ["fetch"]},
    ]
    decode = [
        transfer("read", kind="hbm_read", rank=0, amount=4, direction="read"),
        {"id": "compute", "kind": "compute", "rank": 0, "duration_ns": 2, "deps": ["read"]},
        {"id": "token", "kind": "token", "deps": ["compute"]},
    ]
    long_decode = [
        *decode,
        {"id": "finish", "kind": "finish", "deps": ["token"]},
        {"id": "tail", "kind": "tail", "duration_ns": 5, "deps": ["finish"]},
    ]
    templates = (prefill, decode, long_decode)
    requests = [
        dict(id="first", arrival_ns=0, kv_bytes={0: 4}, segments=[(0, 1), (1, 2), (2, 1)]),
        dict(id="second", arrival_ns=0, kv_bytes={0: 4}, segments=[(0, 1), (1, 1)]),
        dict(id="queued", arrival_ns=0, kv_bytes={0: 8}, segments=[(1, 1)]),
    ]
    options = dict(kv_capacity={0: 8}, staging_slots={"staging:0": 1},
                   hbm_configs={0: config})
    capacities = {"hbf:0": 1}
    expected = replay_segments(
        [dict(row, segments=[templates[index] for index, count in row["segments"]
                             for _ in range(count)]) for row in requests],
        capacities, **options)
    first, second, queued = expected["requests"]
    assert first["token_ticks_ns"][0] == 20
    assert second["token_ticks_ns"] == [22]
    assert second["merged_transfers"] == 1
    assert first["finish_ns"] == first["token_ticks_ns"][-1] + 5
    assert queued["start_ns"] == first["finish_ns"]
    assert expected["kv_peak_bytes"] == {"0": 8}
    assert expected["staging_peak_slots"] == {"staging:0": 1}

    backends = ["python", "auto"]
    if hasattr(_cpp_backend, "prepare_segments"):
        backends.append("cpp")
    for backend in backends:
        prepared = PreparedSegmentReplay(templates, capacities, backend=backend, **options)
        assert json.dumps(prepared.run(iter(requests)), sort_keys=True) == json.dumps(
            expected, sort_keys=True)
        assert prepared.run(iter(requests)) == expected


def test_prepared_segments_backend_selection(monkeypatch):
    import pytest
    import dataflow_replay as replay_module

    monkeypatch.delenv("SIMAI_DATAFLOW_REPLAY_BACKEND", raising=False)
    monkeypatch.setattr(replay_module, "_cpp_backend", None)
    options = dict(kv_capacity={}, staging_slots={})
    templates = ([{"id": "token", "kind": "token"}],)
    prepared = replay_module.PreparedSegmentReplay(templates, {}, **options)
    templates[0][0]["kind"] = "compute"
    result = prepared.run([dict(id=0, arrival_ns=0, kv_bytes={}, segments=[(0, 1)])])
    assert result["requests"][0]["token_ticks_ns"] == [0]
    with pytest.raises(RuntimeError, match="build_dataflow_replay_cpp"):
        replay_module.PreparedSegmentReplay(templates, {}, backend="cpp", **options)
