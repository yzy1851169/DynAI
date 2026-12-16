#!/usr/bin/env python3
"""Tests for the moe-workload/v2 manifest and its rank binding."""

import json
import tempfile
from pathlib import Path

import moe_workload_manifest as manifest_mod


def _fixture(root):
    workload = root / "prefill.txt"
    workload.write_text("DISTRIBUTED_INFERENCE\n1\nlayer_0\n")
    route = root / "route_plan"
    route.mkdir()
    (route / "plan.json").write_text('{"layers": []}\n')
    (route / "layers.json").write_text('{"layers": 1}\n')
    ep = root / "ep"
    ep.mkdir()
    for rank in range(4):
        (ep / ("rank_%d.csv" % rank)).write_text("0,0,0,0,0\n")
    compute = root / "rank_compute"
    compute.mkdir()
    for rank in range(4):
        (compute / ("rank_%d.compute.csv" % rank)).write_text(
            "0,1,FORWARD,10,MODELLED_LINEAR,x\n"
        )
    profile = root / "profile.csv"
    profile.write_text("# status VALIDATED\nfit,1,1\n")
    return workload, route, ep, compute, profile


def _build(root, **overrides):
    workload, route, ep, compute, profile = _fixture(root)
    kwargs = dict(
        generator="unit-test",
        model_family="moe",
        phase="prefill",
        passes=1,
        world=4,
        tp=1,
        ep=4,
        pp=1,
        workload=workload,
        route_plan=route,
        ep_matrix_dir=ep,
        rank_compute_dir=compute,
        profile={"path": str(profile), "sha256": manifest_mod.file_sha256(profile),
                 "status": "VALIDATED", "source": "TEST_FIXTURE"},
        ops=[{"layer_id": 0, "dispatch": {"row_index": 2}}],
    )
    kwargs.update(overrides)
    return manifest_mod.build_manifest(**kwargs), workload, route, ep, profile


def test_standalone_binding_matches_workload_peer_formula():
    binding = manifest_mod.rank_binding(world=8, tp=2, ep=4)
    assert len(binding) == 8
    for item in binding:
        # The workload emits EP peer id ep_rank * tp + tp_rank.
        assert item["ep_rank"] * 2 + item["tp_rank"] == item["global_rank"]
        assert item["pp_stage"] == 0
    try:
        manifest_mod.rank_binding(world=8, tp=2, ep=3)
    except manifest_mod.ManifestError as exc:
        assert "world" in str(exc)
    else:
        raise AssertionError("inconsistent tp/ep/pp was accepted")


def test_megatron_binding_keeps_ep_inside_dp():
    binding = manifest_mod.rank_binding(world=8, tp=2, ep=2, pp=1, dp=4,
                                        ep_within_dp=True)
    assert [item["dp_rank"] for item in binding] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert [item["ep_rank"] for item in binding] == [0, 0, 1, 1, 0, 0, 1, 1]
    assert [item["ep_group"] for item in binding] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert [item["tp_rank"] for item in binding] == [0, 1] * 4
    try:
        manifest_mod.rank_binding(world=8, tp=2, ep=3, dp=4, ep_within_dp=True)
    except manifest_mod.ManifestError as exc:
        assert "divide" in str(exc)
    else:
        raise AssertionError("EP that does not divide DP was accepted")


def test_manifest_roundtrip_and_hash_gate():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        payload, workload, route, ep, profile = _build(root)
        path = manifest_mod.write_manifest(root / "ep" / manifest_mod.MANIFEST_NAME,
                                           payload)
        loaded = manifest_mod.load_manifest(path)
        manifest_mod.verify_manifest(
            loaded, workload=workload, route_plan=route, ep_matrix_dir=ep,
            profile_path=profile,
        )
        # The manifest itself lives in the run dir; the digest must ignore it.
        assert payload["ep_matrices"]["forward"]["rank_files_sha256"] == (
            manifest_mod.rank_files_sha256(ep)
        )
        (ep / "rank_0.csv").write_text("0,0,0,9,9\n")
        try:
            manifest_mod.verify_manifest(loaded, ep_matrix_dir=ep)
        except manifest_mod.ManifestError as exc:
            assert "ep_matrices.forward" in str(exc)
        else:
            raise AssertionError("a changed EP sidecar passed verification")
        workload.write_text("DISTRIBUTED_INFERENCE\n2\n")
        try:
            manifest_mod.verify_manifest(loaded, workload=workload)
        except manifest_mod.ManifestError as exc:
            assert "workload" in str(exc)
        else:
            raise AssertionError("a changed workload passed verification")


def test_manifest_rejects_other_schema_and_missing_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bad = root / "bad.json"
        bad.write_text(json.dumps({"schema": "moe-workload/v1"}))
        try:
            manifest_mod.load_manifest(bad)
        except manifest_mod.ManifestError as exc:
            assert "schema" in str(exc)
        else:
            raise AssertionError("foreign schema accepted")
        try:
            manifest_mod.load_manifest(root / "absent.json")
        except manifest_mod.ManifestError as exc:
            assert "not found" in str(exc)
        else:
            raise AssertionError("missing manifest accepted")


def test_resolved_view_records_runtime_choices():
    with tempfile.TemporaryDirectory() as tmp:
        payload, _, _, _, _ = _build(Path(tmp))
        resolved = manifest_mod.resolved_manifest(
            payload, backend="ns3", mtu=1024, binary_sha256="abc",
            nccl_version="2.30.4",
        )
        assert resolved["schema"] == manifest_mod.RESOLVED_SCHEMA
        assert resolved["backend"] == "ns3"
        assert resolved["mtu"] == 1024
        assert resolved["binary_sha256"] == "abc"
        assert resolved["nccl"]["mock_version"] == "2.30"
        assert resolved["nccl"]["runtime_version"] == "2.30.4"
        assert resolved["workload_sha256"] == payload["workload"]["sha256"]
        assert resolved["passes"] == 1


def main():
    for test in (
        test_standalone_binding_matches_workload_peer_formula,
        test_megatron_binding_keeps_ep_inside_dp,
        test_manifest_roundtrip_and_hash_gate,
        test_manifest_rejects_other_schema_and_missing_file,
        test_resolved_view_records_runtime_choices,
    ):
        test()
        print("PASS", test.__name__)
    print("all moe workload manifest tests passed")


if __name__ == "__main__":
    main()