#!/usr/bin/env python3
"""Tests for the shared MoE routing plan."""

import tempfile
from pathlib import Path

import numpy as np

import moe_plan


def _selection():
    # 2 layers, 4 tokens, top2, 4 experts.
    return np.asarray(
        [
            [[0, 1], [1, 2], [2, 3], [3, 0]],
            [[0, 0], [1, 1], [2, 2], [3, 3]],
        ],
        dtype=np.int16,
    )


def test_fixture():
    selection = _selection()
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=2, num_experts=4
    )
    assert plan.world == 4
    assert plan.selection_sha256
    first = plan.layer(0)
    assert first.dispatch.tolist() == [[2, 2], [2, 2]]
    assert first.incoming_tokens.tolist() == [4, 4]
    assert first.touched_experts == ((0, 2), (1, 3))
    assert first.matrix("C").tolist() == [[2, 2], [2, 2]]
    assert first.matrix("CT").tolist() == [[2, 2], [2, 2]]
    assert first.dispatch.sum() == selection.shape[1] * selection.shape[2]


def test_asymmetric_transpose():
    selection = np.asarray(
        [
            [[0, 0], [0, 0], [0, 0], [0, 0]],
        ],
        dtype=np.int16,
    )
    plan = moe_plan.build_route_plan(selection, ep=2, tp=1, num_experts=4)
    layer = plan.layer(0)
    assert layer.dispatch.tolist() == [[4, 0], [4, 0]]
    assert layer.matrix("C").tolist() == [[4, 0], [4, 0]]
    assert layer.matrix("CT").tolist() == [[4, 4], [0, 0]]
    assert layer.incoming_tokens.tolist() == [8, 0]
    assert layer.touched_experts == ((0,), ())


def test_skew_and_zero_peers():
    selection = np.asarray(
        [
            [[0, 0], [0, 0], [1, 1], [3, 3]],
        ],
        dtype=np.int16,
    )
    plan = moe_plan.build_route_plan(selection, ep=4, tp=1, num_experts=4)
    layer = plan.layer(0)
    assert layer.dispatch.tolist() == [
        [2, 0, 0, 0],
        [2, 0, 0, 0],
        [0, 2, 0, 0],
        [0, 0, 0, 2],
    ]
    assert layer.incoming_tokens.tolist() == [4, 2, 0, 2]
    assert layer.touched_experts[2] == ()


def test_persist_and_hash():
    plan = moe_plan.build_route_plan(
        _selection(), ep=2, tp=2, num_experts=4
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = moe_plan.write_route_plan(root, plan)
        loaded = moe_plan.load_route_plan(root)
        assert path.exists()
        assert loaded.selection_sha256 == plan.selection_sha256
        assert loaded.layers[1].dispatch.tolist() == plan.layers[1].dispatch.tolist()

        payload = path.read_text()
        path.write_text(payload.replace(plan.selection_sha256, "0" * 64))
        try:
            moe_plan.load_route_plan(root)
        except moe_plan.PlanError as exc:
            assert "hash" in str(exc)
        else:
            raise AssertionError("stale route plan was accepted")


def test_write_ep_matrices_directions():
    plan = moe_plan.build_route_plan(
        _selection(), ep=2, tp=2, num_experts=4
    )
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_ep_matrices(
            root / "fwd",
            plan,
            line_indices=[1, 3],
            op_indices=[0, 0],
            activation_bytes=10,
            direction="C",
        )
        moe_plan.write_ep_matrices(
            root / "combine",
            plan,
            line_indices=[2, 4],
            op_indices=[0, 0],
            activation_bytes=10,
            direction="CT",
        )
        fwd = (root / "fwd" / "rank_0.csv").read_text().splitlines()
        combine = (root / "combine" / "rank_0.csv").read_text().splitlines()
        assert fwd[0].split(",")[:3] == ["1", "0", "0"]
        assert combine[0].split(",")[:3] == ["2", "0", "0"]
        # rank0 EP0 send/recv 20 bytes each; rank1 EP0 peer sends 20 recv 20.
        assert fwd[0].split(",")[3:5] == ["20", "20"]


def test_rank_compute_scaling_and_touched_blocks():
    selection = np.asarray(
        [
            [[0, 0], [0, 0], [1, 1], [3, 3]],
        ],
        dtype=np.int16,
    )
    plan = moe_plan.build_route_plan(selection, ep=4, tp=1, num_experts=4)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_rank_compute(
            root,
            plan,
            row_indices=[7],
            base_compute_ns=[100],
            phase="FORWARD",
            pass_index=2,
        )
        values = moe_plan.load_rank_compute(root / "rank_0.compute.csv")
        # EP0 receives 4 of the balanced 2 assignments -> 2x compute.
        assert values[(2, 7, "FORWARD")] == 200
        values = moe_plan.load_rank_compute(root / "rank_2.compute.csv")
        # EP2 receives nothing; the override remains positive but minimal.
        assert values[(2, 7, "FORWARD")] == 1

        blocks = [{"expert_id": eid, "bytes": eid + 1} for eid in range(4)]
        selected = moe_plan.iter_expert_blocks((3, 1), blocks)
        assert [block["expert_id"] for block in selected] == [3, 1]


def test_single_expert_and_send_recv_conservation():
    # Every token picks expert 0 (E=4, EP=2 -> owner EP0): the whole collective
    # collapses onto one destination, which is the degenerate hot-expert case.
    concentrated = np.zeros((1, 4, 1), dtype=np.int16)
    plan = moe_plan.build_route_plan(
        concentrated, ep=2, tp=1, world=2, num_experts=4
    )
    layer = plan.layer(0)
    # Token i originates on EP i%2, so both source EPs ship everything to EP0.
    assert layer.dispatch.tolist() == [[2, 0], [2, 0]]
    assert layer.incoming_tokens.tolist() == [4, 0]
    assert layer.touched_experts[0] == (0,)
    assert layer.touched_experts[1] == ()

    # Mixed selection: whatever rank r sends to peer p, peer p must book as
    # received from r. A direction bug breaks this equality pair by pair.
    selection = np.asarray([[[0], [1], [1], [3]]], dtype=np.int16)
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=1, world=2, num_experts=4
    )
    assert plan.layer(0).dispatch.tolist() == [[1, 1], [0, 2]]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_ep_matrices(
            root, plan, line_indices=[1], op_indices=[0],
            activation_bytes=8, direction="C",
        )
        sent = {}
        recv = {}
        for rank in range(2):
            for line in (root / ("rank_%d.csv" % rank)).read_text().splitlines():
                _, op, peer, send, receive = line.split(",")
                sent[(rank, int(peer), int(op))] = int(send)
                recv[(rank, int(peer), int(op))] = int(receive)
        for (src, dst, op), value in sent.items():
            assert recv[(dst, src, op)] == value, (src, dst, op, value)
        # rank0 -> rank1 carries one token (8 B); self traffic stays local.
        assert sent[(0, 1, 0)] == 8 and recv[(0, 0, 0)] == 8
        assert sent[(1, 1, 0)] == 16 and sent[(1, 0, 0)] == 0


def test_capacity_drop_and_owner_override():
    selection = np.asarray(
        [[[0, 0], [0, 1], [1, 0], [1, 1]]], dtype=np.int16
    )
    owners = np.asarray([[1, 0]], dtype=np.int64)
    semantics = moe_plan.RouteSemantics(
        capacity_per_expert=1,
        overflow="drop",
        compute_padding="capacity",
    )
    plan = moe_plan.build_route_plan(
        selection,
        ep=2,
        tp=1,
        num_experts=2,
        semantics=semantics,
        owners_by_layer=owners,
    )
    layer = plan.layer(0)
    assert layer.attempted == 8
    assert layer.accepted == 2
    assert layer.dropped == 6
    assert layer.padding_slots == 0
    assert int(layer.dispatch.sum()) == layer.accepted
    assert layer.assignment_owners.shape == (4, 2)
    accepted_owners = layer.assignment_owners[layer.assignment_owners >= 0]
    # Expert 0 is owned by EP1 and expert 1 by EP0.
    assert accepted_owners.tolist() == [1, 0]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root, plan)
        loaded = moe_plan.load_route_plan(root)
        assert loaded.semantics.capacity_per_expert == 1
        assert loaded.layers[0].dropped == 6
        assert loaded.owners_by_layer.tolist() == [[1, 0]]

    padding_plan = moe_plan.build_route_plan(
        selection,
        ep=2,
        tp=1,
        num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=5,
            compute_padding="capacity",
        ),
    )
    assert padding_plan.layer(0).accepted == 8
    assert padding_plan.layer(0).padding_slots == 2


def test_replica_least_loaded_and_lowest_rank():
    selection = np.zeros((1, 4, 1), dtype=np.int16)
    replicas = np.asarray([[[0, 1]]], dtype=np.int64)
    balanced = moe_plan.build_route_plan(
        selection,
        ep=2,
        tp=1,
        num_experts=1,
        replica_table=replicas,
    )
    # Four assignments alternate between the two least-loaded replicas.
    assert balanced.layer(0).assignment_owners.ravel().tolist() == [
        0, 1, 0, 1
    ]
    assert balanced.layer(0).destination_expert_counts.tolist() == [
        [2], [2]
    ]
    ranked = moe_plan.build_route_plan(
        selection,
        ep=2,
        tp=1,
        num_experts=1,
        replica_table=replicas,
        semantics=moe_plan.RouteSemantics(replica_policy="lowest_rank"),
    )
    assert ranked.layer(0).assignment_owners.ravel().tolist() == [0, 0, 0, 0]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root, balanced)
        loaded = moe_plan.load_route_plan(root)
        assert loaded.replicas_by_layer.tolist() == [[[0, 1]]]
        assert loaded.layer(0).assignment_owners.ravel().tolist() == [
            0, 1, 0, 1
        ]


def test_rank_binding_spans_dp_and_requires_tp_colocation():
    selection = np.asarray([[[0, 1], [2, 3]]], dtype=np.int16)
    binding = moe_plan.default_rank_binding(
        tp=2, ep=2, dp=2, node_size=2
    )
    plan = moe_plan.build_route_plan(
        selection, ep=2, tp=2, num_experts=4, binding=binding
    )
    # The dispatch world stays EP*TP; the binding covers EP*TP*DP.
    assert plan.world == 4
    assert plan.binding.world == 8
    assert plan.binding.peer(1, 0, 1, 0) == 6
    assert plan.binding.node_of_ep() == (0, 1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root, plan)
        loaded = moe_plan.load_route_plan(root)
        assert loaded.binding.world == 8
        assert loaded.binding.peer(1, 1, 1, 0) == 7

    single_node = moe_plan.default_rank_binding(
        tp=2, ep=2, dp=1, node_size=1
    )
    try:
        moe_plan.build_route_plan(
            selection, ep=2, tp=2, num_experts=4, binding=single_node
        )
    except moe_plan.PlanError as error:
        assert "spans nodes" in str(error)
    else:
        raise AssertionError("TP shards split across nodes must fail")


def test_routing_epochs_persist_and_replay_without_future_tokens():
    prefix = np.asarray([[[0], [0], [0], [1]]], dtype=np.int16)
    observed = moe_plan.observed_least_loaded_replicas(
        prefix, ep=2, num_experts=3
    )
    # Only the observed window may drive placement: a different future must
    # not change the replica table computed from the same prefix.
    future_a = np.asarray(
        [[[0], [0], [0], [1], [2], [2], [2], [2]]], dtype=np.int16
    )
    future_b = future_a.copy()
    future_b[0, 4:] = 0
    table_a = moe_plan.observed_least_loaded_replicas(
        future_a[:, :4], ep=2, num_experts=3
    )
    table_b = moe_plan.observed_least_loaded_replicas(
        future_b[:, :4], ep=2, num_experts=3
    )
    assert np.array_equal(table_a, table_b)
    table_full = moe_plan.observed_least_loaded_replicas(
        future_a, ep=2, num_experts=3
    )
    assert not np.array_equal(table_a, table_full)

    epoch1 = np.asarray([[[1], [1], [2], [2]]], dtype=np.int16)
    snapshots = [
        moe_plan.RoutingSnapshot(
            epoch=0, selection=prefix, replicas=observed,
            source="observed_least_loaded",
        ),
        moe_plan.RoutingSnapshot(epoch=7, selection=epoch1, source="trace"),
    ]
    plan = moe_plan.build_route_plan(
        prefix, ep=2, tp=1, num_experts=3, routing_epochs=snapshots
    )
    assert plan.epoch_count() == 2
    assert plan.layers_for_epoch(0)[0].attempted == 4
    assert plan.layers_for_epoch(1)[0].attempted == 4
    assert plan.epochs[1].epoch == 7
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        moe_plan.write_route_plan(root, plan)
        loaded = moe_plan.load_route_plan(root)
        assert loaded.epoch_count() == 2
        assert loaded.epochs[1].snapshot.source == "trace"
        assert np.array_equal(
            loaded.epochs[1].snapshot.selection, epoch1
        )
        assert loaded.layers_for_epoch(1)[0].dispatch.tolist() == (
            plan.layers_for_epoch(1)[0].dispatch.tolist()
        )

    out_of_order = [
        moe_plan.RoutingSnapshot(epoch=2, selection=prefix),
        moe_plan.RoutingSnapshot(epoch=1, selection=prefix),
    ]
    try:
        moe_plan.build_route_plan(
            prefix, ep=2, tp=1, num_experts=3,
            routing_epochs=out_of_order,
        )
    except moe_plan.PlanError as error:
        assert "increase" in str(error)
    else:
        raise AssertionError("decreasing epochs must be rejected")


def test_wire_padding_counts_only_transmitted_padding():
    selection = np.zeros((1, 4, 1), dtype=np.int16)
    compute_only = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=2, compute_padding="capacity"
        ),
    ).layer(0)
    assert compute_only.accepted == 2
    assert compute_only.dropped == 2
    assert compute_only.padding_slots == 2
    assert int(compute_only.dispatch.sum()) == 2
    assert int(compute_only.wire_dispatch.sum()) == 2
    assert int(compute_only.matrix("C", wire=True).sum()) == 2

    wired = moe_plan.build_route_plan(
        selection, ep=2, tp=1, num_experts=2,
        semantics=moe_plan.RouteSemantics(
            capacity_per_expert=2, compute_padding="capacity",
            wire_padding=True,
        ),
    ).layer(0)
    # Padded slots are transmitted but never enter the expert batch.
    assert wired.accepted == 2
    assert int(wired.dispatch.sum()) == 2
    assert int(wired.wire_dispatch.sum()) == 4
    assert wired.wire_dispatch.tolist() == [[2, 0], [2, 0]]
    assert int(wired.matrix("CT", wire=True).sum()) == 4


def main():
    tests = [
        test_fixture,
        test_asymmetric_transpose,
        test_skew_and_zero_peers,
        test_single_expert_and_send_recv_conservation,
        test_persist_and_hash,
        test_write_ep_matrices_directions,
        test_rank_compute_scaling_and_touched_blocks,
        test_capacity_drop_and_owner_override,
        test_replica_least_loaded_and_lowest_rank,
        test_rank_binding_spans_dp_and_requires_tp_colocation,
        test_routing_epochs_persist_and_replay_without_future_tokens,
        test_wire_padding_counts_only_transmitted_padding,
    ]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("all moe plan tests passed")


if __name__ == "__main__":
    main()