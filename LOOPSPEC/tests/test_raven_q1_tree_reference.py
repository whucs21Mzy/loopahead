"""CPU regression checks for Raven's staged q1-tree KV handoff."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.request import (
    PendingQ1TreeVerification,
    RecurrentRequest,
    _RavenBlockStates,
    _gather_owned_kv_slots,
    _scatter_kv_slots,
)
from sglang_recurrent.loopspec.branching.manager import (
    BranchManager,
    TimelineCursor,
    _BranchNode,
)
from sglang_recurrent.server.loopspec_runner import (
    _graph_configuration,
    _pipeline_branch_width,
)


class _DoneEvent:
    def synchronize(self):
        return None


class _BranchManager:
    def __init__(self, cursors):
        self.cursors = cursors
        self.discarded = []

    def get_or_create_cursors(self, role, stages, branches, parents):
        return [
            self.cursors[(role, stage, branch)]
            for stage, branch in zip(stages, branches, strict=True)
        ]

    def discard_branches(self, branches):
        self.discarded.extend(branches)


class RavenQ1TreeReferenceTest(unittest.TestCase):
    def test_stage0_reuse_requires_all_installed_q1_role_slots(self):
        roles = (("pre", 0), ("core", 0), ("core", 1), ("post", 1))
        parent = _BranchNode(branch_id=5)
        node = _BranchNode(branch_id=6, parent=parent)
        slots = tuple((role, stage, 100 + row) for row, (role, stage) in enumerate(roles))
        for row, (role, stage) in enumerate(roles):
            getattr(parent, f"{role}_cursors")[stage] = TimelineCursor(row, 14)
            getattr(node, f"{role}_cursors")[stage] = TimelineCursor(
                row + 4, 15, owned_kv_slots=[100 + row],
            )
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.request = SimpleNamespace(prefill_len=10,
            branch_manager=SimpleNamespace(_branch_nodes={5: parent, 6: node}))
        executor.schedule = SimpleNamespace(step_size=2, stages=8, proposal_stage=1)
        executor.endpoint_kind = {1: "q1"}
        cached = SimpleNamespace(token=7, state=42, role_kv_slots=slots)
        lane = PipelineLane(stage=0, index=4, token=7, state=42,
                            branch=6, parent_branch=5, prefetched_q1=cached)
        self.assertTrue(executor.can_reuse_raven_block_continuation(lane, 5))
        node.post_cursors[1].owned_kv_slots.clear()
        self.assertFalse(executor.can_reuse_raven_block_continuation(lane, 5))
        node.post_cursors[1].owned_kv_slots.append(103)
        node.core_cursors[0].seq_len = 14
        self.assertFalse(executor.can_reuse_raven_block_continuation(lane, 5))

    def test_bulk_mapping_matches_scalar_writes_and_rejects_duplicate_rows(self):
        mapping = torch.zeros((3, 5), dtype=torch.int32)
        expected = mapping.clone()
        rows, positions, slots = [0, 1, 1, 2], [1, 0, 3, 4], [10, 20, 23, 34]
        for row, position, slot in zip(rows, positions, slots):
            expected[row, position] = slot
        _scatter_kv_slots(mapping, rows, positions, slots)
        torch.testing.assert_close(mapping, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            _scatter_kv_slots(mapping, [1, 1], [2, 2], [30, 31])
        torch.testing.assert_close(mapping, expected, rtol=0, atol=0)

    def test_bulk_cached_kv_read_has_no_scalar_readbacks_or_ownership_mutation(self):
        mapping = torch.tensor([[11, 12, 13], [21, 22, 23]])
        cursors = [TimelineCursor(0, 3, owned_kv_slots=[12]),
                   TimelineCursor(1, 3, owned_kv_slots=[23])]
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar sync")):
            self.assertEqual(_gather_owned_kv_slots(mapping, cursors, [1, 2]), (12, 23))
        self.assertEqual([cursor.owned_kv_slots for cursor in cursors], [[12], [23]])
        with self.assertRaisesRegex(RuntimeError, "not owned"):
            _gather_owned_kv_slots(mapping, cursors, [0, 2])
        with self.assertRaisesRegex(RuntimeError, "outside"):
            _gather_owned_kv_slots(mapping, cursors, [3, 2])
        self.assertEqual(_gather_owned_kv_slots(mapping, [], []), ())

    def test_late_takeover_keeps_gate_and_uses_post_cycle_suffix_state(self):
        root = PipelineLane(stage=4, index=2, token=3, branch=20,
                            parent_branch=19, context=(1, 2, 3))
        root.q1_block = SimpleNamespace(nodes=(SimpleNamespace(token=3),
                                             SimpleNamespace(token=5)))
        child = PipelineLane(stage=4, index=3, token=5, state=8,
                             branch=21, parent_branch=20, context=(1, 2, 3, 5))
        launches = []
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.schedule = SimpleNamespace(stages=6, step_size=2)
        executor.raven_q1_block = True
        executor._q1_block_commit_enabled = True
        executor.echo_q1_block_min_tokens = 2
        executor.raven_block_net_cycle_gate = False
        executor._q1_block_yield_gate = SimpleNamespace(should_launch=lambda width: True)
        executor._pending_raven_q1_blocks = {}
        executor._q1_block_launch_decisions = {}
        executor._block_ledger = None
        executor.q1_block_prefix_calls = 0
        executor.q1_block_launch_host_seconds = 0.0
        executor.request = SimpleNamespace(
            runner=SimpleNamespace(decode_cuda_graph_runner=SimpleNamespace(
                raven_q1_role_graphs={("core", 0, 1): True})),
            launch_raven_q1_block_prefix=lambda lane, block, lanes:
                launches.append(tuple(lanes)) or SimpleNamespace(progress=(4,)),
        )
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER": "1",
                                       "LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE": "0"}):
            self.assertFalse(executor.prelaunch_raven_q1_block(root, (child,)))
            self.assertEqual(launches, [])
            self.assertTrue(executor._q1_block_launch_decisions[20])
            executor.prepare_raven_q1_block_tail_candidates(root, (child,))
            self.assertEqual(launches, [(child,)])
            self.assertEqual(executor.q1_block_prefix_calls, 1)
            executor._pending_raven_q1_blocks.clear()
            executor._q1_block_launch_decisions[20] = False
            executor.prepare_raven_q1_block_tail_candidates(root, (child,))
            self.assertEqual(len(launches), 1)

    def test_tail_refresh_replaces_prebound_lane_and_drops_pruned_cache(self):
        root = PipelineLane(stage=30, index=2, token=3, branch=20,
                            context=(1, 2, 3))
        root.q1_block = SimpleNamespace(nodes=(
            SimpleNamespace(token=3, prediction=5),
            SimpleNamespace(token=5, prediction=7),
        ))
        old = PipelineLane(stage=20, index=4, token=7, state=1,
                           branch=21, context=(1, 2, 3, 5, 7))
        advanced = PipelineLane(stage=24, index=4, token=7, state=2,
                                branch=22, context=old.context)
        pending = SimpleNamespace(continuation_lane=old)
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.schedule = SimpleNamespace(stages=32)
        executor._pending_raven_q1_blocks = {20: pending}
        executor._block_ledger = None
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE": "1"}):
            executor.prepare_raven_q1_block_tail_candidates(root, (old, advanced))
            self.assertIs(pending.continuation_lane, advanced)
            self.assertEqual(pending.continuation_lanes, (advanced,))
            executor.prepare_raven_q1_block_tail_candidates(root, ())
            self.assertIsNone(pending.continuation_lane)
            self.assertEqual(pending.continuation_lanes, ())

    def test_tail_budget_keeps_descendants_live_in_the_ordinary_wavefront(self):
        root = PipelineLane(stage=30, index=2, token=3, branch=20,
                            context=(1, 2, 3))
        root.q1_block = SimpleNamespace(nodes=(
            SimpleNamespace(token=3, prediction=5),
            SimpleNamespace(token=5, prediction=7),
        ))
        first = PipelineLane(stage=20, index=4, token=7, state=1,
                             branch=21, context=(1, 2, 3, 5, 7))
        child = PipelineLane(stage=18, index=5, token=9, state=2,
                             branch=22, parent_branch=21,
                             context=first.context + (9,))
        grandchild = PipelineLane(stage=16, index=6, token=11, state=3,
                                  branch=23, parent_branch=22,
                                  context=child.context + (11,))
        pending = SimpleNamespace(continuation_lane=first)
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.schedule = SimpleNamespace(stages=32)
        executor._pending_raven_q1_blocks = {20: pending}
        executor._block_ledger = None
        executor.raven_block_tail_max_lanes = 2
        lanes = (first, child, grandchild)
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE": "1"}):
            executor.prepare_raven_q1_block_tail_candidates(root, lanes)
        self.assertEqual(pending.continuation_lanes, (first, child))
        self.assertEqual(lanes, (first, child, grandchild))
        self.assertEqual(grandchild.stage, 16)
        self.assertEqual(grandchild.parent_branch, child.branch)

    def test_dense_frontier_matches_row_clones_and_owns_replay_outputs(self):
        torch.manual_seed(7)
        hidden = list(torch.randn(4, 5).unbind())
        injected = list(torch.randn(4, 5).unbind())
        states = _RavenBlockStates(hidden, injected)
        for active_start in (3, 2, 1, 0, 0):
            h, i = states.inputs(active_start)
            torch.testing.assert_close(h, torch.stack(hidden[active_start:]),
                                       rtol=0, atol=0)
            torch.testing.assert_close(i, torch.stack(injected[active_start:]),
                                       rtol=0, atol=0)
            output = (h * 2 + i, i + 1)
            hidden[active_start:] = list(output[0].clone().unbind())
            injected[active_start:] = list(output[1].clone().unbind())
            states.update(active_start, output)
            # The next replay overwrites its output storage. Saved frontier
            # rows must not alias it, even across changing graph widths.
            output[0].zero_()
            output[1].zero_()
        torch.testing.assert_close(states.hidden, torch.stack(hidden),
                                   rtol=0, atol=0)
        torch.testing.assert_close(states.injected, torch.stack(injected),
                                   rtol=0, atol=0)

    def test_continuation_graph_widths_follow_stage_frontier(self):
        lanes = (
            SimpleNamespace(stage=4),
            SimpleNamespace(stage=2),
            SimpleNamespace(stage=2),
        )
        widths = RecurrentRequest._raven_continuation_graph_widths(
            lanes, stages=6
        )
        self.assertEqual(widths, {2, 3})

    def test_deferred_retention_keeps_staged_descendant_until_kv_transfer(self):
        root = _BranchNode(branch_id=21, child_count=1)
        tree_root = _BranchNode(branch_id=22, parent=root, child_count=1)
        child_branch = -(1 << 60) - 1
        child_cursor = TimelineCursor(
            req_pool_idx=3, seq_len=75, owned_kv_slots=[103]
        )
        child = _BranchNode(
            branch_id=child_branch, parent=tree_root,
            pre_cursors={0: child_cursor},
        )
        released = []
        manager = BranchManager.__new__(BranchManager)
        manager._branch_nodes = {
            21: root, 22: tree_root, child_branch: child,
        }
        manager._timeline_manager = SimpleNamespace(
            release=released.append, finish_request=lambda: None,
        )
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor._deferred_lanes = (
            PipelineLane(stage=2, index=1, token=17, branch=21),
        )
        executor._pending_q1_block_prefix = {}
        executor.request = SimpleNamespace(retain_branches=manager.retain_branches)
        pending = SimpleNamespace(
            reference_mode=True,
            reference_branch_ids={0: 22, 1: child_branch},
            reference_parent_ids={0: 21, 1: 22},
        )

        executor._flush_deferred_retention(
            (PipelineLane(stage=0, index=2, token=23,
                          branch=22, parent_branch=21),),
            pending,
        )

        self.assertIs(manager._branch_nodes[child_branch], child)
        self.assertIs(child.pre_cursors[0], child_cursor)
        self.assertEqual(child_cursor.owned_kv_slots, [103])
        self.assertEqual(released, [])

    def test_staged_raven_tree_does_not_reserve_fused_sibling_width(self):
        server_args = SimpleNamespace(
            echo_q1_tree_nodes=8,
            echo_q1_graph_prefetch=False,
            echo_chain_branches=1,
        )
        raven_width = _pipeline_branch_width(
            SimpleNamespace(model_type="huginn_raven"), server_args
        )
        ouro_width = _pipeline_branch_width(
            SimpleNamespace(model_type="ouro"), server_args
        )
        self.assertEqual(raven_width, 1)
        self.assertEqual(ouro_width, 2)

        schedule, role_sizes, graph_sizes, _ = _graph_configuration(
            stages=32, step_size=2, second_step=4, branch_width=raven_width
        )
        self.assertEqual(schedule.max_rows, 249)
        self.assertEqual(max(graph_sizes), 249)
        self.assertLessEqual(max(max(sizes) for sizes in role_sizes.values()),
                             schedule.max_rows)

    def test_finish_promotes_selected_role_kv_using_saved_root_identity(self):
        tree = EchoQ1Tree.from_chain((17, 23, 29))
        prefix = 10
        root_branch = 40
        root_parent = 31
        child_branch = -(1 << 60) - 1
        roles = (("pre", 0), ("core", 0), ("core", 1), ("post", 1))
        cursors = {}
        role_slots = {}
        mapping = torch.full((8, 32), -1, dtype=torch.int64)

        for role_index, (role, stage) in enumerate(roles):
            root_slot = 100 + 2 * role_index
            child_slot = root_slot + 1
            root_row = role_index
            child_row = role_index + len(roles)
            mapping[root_row, prefix] = root_slot
            mapping[child_row, prefix : prefix + 2] = torch.tensor(
                [root_slot, child_slot]
            )
            cursors[(role, stage, root_branch)] = TimelineCursor(
                req_pool_idx=root_row,
                seq_len=prefix + 1,
                owned_kv_slots=[root_slot],
            )
            cursors[(role, stage, child_branch)] = TimelineCursor(
                req_pool_idx=child_row,
                seq_len=prefix + 2,
                owned_kv_slots=[child_slot],
            )
            role_slots[(role, stage)] = {0: root_slot, 1: child_slot}

        request = RecurrentRequest.__new__(RecurrentRequest)
        request.runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace()
        )
        request.branch_manager = _BranchManager(cursors)
        request.runner.req_to_token_pool = SimpleNamespace(req_to_token=mapping)

        pending = PendingQ1TreeVerification(
            tree=tree,
            max_accept=2,
            graph_width=2,
            requested_budget=8,
            cursor=cursors[("core", 0, root_branch)],
            prefix=prefix,
            reserved=(),
            hidden=torch.arange(12, dtype=torch.float32).view(3, 4),
            q1_logits=torch.empty((0, 0)),
            tree_tokens=torch.tensor(tree.tokens, dtype=torch.int32),
            paths_gpu=torch.empty((0, 0), dtype=torch.int32),
            lengths_gpu=torch.empty((0,), dtype=torch.int32),
            breadth=3,
            compact_host=torch.tensor([2, 0, 1, 29], dtype=torch.int32),
            topk_host=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32),
            ready=_DoneEvent(),
            started=_DoneEvent(),
            model_done=_DoneEvent(),
            done=_DoneEvent(),
            selection_queued=True,
            keepalive=(),
            reference_mode=True,
            reference_root_branch=root_branch,
            reference_root_parent_branch=root_parent,
            reference_injected=None,
            reference_state_slots={0: 71, 1: 72},
            reference_branch_ids={0: root_branch, 1: child_branch},
            reference_parent_ids={0: root_parent, 1: root_branch},
            reference_role_slots=role_slots,
        )

        result = request.finish_q1_tree(pending)

        self.assertEqual(result.path.tokens, (17, 23))
        self.assertEqual(result.path.next_token, 29)
        self.assertEqual(result.slots, (102, 103))
        self.assertEqual(result.state_slots, (71, 72))
        self.assertEqual(request.branch_manager.discarded, [child_branch])
        for role, stage in roles:
            root_cursor = cursors[(role, stage, root_branch)]
            self.assertEqual(root_cursor.seq_len, prefix + 1)
            self.assertEqual(mapping[root_cursor.req_pool_idx, prefix + 1].item(),
                             role_slots[(role, stage)][1])
            child_cursor = cursors[(role, stage, child_branch)]
            self.assertEqual(child_cursor.owned_kv_slots, [])

    def test_parallel_finish_keeps_only_selected_slots_for_each_role(self):
        tree = EchoQ1Tree.from_chain((17, 23, 29))
        roles = (("pre", 0), ("core", 0), ("core", 1), ("post", 1))
        prefix = 10
        root_branch = 40
        records = []
        cursors = {}
        mapping = torch.full((len(roles), 32), -1, dtype=torch.int64)
        released = []
        for row, (role, stage) in enumerate(roles):
            cursor = TimelineCursor(req_pool_idx=row, seq_len=prefix)
            cursors[(role, stage, root_branch)] = cursor
            slots = tuple(100 * (row + 1) + index for index in range(4))
            records.append((role, stage, cursor, prefix, slots))

        request = RecurrentRequest.__new__(RecurrentRequest)
        request.runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(
                release_decode_slots=lambda slots: released.extend(slots)
            ),
            req_to_token_pool=SimpleNamespace(req_to_token=mapping),
        )
        request.branch_manager = _BranchManager(cursors)
        injected = torch.ones((4, 3))
        pending = PendingQ1TreeVerification(
            tree=tree, max_accept=3, graph_width=4, requested_budget=4,
            cursor=records[1][2], prefix=prefix, reserved=records[1][4],
            hidden=torch.arange(12, dtype=torch.float32).view(4, 3),
            q1_logits=torch.empty((0, 0)),
            tree_tokens=torch.tensor(tree.tokens, dtype=torch.int32),
            paths_gpu=torch.empty((0, 0), dtype=torch.int32),
            lengths_gpu=torch.empty((0,), dtype=torch.int32), breadth=2,
            compact_host=torch.tensor([2, 0, 1, -1, 29], dtype=torch.int32),
            topk_host=torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32),
            ready=_DoneEvent(), started=_DoneEvent(), model_done=_DoneEvent(),
            done=_DoneEvent(), selection_queued=True, keepalive=(),
            reference_injected=injected, raven_parallel_roles=tuple(records),
        )

        result = request.finish_q1_tree(pending)

        self.assertEqual(result.path.tokens, (17, 23))
        self.assertEqual(result.slots, (200, 201))
        self.assertIs(result.injected, injected)
        self.assertEqual(len(result.role_kv_slots), 2)
        self.assertEqual(len(released), 8)
        for row, (_, _, cursor, _, slots) in enumerate(records):
            self.assertEqual(cursor.owned_kv_slots, list(slots[:2]))
            self.assertEqual(cursor.seq_len, prefix + 1)
            self.assertEqual(mapping[row, prefix:prefix + 2].tolist(), list(slots[:2]))

    def test_parallel_finish_caches_all_real_nodes_before_offpath_slot_release(self):
        from sglang_recurrent.loopspec.branching.decode_slots import DecodeSlotPool
        from sglang_recurrent.loopspec.q1_state_reuse import Q1StateReuse
        tree = EchoQ1Tree.from_chain((17, 23, 29))
        roles = (("pre", 0), ("core", 0), ("core", 1), ("post", 1))
        prefix, root_branch = 10, 40
        mapping = torch.full((len(roles), 32), -1, dtype=torch.int64)
        records, cursors = [], {}
        for row, (role, stage) in enumerate(roles):
            cursor = TimelineCursor(row, prefix)
            cursors[(role, stage, root_branch)] = cursor
            slots = tuple(100 * (row + 1) + index for index in range(4))
            records.append((role, stage, cursor, prefix, slots))
        pool = DecodeSlotPool.__new__(DecodeSlotPool)
        pool.live = {slot for *_, slots in records for slot in slots}
        pool.shared_refs, pool.recycled = {}, []
        cache = Q1StateReuse(pool.retain, pool.release, mode='reuse', capacity=8)
        request = RecurrentRequest.__new__(RecurrentRequest)
        request.runner = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(release_decode_slots=pool.release),
            req_to_token_pool=SimpleNamespace(req_to_token=mapping))
        request.branch_manager = _BranchManager(cursors)
        request.q1_state_reuse = cache
        hidden = torch.arange(12, dtype=torch.float32).view(4, 3)
        injected = torch.ones((4, 3))
        pending = PendingQ1TreeVerification(
            tree=tree, max_accept=3, graph_width=4, requested_budget=4,
            cursor=records[1][2], prefix=prefix, reserved=records[1][4],
            hidden=hidden, q1_logits=torch.empty((0, 0)),
            tree_tokens=torch.tensor(tree.tokens, dtype=torch.int32),
            paths_gpu=torch.empty((0, 0), dtype=torch.int32),
            lengths_gpu=torch.empty((0,), dtype=torch.int32), breadth=2,
            compact_host=torch.tensor([2, 0, 1, -1, 29], dtype=torch.int32),
            topk_host=torch.tensor([[23, 5], [29, 6], [31, 7]], dtype=torch.int32),
            future_topk_host=torch.tensor([[23, 5], [29, 6], [31, 7]], dtype=torch.int32),
            ready=_DoneEvent(), started=_DoneEvent(), model_done=_DoneEvent(),
            done=_DoneEvent(), selection_queued=True, keepalive=(),
            reference_injected=injected, raven_parallel_roles=tuple(records),
            future_root_lane=PipelineLane(stage=0, index=1, token=17,
                branch=root_branch, parent_branch=39, context=(9, 17)),
            future_root_context=(5, 17), q1_final_prefix_limit=8)
        pending.sibling_cycle = 1
        pending.sibling_predictions = torch.tensor([23, 29, 31], dtype=torch.int32)
        result = request.finish_q1_tree(pending)
        self.assertEqual(result.path.tokens, (17, 23))
        self.assertEqual(cache.counts['early_tree_nodes'], 3)
        self.assertEqual(set(cache.entries), {(5, 17), (5, 17, 23), (5, 17, 23, 29)})
        self.assertEqual(pool.recycled, [slots[3] for *_, slots in records])
        # Actual future rows survive, while graph padding is never retained.
        for row, (_, _, cursor, _, slots) in enumerate(records):
            self.assertEqual(cursor.owned_kv_slots, list(slots[:2]))
            self.assertEqual(mapping[row, prefix:prefix + 2].tolist(), list(slots[:2]))
            self.assertTrue(set(slots[:3]) <= pool.live)
        hidden.fill_(99)
        injected.fill_(99)
        future = cache.find(PipelineLane(stage=0, index=3, token=29,
            branch=42, parent_branch=41, context=(5, 17, 23, 29)),
            position=12, cycle=2, read_bound=8)
        torch.testing.assert_close(future.hidden, torch.tensor([6., 7., 8.]))
        torch.testing.assert_close(future.injected, torch.ones(3))
        cache.close()
        self.assertFalse(pool.shared_refs)
        self.assertTrue(all(slots[2] not in pool.live for *_, slots in records))
        for _, _, cursor, _, _ in records:
            pool.release(cursor.owned_kv_slots)
        self.assertFalse(pool.live)


if __name__ == "__main__":
    unittest.main()
