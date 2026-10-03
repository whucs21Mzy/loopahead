import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang_recurrent.loopspec.block_ledger import BlockPipelineLedger
from sglang_recurrent.loopspec.pipeline import PipelineLane
from sglang_recurrent.loopspec.request import RecurrentRequest
from sglang_recurrent.loopspec.branching.manager import TimelineCursor
from sglang_recurrent.loopspec.raven_refill import (
    RavenRefillWatch, refill_dependency_snapshot, refill_catchup_target,
)


def node(**roles):
    return NS(**{f"{role}_cursors": roles.get(role, {}) for role in ("pre", "core", "post")})


def cursor(length):
    return NS(seq_len=length, pending_parent_req_pool_idx=None)


class RavenRefillTest(unittest.TestCase):
    schedule = dict(prefill_len=3, stages=32, step_size=2, proposal_stage=1,
                    endpoints=(1, 15, 31))

    def test_catchup_never_crosses_intermediate_readouts_or_final_cycle(self):
        self.assertEqual(refill_catchup_target(18, stages=32, step_size=2,
                         endpoints=(1, 15, 31), cycles=6), 30)
        self.assertEqual(refill_catchup_target(18, stages=32, step_size=2,
                         endpoints=(1, 15, 31), cycles=1), 20)
        self.assertEqual(refill_catchup_target(14, stages=32, step_size=2,
                         endpoints=(1, 15, 31), cycles=6), 14)
        self.assertEqual(refill_catchup_target(30, stages=32, step_size=2,
                         endpoints=(1, 15, 31), cycles=6), 30)
        self.assertEqual(refill_catchup_target(12, stages=24, step_size=3,
                         endpoints=(2, 8, 23), cycles=2), 18)
        with self.assertRaises(ValueError):
            refill_catchup_target(18, stages=32, step_size=2, endpoints=(1, 15, 31), cycles=-1)

    def test_final_parent_kv_is_ready_but_successor_still_has_seven_cycles(self):
        lane = PipelineLane(stage=18, index=33, token=56, branch=32, parent_branch=31,
                            context=(1, 56))
        manager = NS(_branch_nodes={31: node(core={18: cursor(36), 19: cursor(36)}),
                                    32: node()})
        snap = refill_dependency_snapshot(lane, (lane,), {32: 31}, manager, **self.schedule)
        self.assertEqual(snap["remaining_cycles"], 7)
        self.assertEqual(snap["missing_next_roles"], [])
        self.assertEqual(snap["ancestor_holds"], [])
        self.assertTrue(all(row["prefix_source"] == "parent" for row in snap["next_roles"]))

    def test_live_equal_stage_ancestor_and_missing_prefix_are_distinct(self):
        parent = PipelineLane(stage=18, index=32, token=56, branch=31)
        lane = PipelineLane(stage=18, index=33, token=56, branch=32, parent_branch=31)
        manager = NS(_branch_nodes={31: node(core={18: cursor(35)}), 32: node()})
        snap = refill_dependency_snapshot(lane, (parent, lane), {32: 31}, manager, **self.schedule)
        self.assertEqual(snap["ancestor_holds"], [{"branch": 31, "index": 32, "stage": 18}])
        self.assertEqual(snap["missing_next_roles"], ["core-18", "core-19"])

    def test_cached_q1_cycle_does_not_report_replayed_roles_as_missing(self):
        lane = PipelineLane(stage=0, index=33, token=56, branch=32,
                            parent_branch=31, prefetched_q1=NS(token=56))
        snap = refill_dependency_snapshot(lane, (lane,), {32: 31},
                                         NS(_branch_nodes={}), **self.schedule)
        self.assertEqual(snap["next_roles"], [])
        self.assertEqual(snap["missing_next_roles"], [])

    def test_watch_tracks_exact_computation_and_closes_synthetic_tail(self):
        ledger = BlockPipelineLedger("/tmp/not-written-raven-refill-test", (1,), 64)
        ledger.offer(branch=25, parent_branch=24, index=26, tokens=(56,) * 5,
                     tree_path_length=8, tree_node_count=16, cycle=10)
        watch = RavenRefillWatch(ledger)
        lane = PipelineLane(stage=18, index=33, token=56, branch=32, parent_branch=31,
                            context=(1, 56))
        manager = NS(_branch_nodes={31: node(core={18: cursor(36), 19: cursor(36)}),
                                    32: node()})
        watch.register(25, lane, "first_successor", 50)
        watch.observe((lane,), (lane,), 51, {32: 31}, manager, **self.schedule)
        watch.committed(PipelineLane(stage=31, index=33, token=56, context=(1, 55)), 56, 57)
        self.assertEqual(len(watch.active), 1)
        watch.committed(PipelineLane(stage=31, index=33, token=56, context=(1, 56)), 56, 57)
        target = ledger.rows[25]["refill_targets"][0]
        self.assertEqual(target["elapsed_cycles"], 7)
        self.assertEqual(target["status"], "committed")
        self.assertEqual(len(watch.active), 0)

    def test_pruned_branch_is_not_matched_to_an_unrelated_same_token(self):
        ledger = NS(rows={25: {}})
        watch = RavenRefillWatch(ledger)
        lane = PipelineLane(stage=18, index=33, token=56, branch=32, context=(1, 56))
        watch.register(25, lane, "first_successor", 50)
        other = PipelineLane(stage=20, index=33, token=56, branch=40, context=(1, 56))
        watch.observe((other,), (other,), 51, {}, NS(_branch_nodes={}), **self.schedule)
        self.assertEqual(ledger.rows[25]["refill_targets"][0]["status"], "pruned")

    def test_partial_catchup_requires_parent_final_not_q1_and_validates_all_kv_first(self):
        request = RecurrentRequest.__new__(RecurrentRequest)
        request.stages = 32
        request.prefill_len = 3
        request.endpoint_stages = (1, 15, 31)
        mapping = torch.arange(8 * 50, dtype=torch.int32).reshape(8, 50)
        graph = NS(recurrent_hidden_bank=torch.zeros(2, 4),
                   recurrent_injected_bank=torch.zeros(2, 4))
        request.runner = NS(pipeline_schedule=NS(step_size=2),
                            req_to_token_pool=NS(req_to_token=mapping),
                            decode_cuda_graph_runner=graph)
        parent = PipelineLane(stage=32, index=32, token=56, branch=31,
                              context=(1, 56), raven_block_tail_prediction=56)
        lane = PipelineLane(stage=18, index=33, token=56, branch=32, parent_branch=31,
                            state=1, context=(1, 56, 56))
        parent_node = node(core={18: TimelineCursor(2, 36), 19: TimelineCursor(3, 36)})
        target_node = node(core={stage: TimelineCursor(stage - 12, 36,
                                    pending_parent_req_pool_idx=stage - 16)
                                 for stage in (18, 19)})
        shadows = [TimelineCursor(4 + offset, 37, owned_kv_slots=[10 + offset])
                   for offset in (0, 1)]
        pending = NS()
        def queue(*args, **kwargs):
            self.assertEqual(kwargs["target_stage"], 20)
            pending.continuation_done = NS(synchronize=lambda: None)
            pending.continuation_hidden = torch.ones(1, 4)
            pending.continuation_injected = torch.full((1, 4), 2.0)
            pending.continuation_records = [
                ("core", 18 + i, None, shadows[i], 36, (10 + i,), 0) for i in (0, 1)
            ]
            return True
        request.branch_manager = NS(_branch_nodes={31: parent_node, 32: target_node})
        request._queue_raven_block_continuation_chain = Mock(side_effect=queue)
        request._discard_raven_block_continuation_batch = Mock()
        reparent = Mock(return_value=True)
        with patch.dict("os.environ", {"LOOPSPEC_RAVEN_REFILL_CATCHUP_CYCLES": "1"}):
            parent.raven_block_tail_prediction = 55
            result = request._advance_raven_refill_frontier(pending, lane, parent, reparent)
            self.assertEqual(result["reason"], "parent_final_or_full_context")
            request._queue_raven_block_continuation_chain.assert_not_called()
            reparent.assert_not_called()

            parent.raven_block_tail_prediction = 56
            parent_node.core_cursors[19].seq_len = 35
            result = request._advance_raven_refill_frontier(pending, lane, parent, reparent)
            self.assertEqual(result["reason"], "private_role_kv_gate:core-19")
            self.assertEqual(shadows[0].owned_kv_slots, [10])
            self.assertEqual(target_node.core_cursors[18].seq_len, 36)
            self.assertEqual(lane.stage, 18)
            parent_node.core_cursors[19].seq_len = 36

            result = request._advance_raven_refill_frontier(pending, lane, parent, reparent)
            self.assertEqual(result["status"], "advanced")
            self.assertEqual(lane.stage, 20)
            self.assertIsNone(lane.raven_block_tail_prediction)
            self.assertEqual(target_node.core_cursors[18].owned_kv_slots, [10])
            self.assertEqual(target_node.core_cursors[19].owned_kv_slots, [11])
            self.assertEqual(mapping[6, 36].item(), 10)
            self.assertEqual(mapping[7, 36].item(), 11)
            torch.testing.assert_close(mapping[6, :36], mapping[2, :36], rtol=0, atol=0)
            torch.testing.assert_close(graph.recurrent_hidden_bank[1], torch.ones(4))


if __name__ == "__main__":
    unittest.main()
