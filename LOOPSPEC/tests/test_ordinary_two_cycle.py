import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace as NS

import torch

from sglang_recurrent.loopspec.decisions import WindowGreedyDecisionPolicy
from sglang_recurrent.loopspec.ordinary_two_cycle import (
    OrdinaryTwoCycleWindow, PendingOrdinaryRow, plan_second_wavefront,
)
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult, PrefetchedQ1Node, PipelineSchedule


class CPUReadback:
    def __init__(self):
        self.calls = 0
        self.last_wait_seconds = 0

    def stage(self, choices):
        self.choices = choices.clone()
        return tuple(choices.shape)

    def read(self, staged):
        self.calls += 1
        return self.choices.tolist()


def policy():
    value = WindowGreedyDecisionPolicy.__new__(WindowGreedyDecisionPolicy)
    value.readback, value.target_topk_width = CPUReadback(), 0
    return value


class OrdinaryTwoCycleTest(unittest.TestCase):
    def lanes(self, stages=32, stride=2):
        nodes = (PrefetchedQ1Node(12, 12, 13, 112), PrefetchedQ1Node(13, 13, 14, 113))
        root = PipelineLane(stages - stride, 1, 10, state=10, branch=1, context=(10,), first_token=11)
        child = PipelineLane(stages - 2 * stride, 2, 11, state=11, branch=2, parent_branch=1,
                             origin_stage=stride - 1, context=(10, 11), first_token=12)
        cached = PipelineLane(0, 3, 12, state=12, branch=3, parent_branch=2,
                              origin_stage=stride - 1, context=(10, 11, 12),
                              prefetched_q1=nodes[0], prefetched_q1_suffix=nodes[1:])
        return [root, child, cached]

    def test_known_cached_birth_and_final_removed_without_guessing_the_final(self):
        for stages, stride in ((32, 2), (48, 3)):
            lanes = self.lanes(stages, stride)
            before = [(lane.stage, lane.state, lane.prefetched_q1) for lane in lanes]
            plan = plan_second_wavefront(lanes, stages, stride, 20)
            self.assertEqual([lane.stage for lane in plan], [stages - stride, stride, 0])
            self.assertEqual(plan[-1].token, 13)
            self.assertEqual(plan[-1].parent_branch, 3)
            self.assertEqual(plan[-1].branch, -1)  # Not a physical branch.
            self.assertEqual(before, [(lane.stage, lane.state, lane.prefetched_q1) for lane in lanes])

    def test_unknown_birth_missing_state_q2_alternative_or_wrong_prefix_falls_back(self):
        for field, value in [('state', None), ('pending_q1_tree_max_accept', 4),
                             ('second_token', 99), ('context', (99,)),
                             ('origin_stage', 15)]:
            lanes = self.lanes()
            setattr(lanes[1], field, value)
            self.assertIsNone(plan_second_wavefront(lanes, 32, 2, 20))
        lanes = self.lanes()
        lanes[-1].prefetched_q1_suffix = ()
        self.assertIsNone(plan_second_wavefront(lanes, 32, 2, 20))
        self.assertIsNone(plan_second_wavefront(self.lanes(), 32, 2, 4))

    def test_argmax_snapshots_survive_logits_replay_and_two_batches_use_one_readback(self):
        p = policy()
        logits = torch.tensor([[0., 1., 0.], [0., 0., 1.]])
        first = p.queue(NS(next_token_logits=logits), {2: 'final', 5: 'q2'}, [])
        logits.zero_()  # Model logits storage can be replayed immediately.
        second = p.queue(NS(next_token_logits=torch.tensor([[1., 0., 0.]])), {7: 'final'}, [])
        first.peer = second
        self.assertEqual(p.read([], {2: 'final', 5: 'q2'}, first), {2: [1], 5: [2]})
        self.assertEqual(p.read([], {7: 'final'}, second), {7: [0]})
        self.assertEqual(p.readback.calls, 1)
        self.assertIsNone(first.choices)
        self.assertIsNone(second.choices)

    def test_cached_birth_matches_actual_branch_identity_not_placeholder_id(self):
        plan = plan_second_wavefront(self.lanes(), 32, 2, 20)
        ghost = plan[-1]
        entry = PendingOrdinaryRow(ghost, 'q1', None, ghost.prefetched_q1)
        actual = replace(ghost, branch=100)
        self.assertTrue(entry.matches(actual))
        actual.context = (99,)
        self.assertFalse(entry.matches(actual))

    def test_second_cycle_queues_native_k_cores_and_post_without_starting_readback(self):
        ex = self.fake_executor()
        ex.max_new_tokens = 20
        ex._ordinary_window_no_holds = True
        ex.endpoint_kind = {1: 'q1', 15: 'q2', 31: 'final'}
        ex.metrics = Counter(pipeline_cycles=1)
        calls = []
        def prepare(lanes, *, begin):
            self.assertFalse(begin)  # Do not rewind call-order pinned staging.
            return NS(start_stages=[lane.stage for lane in lanes],
                      end_stages=[lane.stage + 1 for lane in lanes],
                      token_ids=[lane.token for lane in lanes],
                      branch_ids=[lane.branch for lane in lanes],
                      parent_branch_ids=[lane.parent_branch for lane in lanes],
                      state_slots=[lane.state for lane in lanes])
        def recurrent(stages, tokens, branches, parents, states):
            calls.append(tuple(stages))
            return NS()
        def post(forward, rows, stages, branches, parents, *, state_slots):
            self.assertEqual(rows, [0])
            self.assertEqual(stages, [31])
            self.assertEqual(branches, [2])
            return NS(next_token_logits=torch.tensor([[0., 1., 0.]]))
        ex._prepare_cycle = prepare
        ex.request = NS(recurrent=recurrent, post=post)
        first = ex.decisions.queue(NS(next_token_logits=torch.tensor([[1., 0., 0.]])), {0: 'final'}, [])
        window = OrdinaryTwoCycleWindow(ex)
        self.assertTrue(window.queue_second(self.lanes(), first))
        self.assertEqual(calls, [(30, 2), (31, 3)])
        self.assertEqual(ex.decisions.readback.calls, 0)
        self.assertIs(first.peer, window.batch)
        self.assertEqual(ex.metrics['recurrent_rows'], 4)
        self.assertEqual(ex.metrics['post_rows'], 1)
        self.assertEqual(ex.metrics['pipeline_cycles'], 1)
        ex.decisions.read([], {0: 'final'}, first)
        self.assertEqual(window.batch.decoded, [[1]])
        self.assertEqual(ex.decisions.readback.calls, 1)

    def fake_executor(self):
        ex = NS(schedule=PipelineSchedule(32, 2, second_step=8, branch_width=2),
                metrics={'pipeline_cycles': 1}, _branch_parents={}, q1_tree_reused_rows=0,
                flushed=[], decisions=policy())
        ex._flush_deferred_retention = lambda lanes: ex.flushed.append(tuple(lanes))
        def make(lane, state, endpoint, choice, unused):
            outcome = ex.decisions.resolve(lane, endpoint, choice, None, ex.schedule)
            return PipelineResult(state, outcome.prediction, outcome.proposed,
                                  accepted_stage=outcome.accepted_stage,
                                  proposal_action=outcome.proposal_action)
        ex._make_pipeline_result = make
        return ex

    def test_q2_history_resolved_only_after_first_cycle_and_pruned_endpoint_order_preserved(self):
        ex = self.fake_executor()
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        # First-cycle q2 differs from q1; second final selects that real q2.
        child.second_token = 99
        dead = replace(child, branch=500, context=(500,))
        window = OrdinaryTwoCycleWindow(ex)
        window.pending = [PendingOrdinaryRow(dead, 'final', 0), PendingOrdinaryRow(child, 'final', 2)]
        window.batch = NS(decoded=[[77], [99]], endpoint_rows=(0, 2))
        results = window.consume([child])
        self.assertEqual(results[0].prediction, 99)
        self.assertEqual(results[0].accepted_stage, ex.schedule.second_stage)
        self.assertEqual(window.counts['discarded_rows'], 1)
        self.assertEqual(ex.metrics['pipeline_cycles'], 2)

    def test_unknown_q2_child_computes_only_residual_rows_not_cached_wavefront_again(self):
        ex = self.fake_executor()
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        unknown = PipelineLane(0, 4, 99, branch=99, parent_branch=child.branch,
                               origin_stage=15, context=child.context + (99,))
        window = OrdinaryTwoCycleWindow(ex)
        window.pending = [PendingOrdinaryRow(child, 'final', 0)]
        window.batch = NS(decoded=[[12]], endpoint_rows=(0,))
        def residual(lanes):
            self.assertEqual(lanes, [unknown])
            ex.metrics['pipeline_cycles'] += 1
            return [PipelineResult(99, 100, proposed=True)]
        ex._forward_runtime = residual
        results = window.consume([child, unknown])
        self.assertEqual([result.prediction for result in results], [12, 100])
        self.assertEqual(window.counts['partial_cycles'], 1)

    def test_eos_or_first_final_rejection_drops_pending_without_recomputation(self):
        ex = self.fake_executor()
        window = OrdinaryTwoCycleWindow(ex)
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        window.pending = [PendingOrdinaryRow(child, 'final', 0)]
        window.batch = NS(decoded=[[12]])
        window.retain([])
        self.assertFalse(window.pending)
        self.assertIsNone(window.batch)
        self.assertEqual(window.counts['discarded_rows'], 1)

    def test_live_identity_mismatch_is_not_silently_recomputed(self):
        ex = self.fake_executor()
        window = OrdinaryTwoCycleWindow(ex)
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        window.pending = [PendingOrdinaryRow(child, 'final', 0)]
        window.batch = NS(decoded=[[12]], endpoint_rows=(0,))
        with self.assertRaisesRegex(RuntimeError, 'identity changed'):
            window.consume([replace(child, state=999)])

    def test_retention_identity_mismatch_and_unexpected_hold_are_hard_errors(self):
        ex = self.fake_executor()
        window = OrdinaryTwoCycleWindow(ex)
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        window.pending = [PendingOrdinaryRow(child, 'final', 0)]
        window.batch = NS(decoded=[[12]], endpoint_rows=(0,))
        with self.assertRaisesRegex(RuntimeError, 'identity changed during retention'):
            window.retain([replace(child, context=(99,))])
        ex._ordinary_window_no_holds = False
        with self.assertRaisesRegex(RuntimeError, 'causally held'):
            window.consume([child])

    def test_final_topk_is_published_only_when_second_logical_cycle_consumes_it(self):
        ex = self.fake_executor()
        ex.echo_q1_tree_target_logits = True
        child = plan_second_wavefront(self.lanes(), 32, 2, 20)[0]
        window = OrdinaryTwoCycleWindow(ex)
        window.pending = [PendingOrdinaryRow(child, 'final', 0)]
        window.batch = NS(decoded=[[12, 12, 11, 10, 9]], endpoint_rows=(0,))
        self.assertEqual(child.final_topk, ())
        window.consume([child])
        self.assertEqual(child.final_topk, (12, 11, 10, 9))


if __name__ == '__main__':
    unittest.main()
