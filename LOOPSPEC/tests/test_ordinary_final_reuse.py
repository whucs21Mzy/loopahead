import unittest
from types import SimpleNamespace as NS

from sglang_recurrent.loopspec.ordinary_final_reuse import OrdinaryFinalReuseAudit, ready_final_window
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult, PipelineSchedule, continue_pipelined


class OrdinaryFinalReuseTest(unittest.TestCase):
    def chain(self):
        parent = PipelineLane(stage=30, index=1, token=10, branch=1, state=1, context=(10,))
        child = PipelineLane(stage=30, index=2, token=11, branch=2, state=2,
                             parent_branch=1, origin_stage=1, context=(10, 11))
        return parent, child, PipelineResult(1, 11, accepted_stage=1), PipelineResult(2, 12, accepted_stage=1)

    def test_final_result_can_be_reused_only_on_the_selected_complete_prefix(self):
        parent, child, first, second = self.chain()
        ready, successor = ready_final_window([(child, second), (parent, first)], [], 1, (10,))
        self.assertEqual(ready, (1, 2))
        self.assertIsNone(successor)
        self.assertEqual(child.stage, 30)  # Planner never advances or publishes.

    def test_child_at_nonfinal_stage_is_not_a_cached_final(self):
        parent, child, first, _ = self.chain()
        ready, successor = ready_final_window([(parent, first)], [child], 1, (10,))
        self.assertEqual(ready, (1,))
        self.assertIs(successor, child)

    def test_siblings_wrong_parent_context_index_origin_or_token_cannot_be_reused(self):
        for field, value in [('parent_branch', 99), ('context', (99, 11)),
                             ('index', 3), ('origin_stage', 15), ('token', 90)]:
            parent, child, first, second = self.chain()
            setattr(child, field, value)
            ready, _ = ready_final_window([(parent, first), (child, second)], [], 1, (10,))
            self.assertEqual(ready, (1,), (field, value))

    def test_following_lane_precedence_cannot_be_changed_to_inflate_ready_width(self):
        parent, child, first, second = self.chain()
        live = PipelineLane(stage=28, index=2, token=11, branch=3, state=3,
                            parent_branch=1, origin_stage=1, context=(10, 11))
        ready, successor = ready_final_window([(parent, first), (child, second)], [live], 1, (10,))
        self.assertEqual(ready, (1,))
        self.assertIs(successor, live)

    def test_no_frontier_final_means_no_opportunity(self):
        parent, child, _, second = self.chain()
        self.assertEqual(ready_final_window([(child, second)], [], 1, (10,)), ((), None))

    def test_audit_histograms_measure_only_actual_final_results(self):
        parent, child, first, _ = self.chain()
        audit = OrdinaryFinalReuseAudit(32, 2, sample_limit=1)
        audit.observe(1, [], [child], [], 1, (10,))
        audit.observe(2, [(parent, first)], [child], [], 1, (10,))
        audit.committed()
        metrics = audit.metrics(3)
        self.assertEqual(audit.widths, {0: 1, 1: 1})
        self.assertEqual(audit.gaps, {1: 1})
        self.assertEqual(metrics['raven_ordinary_final_extra_committed_tokens'], 0)
        self.assertEqual(len(audit.samples), 1)

    def test_current_causal_wavefront_cannot_make_two_selected_finals_in_one_batch(self):
        for stages, stride in ((4, 1), (32, 2), (48, 3)):
            class Executor:
                echo_q1_graph_prefetch = True
                schedule = PipelineSchedule(stages, stride, second_step=2, branch_width=2)

                def __init__(self, audited):
                    self.metrics = {'pipeline_cycles': 0}
                    self._ordinary_final_reuse_audit = OrdinaryFinalReuseAudit(stages, stride) if audited else None
                    self.batches = []

                def forward(self, lanes):
                    self.metrics['pipeline_cycles'] += 1
                    self.batches.append([(lane.index, lane.stage) for lane in lanes])
                    return [PipelineResult(state=lane.token, prediction=lane.token + 1,
                                proposed=lane.stage == 0,
                                accepted_stage=stride - 1 if lane.stage == stages - stride else None)
                            for lane in lanes]

                def prefetch_q1(self, lane):
                    return PipelineResult(lane.token, lane.token + 1, proposed=True), lane.token + 1

                def should_stop(self, output_ids):
                    return False

                def retain_branches(self, lanes, accepted_stage=None):
                    pass

            off, on = Executor(False), Executor(True)
            self.assertEqual(continue_pipelined(1, 32, off), list(range(1, 33)))
            self.assertEqual(continue_pipelined(1, 32, on), list(range(1, 33)))
            self.assertEqual(off.batches, on.batches)
            self.assertEqual(on._ordinary_final_reuse_audit.counts['multi_ready_cycles'], 0)
            self.assertEqual(on._ordinary_final_reuse_audit.counts['extra_committed_tokens'], 0)
            self.assertEqual(on._ordinary_final_reuse_audit.counts['committed_tokens'], 31)


if __name__ == '__main__':
    unittest.main()
