import os
import unittest
from types import SimpleNamespace as NS

from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineSchedule, PipelineResult, continue_pipelined


class LateQ2SchedulingTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('RUN_RAVEN_CUDA_TESTS') == '1', 'explicit unsandboxed GPU test')
    def test_cuda_birth_does_not_overwrite_outstanding_normal_decision(self):
        import torch
        from sglang_recurrent.loopspec.decisions import GreedyDecisionPolicy
        from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.schedule = PipelineSchedule(24, 3, 4)
        executor.endpoint_kind = executor.schedule.endpoint_kinds
        executor._state_slots = NS(acquire=lambda: 17)
        executor._branch_parents = {}
        executor.metrics = dict(pipeline_cycles=10, pre_rows=0, recurrent_rows=0, post_rows=0)
        executor.decision_read_host_seconds = executor.decision_read_sync_wait_seconds = 0
        executor.decisions = GreedyDecisionPolicy(2, 'cuda')
        executor._late_q2_decisions = GreedyDecisionPolicy(1, 'cuda')
        normal_lanes = (PipelineLane(stage=0, index=1, token=1), PipelineLane(stage=0, index=1, token=2))
        normal = executor.decisions.queue(NS(next_token_logits=torch.tensor([[0., 7., 0.], [0., 0., 8.]],
                                                                             device='cuda')),
                                          {0:'q1', 1:'q1'}, normal_lanes)
        executor.request = NS(begin_decode_cycle=lambda: None, pre_batch=lambda *args, **kwargs: None,
                              recurrent=lambda *args: NS(), post=lambda *args, **kwargs:
                              NS(next_token_logits=torch.arange(23., device='cuda')[None]))
        executor._raven_staircase = NS(runtime_views=lambda lanes: list(lanes), finish_runtime=lambda *args: None,
                                      async_counts={'late_q2_birth_rows': 0})
        child = PipelineLane(stage=0, index=2, token=21, branch=8, parent_branch=7, context=(1,21))
        result = executor.forward_late_q2_births((child,))
        self.assertEqual(result[0].prediction, 22)
        self.assertEqual(executor.decisions.read(normal_lanes, {0:'q1',1:'q1'}, normal), {0:[1],1:[2]})
        self.assertNotEqual(executor.decisions.readback.host.data_ptr(), executor._late_q2_decisions.readback.host.data_ptr())

    def test_real_birth_executor_runs_exact_k_and_no_extra_cycle(self):
        from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        executor.schedule = PipelineSchedule(24, 3, 4)
        executor.endpoint_kind = executor.schedule.endpoint_kinds
        executor._state_slots = NS(acquire=lambda: 17)
        executor._branch_parents = {}
        executor.metrics = dict(pipeline_cycles=10, pre_rows=0, recurrent_rows=0, post_rows=0)
        executor.decision_read_host_seconds = executor.decision_read_sync_wait_seconds = 0
        calls = []
        executor.request = NS(begin_decode_cycle=lambda: calls.append('begin'),
                              pre_batch=lambda *args, **kwargs: calls.append('pre'),
                              recurrent=lambda stages, *args: calls.append(tuple(stages)),
                              post=lambda *args, **kwargs: calls.append('post'))
        decision = NS(sync_wait_seconds=0, proposal_states={})
        executor.decisions = NS(resolve=lambda lane, kind, values, state, schedule:
                                NS(prediction=values[0], proposed=True, proposal_state=None,
                                   accepted_stage=None, proposal_action='argmax'))
        executor._late_q2_decisions = NS(queue=lambda *args: decision, read=lambda *args: {0: [22]})
        finished = []
        executor._raven_staircase = NS(runtime_views=lambda lanes: list(lanes),
                                      finish_runtime=lambda *args: finished.append(args),
                                      async_counts={'late_q2_birth_rows': 0})
        child = PipelineLane(stage=0, index=2, token=21, branch=8, parent_branch=7, context=(1, 21))
        result = executor.forward_late_q2_births((child,))
        self.assertEqual(calls, ['begin', 'pre', (0,), (1,), (2,), 'post'])
        self.assertEqual((result[0].state, result[0].prediction), (17, 22))
        self.assertEqual(executor.metrics, dict(pipeline_cycles=10, pre_rows=1, recurrent_rows=3, post_rows=1))
        self.assertEqual(executor._late_q2_retention, (child,))
        self.assertEqual(len(finished), 1)

    def test_late_read_updates_runtime_final_comparison_token(self):
        from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
        executor = LosslessLoopSpecExecutor.__new__(LosslessLoopSpecExecutor)
        logical, runtime = NS(second_token=None), NS(second_token=None)
        executor._late_q2_runtime_pairs = ((logical, runtime),)
        executor._late_q2_callback = lambda: setattr(logical, 'second_token', 21)
        executor._service_late_q2()
        self.assertEqual(runtime.second_token, 21)

    def test_alternative_is_born_and_finishes_q1_in_same_cycle(self):
        class Executor:
            def __init__(self, schedule, late):
                self.schedule = schedule
                self._raven_staircase = NS(late_q2=late, async_counts={'q2_births': 0})
                self.cycles = 0
                self.pending = True
                self.live = ()
                self.births = []

            def consume_raven_private_q2(self, lanes):
                root = next((lane for lane in lanes if lane.branch == 0), None)
                if self.pending and root is not None and root.stage == self.schedule.second_stage+1:
                    root.second_token = 21
                    self.pending = False
                    return (root,)
                return ()

            def result(self, lane):
                final = lane.stage + self.schedule.step_size == self.schedule.stages
                return PipelineResult(state=lane.token, prediction=21 if final and lane.token == 1 else lane.token+1,
                                      proposed=lane.stage == 0,
                                      accepted_stage=(self.schedule.second_stage if lane.token == 1
                                                      else self.schedule.proposal_stage) if final else None)

            def forward(self, lanes):
                self.cycles += 1
                self.births.extend((lane.branch, self.cycles) for lane in lanes
                                   if lane.stage == 0 and lane.origin_stage == self.schedule.second_stage)
                results = [self.result(lane) for lane in lanes]
                callback = getattr(self, '_late_q2_callback', None)
                if callback is not None:
                    callback()
                return results

            def forward_late_q2_births(self, lanes):
                self.births.extend((lane.branch, self.cycles) for lane in lanes)
                return [self.result(lane) for lane in lanes]

            def should_stop(self, ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                self.live = tuple(lanes)

        for schedule in (PipelineSchedule(8, 2, 2), PipelineSchedule(24, 3, 4), PipelineSchedule(32, 2, 8)):
            with self.subTest(schedule=schedule):
                early, late = Executor(schedule, False), Executor(schedule, True)
                a = continue_pipelined(1, 6, early, initial_context=(99,))
                b = continue_pipelined(1, 6, late, initial_context=(99,))
                self.assertEqual(a, [1, 21, 22, 23, 24, 25])
                self.assertEqual(a, b)
                self.assertEqual(early.cycles, late.cycles)
                self.assertEqual(early.births, late.births)
                self.assertEqual(late._raven_staircase.async_counts['q2_births'], 1)
                self.assertIsNone(getattr(late, '_late_q2_callback', None))


if __name__ == '__main__':
    unittest.main()
