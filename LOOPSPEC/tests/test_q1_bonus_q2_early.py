"""Check that bonus q2 can be queued before q1's CPU decision arrives."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang_recurrent.loopspec.executor import LosslessLoopSpecExecutor
from sglang_recurrent.loopspec.pipeline import PipelineLane, PipelineResult, PipelineSchedule


class _FakeEvent:
    def __init__(self, *args, **kwargs):
        pass

    def record(self, stream):
        pass

    def elapsed_time(self, other):
        return 1.0


class EarlyBonusQ2Test(unittest.TestCase):
    def test_q2_recurrence_precedes_q1_readback_and_keeps_child_wavefront(self):
        calls = []

        class Request:
            runner = SimpleNamespace(device="cuda:0")

            def pre_batch(self, tokens, indexes, branches, parents, state_output_slots):
                calls.append(("pre", tokens[0]))

            def recurrent(self, stages, tokens, branches, parents, slots):
                calls.append(("recurrent", stages[0], tokens[0]))
                return SimpleNamespace(stage=stages[0])

            def post(self, batch, endpoints, stages, branches, parents, slots):
                kind = next(iter(endpoints.values()))
                calls.append(("post", kind))
                return SimpleNamespace(kind=kind)

        class Decisions:
            def queue(self, output, endpoints, lanes):
                calls.append(("queue", output.kind))
                return output.kind

            def read(self, lanes, endpoints, batch):
                calls.append(("read", batch))
                return [[42 if batch == "q2" else 43]]

        executor = object.__new__(LosslessLoopSpecExecutor)
        executor.request = Request()
        executor.schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)
        executor.decisions = Decisions()
        executor.echo_q1_block_bonus_wavefront = True
        executor._state_slots = SimpleNamespace(acquire=lambda: 99)
        executor._prepare_q1_block_bonus_q2_prefix = (
            lambda bonus, pending: calls.append(("prefix", bonus.token))
        )
        executor._make_pipeline_result = (
            lambda lane, slot, kind, decision, state: PipelineResult(
                state=slot, prediction=decision[0], proposed=True,
                proposal_action="argmax" if kind == "q2" else None,
            )
        )
        executor.metrics = {"pre_rows": 0, "recurrent_rows": 0, "post_rows": 0}
        executor.q1_block_bonus_q2_early_calls = 0
        executor.q1_block_bonus_q2_early_gpu_seconds = 0.0
        executor.q1_block_bonus_continuation_gpu_seconds = 0.0
        executor.q1_block_bonus_continuation_host_seconds = 0.0
        executor.q1_block_bonus_continuation_read_wait_seconds = 0.0
        executor.q1_block_bonus_q2_advances = 0
        executor.q1_block_bonus_wavefront_attempts = 0
        child = PipelineLane(stage=0, index=11, token=0, branch=21, parent_branch=20)
        bonus = PipelineLane(
            stage=0, index=10, token=33, branch=20, parent_branch=19,
            context=(31, 32, 33), q1_block_bonus_child=child,
        )
        pending = SimpleNamespace(
            bonus_continuation_started=None,
            bonus_continuation_done=None,
            bonus_continuation_late_spans=(),
        )

        with patch("sglang_recurrent.loopspec.executor.torch.cuda.Event", _FakeEvent), patch(
            "sglang_recurrent.loopspec.executor.torch.cuda.current_stream",
            return_value=object(),
        ):
            early = executor._queue_q1_block_bonus_q2_early(bonus, 7, pending)
            self.assertEqual(calls, [("prefix", 33), ("recurrent", 1, 33)])
            bonus.first_token = 34
            executor._finish_q1_block_bonus_q2_early(bonus, early, pending)

        self.assertEqual(calls[2:], [
            ("post", "q2"), ("queue", "q2"),
            ("pre", 34), ("recurrent", 0, 34), ("post", "q1"),
            ("read", "q2"), ("queue", "q1"), ("read", "q1"),
        ])
        self.assertEqual(bonus.q1_block_bonus_q2.prediction, 42)
        self.assertEqual((child.token, child.stage, child.first_token), (34, 1, 43))
        self.assertEqual(executor.metrics, {
            "pre_rows": 1, "recurrent_rows": 2, "post_rows": 2,
        })
        self.assertEqual(executor.q1_block_bonus_q2_early_calls, 1)
        self.assertEqual(executor.q1_block_bonus_q2_advances, 1)
        self.assertEqual(executor.q1_block_bonus_wavefront_attempts, 1)
        self.assertEqual(len(pending.bonus_continuation_late_spans), 3)


if __name__ == "__main__":
    unittest.main()
