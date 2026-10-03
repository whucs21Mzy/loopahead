"""Model-free checks for ECHO q1 prefetch inside LoopSpec's pipeline."""

import unittest

from sglang_recurrent.loopspec.pipeline import (
    PipelineResult,
    PipelineSchedule,
    continue_pipelined,
)


class GraphPrefetchPipelineTest(unittest.TestCase):
    def test_prefetched_q1_lanes_wait_for_parent_kv_at_deep_stages(self):
        class Executor:
            echo_q1_graph_prefetch = True
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)

            def __init__(self):
                self.final_batches = []
                self.committed = []
                self.prefetches = 0

            def forward(self, lanes):
                self.final_batches.append(sum(lane.stage == 3 for lane in lanes))
                return [
                    PipelineResult(
                        state=lane.token,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    )
                    for lane in lanes
                ]

            def prefetch_q1(self, lane):
                self.prefetches += 1
                return PipelineResult(state=lane.token, prediction=lane.token + 1, proposed=True), lane.token + 1

            def record_committed_final(self, lane, token):
                self.committed.append((lane.index, token))

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

        executor = Executor()
        self.assertEqual(continue_pipelined(1, 8, executor), list(range(1, 9)))
        self.assertGreater(executor.prefetches, 0)
        self.assertTrue(all(count <= 1 for count in executor.final_batches))
        self.assertEqual([index for index, _ in executor.committed], list(range(1, 8)))

    def test_q1_miss_does_not_seed_an_echo_grandchild(self):
        class Executor:
            echo_q1_graph_prefetch = True
            schedule = PipelineSchedule(4, 1, second_step=2, branch_width=2)

            def __init__(self):
                self.forward_batches = []

            def forward(self, lanes):
                self.forward_batches.append([(lane.index, lane.stage) for lane in lanes])
                return [
                    PipelineResult(
                        state=lane.token,
                        prediction=lane.token + 1,
                        proposed=lane.stage == 0,
                        accepted_stage=0 if lane.stage == 3 else None,
                    )
                    for lane in lanes
                ]

            def prefetch_q1(self, lane):
                # Native q1 disagrees with ECHO's guessed successor.
                return PipelineResult(state=lane.token, prediction=lane.token + 1, proposed=True), -1

            def should_stop(self, output_ids):
                return False

            def retain_branches(self, lanes, accepted_stage=None):
                pass

        executor = Executor()
        self.assertEqual(continue_pipelined(1, 5, executor), [1, 2, 3, 4, 5])
        # The second normal pipeline cycle has no index-3 ECHO grandchild.
        self.assertFalse(any(index == 3 for index, _ in executor.forward_batches[1]))


if __name__ == "__main__":
    unittest.main()
