import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang_recurrent.loopspec.raven_role_group import core_plan_groups
from sglang_recurrent.loopspec.request import RecurrentRequest


class RoleGroupTest(unittest.TestCase):
    def plan(self, stages, active, post=()):
        return [(stage, first, None, [("core", stage, None)] +
                 ([("post", stage, None)] if stage in post else []))
                for stage, first in zip(stages, active)]

    def test_never_cross_activity_change_gap_or_readout(self):
        plan = self.plan(range(2, 8), (2, 2, 1, 1, 0, 0), post=(7,))
        self.assertEqual([len(group) for group in core_plan_groups(plan, 2)], [2, 2, 2])
        plan = self.plan(range(6), (0,) * 6, post=(1, 4))
        groups = list(core_plan_groups(plan, 3))
        self.assertEqual([len(group) for group in groups], [1, 1, 3, 1])
        self.assertEqual([item[0] for group in groups for item in group], list(range(6)))
        self.assertEqual([len(group) for group in core_plan_groups(self.plan((0, 2), (0, 0)), 2)], [1, 1])
        with self.assertRaises(ValueError):
            list(core_plan_groups([], 0))

    def test_grouping_preserves_state_and_every_role_without_padding(self):
        def run(stride):
            graph = NS()
            calls = []
            def core(role, stage, width, ids, positions, mask, req, prefix, slots, hidden, injected):
                calls.append((role, width, 1))
                return (hidden + 1, injected) if role == 'core' else hidden.clone()
            def grouped(width, ids, items, hidden, injected):
                calls.append(('core', width, len(items)))
                return hidden + len(items), injected
            graph.execute_raven_q1_role = core
            graph.execute_raven_core_group = grouped
            request = RecurrentRequest.__new__(RecurrentRequest)
            request.runner = NS(decode_cuda_graph_runner=graph, pipeline_schedule=NS(step_size=stride))
            pending = NS(tokens=(1, 2, 3), hidden_rows=[torch.zeros(2) for _ in range(3)],
                         injected_rows=[torch.ones(2) for _ in range(3)], block_role_events={},
                         target_core_group_launches=0, target_core_group_rows=0,
                         target_core_rows=0, target_core_launches=0, target_post_rows=0)
            progress = (6, 4, 2)
            plan = []
            cursors = []
            for stage in range(2, 8):
                first = next(i for i, start in enumerate(progress) if start <= stage)
                width = 3 - first
                roles = []
                for role in ('core', 'post') if stage == 7 else ('core',):
                    cursor = NS(seq_len=0, req_pool_idx=stage)
                    cursors.append(cursor)
                    item = cursor, 10 + first, tuple(range(width)), None, None, None, None
                    roles.append((role, stage, item))
                plan.append((stage, first, torch.arange(width), roles))
            with patch.dict(os.environ, {'LOOPSPEC_RAVEN_BLOCK_CORE_GROUP': '1' if stride > 1 else '0',
                                         'LOOPSPEC_RAVEN_BLOCK_DENSE_STATE': '0'}):
                logits = request._execute_raven_block_plan(pending, plan)
            self.assertTrue(all(cursor.seq_len == 13 for cursor in cursors))
            self.assertEqual(pending.target_core_rows, 12)
            self.assertEqual(pending.target_post_rows, 3)
            return logits, pending, calls
        old, baseline, _ = run(1)
        new, grouped, _ = run(2)
        self.assertTrue(torch.equal(old, new))
        self.assertEqual(old[:, 0].tolist(), [2, 4, 6])
        self.assertEqual((baseline.target_core_launches, grouped.target_core_launches), (6, 3))


if __name__ == '__main__':
    unittest.main()
