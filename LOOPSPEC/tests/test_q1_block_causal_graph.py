"""A q1 block is a causal chain, so it needs no custom tree mask."""

import unittest
from types import SimpleNamespace

import torch

from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree
from sglang_recurrent.loopspec.block_stage_plan import Q1BlockStagePlan
from sglang_recurrent.loopspec.request import RecurrentRequest


class Q1BlockCausalGraphTest(unittest.TestCase):
    def test_final_stage_plan_scales_beyond_four_loops(self):
        self.assertEqual(Q1BlockStagePlan.for_loops(4).prefix_stages, (1, 2))
        self.assertEqual(Q1BlockStagePlan.for_loops(4).final_stage, 3)
        plan = Q1BlockStagePlan.for_loops(12)
        self.assertEqual(plan.prefix_stages, tuple(range(1, 11)))
        self.assertEqual(plan.final_stage, 11)
        self.assertEqual(
            Q1BlockStagePlan.for_loops(4).reusable_root_stages(2), (1,)
        )
        self.assertEqual(
            Q1BlockStagePlan.for_loops(5).reusable_root_stages(3), (1, 2)
        )
        self.assertEqual(
            Q1BlockStagePlan.for_loops(6).reusable_root_stages(4), (1, 2, 3)
        )
        self.assertEqual(
            Q1BlockStagePlan.for_loops(6).reusable_root_stages(
                4, start_stage=2,
            ), (2, 3)
        )
        self.assertEqual(plan.reusable_root_stages(10), tuple(range(1, 10)))
        self.assertEqual(plan.reusable_root_stages(10, start_stage=9), (9,))
        self.assertEqual(plan.reusable_root_stages(10, start_stage=7), (7, 8, 9))
        with self.assertRaises(ValueError):
            plan.reusable_root_stages(10, start_stage=0)
        with self.assertRaises(ValueError):
            plan.reusable_root_stages(0)
        with self.assertRaises(ValueError):
            plan.reusable_root_stages(12)
        with self.assertRaises(ValueError):
            Q1BlockStagePlan.for_loops(3)

    def test_chain_mask_equals_prefix_plus_causal_lower_triangle(self):
        tree = EchoQ1Tree.from_chain((7, 8, 9, 10))
        prefix = 5
        mask = tree.custom_mask(prefix).view(4, prefix + 4)
        self.assertTrue(mask[:, :prefix].all().item())
        torch.testing.assert_close(
            mask[:, prefix:],
            torch.tril(torch.ones((4, 4), dtype=torch.bool)),
        )

    def test_causal_graph_skips_dense_mask_allocation(self):
        tree = EchoQ1Tree.from_chain((7, 8, 9))
        graph = SimpleNamespace(
            tree_decode_attention=False, q1_block_causal_verify=True,
        )
        request = SimpleNamespace(
            runner=SimpleNamespace(
                device=torch.device("cpu"), decode_cuda_graph_runner=graph,
            )
        )
        mask = RecurrentRequest._block_attention_mask(request, tree, 128, 3)
        self.assertEqual(mask.numel(), 0)

        graph.q1_block_causal_verify = False
        original = RecurrentRequest._block_attention_mask(request, tree, 128, 3)
        self.assertEqual(original.numel(), 3 * 131)

if __name__ == "__main__":
    unittest.main()
