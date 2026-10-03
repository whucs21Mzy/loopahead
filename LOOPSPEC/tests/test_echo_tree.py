"""CPU checks for ECHO tree -> SGLang target-verify metadata."""

import unittest
from types import SimpleNamespace

import torch

from sglang_recurrent.loopspec.echo_tree import (
    AdaptiveQ1TreeBudget,
    EchoQ1Tree,
    LowYieldGate,
    merge_q1_target_topk,
)
from sglang_recurrent.loopspec.echo_tree_gpu import (
    greedy_path_metadata,
    select_greedy_path_gpu,
)


class EchoTreeTest(unittest.TestCase):
    def test_target_logits_fill_unique_slots_after_q1_head(self):
        self.assertEqual(
            merge_q1_target_topk((10, 11, 12, 13), (11, 20, 21), 4),
            (10, 11, 12, 13),
        )
        self.assertEqual(
            merge_q1_target_topk((10, 11, 12, 13), (20, 21), 4),
            (10, 11, 20, 12),
        )
        self.assertEqual(merge_q1_target_topk((), (20, 21), 4), (20, 21))

    def test_adaptive_budget_widens_productive_root_and_demotes_weak_root(self):
        budget = AdaptiveQ1TreeBudget(32, promote_observations=2, probe_interval=8)
        self.assertEqual(budget.budget(7), 8)
        budget.observe(7, 8, 5)
        self.assertEqual(budget.budget(7), 8)
        budget.observe(7, 8, 5)
        self.assertEqual(budget.budget(7), 16)

        budget.observe(7, 16, 1)
        budget.observe(7, 16, 1)
        self.assertEqual(budget.budget(7), 8)
        self.assertEqual(budget.promotions, 1)
        self.assertEqual(budget.demotions, 1)

    def test_adaptive_budget_periodically_probes_next_width(self):
        budget = AdaptiveQ1TreeBudget(32, probe_interval=2)
        self.assertEqual(budget.budget(3), 8)
        self.assertEqual(budget.budget(3), 16)
        self.assertEqual(budget.probes, 1)

    def test_unproductive_probe_eventually_checks_widest_graph(self):
        budget = AdaptiveQ1TreeBudget(32, probe_interval=3)
        self.assertEqual(budget.budget(5), 8)
        budget.observe(5, 8, 2)
        self.assertEqual(budget.budget(5), 8)
        requested = budget.budget(5)
        self.assertEqual(requested, 16)
        budget.observe(5, requested, 2)

        self.assertEqual(budget.budget(5), 8)
        self.assertEqual(budget.budget(5), 8)
        requested = budget.budget(5)
        self.assertEqual(requested, 32)
        budget.observe(5, requested, 2)
        self.assertEqual(budget.budget(5), 8)

    def test_low_yield_gate_warms_up_then_skips_with_periodic_probe(self):
        gate = LowYieldGate(2.0, min_observations=2, probe_interval=3)
        key = (10, 11, 12, 13)
        self.assertTrue(gate.should_launch(key))
        gate.observe(key, 1.0)
        self.assertTrue(gate.should_launch(key))
        gate.observe(key, 1.0)
        self.assertFalse(gate.should_launch(key))
        self.assertFalse(gate.should_launch(key))
        self.assertTrue(gate.should_launch(key))
        self.assertEqual(gate.skipped, 2)
        self.assertEqual(gate.probes, 1)

    def test_low_yield_gate_reopens_after_a_successful_probe(self):
        gate = LowYieldGate(2.0, min_observations=2, probe_interval=1)
        key = 7
        gate.observe(key, 1.0)
        gate.observe(key, 1.0)
        self.assertTrue(gate.should_launch(key))
        gate.observe(key, 4.0)
        self.assertTrue(gate.should_launch(key))
        self.assertAlmostEqual(gate._stats[key].mean, 2.5)

    def test_q2_chain_uses_only_q1_selected_ancestry(self):
        tree = EchoQ1Tree.from_chain((7, 9, 11))
        self.assertEqual(tree.tokens, (7, 9, 11))
        self.assertEqual(tree.paths, ((0, 1, 2),))
        self.assertEqual(tree.ancestor_mask[2], (True, True, True))
        self.assertEqual(tree.absolute_positions(10).tolist(), [10, 11, 12])

    @staticmethod
    def tree():
        #     7
        #    / \
        #   8   9
        #   |   |
        #  10  11
        return EchoQ1Tree.from_buffer(
            SimpleNamespace(
                tree_candidates=[7, 8, 9, 10, 11],
                position_ids=[0, 1, 1, 2, 2],
                attn_mask=[
                    [1, 0, 0, 0, 0],
                    [1, 1, 0, 0, 0],
                    [1, 0, 1, 0, 0],
                    [1, 1, 0, 1, 0],
                    [1, 0, 1, 0, 1],
                ],
                candidates=[[7, 8, 10], [7, 9, 11]],
                retrieve_indices=[[0, 1, 3], [0, 2, 4]],
            ),
            7,
        )

    def test_target_verify_mask_and_fixed_width_padding(self):
        tree = self.tree()
        self.assertEqual(tree.padded_tokens(7, 0).tolist(), [7, 8, 9, 10, 11, 0, 0])
        self.assertEqual(tree.absolute_positions(12, width=7).tolist(), [12, 13, 13, 14, 14, 12, 12])
        mask = tree.custom_mask(12, width=7).view(7, 19)
        self.assertTrue(mask[:, :12].all().item())
        self.assertEqual(mask[4, 12:].tolist(), [True, False, True, False, True, False, False])
        self.assertEqual(mask[5, 12:].tolist(), [False, False, False, False, False, True, False])

    def test_tree_attention_equals_each_causal_path(self):
        tree = self.tree()
        torch.manual_seed(3)
        prefix = 3
        query = torch.randn(tree.node_count, 4)
        key = torch.randn(prefix + tree.node_count, 4)
        value = torch.randn(prefix + tree.node_count, 4)
        mask = tree.custom_mask(prefix).view(tree.node_count, prefix + tree.node_count)
        scores = (query @ key.T).masked_fill(~mask, float("-inf"))
        tree_output = scores.softmax(dim=-1) @ value
        for path in tree.paths:
            for depth, node in enumerate(path):
                allowed = [*range(prefix), *(prefix + index for index in path[: depth + 1])]
                reference_scores = query[node] @ key[allowed].T
                reference = reference_scores.softmax(dim=-1) @ value[allowed]
                torch.testing.assert_close(tree_output[node], reference)

    def test_select_longest_path_not_sibling_logits(self):
        tree = self.tree()
        logits = torch.zeros((5, 20))
        logits[0, 9] = 3  # Select the right branch.
        logits[1, 10] = 3  # This sibling would match if paths were flattened.
        logits[2, 11] = 3
        logits[4, 12] = 3
        accepted = tree.select_greedy_path(logits)
        self.assertEqual(accepted.tokens, (7, 9, 11))
        self.assertEqual(accepted.node_indices, (0, 2, 4))
        self.assertEqual(accepted.next_token, 12)
        predicted = logits.argmax(dim=-1).tolist()
        self.assertEqual(tree.select_greedy_path_from_predictions(predicted), accepted)
        with self.assertRaisesRegex(ValueError, "cover every tree node"):
            tree.select_greedy_path_from_predictions(predicted[:-1])

    def test_matching_child_walk_matches_whole_tree_greedy_selection(self):
        tree = self.tree()
        cases = (
            (9, 10, 11, 0, 12),
            (8, 10, 11, 13, 14),
            (15, 10, 11, 13, 14),
            (9, 15, 11, 13, 14),
        )
        for predicted in cases:
            expected = tree.select_greedy_path_from_predictions(predicted)
            walked = [0]
            while True:
                child = tree.matching_child(
                    walked[-1], predicted[walked[-1]]
                )
                if child is None:
                    break
                walked.append(child)
            self.assertEqual(tuple(walked), expected.node_indices)

    def test_root_only_and_rejected_child(self):
        tree = EchoQ1Tree.from_buffer(
            SimpleNamespace(
                tree_candidates=[7], position_ids=[0], attn_mask=[[1]],
                candidates=[[7]], retrieve_indices=[[0]],
            ), 7,
        )
        logits = torch.zeros((1, 20))
        logits[0, 8] = 1
        self.assertEqual(tree.select_greedy_path(logits).tokens, (7,))
        self.assertEqual(tree.select_greedy_path(logits).next_token, 8)

    def test_reject_cross_branch_retrieval(self):
        buffer = SimpleNamespace(
            tree_candidates=[7, 8, 9], position_ids=[0, 1, 1],
            attn_mask=[[1, 0, 0], [1, 1, 0], [1, 0, 1]],
            candidates=[[7, 8, 9]], retrieve_indices=[[0, 1, 2]],
        )
        with self.assertRaisesRegex(ValueError, "invalid node"):
            EchoQ1Tree.from_buffer(buffer, 7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is needed for tree selector")
    def test_gpu_compact_path_matches_cpu_reference(self):
        tree = self.tree()
        paths, lengths = greedy_path_metadata(tree)
        tokens = torch.tensor(tree.tokens, dtype=torch.int32, device="cuda")
        paths = paths.cuda()
        lengths = lengths.cuda()
        cases = (
            (9, 10, 11, 0, 12),  # right path
            (8, 10, 11, 13, 14),  # left path
            (15, 10, 11, 13, 14),  # root only
        )
        for predictions in cases:
            logits = torch.full((tree.node_count, 20), -10.0, device="cuda")
            for row, token in enumerate(predictions):
                logits[row, token] = 10.0
            for cap in (1, 2, 3):
                compact = select_greedy_path_gpu(
                    logits, tokens, paths, lengths, cap
                ).cpu().tolist()
                reference = tree.select_greedy_path_from_predictions(predictions)
                nodes = reference.node_indices[:cap]
                self.assertEqual(compact[0], len(nodes))
                self.assertEqual(compact[1 : 1 + len(nodes)], list(nodes))
                self.assertEqual(compact[1 + cap], predictions[nodes[-1]])


if __name__ == "__main__":
    unittest.main()
