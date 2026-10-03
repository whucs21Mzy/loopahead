import os
import unittest
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from echo.model.looped_ouro import OuroLoopedEchoBackend
from echo.inference.looped_echo import (
    AdaptiveDraftBudget,
    LoopedEchoGenerator,
    _first_stop_index,
)


MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "LOOPSPEC", "models", "Ouro-1.4B")
)


def tiny_ouro():
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
    config.pad_token_id = 0
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.num_key_value_heads = 4
    config.head_dim = 8
    config.vocab_size = 97
    config.total_ut_steps = 3
    config.layer_types = ["full_attention"] * config.num_hidden_layers
    config.max_position_embeddings = 128
    config._attn_implementation = "eager"
    config.use_cache = False
    return AutoModelForCausalLM.from_config(config, trust_remote_code=True).eval()


class FakeAutomaton:
    """Small adjacency-backed two-branch trie for an end-to-end CPU test."""

    def __init__(self):
        self.adjacency = {}

    def reset_to_root(self):
        pass

    def insert(self, pattern):
        pass

    def build(self):
        pass

    def trans_tokens(self, tokens):
        pass

    def update(self, tokens, adjacency):
        for token, children in zip(tokens, adjacency):
            self.adjacency[int(token)] = [int(child) for child in children]

    def retrieve(self, root, max_num_draft):
        del max_num_draft
        children = self.adjacency.get(int(root), [0, 1])[:2]
        if len(children) < 2:
            children = children + [0] * (2 - len(children))
        return SimpleNamespace(
            tree_candidates=[int(root), *children],
            position_ids=[0, 1, 1],
            candidates=[[int(root), children[0]], [int(root), children[1]]],
            attn_mask=[[1, 0, 0], [1, 1, 0], [1, 0, 1]],
            retrieve_indices=[[0, 1], [0, 2]],
        )


class DummyTokenizer:
    eos_token_id = None
    pad_token_id = 0


class AdaptiveDraftBudgetTest(unittest.TestCase):
    def test_recovers_after_rejection(self):
        budget = AdaptiveDraftBudget(4, 16)
        self.assertEqual(budget.current, 16)
        budget.observe_target(3, 3)
        self.assertEqual(budget.current, 16)
        budget.observe_target(3, 3)
        self.assertEqual(budget.current, 4)
        budget.observe_shallow(1)
        self.assertEqual(budget.current, 16)
        budget.observe_target(2, 3)
        self.assertEqual(budget.full_accept_streak, 0)


class OuroLoopedEchoBackendTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_ouro()
        self.backend = OuroLoopedEchoBackend(self.model, shallow_steps=1)

    def test_prefill_and_incremental_match_native_forward(self):
        ids = torch.tensor([[2, 5, 7, 11, 13]])
        with torch.inference_mode():
            native = self.model(ids, use_cache=False, exit_threshold=None).logits
        cache, prefill = self.backend.prefill(ids)
        torch.testing.assert_close(prefill.logits, native, atol=0, rtol=0)
        cache.assert_lengths(5, 0, self.backend.num_cache_slots)

        prefix = ids[:, :3]
        suffix = ids[:, 3:]
        cache, _ = self.backend.prefill(prefix)
        incremental = self.backend.forward_token_ids(suffix, 3, cache)
        torch.testing.assert_close(incremental.logits, native[:, -2:], atol=0, rtol=0)

    def test_recurrent_split_matches_full_execution(self):
        ids = torch.tensor([[2, 5, 7, 11, 13]])
        with torch.inference_mode():
            native = self.model(ids, use_cache=False, exit_threshold=None).logits
        cache, _ = self.backend.prefill(ids[:, :3])
        positions = torch.arange(3, 5).unsqueeze(0)
        shallow = self.backend.forward_steps(
            input_ids=ids[:, 3:],
            step_start=0,
            step_end=1,
            cache=cache,
            position_ids=positions,
        )
        deep = self.backend.forward_deep(shallow.hidden_states, 3, cache)
        torch.testing.assert_close(deep.logits, native[:, -2:], atol=0, rtol=0)

    def test_tree_attention_matches_each_linear_branch(self):
        prefix = torch.tensor([[2, 5, 7]])
        tree_tokens = torch.tensor([11, 13, 17, 19, 23])
        tree_positions = torch.tensor([0, 1, 1, 2, 2])
        tree_mask = torch.tensor(
            [
                [1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [1, 0, 1, 0, 0],
                [1, 1, 0, 1, 0],
                [1, 0, 1, 0, 1],
            ],
            dtype=torch.bool,
        )
        tree_cache, _ = self.backend.prefill(prefix)
        tree = self.backend.forward_shallow_tree(
            tree_tokens, tree_mask, tree_positions, 3, tree_cache
        )

        for path, node_indices in (
            ([11, 13, 19], [0, 1, 3]),
            ([11, 17, 23], [0, 2, 4]),
        ):
            branch_cache, _ = self.backend.prefill(prefix)
            branch = self.backend.forward_steps(
                input_ids=torch.tensor([path]),
                step_start=0,
                step_end=1,
                cache=branch_cache,
                position_ids=torch.arange(3, 6).unsqueeze(0),
            )
            torch.testing.assert_close(
                tree.hidden_states[:, node_indices], branch.hidden_states, atol=0, rtol=0
            )

        tree_cache.compact_tree(
            3,
            torch.tensor([0, 2, 4]),
            0,
            self.backend.shallow_slot_end,
        )
        tree_cache.assert_lengths(6, 0, self.backend.shallow_slot_end)
        tree_cache.assert_lengths(
            3, self.backend.shallow_slot_end, self.backend.num_cache_slots
        )

    def test_end_to_end_echo_is_lossless_against_greedy_target(self):
        prompt = torch.tensor([[2, 5, 7]])
        baseline_cache, baseline_prefill = self.backend.prefill(prompt)
        baseline = prompt.clone()
        logits = baseline_prefill.logits[:, -1:, :]
        for _ in range(12):
            token = logits[:, -1, :].argmax(dim=-1)
            output = self.backend.forward_token_ids(
                token, baseline.shape[1], baseline_cache
            )
            baseline = torch.cat((baseline, token[:, None]), dim=1)
            logits = output.logits[:, -1:, :]

        result = LoopedEchoGenerator(
            self.backend, DummyTokenizer(), FakeAutomaton()
        ).generate(
            prompt,
            max_new_tokens=12,
            verification_threshold=4,
            max_num_draft=8,
            max_breadth=2,
            ngram=2,
        )
        self.assertTrue(torch.equal(result.sequences, baseline))
        self.assertGreater(result.stats.draft_trees, 0)

    def test_adaptive_tree_budget_keeps_greedy_tokens(self):
        prompt = torch.tensor([[2, 5, 7]])
        fixed = LoopedEchoGenerator(
            self.backend, DummyTokenizer(), FakeAutomaton()
        ).generate(
            prompt, max_new_tokens=12, verification_threshold=4,
            max_num_draft=8, max_breadth=2, ngram=2,
        )
        adaptive = LoopedEchoGenerator(
            self.backend, DummyTokenizer(), FakeAutomaton()
        ).generate(
            prompt, max_new_tokens=12, verification_threshold=4,
            max_num_draft=8, min_num_draft=2, max_breadth=2, ngram=2,
        )
        self.assertTrue(torch.equal(adaptive.sequences, fixed.sequences))
        self.assertEqual(len(adaptive.stats.draft_budgets), adaptive.stats.draft_trees)

    def test_stop_sequence_finds_earliest_completion_boundary(self):
        ids = torch.tensor([[80, 81, 10, 11, 12, 13, 11, 12]])
        self.assertEqual(_first_stop_index(ids, 2, ([11, 12], [13])), 1)
        self.assertIsNone(_first_stop_index(ids, 2, ([99],)))


if __name__ == "__main__":
    unittest.main()
