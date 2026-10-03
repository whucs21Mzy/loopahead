"""Per-node DECODE attention must see prefix and only causal ancestors."""

import unittest

import torch

from sglang_recurrent.loopspec.decode_tree_attention import (
    _build_decode_tree_indices,
    causal_ancestors,
    _pack_mask_ancestors,
)
from sglang_recurrent.loopspec.echo_tree import EchoQ1Tree


class DecodeTreeAncestryTest(unittest.TestCase):
    def test_branching_tree_and_padding(self):
        tree = EchoQ1Tree(
            tokens=(10, 11, 12), depths=(0, 1, 1),
            ancestor_mask=((True, False, False),
                           (True, True, False),
                           (True, False, True)),
            paths=((0, 1), (0, 2)),
        )
        rows, cumulative = tree.decode_ancestors(4)
        self.assertEqual(rows[0, :1].tolist(), [0])
        self.assertEqual(rows[1, :2].tolist(), [0, 1])
        self.assertEqual(rows[2, :2].tolist(), [0, 2])
        self.assertEqual(rows[3, :1].tolist(), [3])
        self.assertEqual(cumulative.tolist(), [0, 1, 3, 5, 6])

    def test_chain(self):
        rows, cumulative = causal_ancestors(3, torch.device("cpu"))
        self.assertEqual(rows[2].tolist(), [0, 1, 2])
        self.assertEqual(cumulative.tolist(), [0, 1, 3, 6])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class DecodeTreeIndexKernelTest(unittest.TestCase):
    def test_gpu_mask_compaction_matches_branch_metadata(self):
        tree = EchoQ1Tree(
            tokens=(10, 11, 12), depths=(0, 1, 1),
            ancestor_mask=((True, False, False), (True, True, False), (True, False, True)),
            paths=((0, 1), (0, 2)),
        )
        expected, cumulative = tree.decode_ancestors(4)
        for prefix in (0, 3, 65):
            mask = tree.custom_mask(prefix, width=4).cuda()
            actual = torch.zeros((4, 4), device="cuda", dtype=torch.int32)
            sums = torch.empty(5, device="cuda", dtype=torch.int32)
            _pack_mask_ancestors[(1,)](mask, torch.tensor([prefix], device="cuda"),
                                      actual, sums, 4, 4, num_warps=4)
            self.assertTrue(torch.equal(actual.cpu(), expected))
            self.assertTrue(torch.equal(sums.cpu(), cumulative))

    def test_compacts_prefix_and_branch_ancestors(self):
        device = torch.device("cuda")
        tree = EchoQ1Tree(
            tokens=(10, 11, 12), depths=(0, 1, 1),
            ancestor_mask=((True, False, False),
                           (True, True, False),
                           (True, False, True)),
            paths=((0, 1), (0, 2)),
        )
        ancestors, cumulative = (
            x.to(device) for x in tree.decode_ancestors(4)
        )
        mapping = torch.tensor([[11, 12, 13, 0]], dtype=torch.int32, device=device)
        request = torch.tensor([0], dtype=torch.int32, device=device)
        prefix = torch.tensor([3], dtype=torch.int32, device=device)
        slots = torch.tensor([21, 22, 23, 24], dtype=torch.int64, device=device)
        indptr = torch.empty(5, dtype=torch.int32, device=device)
        indices = torch.empty(28, dtype=torch.int64, device=device)
        lengths = torch.empty(4, dtype=torch.int32, device=device)
        _build_decode_tree_indices[(4,)](
            mapping, request, prefix, slots, ancestors, cumulative,
            indptr, indices, lengths, 4, mapping.stride(0), 256, 4,
        )
        self.assertEqual(indptr.tolist(), [0, 4, 9, 14, 18])
        self.assertEqual(lengths.tolist(), [4, 5, 5, 4])
        self.assertEqual(indices[:18].tolist(), [
            11, 12, 13, 21,
            11, 12, 13, 21, 22,
            11, 12, 13, 21, 23,
            11, 12, 13, 24,
        ])

        from sglang.srt.layers.attention.triton_ops.decode_attention import (
            decode_attention_fwd,
        )

        # The same split-KV kernel must give each packed tree row the same
        # result it would produce as an ordinary one-token DECODE request.
        torch.manual_seed(3)
        q = torch.randn((4, 4, 64), dtype=torch.bfloat16, device=device)
        keys = torch.randn((32, 4, 64), dtype=torch.bfloat16, device=device)
        values = torch.randn((32, 4, 64), dtype=torch.bfloat16, device=device)
        output = torch.empty_like(q)
        logits = torch.empty((4, 4, 4, 64), dtype=torch.float32, device=device)
        lse = torch.empty((4, 4, 4), dtype=torch.float32, device=device)
        splits = torch.full((4,), 4, dtype=torch.int32, device=device)
        decode_attention_fwd(
            q, keys, values, output, indptr, indices, logits, lse,
            splits, 4, 64 ** -0.5, 1.0, 1.0,
        )
        for row in range(4):
            begin, end = indptr[row:row + 2].tolist()
            expected = torch.empty_like(q[row:row + 1])
            decode_attention_fwd(
                q[row:row + 1], keys, values, expected,
                torch.tensor([0, end - begin], dtype=torch.int32, device=device),
                indices[begin:end],
                torch.empty_like(logits[:1]), torch.empty_like(lse[:1]),
                splits[:1], 4, 64 ** -0.5, 1.0, 1.0,
            )
            self.assertTrue(torch.equal(output[row:row + 1], expected))


if __name__ == "__main__":
    unittest.main()
