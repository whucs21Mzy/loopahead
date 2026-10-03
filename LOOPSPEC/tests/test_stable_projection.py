"""GPU-only numerical checks for the experimental no-padding projection."""

import unittest

import torch

from sglang_recurrent.modeling.stable_projection import stable_projection


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class StableProjectionTest(unittest.TestCase):
    def test_shared_rows_do_not_depend_on_batch_width(self):
        torch.manual_seed(1)
        for inner in (192, 320):
            x = torch.randn((8, inner), device="cuda", dtype=torch.bfloat16)
            weight = torch.randn((96, inner), device="cuda", dtype=torch.bfloat16)
            wide = stable_projection(x, weight)
            for rows in (1, 2, 3, 5, 7):
                self.assertTrue(
                    torch.equal(wide[:rows], stable_projection(x[:rows], weight))
                )

    def test_rejects_unsupported_precision(self):
        x = torch.randn((2, 32), device="cuda", dtype=torch.float32)
        weight = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        with self.assertRaises(ValueError):
            stable_projection(x, weight)


if __name__ == "__main__":
    unittest.main()
