import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if torch is not None:
    sys.path.append(str(ROOT / "05_inference" / "code"))
    from sampler import sample_next_token, top_k_filter, top_p_filter  # noqa: E402


@unittest.skipIf(torch is None, "torch is not installed")
class SamplerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(2, 10)

    def test_top_k_filter_keeps_shape(self):
        out = top_k_filter(self.logits.clone(), k=3)
        self.assertEqual(out.shape, self.logits.shape)

    def test_top_p_filter_keeps_shape(self):
        out = top_p_filter(self.logits.clone(), p=0.9)
        self.assertEqual(out.shape, self.logits.shape)

    def test_sample_next_token_shape(self):
        out = sample_next_token(self.logits, temperature=1.0, top_k=5, top_p=0.9, do_sample=True)
        self.assertEqual(tuple(out.shape), (2, 1))


if __name__ == "__main__":
    unittest.main()
