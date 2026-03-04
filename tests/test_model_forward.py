import unittest

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if torch is not None:
    sys.path.append(str(ROOT / "02_transformer" / "code"))
    from mini_gpt import GPTConfig, MiniGPT  # noqa: E402


@unittest.skipIf(torch is None, "torch is not installed")
class ModelForwardTests(unittest.TestCase):
    def test_forward_shapes(self):
        cfg = GPTConfig(vocab_size=100, block_size=32, n_layer=2, n_head=4, n_embd=64)
        model = MiniGPT(cfg)

        x = torch.randint(0, cfg.vocab_size, (4, 32))
        y = torch.randint(0, cfg.vocab_size, (4, 32))
        logits, loss = model(x, y)

        self.assertEqual(tuple(logits.shape), (4, 32, cfg.vocab_size))
        self.assertIsNotNone(loss)


if __name__ == "__main__":
    unittest.main()
