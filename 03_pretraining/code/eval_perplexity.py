"""Evaluate perplexity from a saved tiny causal LM checkpoint."""

from __future__ import annotations

import argparse
import math

import torch

from tiny_causal_lm import ModelConfig, TinyCausalLM


class CharTokenizer:
    def __init__(self, vocab: list[str]) -> None:
        self.vocab = vocab
        self.stoi = {c: i for i, c in enumerate(vocab)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text.lower() if c in self.stoi]


def evaluate(checkpoint_path: str, text: str, device: str) -> tuple[float, float]:
    ckpt = torch.load(checkpoint_path, map_location=device)

    cfg = ModelConfig(**ckpt["model_cfg"])
    model = TinyCausalLM(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    tok = CharTokenizer(ckpt["vocab"])
    ids = tok.encode(text)

    if len(ids) <= 2:
        raise ValueError("Input text too short after tokenization.")

    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)

    with torch.no_grad():
        _, loss = model(x, y)

    loss_val = float(loss.item())
    ppl = math.exp(loss_val)
    return loss_val, ppl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--text",
        type=str,
        default="transformer training quality depends on clean data and stable optimization.",
    )
    args = parser.parse_args()

    loss, ppl = evaluate(args.checkpoint, args.text, args.device)
    print(f"loss={loss:.4f} perplexity={ppl:.2f}")


if __name__ == "__main__":
    main()
