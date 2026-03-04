"""Train tiny GPT on a toy corpus.

Usage:
  python 02_transformer/code/train_tiny_gpt.py --max_steps 500 --device cpu
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass

import numpy as np
import torch

from mini_gpt import GPTConfig, MiniGPT


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)

CORPUS = """
To build large language models, start with first principles.
Attention lets each token weigh other tokens by relevance.
Transformers stack blocks of attention and feed-forward networks.
Training objective for decoder-only models is next-token prediction.
Quality depends on data, compute, optimization, and evaluation discipline.
""".strip().lower()


@dataclass
class TrainConfig:
    batch_size: int = 32
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    lr: float = 3e-4
    max_steps: int = 500
    eval_interval: int = 100
    eval_iters: int = 20
    seed: int = 42
    device: str = "cpu"


class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.vocab = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for i, ch in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_batch(data: torch.Tensor, cfg: TrainConfig, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, len(data) - cfg.block_size - 1, (cfg.batch_size,))
    x = torch.stack([data[s : s + cfg.block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + cfg.block_size + 1] for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model: MiniGPT, data: torch.Tensor, cfg: TrainConfig, device: torch.device) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_iters):
        xb, yb = get_batch(data, cfg, device)
        _, loss = model(xb, yb)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    tokenizer = CharTokenizer(CORPUS)
    data = torch.tensor(tokenizer.encode(CORPUS), dtype=torch.long)

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    model_cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    )

    model = MiniGPT(model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.1)

    for step in range(1, cfg.max_steps + 1):
        xb, yb = get_batch(train_data, cfg, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step % cfg.eval_interval == 0 or step == 1:
            train_loss = estimate_loss(model, train_data, cfg, device)
            val_loss = estimate_loss(model, val_data, cfg, device)
            LOGGER.info("step=%d train_loss=%.4f val_loss=%.4f", step, train_loss, val_loss)

    prompt = "attention "
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(prompt_ids, max_new_tokens=120, temperature=0.9, top_k=20)
    text = tokenizer.decode(out[0].tolist())

    print("\n=== Generated Sample ===")
    print(text)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    return TrainConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=args.device,
        lr=args.lr,
    )


if __name__ == "__main__":
    train(parse_args())
