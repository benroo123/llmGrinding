"""Tiny causal LM pretraining script with checkpointing and validation.

This mirrors production structure in simplified form.
"""

from __future__ import annotations

import argparse
import logging
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

from dataset_pipeline import PipelineConfig, build_packed_dataset
from tiny_causal_lm import ModelConfig, TinyCausalLM


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    block_size: int = 64
    batch_size: int = 32
    lr: float = 3e-4
    max_steps: int = 1000
    eval_interval: int = 100
    eval_iters: int = 20
    seed: int = 42
    device: str = "cpu"
    save_dir: str = "./checkpoints/pretrain"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_corpus() -> list[str]:
    return [
        "large language models are trained with next token prediction.",
        "scaling laws connect compute, data, parameters, and loss.",
        "quality data curation improves safety and task performance.",
        "evaluation should include robustness and factual consistency.",
        "retrieval augmented generation combines parametric and external memory.",
        "transformer blocks use attention and feed forward networks.",
    ] * 500


def get_batch(data: torch.Tensor, cfg: TrainConfig, device: torch.device):
    starts = torch.randint(0, len(data) - cfg.block_size - 1, (cfg.batch_size,))
    x = torch.stack([data[s : s + cfg.block_size] for s in starts]).to(device)
    y = torch.stack([data[s + 1 : s + cfg.block_size + 1] for s in starts]).to(device)
    return x, y


@torch.no_grad()
def eval_loss(model: TinyCausalLM, data: torch.Tensor, cfg: TrainConfig, device: torch.device) -> float:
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
    os.makedirs(cfg.save_dir, exist_ok=True)
    device = torch.device(cfg.device)

    docs = build_corpus()
    _, tokenizer, blocks = build_packed_dataset(docs, PipelineConfig(block_size=cfg.block_size))

    flat_tokens = torch.tensor([tok for blk in blocks for tok in blk], dtype=torch.long)
    split = int(0.9 * len(flat_tokens))
    train_data = flat_tokens[:split]
    val_data = flat_tokens[split:]

    model = TinyCausalLM(
        ModelConfig(vocab_size=len(tokenizer.vocab), block_size=cfg.block_size, n_layer=4, n_head=4, n_embd=128)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1)

    for step in range(1, cfg.max_steps + 1):
        xb, yb = get_batch(train_data, cfg, device)
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % cfg.eval_interval == 0 or step == 1:
            tr_loss = eval_loss(model, train_data, cfg, device)
            va_loss = eval_loss(model, val_data, cfg, device)
            LOGGER.info(
                "step=%d train_loss=%.4f val_loss=%.4f val_ppl=%.2f",
                step,
                tr_loss,
                va_loss,
                float(np.exp(va_loss)),
            )

    out_path = os.path.join(cfg.save_dir, "model.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": tokenizer.vocab,
            "model_cfg": model.cfg.__dict__,
        },
        out_path,
    )
    LOGGER.info("Saved checkpoint: %s", out_path)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save_dir", type=str, default="./checkpoints/pretrain")
    args = parser.parse_args()

    return TrainConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=args.device,
        lr=args.lr,
        save_dir=args.save_dir,
    )


if __name__ == "__main__":
    train(parse_args())
