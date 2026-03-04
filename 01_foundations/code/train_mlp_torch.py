"""Production-style MLP training template.

Use this as baseline structure for later LLM trainers.
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    seed: int = 123
    input_dim: int = 20
    hidden_dim: int = 128
    output_dim: int = 2
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 10
    device: str = "cpu"


class Classifier(nn.Module):
    def __init__(self, cfg: TrainConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dataloaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader]:
    x, y = make_classification(
        n_samples=10000,
        n_features=cfg.input_dim,
        n_informative=12,
        n_redundant=2,
        n_classes=cfg.output_dim,
        random_state=cfg.seed,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x.astype(np.float32),
        y.astype(np.int64),
        test_size=0.2,
        random_state=cfg.seed,
        stratify=y,
    )

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-6

    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    return train_loader, val_loader


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    criterion = nn.CrossEntropyLoss()
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            total_loss += float(loss.item()) * y.shape[0]
            total_correct += int((logits.argmax(dim=1) == y).sum().item())
            total += y.shape[0]

    return total_loss / total, total_correct / total


def train(cfg: TrainConfig) -> None:
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    train_loader, val_loader = build_dataloaders(cfg)
    model = Classifier(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item()) * y.shape[0]
            seen += y.shape[0]

        train_loss = running_loss / seen
        val_loss, val_acc = evaluate(model, val_loader, device)
        best_val_acc = max(best_val_acc, val_acc)

        LOGGER.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_acc=%.4f best_val_acc=%.4f",
            epoch,
            train_loss,
            val_loss,
            val_acc,
            best_val_acc,
        )


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
    )


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
