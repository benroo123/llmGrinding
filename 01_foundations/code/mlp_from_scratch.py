"""NumPy MLP with manual backpropagation.

Goal: understand gradient flow before relying on frameworks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


@dataclass
class Config:
    input_dim: int = 20
    hidden_dim: int = 64
    output_dim: int = 2
    lr: float = 0.05
    epochs: int = 200
    batch_size: int = 64
    seed: int = 42


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


class MLP:
    def __init__(self, cfg: Config) -> None:
        rng = np.random.default_rng(cfg.seed)
        self.w1 = rng.normal(0.0, 0.1, size=(cfg.input_dim, cfg.hidden_dim)).astype(np.float32)
        self.b1 = np.zeros((1, cfg.hidden_dim), dtype=np.float32)
        self.w2 = rng.normal(0.0, 0.1, size=(cfg.hidden_dim, cfg.output_dim)).astype(np.float32)
        self.b2 = np.zeros((1, cfg.output_dim), dtype=np.float32)

        self.cache: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.w1 + self.b1
        a1 = np.maximum(z1, 0.0)  # ReLU
        logits = a1 @ self.w2 + self.b2

        self.cache = {"x": x, "z1": z1, "a1": a1, "logits": logits}
        return logits

    def backward(self, y_true: np.ndarray) -> dict[str, np.ndarray]:
        x = self.cache["x"]
        z1 = self.cache["z1"]
        a1 = self.cache["a1"]
        logits = self.cache["logits"]

        n = x.shape[0]
        probs = softmax(logits)
        y_oh = one_hot(y_true, probs.shape[1])

        dlogits = (probs - y_oh) / n
        dw2 = a1.T @ dlogits
        db2 = dlogits.sum(axis=0, keepdims=True)

        da1 = dlogits @ self.w2.T
        dz1 = da1 * (z1 > 0.0)
        dw1 = x.T @ dz1
        db1 = dz1.sum(axis=0, keepdims=True)

        return {"dw1": dw1, "db1": db1, "dw2": dw2, "db2": db2}

    def step(self, grads: dict[str, np.ndarray], lr: float) -> None:
        self.w1 -= lr * grads["dw1"]
        self.b1 -= lr * grads["db1"]
        self.w2 -= lr * grads["dw2"]
        self.b2 -= lr * grads["db2"]


def cross_entropy(logits: np.ndarray, y_true: np.ndarray) -> float:
    probs = softmax(logits)
    safe = np.clip(probs[np.arange(y_true.shape[0]), y_true], 1e-12, 1.0)
    return float(-np.log(safe).mean())


def accuracy(logits: np.ndarray, y_true: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    return float((pred == y_true).mean())


def iterate_minibatches(x: np.ndarray, y: np.ndarray, batch_size: int, rng: np.random.Generator):
    idx = np.arange(x.shape[0])
    rng.shuffle(idx)
    for start in range(0, x.shape[0], batch_size):
        batch = idx[start : start + batch_size]
        yield x[batch], y[batch]


def build_dataset(cfg: Config):
    x, y = make_classification(
        n_samples=5000,
        n_features=cfg.input_dim,
        n_informative=12,
        n_redundant=2,
        n_classes=cfg.output_dim,
        random_state=cfg.seed,
    )
    x = x.astype(np.float32)

    x_train, x_val, y_train, y_val = train_test_split(
        x, y.astype(np.int64), test_size=0.2, random_state=cfg.seed, stratify=y
    )

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-6

    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    return x_train, x_val, y_train, y_val


def train(cfg: Config) -> None:
    x_train, x_val, y_train, y_val = build_dataset(cfg)
    model = MLP(cfg)
    rng = np.random.default_rng(cfg.seed)

    for epoch in range(1, cfg.epochs + 1):
        for xb, yb in iterate_minibatches(x_train, y_train, cfg.batch_size, rng):
            logits = model.forward(xb)
            grads = model.backward(yb)
            model.step(grads, cfg.lr)

        train_logits = model.forward(x_train)
        val_logits = model.forward(x_val)

        train_loss = cross_entropy(train_logits, y_train)
        val_loss = cross_entropy(val_logits, y_val)
        val_acc = accuracy(val_logits, y_val)

        if epoch % 20 == 0 or epoch == 1:
            logging.info(
                "epoch=%d train_loss=%.4f val_loss=%.4f val_acc=%.4f",
                epoch,
                train_loss,
                val_loss,
                val_acc,
            )


def main() -> None:
    cfg = Config()
    train(cfg)


if __name__ == "__main__":
    main()
