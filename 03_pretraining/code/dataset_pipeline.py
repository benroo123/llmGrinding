"""Data pipeline demo for language model pretraining.

Pipeline stages:
1. clean text
2. deduplicate
3. pack into fixed-length token blocks
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass
class PipelineConfig:
    min_chars: int = 40
    block_size: int = 64


class CharTokenizer:
    def __init__(self, corpus: str) -> None:
        self.vocab = sorted(set(corpus))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for i, c in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]


def clean_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def deduplicate(docs: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for doc in docs:
        key = hashlib.sha1(doc.encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(doc)
    return out


def pack_tokens(token_ids: list[int], block_size: int) -> list[list[int]]:
    n_blocks = len(token_ids) // block_size
    return [token_ids[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]


def build_packed_dataset(raw_docs: list[str], cfg: PipelineConfig):
    cleaned = [clean_text(d) for d in raw_docs]
    cleaned = [d for d in cleaned if len(d) >= cfg.min_chars]
    unique_docs = deduplicate(cleaned)

    joined = "\n".join(unique_docs)
    tokenizer = CharTokenizer(joined)
    token_ids = tokenizer.encode(joined)
    blocks = pack_tokens(token_ids, cfg.block_size)

    return {
        "num_raw_docs": len(raw_docs),
        "num_filtered_docs": len(unique_docs),
        "vocab_size": len(tokenizer.vocab),
        "num_tokens": len(token_ids),
        "num_blocks": len(blocks),
    }, tokenizer, blocks


def main() -> None:
    docs = [
        "Transformers use self-attention to model long-range dependencies.",
        "Data quality is a first-order term in LLM outcomes.",
        "Transformers use self-attention to model long-range dependencies.",
        "A robust training pipeline includes deduplication and quality filters.",
        "Perplexity tracks language modeling fitness but not full product performance.",
    ]

    stats, _, _ = build_packed_dataset(docs, PipelineConfig())
    print("Dataset stats:")
    for k, v in stats.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
