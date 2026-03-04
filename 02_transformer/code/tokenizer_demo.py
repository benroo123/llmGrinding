"""Tokenizer intuition demo.

This file uses a simple character tokenizer to keep architecture learning focused.
For production, use SentencePiece/BPE tokenizers from `tokenizers` or HF Tokenizers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CharTokenizer:
    vocab: list[str]

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        vocab = sorted(set(text))
        return cls(vocab=vocab)

    @property
    def stoi(self) -> dict[str, int]:
        return {ch: i for i, ch in enumerate(self.vocab)}

    @property
    def itos(self) -> dict[int, str]:
        return {i: ch for i, ch in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        table = self.stoi
        return [table[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        table = self.itos
        return "".join(table[i] for i in ids)


def main() -> None:
    corpus = "transformers are sequence models with attention"
    tok = CharTokenizer.from_text(corpus)

    sample = "attention"
    encoded = tok.encode(sample)
    decoded = tok.decode(encoded)

    print("vocab_size:", len(tok.vocab))
    print("vocab:", tok.vocab)
    print("sample:", sample)
    print("encoded:", encoded)
    print("decoded:", decoded)


if __name__ == "__main__":
    main()
