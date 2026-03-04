"""Retrieve top-k chunks from built TF-IDF index."""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass

from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    score: float
    text: str
    source: str
    chunk_id: int


def load_index(index_path: str):
    with open(index_path, "rb") as f:
        return pickle.load(f)


def retrieve(index_path: str, query: str, top_k: int = 5) -> list[RetrievedChunk]:
    data = load_index(index_path)
    vec = data["vectorizer"].transform([query])
    scores = cosine_similarity(vec, data["matrix"]).reshape(-1)

    order = scores.argsort()[::-1][:top_k]
    out: list[RetrievedChunk] = []
    for i in order:
        chunk = data["chunks"][int(i)]
        out.append(
            RetrievedChunk(
                score=float(scores[i]),
                text=chunk.text,
                source=chunk.source,
                chunk_id=chunk.chunk_id,
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    hits = retrieve(args.index_path, args.query, args.top_k)
    for rank, h in enumerate(hits, start=1):
        print(f"[{rank}] score={h.score:.4f} source={h.source} chunk={h.chunk_id}")
        print(h.text[:300].replace("\n", " "))
        print("-")


if __name__ == "__main__":
    main()
