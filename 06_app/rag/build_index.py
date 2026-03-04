"""Build a TF-IDF retrieval index from local text documents."""

from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def read_documents(docs_dir: str) -> list[tuple[str, str]]:
    docs = []
    for path in Path(docs_dir).rglob("*"):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            docs.append((str(path), path.read_text(encoding="utf-8", errors="ignore")))
    return docs


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(docs: list[tuple[str, str]], size: int, overlap: int) -> list[Chunk]:
    out = []
    for src, text in docs:
        pieces = chunk_text(text, size=size, overlap=overlap)
        for i, piece in enumerate(pieces):
            cleaned = piece.strip()
            if cleaned:
                out.append(Chunk(text=cleaned, source=src, chunk_id=i))
    return out


def build_index(docs_dir: str, index_out: str, chunk_size: int, chunk_overlap: int) -> None:
    docs = read_documents(docs_dir)
    if not docs:
        raise ValueError(f"No .txt or .md files found in {docs_dir}")

    chunks = build_chunks(docs, size=chunk_size, overlap=chunk_overlap)
    texts = [c.text for c in chunks]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=40000)
    matrix = vectorizer.fit_transform(texts)

    os.makedirs(Path(index_out).parent, exist_ok=True)
    payload = {
        "vectorizer": vectorizer,
        "matrix": matrix,
        "chunks": chunks,
    }
    with open(index_out, "wb") as f:
        pickle.dump(payload, f)

    print("Index built")
    print(f"- docs: {len(docs)}")
    print(f"- chunks: {len(chunks)}")
    print(f"- index_path: {index_out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs_dir", type=str, required=True)
    parser.add_argument("--index_out", type=str, required=True)
    parser.add_argument("--chunk_size", type=int, default=500)
    parser.add_argument("--chunk_overlap", type=int, default=80)
    args = parser.parse_args()

    build_index(args.docs_dir, args.index_out, args.chunk_size, args.chunk_overlap)


if __name__ == "__main__":
    main()
