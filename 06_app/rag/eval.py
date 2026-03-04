"""Simple evaluation harness for RAG retrieval quality."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

try:
    from .retrieve import retrieve
except ImportError:
    from retrieve import retrieve


@dataclass
class EvalItem:
    query: str
    must_contain: str


def build_eval_set() -> list[EvalItem]:
    return [
        EvalItem("What is attention in transformers?", "attention"),
        EvalItem("How do we evaluate language models?", "evaluation"),
        EvalItem("Why does data quality matter?", "quality"),
    ]


def run_eval(index_path: str, top_k: int) -> None:
    items = build_eval_set()
    hits = 0

    for item in items:
        retrieved = retrieve(index_path, item.query, top_k=top_k)
        combined = " ".join(r.text.lower() for r in retrieved)
        ok = item.must_contain.lower() in combined
        hits += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"{status} | query={item.query} | must_contain={item.must_contain}")

    hit_rate = hits / len(items)
    print(f"\nretrieval_hit_rate@{top_k}={hit_rate:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    run_eval(args.index_path, args.top_k)


if __name__ == "__main__":
    main()
