"""Sampling utilities for LLM decoding."""

from __future__ import annotations

import torch


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return logits
    vals, _ = torch.topk(logits, k=min(k, logits.size(-1)))
    threshold = vals[:, [-1]]
    return torch.where(logits < threshold, torch.full_like(logits, float("-inf")), logits)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    probs = torch.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)

    remove = cumulative > p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False

    filtered = sorted_logits.masked_fill(remove, float("-inf"))

    out = torch.full_like(logits, float("-inf"))
    out.scatter_(dim=-1, index=sorted_indices, src=filtered)
    return out


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    do_sample: bool = True,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    logits = logits / temperature
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)

    if not do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def main() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 10)

    greedy = sample_next_token(logits, do_sample=False)
    sampled = sample_next_token(logits, temperature=0.8, top_k=5, top_p=0.9, do_sample=True)

    print("greedy:", greedy.squeeze(-1).tolist())
    print("sampled:", sampled.squeeze(-1).tolist())


if __name__ == "__main__":
    main()
