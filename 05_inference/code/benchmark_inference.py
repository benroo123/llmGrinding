"""Inference benchmark harness for tiny causal LM."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

from sampler import sample_next_token


ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "03_pretraining" / "code"))
from tiny_causal_lm import ModelConfig, TinyCausalLM  # noqa: E402


def build_model(device: torch.device) -> TinyCausalLM:
    cfg = ModelConfig(vocab_size=256, block_size=128, n_layer=2, n_head=4, n_embd=128, dropout=0.0)
    model = TinyCausalLM(cfg).to(device)
    model.eval()
    return model


@torch.no_grad()
def generate(model: TinyCausalLM, prompt: torch.Tensor, new_tokens: int, temperature: float, top_k: int, top_p: float):
    x = prompt
    for _ in range(new_tokens):
        logits, _ = model(x[:, -model.cfg.block_size :])
        next_token = sample_next_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, do_sample=True
        )
        x = torch.cat([x, next_token], dim=1)
    return x


def run_benchmark(device: str, num_runs: int, batch_size: int, prompt_len: int, new_tokens: int) -> None:
    torch_device = torch.device(device)
    model = build_model(torch_device)

    prompt = torch.randint(0, model.cfg.vocab_size, (batch_size, prompt_len), dtype=torch.long, device=torch_device)

    latencies_ms = []
    token_counts = []

    for _ in range(num_runs):
        if torch_device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()
        out = generate(model, prompt, new_tokens=new_tokens, temperature=0.9, top_k=40, top_p=0.95)

        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()

        elapsed_ms = (end - start) * 1000
        latencies_ms.append(elapsed_ms)
        token_counts.append(int(out.numel()))

    avg_latency = statistics.mean(latencies_ms)
    p95_latency = statistics.quantiles(latencies_ms, n=20)[18] if len(latencies_ms) >= 20 else max(latencies_ms)
    avg_tokens = statistics.mean(token_counts)
    tps = (avg_tokens / (avg_latency / 1000.0)) if avg_latency > 0 else 0.0

    print("Inference Benchmark")
    print(f"- device: {device}")
    print(f"- runs: {num_runs}")
    print(f"- batch_size: {batch_size}")
    print(f"- prompt_len: {prompt_len}")
    print(f"- new_tokens: {new_tokens}")
    print(f"- avg_latency_ms: {avg_latency:.2f}")
    print(f"- p95_latency_ms: {p95_latency:.2f}")
    print(f"- avg_tokens_generated: {avg_tokens:.2f}")
    print(f"- tokens_per_second: {tps:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_runs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompt_len", type=int, default=32)
    parser.add_argument("--new_tokens", type=int, default=64)
    args = parser.parse_args()

    run_benchmark(args.device, args.num_runs, args.batch_size, args.prompt_len, args.new_tokens)


if __name__ == "__main__":
    main()
