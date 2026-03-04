# Module 05: Inference and Optimization

## Outcomes

You should be able to:

- Explain decoding controls (`temperature`, `top_k`, `top_p`)
- Understand KV cache purpose and latency impact
- Benchmark throughput and latency under different settings
- Reason about quantization tradeoffs (speed/memory/quality)

## Inference Components

1. **Decoding**
- Greedy: deterministic, often repetitive
- Sampling: diversity via controlled randomness

2. **Caching**
- KV cache avoids recomputing attention history
- Critical for long sequence generation speed

3. **Optimization**
- Mixed precision / quantization
- Better kernels and serving engines
- Dynamic batching

## Files

- `code/sampler.py`: decoding utilities (`greedy`, `top_k`, `top_p`)
- `code/benchmark_inference.py`: benchmark harness for generation latency
- `exercises.md`: optimization experiments

## Run

```bash
python3 05_inference/code/sampler.py
python3 05_inference/code/benchmark_inference.py --device cpu --num_runs 20
```

## Production Notes

- Always benchmark with realistic prompt length distribution.
- Separate TTFT (time-to-first-token) from token throughput metrics.
- Do not optimize latency at the cost of unacceptable accuracy drift.
