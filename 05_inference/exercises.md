# Module 05 Exercises

## Exercise 1: Decoding Policy Matrix

- Compare outputs across settings:
  - greedy
  - temp=0.7 top_k=40
  - temp=1.0 top_p=0.95
- Write tradeoffs for diversity vs coherence.

## Exercise 2: Batch Scaling

- Benchmark `batch_size` in `[1, 2, 4, 8]`.
- Plot throughput vs latency.

## Exercise 3: Prompt Length Sensitivity

- Benchmark `prompt_len` in `[16, 64, 128]`.
- Explain effect on total latency.

## Exercise 4: KV Cache Extension

- Add KV cache support in model forward pass.
- Compare speed for long generation (`new_tokens=256`).

## Exercise 5: Quantization Trial

- Run a quantized model version (int8 or int4 where available).
- Compare memory usage and qualitative generation quality.

## Review Questions

1. Why does greedy decoding often repeat?
2. Why do we need both TTFT and throughput metrics?
3. How can low precision hurt output quality?
