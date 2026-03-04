# Module 02 Exercises

## Exercise 1: Attention Shape Trace

- In `mini_gpt.py`, print shape of `q`, `k`, `v`, and attention matrix for one batch.
- Confirm shape math for `(B, heads, T, T)` attention scores.

## Exercise 2: Mask Removal Experiment

- Temporarily remove causal mask.
- Compare train loss after 200 steps.
- Explain why unmasked training gives misleadingly good loss.

## Exercise 3: Positional Embedding Ablation

- Replace position embeddings with zeros.
- Evaluate generated text quality.
- Write short analysis of order sensitivity.

## Exercise 4: Hyperparameter Sweep

- Try `n_layer` in `[2, 4, 6]` and `n_embd` in `[64, 128, 256]`.
- Track runtime and validation loss.

## Exercise 5: Sampling Strategy

- Add support for `top_p` sampling.
- Compare outputs for:
  - high temperature + high top_p
  - low temperature + low top_p

## Review Questions

1. Why use multi-head attention instead of one large head?
2. Why are residual connections important in deep transformers?
3. Why tie embedding and output projection weights?
