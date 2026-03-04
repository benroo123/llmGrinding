# Capstone 1: MiniGPT (Architecture Track)

## Objective

Build, train, evaluate, and analyze a tiny GPT model end-to-end with clean experiment tracking.

## Deliverables

- Training script with config and seed control
- Validation perplexity report across at least 3 hyperparameter settings
- Generation quality examples (good and failure cases)
- One-page postmortem: what improved quality most

## Required Steps

1. Implement baseline model and verify overfit on tiny corpus.
2. Train on larger corpus with train/val split.
3. Add regularization and gradient clipping.
4. Sweep `n_layer`, `n_embd`, and learning rate.
5. Evaluate perplexity and generation coherence.
6. Document best checkpoint and why.

## Evaluation Rubric

- Correctness: model trains and loss decreases
- Rigor: controlled comparisons and logs
- Insight: can explain tradeoffs clearly
- Engineering quality: modular code and reproducibility

## Stretch Goals

- Add mixed precision
- Add KV cache in generation
- Add token-level error analysis
