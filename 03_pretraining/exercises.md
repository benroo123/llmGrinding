# Module 03 Exercises

## Exercise 1: Data Quality Filter

- Extend `clean_text` to remove URLs and repeated punctuation.
- Re-train and compare validation perplexity.

## Exercise 2: Sequence Packing Efficiency

- Add logging for token utilization (`used_tokens / total_tokens`).
- Try block sizes `[64, 128, 256]` and compare utilization.

## Exercise 3: Learning Rate Schedule

- Add warmup + cosine decay to `train_causal_lm.py`.
- Compare convergence with constant LR.

## Exercise 4: Checkpoint Resume

- Add `--resume_from` argument.
- Restore optimizer state and continue training.

## Exercise 5: Domain Shift

- Evaluate perplexity on text from a different domain (e.g., finance).
- Explain why perplexity typically worsens under domain shift.

## Review Questions

1. Why is deduplication important in pretraining corpora?
2. Why is perplexity useful but insufficient for product-level evaluation?
3. What training signals indicate instability?
