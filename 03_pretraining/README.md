# Module 03: Pretraining Pipeline

## Outcomes

You should be able to:

- Describe causal language modeling objective precisely
- Build a text pipeline: clean -> deduplicate -> tokenize -> pack
- Train a small causal LM with checkpointing and validation
- Evaluate with perplexity and interpret the result correctly

## Pretraining Stack

1. **Data**
- Collect text corpora
- Normalize and deduplicate
- Filter low-quality content

2. **Tokenization and Packing**
- Convert text to token IDs
- Pack contiguous sequences to maximize token utilization

3. **Training Loop**
- Forward pass with shifted targets
- Backprop + optimizer + learning rate schedule
- Log throughput, loss, and validation perplexity

4. **Evaluation**
- Perplexity (`exp(loss)`) as intrinsic metric
- Domain-specific held-out sets for meaningful comparisons

## Files

- `code/dataset_pipeline.py`: cleaning, deduplication, packing
- `code/tiny_causal_lm.py`: standalone model architecture
- `code/train_causal_lm.py`: pretraining loop with checkpointing
- `code/eval_perplexity.py`: perplexity evaluation script
- `exercises.md`: practical experiments

## Run

```bash
python3 03_pretraining/code/dataset_pipeline.py
python3 03_pretraining/code/train_causal_lm.py --max_steps 1000 --save_dir ./checkpoints/pretrain
python3 03_pretraining/code/eval_perplexity.py --checkpoint ./checkpoints/pretrain/model.pt
```

## Production Notes

- Perplexity alone is not enough for product quality.
- Data quality dominates model quality.
- Stability depends on optimizer, schedule, and batch construction.
