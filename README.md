# LLM Mastery Workspace (Architecture -> App)

This repository is your full-stack LLM learning system. It is structured as a practical engineering curriculum:

- Understand core concepts deeply
- Implement minimal versions from scratch
- Upgrade to production patterns
- Validate with exercises and tests
- Build capstone projects

## Learning Path

1. `01_foundations`: math + neural network fundamentals + classical ML relevance
2. `02_transformer`: tokenizer, attention, transformer internals, tiny GPT
3. `03_pretraining`: data pipeline, causal LM training, perplexity evaluation
4. `04_post_training`: SFT, LoRA, DPO-style preference tuning basics
5. `05_inference`: decoding, KV cache intuition, quantization, benchmarking
6. `06_app`: RAG system + tool-calling agent + service layer
7. `projects`: capstones and production checklists

## Why This Structure

Each module contains:

- `README.md`: concepts + architecture
- `code/`: runnable scripts with type hints, configs, logging
- `exercises.md`: deliberate practice and implementation tasks

This pattern mirrors real industry learning: theory, implementation, evaluation.

## Quick Start

```bash
./setup.sh
```

Run module demos:

```bash
python3 01_foundations/code/mlp_from_scratch.py
python3 02_transformer/code/train_tiny_gpt.py --max_steps 200
python3 03_pretraining/code/train_causal_lm.py --max_steps 200
python3 05_inference/code/benchmark_inference.py
python3 06_app/rag/build_index.py --docs_dir ./docs --index_out ./artifacts/rag_index.pkl
```

## Suggested Study Rhythm

- Week 1: module 01 + exercises
- Week 2: module 02 + tiny GPT training
- Week 3: module 03 + perplexity analysis
- Week 4: modules 04/05 + adapter tuning + decoding
- Week 5: module 06 + capstone apps

Use [`30_day_plan.md`](./30_day_plan.md) for daily tasks.

## Classical ML Question (Important)

Yes, classical ML is important for LLM understanding. You do **not** need mastery first, but these topics strongly accelerate progress:

- Linear/logistic regression (loss and optimization intuition)
- kNN (directly relevant to embeddings and retrieval)
- SVM/trees (bias-variance and generalization intuition)
- PCA (representation geometry)
- Metric design (precision/recall/F1 calibration)

## Engineering Practices Used Here

- Reproducible seeds
- Typed configs via `dataclasses`
- Explicit logging
- CLI arguments for experiments
- Separation of data/model/train logic
- Minimal but extensible design

## Next Step

Start with [`01_foundations/README.md`](./01_foundations/README.md), then follow modules in numeric order.
