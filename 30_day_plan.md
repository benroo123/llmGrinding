# 30-Day LLM Learning Plan (Concept -> Code -> App)

## Week 1: Foundations

### Day 1
- Read `01_foundations/README.md`
- Run both foundation scripts
- Write short notes on loss/gradients/backprop

### Day 2
- Trace all tensor shapes in NumPy MLP
- Add gradient checking for one parameter

### Day 3
- Implement logistic regression and compare with MLP
- Record metrics and speed

### Day 4
- Implement kNN baseline
- Write notes connecting kNN to vector retrieval

### Day 5
- Overfitting experiment (small data, large model)
- Plot train/val behavior

### Day 6
- Review and summarize 10 key concepts

### Day 7
- Weekly checkpoint and mini report

## Week 2: Transformer

### Day 8
- Read `02_transformer/README.md`
- Run tokenizer and tiny GPT training

### Day 9
- Manually derive attention score shape math

### Day 10
- Remove causal mask experiment

### Day 11
- Positional embedding ablation

### Day 12
- Hyperparameter sweep (`n_layer`, `n_embd`)

### Day 13
- Add top-p sampling

### Day 14
- Weekly checkpoint report with results table

## Week 3: Pretraining

### Day 15
- Read `03_pretraining/README.md`
- Run dataset pipeline and inspect stats

### Day 16
- Train tiny causal LM 500-1000 steps

### Day 17
- Run perplexity evaluation on in-domain text

### Day 18
- Evaluate on out-of-domain text (domain shift)

### Day 19
- Add learning-rate schedule and compare

### Day 20
- Implement resume-from-checkpoint

### Day 21
- Weekly checkpoint with perplexity trends

## Week 4: Post-Training + Inference + App

### Day 22
- Read `04_post_training/README.md`
- Run SFT LoRA on tiny data

### Day 23
- Run DPO script and inspect loss trends

### Day 24
- Read `05_inference/README.md`
- Benchmark decoding settings

### Day 25
- Add KV cache extension task

### Day 26
- Read `06_app/README.md`
- Build index and test retrieval

### Day 27
- Run API and test grounded responses

### Day 28
- Run retrieval eval and identify top failures

### Day 29
- Start capstone: choose MiniGPT or RAG first

### Day 30
- Final write-up: architecture understanding + app demo + next roadmap

## Daily Output Format

For each day, log:
- What I implemented
- What metric improved/regressed
- What confused me
- Next experiment
