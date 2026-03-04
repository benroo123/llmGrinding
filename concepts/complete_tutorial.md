# Complete LLM Tutorial (Concepts to Production Apps)

## 1. What Is an LLM?

A large language model is a neural network that learns probability distributions over token sequences.
Given previous tokens `x_1...x_t`, it predicts `P(x_{t+1} | x_1...x_t)`.

Core property: LLMs are **next-token predictors** trained at massive scale, then adapted for instruction following and product use.

## 2. Model Architecture

### 2.1 Transformer Decoder Block

For hidden states `H`:

1. `Q = H W_Q`, `K = H W_K`, `V = H W_V`
2. `A = softmax((QK^T)/sqrt(d_k) + mask)`
3. `O = A V`
4. Residual: `H = H + O`
5. Feed-forward: `H = H + FFN(LN(H))`

Stack many blocks, then project to vocabulary logits.

### 2.2 Why Attention Works

Attention gives dynamic, content-based mixing of context. This supports long-range dependency modeling better than fixed-window convolutions and classic RNN memory bottlenecks.

### 2.3 Positional Information

Without positional encoding/embeddings, token order information is ambiguous.

## 3. Training Objective and Optimization

### 3.1 Causal LM Loss

For sequence tokens `x_1...x_n`, minimize:

`L = -(1/(n-1)) * sum_{t=1}^{n-1} log P(x_{t+1} | x_1...x_t)`

Perplexity is `exp(L)`.

### 3.2 Optimization Details

- Optimizer: AdamW
- Stable choices: gradient clipping, warmup schedule, weight decay
- Common failure signals: loss spikes, divergence, NaNs, unstable validation

## 4. Data Pipeline (Most Critical in Practice)

### 4.1 Data Quality Dimensions

- Deduplication
- Language/domain balance
- Noise filtering
- Sensitive content handling
- Leakage prevention (benchmarks/test contamination)

### 4.2 Packing and Throughput

Efficient sequence packing reduces wasted tokens and increases hardware utilization.

## 5. Post-Training

### 5.1 SFT

Train on high-quality instruction-response examples to improve intent following.

### 5.2 Preference Optimization (DPO/RLHF Family)

Use pairwise preference labels (`chosen`, `rejected`) to shift behavior toward preferred outputs.

### 5.3 Safety Alignment

Evaluate and calibrate refusal behavior, harmful content handling, and policy consistency.

## 6. Inference

### 6.1 Decoding

- Greedy: stable, low diversity
- Temperature: randomness control
- Top-k/top-p: restrict candidate space for safer sampling

### 6.2 Latency Components

- TTFT (time-to-first-token)
- Tokens/sec (generation throughput)

### 6.3 Runtime Optimizations

- KV cache
- Quantization
- Better serving kernels
- Dynamic batching

## 7. Application Layer

### 7.1 RAG

1. Ingest and chunk docs
2. Build embeddings/index
3. Retrieve top-k evidence
4. Generate grounded answer with citations

### 7.2 Agentic Systems

- Planner decides tool calls
- Tool executor runs side effects
- Observer/retry loop handles failures
- Guardrails enforce policy and schema

## 8. Evaluation Strategy

### 8.1 Offline

- Task metrics (accuracy, F1, pass@k)
- Retrieval hit rate and precision@k
- Hallucination and factuality audits
- Safety test suites

### 8.2 Online

- User satisfaction and correction rate
- Latency SLOs
- Incident/failure logging

## 9. System Design Patterns

### 9.1 Reliable LLM Product Pattern

- Request validation
- Retrieval and grounding
- Controlled prompting
- Structured output parsing
- Confidence gating + fallback path
- Monitoring and replay-based debugging

### 9.2 Common Failure Modes

- Fluent hallucination
- Retrieval miss with confident answer
- Prompt injection in retrieved context
- Tool misuse due to weak planner constraints

## 10. Practical Learning Advice

1. Implement minimal versions first.
2. Add one production feature at a time.
3. Keep an experiment log for every change.
4. Evaluate on fixed benchmarks before claiming improvement.

## 11. Where Traditional ML Fits

Traditional ML is important because it teaches core statistical intuition:

- kNN: nearest-neighbor retrieval intuition for embeddings/RAG
- Logistic regression: linear decision boundaries and calibration
- SVM: margins and robustness intuition
- PCA: geometric compression and latent structure

You do not need deep specialization in each model. You do need conceptual fluency.

## 12. Suggested Personal Milestones

- Milestone A: train tiny GPT and explain every tensor shape
- Milestone B: run SFT + DPO on small model
- Milestone C: ship RAG API with citations and evaluation
- Milestone D: complete one capstone with report-quality documentation
