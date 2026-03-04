# Module 02: Transformer Architecture

## Outcomes

You should be able to:

- Explain self-attention mathematically and operationally
- Distinguish encoder-only, decoder-only, and encoder-decoder
- Implement a decoder-only transformer block
- Train a tiny GPT model and generate text

## Core Concepts

1. **Tokenization**
- Convert raw text to token IDs
- Tradeoff: vocab size vs sequence length

2. **Embeddings + Position**
- Token embeddings represent lexical identity
- Positional embeddings encode order (critical for language)

3. **Causal Self-Attention**
- Query-Key dot product -> attention scores
- Causal mask prevents access to future tokens
- Weighted sum of values forms context-aware representations

4. **Block Structure**
- LayerNorm -> Attention -> Residual
- LayerNorm -> FFN -> Residual

5. **Decoder-Only Objective**
- Predict next token given previous tokens

## Files

- `code/tokenizer_demo.py`: simple tokenizer and inspection utilities
- `code/mini_gpt.py`: model definition (attention + transformer blocks)
- `code/train_tiny_gpt.py`: toy training loop and generation
- `exercises.md`: architecture-focused exercises

## Run

```bash
python3 02_transformer/code/tokenizer_demo.py
python3 02_transformer/code/train_tiny_gpt.py --max_steps 500 --device cpu
```

## Architecture Checkpoints

- Can you explain tensor shapes for `Q, K, V`?
- Can you describe why masking is needed?
- Can you identify where residual connections help optimization?
