# Attention Basics

Self-attention allows each token to aggregate information from other tokens in the sequence.
The model computes query, key, and value vectors and uses scaled dot-product similarity.
A causal mask ensures decoder-only models cannot attend to future tokens.
