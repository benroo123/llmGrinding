# Module 01: Foundations (Math, DL, and Classical ML)

## Outcomes

By the end of this module you should be able to:

- Explain gradient descent and backpropagation clearly
- Implement a neural network from scratch (NumPy)
- Train a small classifier in PyTorch with clean engineering style
- Explain why classical ML still matters for LLM engineers

## Concept Map

1. **Representation**
- Input features become vectors
- Learned weights transform vectors to useful latent spaces

2. **Objective**
- Define loss function (e.g., cross entropy)
- Minimize expected error over dataset

3. **Optimization**
- Compute gradients with chain rule
- Update parameters with SGD/Adam

4. **Generalization**
- Train vs validation behavior
- Bias-variance tradeoff
- Regularization and early stopping

## Why Classical ML Matters for LLM

- `kNN`: retrieval intuition for RAG and embedding search
- Logistic regression: linear separability and calibrated probabilities
- PCA: geometry and compression of embeddings
- Trees/SVM: alternative inductive biases and margin intuition

You are not trying to become a specialist in all classical models. You are building transferable intuition.

## Files

- `code/mlp_from_scratch.py`: backprop implemented manually with NumPy
- `code/train_mlp_torch.py`: cleaner training stack with PyTorch
- `exercises.md`: implementation and analysis tasks

## Run

```bash
python3 01_foundations/code/mlp_from_scratch.py
python3 01_foundations/code/train_mlp_torch.py --epochs 10
```

## What Good Looks Like

- Loss consistently decreases
- Validation accuracy improves and stabilizes
- You can explain every tensor shape and update step
