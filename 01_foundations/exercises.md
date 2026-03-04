# Module 01 Exercises

## Exercise 1: Gradient Sanity Check

- In `mlp_from_scratch.py`, add numerical gradient checking for `w1[0,0]`.
- Compare analytical and numerical gradients.
- Target: relative error < `1e-3`.

## Exercise 2: Regularization

- Add L2 penalty in both NumPy and PyTorch implementations.
- Observe validation change for `lambda` in `[1e-5, 1e-4, 1e-3]`.

## Exercise 3: Classical Model Baseline

- Train logistic regression (`sklearn.linear_model.LogisticRegression`) on same dataset.
- Compare:
  - train/val accuracy
  - training time
  - calibration quality

## Exercise 4: kNN and Embedding Intuition

- Train `KNeighborsClassifier` with different `k` values.
- Write 5 bullet points connecting behavior to vector retrieval in RAG.

## Exercise 5: Overfitting Drill

- Reduce dataset size to 500 samples.
- Increase hidden size to 512.
- Plot train/val curves and explain overfitting signal.

## Review Questions

1. Why does cross-entropy pair naturally with softmax?
2. Why does feature normalization help optimization?
3. In what way is kNN conceptually similar to embedding retrieval?
4. What is the difference between memorization and generalization?
