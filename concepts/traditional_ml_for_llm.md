# Do You Need Traditional ML for LLMs?

Short answer: **yes, at a conceptual level**.

## Priority Order

1. Logistic regression
2. kNN
3. Decision trees / random forests
4. SVM
5. PCA / dimensionality reduction

## Why These Matter

- Logistic regression -> loss functions, optimization, calibration
- kNN -> nearest-neighbor search, embedding retrieval, RAG intuition
- Trees -> feature interactions and overfitting control intuition
- SVM -> margin concept, robustness framing
- PCA -> vector geometry and information compression

## Minimal Competency Checklist

You are ready for advanced LLM engineering if you can:

- Explain train/validation/test split and leakage
- Explain bias/variance tradeoff
- Describe precision/recall/F1 and when each matters
- Explain why nearest-neighbor retrieval can outperform parametric memory for fresh facts
- Read model performance tables critically

## What You Can Skip Initially

- Deep proofs of SVM dual optimization
- Ensemble theory details beyond intuition
- Exhaustive classical model zoo

## Recommended Practical Drill

1. Train logistic regression and kNN on one dataset.
2. Compare with MLP baseline.
3. Write explicit parallels to RAG retrieval and LLM evaluation.

This gives maximum transfer with minimum detour.
