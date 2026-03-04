# Module 06 Exercises

## Exercise 1: Chunking Strategy

- Try chunk size/overlap combinations:
  - (300, 50)
  - (500, 80)
  - (800, 120)
- Compare retrieval hit rate and latency.

## Exercise 2: Reranking Layer

- Add reranking after retrieval (cross-encoder or heuristic scoring).
- Measure improvement in top-3 relevance.

## Exercise 3: Prompt Injection Guard

- Add filter rules in API that reject obvious injection patterns.
- Test with adversarial prompts.

## Exercise 4: Structured Output

- Make `/ask` return JSON with fields:
  - `final_answer`
  - `evidence`
  - `confidence`
- Enforce schema validation.

## Exercise 5: Observability

- Add request logging for:
  - query
  - top-k chunks
  - response time
- Export daily summary report.

## Review Questions

1. Why is retrieval quality often the biggest lever in RAG?
2. Why should answers always include citations in enterprise settings?
3. What failure modes appear when retrieval is wrong but generation is fluent?
