# Capstone 2: RAG Assistant (Application Track)

## Objective

Ship a production-style RAG service with retrieval evaluation, citations, and monitoring hooks.

## Deliverables

- Ingestion/index pipeline
- Retrieval endpoint + QA endpoint
- Retrieval hit-rate evaluation report
- Failure taxonomy and mitigation plan

## Required Steps

1. Create source document set (at least 50 pages equivalent).
2. Build chunking/index pipeline with versioning.
3. Implement retrieval and citation output.
4. Add API endpoint and error handling.
5. Build evaluation set (minimum 100 queries).
6. Report metrics and top failure categories.

## Evaluation Rubric

- Grounding quality: answers match retrieved evidence
- Reliability: predictable responses and graceful failures
- Observability: logs for query/retrieval/latency
- Safety: prompt injection and sensitive content checks

## Stretch Goals

- Hybrid retrieval (BM25 + dense)
- Reranking with cross-encoder
- Feedback loop for online hard negatives
