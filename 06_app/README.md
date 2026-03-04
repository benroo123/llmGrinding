# Module 06: LLM Application Layer

## Outcomes

You should be able to:

- Build a retrieval-augmented generation (RAG) pipeline
- Serve an app endpoint with retrieval and grounded responses
- Evaluate retrieval relevance and answer faithfulness basics
- Implement a simple tool-calling agent control loop

## App Architecture

1. **Ingestion**
- Load source docs
- Chunk and index embeddings

2. **Retrieval**
- Query vector search
- Return top-k evidence chunks

3. **Generation**
- Prompt model with retrieved context
- Return grounded answer with citations

4. **Evaluation + Monitoring**
- Retrieval hit rate
- Citation coverage
- Latency and error metrics

## Files

- `rag/build_index.py`: ingest and index documents
- `rag/retrieve.py`: query retrieval index
- `rag/app.py`: FastAPI service for QA
- `rag/eval.py`: retrieval/e2e evaluation harness
- `agent/tool_calling_agent.py`: simple planner + tool execution loop
- `exercises.md`: app hardening tasks

## Run

```bash
python3 06_app/rag/build_index.py --docs_dir ./docs --index_out ./artifacts/rag_index.pkl
python3 06_app/rag/retrieve.py --index_path ./artifacts/rag_index.pkl --query "what is attention"
uvicorn app:app --app-dir 06_app/rag --reload --port 8000
python3 06_app/rag/eval.py --index_path ./artifacts/rag_index.pkl
python3 06_app/agent/tool_calling_agent.py --question "What files are in docs directory?"
```

## Production Notes

- Retrieval quality is often the bottleneck, not generation.
- Add prompt-injection and sensitive data filters.
- Keep strict tracing: query, retrieved chunks, model response, citations, latency.
