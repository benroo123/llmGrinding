"""FastAPI RAG service.

This uses extractive grounding (no external LLM dependency) so it runs locally.
You can later replace `compose_answer` with a model call.
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from .retrieve import retrieve
except ImportError:
    from retrieve import retrieve


INDEX_PATH = os.environ.get("RAG_INDEX_PATH", "./artifacts/rag_index.pkl")

app = FastAPI(title="RAG QA Service", version="1.0.0")


class AskRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=4, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]]


def compose_answer(query: str, contexts: list[str]) -> str:
    if not contexts:
        return "I do not have enough indexed context to answer that yet."

    # For tutorial simplicity, we produce grounded extractive synthesis.
    merged = " ".join(contexts[:3])
    return (
        f"Question: {query}\n"
        "Grounded answer (extractive): "
        f"{merged[:900]}"
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if not os.path.exists(INDEX_PATH):
        raise HTTPException(status_code=400, detail=f"Index not found: {INDEX_PATH}")

    hits = retrieve(INDEX_PATH, req.query, top_k=req.top_k)
    contexts = [h.text for h in hits]

    answer = compose_answer(req.query, contexts)
    citations = [
        {
            "source": h.source,
            "chunk_id": h.chunk_id,
            "score": h.score,
        }
        for h in hits
    ]
    return AskResponse(answer=answer, citations=citations)
