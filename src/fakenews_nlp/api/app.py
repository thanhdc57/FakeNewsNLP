from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..common.utils import load_config
from ..retrieval.store import RetrieverStore, build_retriever_indices, retriever_assets_ready


class RetrieveRequest(BaseModel):
    query: str = Field(..., min_length=3, description="User query, claim, or article text")
    top_k: int = Field(5, ge=1, le=20)
    backend: Literal["faiss", "bm25", "hybrid"] | None = None


class RetrieveResponse(BaseModel):
    backend: str
    top_k: int
    results: list[dict]


@lru_cache(maxsize=1)
def get_config() -> dict:
    config_path = os.getenv("FAKENEWS_CONFIG", "configs/pipeline.yaml")
    return load_config(config_path)


@lru_cache(maxsize=1)
def get_store() -> RetrieverStore:
    config = get_config()
    auto_build = os.getenv("FAKENEWS_AUTO_BUILD_INDEX", "false").lower() == "true"
    if auto_build and not retriever_assets_ready(config):
        build_retriever_indices(config, backend="all")
    return RetrieverStore.from_config(config)


config = get_config()
app = FastAPI(
    title="FakeNewsNLP Retriever API",
    version="0.1.0",
    description="Top-k retrieval service for FakeNewsNLP using BM25, FAISS, or hybrid search.",
)


@app.on_event("startup")
def startup_event() -> None:
    preload = os.getenv("FAKENEWS_PRELOAD_RETRIEVER", "false").lower() == "true"
    if preload:
        store = get_store()
        store.warm_up(["bm25", "faiss"])


@app.get("/")
def root() -> dict:
    retrieval_config = config.get("retrieval", {})
    return {
        "service": "FakeNewsNLP Retriever API",
        "default_backend": retrieval_config.get("default_backend", "hybrid"),
        "docs": "/docs",
    }


@app.get("/health")
def health() -> dict:
    ready = retriever_assets_ready(config)
    return {
        "status": "ok",
        "retriever_assets_ready": ready,
        "default_backend": config.get("retrieval", {}).get("default_backend", "hybrid"),
    }


@app.get("/backends")
def backends() -> dict:
    return {
        "supported_backends": ["bm25", "faiss", "hybrid"],
        "default_backend": config.get("retrieval", {}).get("default_backend", "hybrid"),
    }


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(payload: RetrieveRequest) -> dict:
    try:
        store = get_store()
        return store.retrieve(payload.query, top_k=payload.top_k, backend=payload.backend)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc)) from exc
