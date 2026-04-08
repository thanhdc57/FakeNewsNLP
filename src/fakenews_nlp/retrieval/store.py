from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ..common.text import clean_text
from ..common.utils import ensure_dir

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


BackendName = Literal["faiss", "bm25", "hybrid"]


@dataclass
class RetrieverPaths:
    index_dir: Path
    metadata_path: Path
    manifest_path: Path
    bm25_path: Path
    faiss_path: Path


@dataclass
class ChunkHit:
    chunk_id: str
    doc_id: str
    source_name: str
    source_type: str
    split: str
    url: str
    title: str
    label_text: str
    binary_label: object
    published_at: str
    chunk_index: int
    chunk_text: str
    score: float
    backend: str


def _get_retriever_paths(config: dict) -> RetrieverPaths:
    index_dir = ensure_dir(config["retrieval"]["index_dir"])
    return RetrieverPaths(
        index_dir=index_dir,
        metadata_path=index_dir / "metadata.parquet",
        manifest_path=index_dir / "manifest.json",
        bm25_path=index_dir / "bm25.pkl",
        faiss_path=index_dir / "faiss.index",
    )


def retriever_assets_ready(config: dict, backend: str | None = None) -> bool:
    paths = _get_retriever_paths(config)
    desired_backend = backend or config["retrieval"].get("default_backend", "hybrid")

    base_ready = paths.metadata_path.exists() and paths.manifest_path.exists()
    if not base_ready:
        return False
    if desired_backend == "bm25":
        return paths.bm25_path.exists()
    if desired_backend == "faiss":
        return paths.faiss_path.exists()
    return paths.bm25_path.exists() and paths.faiss_path.exists()


def _load_chunk_frame(config: dict, max_chunks: int | None = None) -> pd.DataFrame:
    chunk_path = Path(config["paths"]["rag_dir"]) / "chunks.jsonl"
    if not chunk_path.exists():
        raise FileNotFoundError(f"Chunk corpus not found at {chunk_path}. Run build-rag first.")

    frame = pd.read_json(chunk_path, lines=True).fillna("")
    configured_max = config["retrieval"].get("max_chunks")
    limit = max_chunks if max_chunks is not None else configured_max
    if limit:
        frame = frame.head(int(limit)).copy()
    return frame.reset_index(drop=True)


def _tokenize_for_bm25(text: str) -> list[str]:
    cleaned = clean_text(text, lowercase=True, remove_urls=False)
    return cleaned.split()


def _build_bm25(paths: RetrieverPaths, chunk_texts: list[str], config: dict) -> None:
    tokenized_corpus = [_tokenize_for_bm25(text) for text in chunk_texts]
    bm25 = BM25Okapi(
        tokenized_corpus,
        k1=float(config["retrieval"].get("bm25_k1", 1.5)),
        b=float(config["retrieval"].get("bm25_b", 0.75)),
    )
    with paths.bm25_path.open("wb") as handle:
        pickle.dump(bm25, handle)


def _build_faiss(paths: RetrieverPaths, chunk_texts: list[str], config: dict) -> tuple[int, str]:
    if faiss is None:
        raise ImportError(
            "faiss-cpu is not installed. Install requirements or use Docker to build the FAISS index."
        )

    model_name = config["models"]["retriever"].get("embedding_model_name") or config["models"]["retriever"]["tokenizer_name"]
    batch_size = int(config["retrieval"].get("embedding_batch_size", 64))
    normalize = bool(config["retrieval"].get("normalize_embeddings", True))
    metric_name = str(config["retrieval"].get("faiss_metric", "inner_product")).lower()

    model = SentenceTransformer(model_name)
    model.max_seq_length = int(config["models"]["retriever"].get("max_length", 256))

    index = None
    dimension = 0
    for start in tqdm(range(0, len(chunk_texts), batch_size), desc="Encoding chunks for FAISS"):
        batch_texts = chunk_texts[start : start + batch_size]
        batch_embeddings = model.encode(
            batch_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        batch_embeddings = np.asarray(batch_embeddings, dtype="float32")
        if index is None:
            dimension = int(batch_embeddings.shape[1])
            if metric_name == "l2":
                index = faiss.IndexFlatL2(dimension)
            else:
                metric_name = "inner_product"
                index = faiss.IndexFlatIP(dimension)
        index.add(batch_embeddings)

    if index is None:
        raise ValueError("No embeddings were generated for the FAISS index.")

    faiss.write_index(index, str(paths.faiss_path))
    return dimension, metric_name


def build_retriever_indices(
    config: dict,
    backend: str = "all",
    max_chunks: int | None = None,
) -> dict[str, object]:
    frame = _load_chunk_frame(config, max_chunks=max_chunks)
    if frame.empty:
        raise ValueError("No chunks available to build retriever indices.")

    paths = _get_retriever_paths(config)
    metadata_columns = [
        "chunk_id",
        "doc_id",
        "record_id",
        "source_name",
        "source_type",
        "split",
        "url",
        "title",
        "label_text",
        "binary_label",
        "published_at",
        "chunk_index",
        "chunk_text",
    ]
    metadata = frame[metadata_columns].copy().replace({np.nan: ""})
    metadata["binary_label"] = pd.to_numeric(metadata["binary_label"], errors="coerce")
    metadata.to_parquet(paths.metadata_path, index=False)
    chunk_texts = metadata["chunk_text"].astype(str).tolist()

    built_backends: list[str] = []
    dimension = None
    metric_name = None

    if backend in {"all", "bm25"}:
        _build_bm25(paths, chunk_texts, config)
        built_backends.append("bm25")

    if backend in {"all", "faiss"}:
        dimension, metric_name = _build_faiss(paths, chunk_texts, config)
        built_backends.append("faiss")

    manifest = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_chunks": int(len(metadata)),
        "built_backends": built_backends,
        "embedding_model_name": config["models"]["retriever"].get("embedding_model_name")
        or config["models"]["retriever"]["tokenizer_name"],
        "embedding_dimension": dimension,
        "faiss_metric": metric_name,
    }
    with paths.manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return {
        "index_dir": str(paths.index_dir),
        "metadata_path": str(paths.metadata_path),
        "manifest_path": str(paths.manifest_path),
        "num_chunks": int(len(metadata)),
        "built_backends": built_backends,
    }


class RetrieverStore:
    def __init__(self, config: dict) -> None:
        self.config = config
        self.paths = _get_retriever_paths(config)
        if not self.paths.metadata_path.exists():
            raise FileNotFoundError(
                f"Retriever metadata not found at {self.paths.metadata_path}. Run build-retriever first."
            )
        self.metadata = pd.read_parquet(self.paths.metadata_path).replace({np.nan: ""})
        self._bm25: BM25Okapi | None = None
        self._faiss_index = None
        self._embedding_model: SentenceTransformer | None = None

    @classmethod
    def from_config(cls, config: dict) -> "RetrieverStore":
        return cls(config)

    def _load_bm25(self) -> BM25Okapi:
        if self._bm25 is None:
            if not self.paths.bm25_path.exists():
                raise FileNotFoundError(
                    f"BM25 index not found at {self.paths.bm25_path}. Run build-retriever --backend bm25 or all."
                )
            with self.paths.bm25_path.open("rb") as handle:
                self._bm25 = pickle.load(handle)
        return self._bm25

    def _load_faiss_index(self):
        if self._faiss_index is None:
            if faiss is None:
                raise ImportError(
                    "faiss-cpu is not installed. Install requirements or use Docker to query the FAISS backend."
                )
            if not self.paths.faiss_path.exists():
                raise FileNotFoundError(
                    f"FAISS index not found at {self.paths.faiss_path}. Run build-retriever --backend faiss or all."
                )
            self._faiss_index = faiss.read_index(str(self.paths.faiss_path))
        return self._faiss_index

    def _load_embedding_model(self) -> SentenceTransformer:
        if self._embedding_model is None:
            model_name = self.config["models"]["retriever"].get("embedding_model_name") or self.config["models"]["retriever"]["tokenizer_name"]
            self._embedding_model = SentenceTransformer(model_name)
            self._embedding_model.max_seq_length = int(self.config["models"]["retriever"].get("max_length", 256))
        return self._embedding_model

    def _candidate_pool(self, top_k: int) -> int:
        multiplier = int(self.config["retrieval"].get("candidate_pool_multiplier", 5))
        return max(top_k, top_k * multiplier)

    def _row_to_hit(self, row: pd.Series, score: float, backend: str) -> ChunkHit:
        return ChunkHit(
            chunk_id=str(row["chunk_id"]),
            doc_id=str(row["doc_id"]),
            source_name=str(row["source_name"]),
            source_type=str(row["source_type"]),
            split=str(row.get("split", "")),
            url=str(row.get("url", "")),
            title=str(row.get("title", "")),
            label_text=str(row.get("label_text", "")),
            binary_label=row.get("binary_label", ""),
            published_at=str(row.get("published_at", "")),
            chunk_index=int(row.get("chunk_index", 0) or 0),
            chunk_text=str(row["chunk_text"]),
            score=float(score),
            backend=backend,
        )

    def _search_bm25_chunks(self, query: str, top_k: int) -> list[ChunkHit]:
        bm25 = self._load_bm25()
        tokenized_query = _tokenize_for_bm25(query)
        scores = np.asarray(bm25.get_scores(tokenized_query), dtype="float32")
        candidate_pool = min(self._candidate_pool(top_k), len(scores))
        top_indices = np.argsort(scores)[::-1][:candidate_pool]
        hits: list[ChunkHit] = []
        for idx in top_indices:
            row = self.metadata.iloc[int(idx)]
            hits.append(self._row_to_hit(row, float(scores[idx]), "bm25"))
        return hits

    def _search_faiss_chunks(self, query: str, top_k: int) -> list[ChunkHit]:
        index = self._load_faiss_index()
        model = self._load_embedding_model()
        normalize = bool(self.config["retrieval"].get("normalize_embeddings", True))
        candidate_pool = min(self._candidate_pool(top_k), len(self.metadata))

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        query_embedding = np.asarray(query_embedding, dtype="float32")
        scores, indices = index.search(query_embedding, candidate_pool)

        hits: list[ChunkHit] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0:
                continue
            row = self.metadata.iloc[int(idx)]
            hits.append(self._row_to_hit(row, float(score), "faiss"))
        return hits

    def _aggregate_document_hits(self, chunk_hits: list[ChunkHit], top_k: int) -> list[dict]:
        best_per_doc: dict[str, dict] = {}
        for rank, hit in enumerate(chunk_hits, start=1):
            current = best_per_doc.get(hit.doc_id)
            payload = {
                "doc_id": hit.doc_id,
                "chunk_id": hit.chunk_id,
                "title": hit.title,
                "source_name": hit.source_name,
                "source_type": hit.source_type,
                "split": hit.split,
                "url": hit.url,
                "label_text": hit.label_text,
                "binary_label": hit.binary_label,
                "published_at": hit.published_at,
                "score": hit.score,
                "backend": hit.backend,
                "best_chunk_index": hit.chunk_index,
                "best_chunk_text": hit.chunk_text,
                "first_hit_rank": rank,
            }
            if current is None or payload["score"] > current["score"]:
                best_per_doc[hit.doc_id] = payload

        ranked = sorted(best_per_doc.values(), key=lambda item: item["score"], reverse=True)
        for index, item in enumerate(ranked[:top_k], start=1):
            item["rank"] = index
        return ranked[:top_k]

    def _hybrid_retrieve(self, query: str, top_k: int) -> dict[str, object]:
        faiss_docs = self._aggregate_document_hits(self._search_faiss_chunks(query, top_k), self._candidate_pool(top_k))
        bm25_docs = self._aggregate_document_hits(self._search_bm25_chunks(query, top_k), self._candidate_pool(top_k))

        fused_scores: dict[str, float] = {}
        best_payload: dict[str, dict] = {}
        rrf_k = 60.0

        for backend_name, doc_hits in (("faiss", faiss_docs), ("bm25", bm25_docs)):
            for rank, hit in enumerate(doc_hits, start=1):
                doc_id = hit["doc_id"]
                fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
                payload = best_payload.get(doc_id)
                if payload is None or float(hit["score"]) > float(payload.get("score", float("-inf"))):
                    best_payload[doc_id] = dict(hit)
                best_payload[doc_id].setdefault("matched_by", [])
                if backend_name not in best_payload[doc_id]["matched_by"]:
                    best_payload[doc_id]["matched_by"].append(backend_name)
                best_payload[doc_id].setdefault("backend_scores", {})[backend_name] = float(hit["score"])

        results = []
        for doc_id, payload in best_payload.items():
            item = dict(payload)
            item["score"] = fused_scores[doc_id]
            item["backend"] = "hybrid"
            results.append(item)

        results.sort(key=lambda item: item["score"], reverse=True)
        for index, item in enumerate(results[:top_k], start=1):
            item["rank"] = index

        return {
            "backend": "hybrid",
            "top_k": top_k,
            "results": results[:top_k],
        }

    def retrieve(self, query: str, top_k: int = 5, backend: str | None = None) -> dict[str, object]:
        selected_backend = (backend or self.config["retrieval"].get("default_backend") or "hybrid").lower()
        if selected_backend == "bm25":
            results = self._aggregate_document_hits(self._search_bm25_chunks(query, top_k), top_k)
            return {"backend": "bm25", "top_k": top_k, "results": results}
        if selected_backend == "faiss":
            results = self._aggregate_document_hits(self._search_faiss_chunks(query, top_k), top_k)
            return {"backend": "faiss", "top_k": top_k, "results": results}
        if selected_backend == "hybrid":
            return self._hybrid_retrieve(query, top_k)
        raise ValueError(f"Unsupported backend: {selected_backend}")

    def warm_up(self, backends: list[str] | None = None) -> None:
        selected = backends or [self.config["retrieval"].get("default_backend", "hybrid")]
        expanded: set[str] = set()
        for backend in selected:
            if backend == "hybrid":
                expanded.update({"bm25", "faiss"})
            else:
                expanded.add(backend)

        if "bm25" in expanded:
            self._load_bm25()
        if "faiss" in expanded:
            self._load_faiss_index()
            self._load_embedding_model()
