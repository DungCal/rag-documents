import time

from pinecone import Pinecone, ServerlessSpec
from pinecone.errors import PineconeError

from . import config
from .logging_config import logger
from .sparse import LongTextSpladeEncoder

UPSERT_BATCH_SIZE = 100
UPSERT_MAX_RETRIES = 5


def _slugify(text: str) -> str:
    import re

    t = re.sub(r"[^A-Za-z0-9/._-]+", "_", text).strip("_")
    return t or "chunk"


def _chunk_full_text(chunk: dict) -> str:
    """Return full heading-prefixed text for both dense and sparse indexing."""
    full = (chunk.get("full_text") or "").strip()
    if full:
        return full
    parts = [p for p in (chunk.get("heading"), chunk.get("content")) if p]
    return "\n\n".join(parts).strip()


def _clean_metadata(metadata: dict) -> dict:
    """Pinecone rejects None/null metadata values; drop them and stringify non-list scalars."""
    cleaned = {}
    for k, v in metadata.items():
        if v is None:
            continue
        if isinstance(v, list):
            cleaned[k] = [str(x) for x in v]
        else:
            cleaned[k] = v
    return cleaned


def _build_chunk_metadata(chunk: dict, full_text: str) -> dict:
    return _clean_metadata(
        {
            "chunk_file": chunk.get("chunk_file"),
            "chunk_type": chunk.get("chunk_type"),
            "chapter_code": chunk.get("chapter_code"),
            "chapter_title": chunk.get("chapter_title"),
            "chapter": chunk.get("chapter"),
            "section_number": chunk.get("section_number"),
            "section_title": chunk.get("section_title"),
            "hierarchy": chunk.get("hierarchy"),
            "heading_level": chunk.get("heading_level"),
            "heading": chunk.get("heading"),
            "parent_heading": chunk.get("parent_heading"),
            "parent_chunk_file": chunk.get("parent_chunk_file"),
            "content": chunk.get("content"),
            "full_text": full_text,
            "manual_pages": chunk.get("manual_pages"),
            "pdf_pages": chunk.get("pdf_pages"),
            "page_numbers": chunk.get("page_numbers"),
            "sources": chunk.get("sources"),
            "has_table": bool(chunk.get("has_table", False)),
            "table_schema_types": chunk.get("table_schema_types") or None,
            "table_sidecars": chunk.get("table_sidecars") or None,
            "table_titles": chunk.get("table_titles") or None,
        }
    )


def _upsert_with_retry(idx, vectors: list[dict], namespace: str) -> dict:
    """Upsert one batch with exponential backoff on transient Pinecone errors."""
    last_exc: Exception | None = None
    for attempt in range(UPSERT_MAX_RETRIES):
        try:
            return idx.upsert(vectors=vectors, namespace=namespace)
        except PineconeError as e:
            last_exc = e
            status = getattr(e, "status", None) or getattr(e, "status_code", None)
            if isinstance(status, int) and 400 <= status < 500 and status != 429:
                raise
            if attempt < UPSERT_MAX_RETRIES - 1:
                delay = 2.0 * (2**attempt) + (time.perf_counter() % 1.0)
                logger.warning(
                    "Upsert failed (%s), retry %d/%d in %.1fs",
                    str(e)[:120], attempt + 1, UPSERT_MAX_RETRIES, delay,
                )
                time.sleep(delay)
    raise last_exc


def _upsert_in_batches(idx, vectors: list[dict], namespace: str) -> dict:
    """Upsert vectors in batches to stay under request-size limits."""
    total_resp = {"upserted_count": 0}
    total = len(vectors)
    for start in range(0, total, UPSERT_BATCH_SIZE):
        batch = vectors[start : start + UPSERT_BATCH_SIZE]
        resp = _upsert_with_retry(idx, batch, namespace)
        total_resp["upserted_count"] += resp.get("upserted_count", 0)
        logger.info(
            "Upserted batch %d-%d/%d (upserted_count=%s)",
            start + 1, start + len(batch), total, resp.get("upserted_count"),
        )
    return total_resp


def _clear_index_namespace(idx, name: str, namespace: str) -> int:
    """Delete all vectors in a namespace if any exist (avoids 404 on empty serverless namespaces)."""
    stats = idx.describe_index_stats()
    ns_map = stats.get("namespaces") or {}
    # Default namespace is reported under "__default__" or "" depending on SDK/API version.
    ns_keys = [namespace] if namespace else ["", "__default__"]
    existing_count = 0
    for k in ns_keys:
        if k in ns_map:
            info = ns_map[k]
            existing_count += info.get("vector_count", 0) if isinstance(info, dict) else getattr(info, "vector_count", 0)

    if existing_count == 0:
        logger.info("Namespace %r in index '%s' is already empty; skipping delete", namespace, name)
        return 0

    logger.info("Clearing %d existing vectors from index '%s' (namespace=%r)", existing_count, name, namespace)
    idx.delete(delete_all=True, namespace=namespace)
    return existing_count


class PineconeIndexer:
    """Create/use a Pinecone dotproduct index and upsert hybrid (dense + SPLADE) chunk vectors."""

    def __init__(
        self,
        api_key: str | None = None,
        splade: LongTextSpladeEncoder | None = None,
        pc: Pinecone | None = None,
    ):
        self.api_key = api_key or config.PINECONE_API_KEY
        self.pc = pc if pc is not None else Pinecone(api_key=self.api_key)
        self.splade = splade if splade is not None else LongTextSpladeEncoder()

    def ensure_index(self, index_name: str | None = None) -> str:
        name = index_name or config.PINECONE_INDEX_NAME
        if name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=name,
                dimension=config.EMBEDDING_DIM,
                metric=config.METRIC,
                spec=ServerlessSpec(
                    cloud="aws",
                    region=config.PINECONE_ENVIRONMENT or "us-east-1",
                ),
                vector_type="dense",
            )
            return name

        desc = self.pc.describe_index(name)
        metric = desc.get("metric") if isinstance(desc, dict) else getattr(desc, "metric", None)
        if metric and metric != "dotproduct":
            raise ValueError(
                f"Pinecone index {name!r} uses metric={metric!r}, but hybrid dense+sparse "
                f"search requires metric='dotproduct'. Point PINECONE_INDEX_NAME (or --index-name) "
                f"to a 'dotproduct' index."
            )
        return name

    def clear_namespace(self, namespace: str = "", index_name: str | None = None) -> int:
        name = self.ensure_index(index_name)
        idx = self.pc.Index(name)
        return _clear_index_namespace(idx, name, namespace)

    def upsert_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        namespace: str = "",
        index_name: str | None = None,
    ) -> dict:
        name = self.ensure_index(index_name)
        idx = self.pc.Index(name)
        logger.info("Upserting %d hybrid chunks into index '%s' (namespace=%r)", len(chunks), name, namespace)

        vectors = []
        total = len(chunks)
        sparse_dims: list[int] = []
        window_counts: list[int] = []

        for i, (chunk, emb) in enumerate(zip(chunks, embeddings), 1):
            start = time.perf_counter()
            full_text = _chunk_full_text(chunk)
            sparse = self.splade.encode_document(full_text)
            windows = self.splade.last_window_count
            elapsed = time.perf_counter() - start

            cid = _slugify(chunk["chunk_file"])
            vec: dict = {
                "id": cid,
                "values": emb,
                "metadata": _build_chunk_metadata(chunk, full_text),
            }
            if sparse.get("indices"):
                vec["sparse_values"] = sparse
            else:
                logger.warning("Chunk %s produced empty sparse vector; upserting dense-only", cid)

            vectors.append(vec)
            sparse_dims.append(len(sparse.get("indices", [])))
            window_counts.append(windows)
            logger.info(
                "Encoded chunk %d/%d: id=%s, sparse_dim=%d, windows=%d, took=%.3fs",
                i,
                total,
                cid,
                len(sparse.get("indices", [])),
                windows,
                elapsed,
            )

        if sparse_dims:
            multi_win = sum(1 for w in window_counts if w > 1)
            logger.info(
                "SPLADE summary: chunks=%d, avg_sparse_dim=%.1f, max_windows=%d, multi_window_chunks=%d",
                total,
                sum(sparse_dims) / len(sparse_dims),
                max(window_counts),
                multi_win,
            )

        start = time.perf_counter()
        resp = _upsert_in_batches(idx, vectors, namespace)
        elapsed = time.perf_counter() - start
        logger.info("Pinecone upsert response: %s (took=%.3fs)", resp, elapsed)
        return resp


class DenseIndexer:
    """Create/use a dense-only Pinecone index and upsert chunk vectors without sparse values."""

    def __init__(self, api_key: str | None = None, pc: Pinecone | None = None):
        self.api_key = api_key or config.PINECONE_API_KEY
        self.pc = pc if pc is not None else Pinecone(api_key=self.api_key)

    def ensure_index(self, index_name: str | None = None) -> str:
        name = index_name or config.PINECONE_DENSE_INDEX_NAME
        if name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=name,
                dimension=config.EMBEDDING_DIM,
                metric=config.METRIC,
                spec=ServerlessSpec(
                    cloud="aws",
                    region=config.PINECONE_ENVIRONMENT or "us-east-1",
                ),
                vector_type="dense",
            )
        return name

    def clear_namespace(self, namespace: str = "", index_name: str | None = None) -> int:
        name = self.ensure_index(index_name)
        idx = self.pc.Index(name)
        return _clear_index_namespace(idx, name, namespace)

    def upsert_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        namespace: str = "",
        index_name: str | None = None,
    ) -> dict:
        name = self.ensure_index(index_name)
        idx = self.pc.Index(name)
        logger.info("Upserting %d chunks into dense index '%s' (namespace=%r)", len(chunks), name, namespace)

        vectors = []
        total = len(chunks)
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings), 1):
            cid = _slugify(chunk["chunk_file"])
            full_text = _chunk_full_text(chunk)
            vectors.append(
                {
                    "id": cid,
                    "values": emb,
                    "metadata": _build_chunk_metadata(chunk, full_text),
                }
            )
            logger.info(
                "Prepared chunk %d/%d: id=%s (dense-only)",
                i,
                total,
                cid,
            )

        start = time.perf_counter()
        resp = _upsert_in_batches(idx, vectors, namespace)
        elapsed = time.perf_counter() - start
        logger.info("Pinecone upsert response: %s (took=%.3fs)", resp, elapsed)
        return resp
