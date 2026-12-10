from __future__ import annotations

from pinecone import Pinecone

from . import config
from .embedder import BGE_M3_Embedder
from .reranker import BGEReranker
from .sparse import LongTextSpladeEncoder


def scale_hybrid(
    dense: list[float],
    sparse: dict | None,
    alpha: float,
) -> tuple[list[float], dict | None]:
    """Apply convex weighting ``alpha * dense + (1 - alpha) * sparse`` for Pinecone dotproduct.

    Both ``dense`` and ``sparse`` are expected to be L2-normalized so that
    ``dot(dense_q, dense_d)`` and ``dot(sparse_q, sparse_d)`` share the ``[0, 1]`` scale.
    """
    alpha = max(0.0, min(1.0, float(alpha)))
    scaled_dense = [v * alpha for v in dense]

    if alpha >= 1.0 or not sparse or not sparse.get("indices"):
        return scaled_dense, None

    sparse_weight = 1.0 - alpha
    scaled_sparse = {
        "indices": list(sparse["indices"]),
        "values": [v * sparse_weight for v in sparse["values"]],
    }
    return scaled_dense, scaled_sparse


def merge_by_parent(results: list[dict], top_k: int = 10) -> list[dict]:
    """
    Group level-3/level-4 chunks by parent_chunk_file and merge their content
    into a single result block (per the hierarchical retrieval strategy).
    Level-2/special chunks pass through untouched.
    """
    groups: dict[str, dict] = {}
    singles: list[dict] = []

    for r in results:
        md = r["metadata"]
        parent_file = md.get("parent_chunk_file")
        if parent_file:
            g = groups.setdefault(
                parent_file,
                {
                    "id": parent_file,
                    "scores": [],
                    "retrieval_scores": [],
                    "rerank_scores": [],
                    "content_parts": [],
                    "page_numbers": set(),
                    "manual_pages": set(),
                    "pdf_pages": set(),
                    "sources": set(),
                    "parent_heading": md.get("parent_heading"),
                    "chapter_code": md.get("chapter_code"),
                    "chapter_title": md.get("chapter_title"),
                    "chapter": md.get("chapter"),
                    "section_number": md.get("section_number"),
                    "section_title": md.get("section_title"),
                    "hierarchy": md.get("hierarchy"),
                    "chunk_type": md.get("chunk_type"),
                    "heading_level": md.get("heading_level"),
                    "has_table": False,
                    "table_schema_types": [],
                    "table_sidecars": [],
                    "table_titles": [],
                },
            )
            g["scores"].append(r["score"])
            if "retrieval_score" in r:
                g["retrieval_scores"].append(r["retrieval_score"])
            if "rerank_score" in r:
                g["rerank_scores"].append(r["rerank_score"])
            g["content_parts"].append(md.get("content", ""))
            g["page_numbers"].update(md.get("page_numbers") or [])
            g["manual_pages"].update(md.get("manual_pages") or [])
            g["pdf_pages"].update(md.get("pdf_pages") or [])
            g["sources"].update(md.get("sources") or [])
            if md.get("has_table"):
                g["has_table"] = True
            for tkey in ("table_schema_types", "table_sidecars", "table_titles"):
                for val in md.get(tkey) or []:
                    if val and val not in g[tkey]:
                        g[tkey].append(val)
        else:
            singles.append(r)

    merged = []
    for g in groups.values():
        merged_md = {
            "chunk_type": g["chunk_type"],
            "heading_level": g["heading_level"],
            "heading": g["parent_heading"],
            "parent_heading": g["parent_heading"],
            "parent_chunk_file": g["id"],
            "content": "\n\n".join(g["content_parts"]),
            "page_numbers": sorted(g["page_numbers"]),
            "manual_pages": sorted(g["manual_pages"]),
            "pdf_pages": sorted(g["pdf_pages"]),
            "sources": sorted(g["sources"]),
            "has_table": g["has_table"],
        }
        for tkey in ("table_schema_types", "table_sidecars", "table_titles"):
            if g[tkey]:
                merged_md[tkey] = g[tkey]
        for key in ("chapter_code", "chapter_title", "chapter", "section_number", "section_title", "hierarchy"):
            if g.get(key) is not None:
                merged_md[key] = g[key]
        entry: dict = {
            "id": g["id"],
            "score": max(g["scores"]),
            "merged": True,
            "num_merged": len(g["content_parts"]),
            "metadata": merged_md,
        }
        if g["retrieval_scores"]:
            entry["retrieval_score"] = max(g["retrieval_scores"])
        if g["rerank_scores"]:
            entry["rerank_score"] = max(g["rerank_scores"])
        merged.append(entry)

    merged.extend(singles)
    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k]


class HybridSearcher:
    """Balanced hybrid (BGE-M3 dense + sliding-window SPLADE sparse) search with optional reranking."""

    def __init__(
        self,
        embedder: BGE_M3_Embedder | None = None,
        api_key: str | None = None,
        index_name: str | None = None,
        alpha: float | None = None,
        splade: LongTextSpladeEncoder | None = None,
        reranker: BGEReranker | None = None,
        use_rerank: bool | None = None,
        pc: Pinecone | None = None,
    ):
        self.embedder = embedder or BGE_M3_Embedder()
        self.api_key = api_key or config.PINECONE_API_KEY
        self.index_name = index_name or config.PINECONE_INDEX_NAME
        self.alpha = config.HYBRID_ALPHA if alpha is None else float(alpha)
        self.use_rerank = config.RERANKER_ENABLED if use_rerank is None else bool(use_rerank)
        self.pc = pc if pc is not None else Pinecone(api_key=self.api_key)
        self.splade = splade if splade is not None else LongTextSpladeEncoder()
        self.reranker = reranker
        self.idx = self.pc.Index(self.index_name)

    def _get_reranker(self) -> BGEReranker:
        if self.reranker is None:
            self.reranker = BGEReranker(api_key=self.api_key, pc=self.pc)
        return self.reranker

    def search(
        self,
        query: str,
        top_k: int = 10,
        namespace: str = "",
        alpha: float | None = None,
        rerank: bool | None = None,
        fetch_k: int | None = None,
        metadata_filter: dict | None = None,
    ) -> list[dict]:
        eff_alpha = self.alpha if alpha is None else float(alpha)
        eff_rerank = self.use_rerank if rerank is None else bool(rerank)
        candidate_k = (
            (fetch_k or max(top_k * 4, config.RERANK_CANDIDATES))
            if eff_rerank
            else top_k
        )

        dense = (
            self.embedder.embed(query)
            if eff_alpha > 0.0
            else [0.0] * config.EMBEDDING_DIM
        )
        sparse = self.splade.encode_query(query) if eff_alpha < 1.0 else None
        scaled_dense, scaled_sparse = scale_hybrid(dense, sparse, eff_alpha)

        query_kwargs: dict = {
            "vector": scaled_dense,
            "top_k": candidate_k,
            "namespace": namespace,
            "include_metadata": True,
        }
        if scaled_sparse is not None:
            query_kwargs["sparse_vector"] = scaled_sparse
        if metadata_filter:
            query_kwargs["filter"] = metadata_filter

        res = self.idx.query(**query_kwargs)
        hits = [
            {
                "id": hit["id"],
                "score": float(hit["score"]),
                "retrieval_score": float(hit["score"]),
                "metadata": hit.get("metadata", {}),
            }
            for hit in res.get("matches", [])
        ]

        if eff_rerank and hits:
            return self._get_reranker().rerank(query, hits, top_n=top_k)
        return hits[:top_k]

    @staticmethod
    def merge_by_parent(results: list[dict], top_k: int = 10) -> list[dict]:
        return merge_by_parent(results, top_k=top_k)


class DenseSearcher:
    """Dense-only search over Pinecone with optional Stage-2 reranking and parent-section merging."""

    def __init__(
        self,
        embedder: BGE_M3_Embedder | None = None,
        api_key: str | None = None,
        index_name: str | None = None,
        reranker: BGEReranker | None = None,
        use_rerank: bool | None = None,
        pc: Pinecone | None = None,
    ):
        self.embedder = embedder or BGE_M3_Embedder()
        self.api_key = api_key or config.PINECONE_API_KEY
        self.index_name = index_name or config.PINECONE_DENSE_INDEX_NAME
        self.use_rerank = config.RERANKER_ENABLED if use_rerank is None else bool(use_rerank)
        self.pc = pc if pc is not None else Pinecone(api_key=self.api_key)
        self.reranker = reranker
        self.idx = self.pc.Index(self.index_name)

    def _get_reranker(self) -> BGEReranker:
        if self.reranker is None:
            self.reranker = BGEReranker(api_key=self.api_key, pc=self.pc)
        return self.reranker

    def search(
        self,
        query: str,
        top_k: int = 10,
        namespace: str = "",
        rerank: bool | None = None,
        fetch_k: int | None = None,
        metadata_filter: dict | None = None,
    ) -> list[dict]:
        eff_rerank = self.use_rerank if rerank is None else bool(rerank)
        candidate_k = (
            (fetch_k or max(top_k * 4, config.RERANK_CANDIDATES))
            if eff_rerank
            else top_k
        )
        dense = self.embedder.embed(query)

        query_kwargs: dict = {
            "vector": dense,
            "top_k": candidate_k,
            "namespace": namespace,
            "include_metadata": True,
        }
        if metadata_filter:
            query_kwargs["filter"] = metadata_filter

        res = self.idx.query(**query_kwargs)
        hits = [
            {
                "id": hit["id"],
                "score": float(hit["score"]),
                "retrieval_score": float(hit["score"]),
                "metadata": hit.get("metadata", {}),
            }
            for hit in res.get("matches", [])
        ]

        if eff_rerank and hits:
            return self._get_reranker().rerank(query, hits, top_n=top_k)
        return hits[:top_k]

    @staticmethod
    def merge_by_parent(results: list[dict], top_k: int = 10) -> list[dict]:
        return merge_by_parent(results, top_k=top_k)
