"""Hybrid/dense search over Pinecone with Stage-2 BGE reranking and parent-section merging.

Usage:
    python -m rag_index.query [--index-type {hybrid,dense}] [--alpha 0.6] [--rerank|--no-rerank] "how do I adjust the seat belt"
"""
import argparse
import json
import sys
import time
from datetime import datetime

from . import config
from .logging_config import query_logger
from .searcher import DenseSearcher, HybridSearcher


def log_query(
    query: str,
    index_type: str,
    merge: bool,
    top_k: int,
    elapsed: float,
    results: list,
    *,
    alpha: float | None = None,
    rerank: bool = False,
    fetch_k: int | None = None,
    index_name: str | None = None,
) -> None:
    entry = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "cli",
        "query": query,
        "index_type": index_type,
        "index_name": index_name,
        "alpha": alpha if index_type == "hybrid" else None,
        "rerank": rerank,
        "fetch_k": fetch_k if rerank else top_k,
        "merge": merge,
        "top_k": top_k,
        "elapsed_seconds": round(elapsed, 3),
        "num_results": len(results),
        "results": [],
    }
    for rank, r in enumerate(results, 1):
        md = r["metadata"]
        entry["results"].append(
            {
                "rank": rank,
                "score": r["score"],
                "rerank_score": r.get("rerank_score"),
                "retrieval_score": r.get("retrieval_score"),
                "chapter": md.get("chapter"),
                "hierarchy": md.get("hierarchy"),
                "heading": md.get("heading"),
                "heading_level": md.get("heading_level"),
                "chunk_type": md.get("chunk_type"),
                "chunk_file": md.get("chunk_file"),
                "parent_chunk_file": md.get("parent_chunk_file"),
                "manual_pages": md.get("manual_pages"),
                "page_numbers": md.get("page_numbers"),
                "sources": md.get("sources"),
                "merged": r.get("merged", False),
                "num_merged": r.get("num_merged", 1),
                "content": md.get("content", ""),
            }
        )
    try:
        query_logger.info(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
    except Exception as exc:
        print(f"warning: failed to write query log: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", default=None)
    parser.add_argument("--index-type", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--index-name", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=config.RERANKER_ENABLED)
    parser.add_argument("--fetch-k", type=int, default=config.RERANK_CANDIDATES)
    parser.add_argument("--merge", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    query = args.query or sys.stdin.read().strip()

    if args.index_type == "dense":
        searcher = DenseSearcher(index_name=args.index_name, use_rerank=args.rerank)
    else:
        searcher = HybridSearcher(index_name=args.index_name, alpha=args.alpha, use_rerank=args.rerank)

    search_top_k = (
        min(args.fetch_k, max(args.top_k * 2, args.top_k))
        if (args.merge and args.rerank)
        else args.top_k
    )

    t0 = time.perf_counter()
    if args.index_type == "hybrid":
        results = searcher.search(
            query,
            top_k=search_top_k,
            alpha=args.alpha,
            rerank=args.rerank,
            fetch_k=args.fetch_k,
        )
    else:
        results = searcher.search(
            query,
            top_k=search_top_k,
            rerank=args.rerank,
            fetch_k=args.fetch_k,
        )
    if args.merge:
        results = searcher.merge_by_parent(results, top_k=args.top_k)
    elapsed = time.perf_counter() - t0

    for i, r in enumerate(results, 1):
        md = r["metadata"]
        ret_sc = r.get("retrieval_score")
        score_str = (
            f"score={r['score']:.4f} (retrieval={ret_sc:.4f})"
            if (args.rerank and ret_sc is not None)
            else f"score={r['score']:.4f}"
        )
        print(f"#{i} {score_str} merged={r.get('merged', False)} ({r.get('num_merged', 1)} parts)")
        if md.get("chapter"):
            print(f"  chapter: {md.get('chapter')}")
        print(f"  heading: {md.get('heading')}")
        print(f"  level: {md.get('heading_level')}  type: {md.get('chunk_type')}")
        pages = md.get("manual_pages") or md.get("page_numbers")
        print(f"  pages: {pages}  sources: {md.get('sources')}")
        print(f"  content: {json.dumps(md.get('content', '')[:200])}")
        print()

    log_query(
        query,
        args.index_type,
        args.merge,
        args.top_k,
        elapsed,
        results,
        alpha=args.alpha,
        rerank=args.rerank,
        fetch_k=args.fetch_k,
        index_name=searcher.index_name,
    )


if __name__ == "__main__":
    main()
