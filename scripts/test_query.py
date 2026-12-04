"""Smoke-test the rag_index query path against the Pinecone indexes.

Runs a battery of manual-related queries through a searcher (hybrid + rerank by default)
with parent-section merging, prints ranked results, and exits non-zero if any
query returns no hits.

Usage (from repo root):
    python scripts\test_query.py                       # hybrid + rerank
    python scripts\test_query.py --index-type dense    # dense index
    python scripts\test_query.py --no-rerank --top-k 3 --verbose
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_index import config  # noqa: E402
from rag_index.logging_config import query_logger  # noqa: E402
from rag_index.searcher import DenseSearcher, HybridSearcher  # noqa: E402

TEST_QUERIES = [
    "how do I adjust the seat belt",
    "how to replace the fuel filter",
    "DPF regeneration warning lamp",
    "urea tank capacity and refilling",
    "tire pressure specification",
    "jump start the tractor battery",
    "bluetooth phone pairing",
    "PTO switch operation",
    "transmission oil change interval",
    "remote engine start from the app",
]

CONTENT_SNIPPET_LEN = 160


def log_test_query(
    qi: int,
    query: str,
    index_type: str,
    merge: bool,
    top_k: int,
    elapsed: float,
    status: str,
    results: list,
    *,
    alpha: float | None = None,
    rerank: bool = False,
    fetch_k: int | None = None,
    index_name: str | None = None,
) -> None:
    entry = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": "test_query",
        "test_index": qi,
        "status": status,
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


def print_result(rank: int, r: dict, show_retrieval: bool = False) -> None:
    md = r["metadata"]
    merged = r.get("merged", False)
    parts = r.get("num_merged", 1)
    tag = f"merged({parts})" if merged else "single"
    ret_sc = r.get("retrieval_score")
    score_str = (
        f"score={r['score']:.4f} (ret={ret_sc:.4f})"
        if (show_retrieval and ret_sc is not None)
        else f"score={r['score']:.4f}"
    )
    print(f"  #{rank} {score_str} [{tag}]")
    if md.get("chapter"):
        print(f"     chapter: {md.get('chapter')}")
    print(f"     heading: {md.get('heading')}")
    print(f"     level: {md.get('heading_level')}  type: {md.get('chunk_type')}")
    pages = md.get("manual_pages") or md.get("page_numbers")
    print(f"     pages: {pages}  sources: {md.get('sources')}")
    snippet = json.dumps((md.get("content") or "")[:CONTENT_SNIPPET_LEN])
    print(f"     content: {snippet}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-type", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--index-name", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=config.RERANKER_ENABLED)
    parser.add_argument("--fetch-k", type=int, default=config.RERANK_CANDIDATES)
    parser.add_argument("--no-merge", action="store_true", help="disable parent merging")
    parser.add_argument("--verbose", action="store_true", help="print every result instead of top-3")
    args = parser.parse_args()

    if args.index_type == "hybrid":
        searcher = HybridSearcher(index_name=args.index_name, alpha=args.alpha, use_rerank=args.rerank)
    else:
        searcher = DenseSearcher(index_name=args.index_name, use_rerank=args.rerank)

    show = args.top_k if args.verbose else min(3, args.top_k)
    merge = not args.no_merge
    search_top_k = (
        min(args.fetch_k, max(args.top_k * 2, args.top_k))
        if (merge and args.rerank)
        else args.top_k
    )

    failures = []
    total_hits = 0
    t_all = time.perf_counter()

    for qi, query in enumerate(TEST_QUERIES, 1):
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
        if merge:
            results = searcher.merge_by_parent(results, top_k=args.top_k)
        elapsed = time.perf_counter() - t0

        status = "OK" if results else "NO HITS"
        print(f"[{qi}/{len(TEST_QUERIES)}] {status} ({elapsed:.2f}s) {query!r}")
        log_test_query(
            qi,
            query,
            args.index_type,
            merge,
            args.top_k,
            elapsed,
            status,
            results,
            alpha=args.alpha,
            rerank=args.rerank,
            fetch_k=args.fetch_k,
            index_name=searcher.index_name,
        )
        if not results:
            failures.append(query)
            continue

        total_hits += len(results)
        for rank, r in enumerate(results[:show], 1):
            print_result(rank, r, show_retrieval=args.rerank)
        print()

    print("=" * 60)
    print(
        f"{len(TEST_QUERIES) - len(failures)}/{len(TEST_QUERIES)} queries passed, "
        f"{total_hits} total hits, took {time.perf_counter() - t_all:.1f}s "
        f"(index-type={args.index_type}, index={searcher.index_name}, "
        f"alpha={args.alpha if args.index_type == 'hybrid' else 'n/a'}, "
        f"rerank={args.rerank}, merge={merge})"
    )
    if failures:
        print("FAILED queries:")
        for q in failures:
            print(f"  - {q}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
