"""Run one query and verify it lands as a pretty-printed JSON entry in the query log.

Usage (from repo root):
    python scripts\test_single_query.py
    python scripts\test_single_query.py "DPF regeneration warning lamp" --index-type hybrid --rerank
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_index import config  # noqa: E402
from rag_index.query import log_query  # noqa: E402
from rag_index.searcher import DenseSearcher, HybridSearcher  # noqa: E402

DEFAULT_QUERY = "how do I adjust the seat belt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default=DEFAULT_QUERY)
    parser.add_argument("--index-type", choices=["hybrid", "dense"], default="hybrid")
    parser.add_argument("--index-name", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=config.HYBRID_ALPHA)
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=config.RERANKER_ENABLED)
    parser.add_argument("--fetch-k", type=int, default=config.RERANK_CANDIDATES)
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    log_path = Path(config.QUERY_LOG_FILE)
    merge = not args.no_merge

    if args.index_type == "hybrid":
        searcher = HybridSearcher(index_name=args.index_name, alpha=args.alpha, use_rerank=args.rerank)
    else:
        searcher = DenseSearcher(index_name=args.index_name, use_rerank=args.rerank)

    search_top_k = (
        min(args.fetch_k, max(args.top_k * 2, args.top_k))
        if (merge and args.rerank)
        else args.top_k
    )

    t0 = time.perf_counter()
    if args.index_type == "hybrid":
        results = searcher.search(
            args.query,
            top_k=search_top_k,
            alpha=args.alpha,
            rerank=args.rerank,
            fetch_k=args.fetch_k,
        )
    else:
        results = searcher.search(
            args.query,
            top_k=search_top_k,
            rerank=args.rerank,
            fetch_k=args.fetch_k,
        )
    if merge:
        results = searcher.merge_by_parent(results, top_k=args.top_k)
    elapsed = time.perf_counter() - t0

    print(f"query: {args.query!r} ({elapsed:.2f}s, {len(results)} hits, rerank={args.rerank})")
    for rank, r in enumerate(results, 1):
        md = r["metadata"]
        tag = f"merged({r.get('num_merged', 1)})" if r.get("merged") else "single"
        ret_sc = r.get("retrieval_score")
        score_str = (
            f"score={r['score']:.4f} (ret={ret_sc:.4f})"
            if (args.rerank and ret_sc is not None)
            else f"score={r['score']:.4f}"
        )
        print(f"  #{rank} {score_str} [{tag}] {md.get('heading')}")

    log_query(
        args.query,
        args.index_type,
        merge,
        args.top_k,
        elapsed,
        results,
        alpha=args.alpha,
        rerank=args.rerank,
        fetch_k=args.fetch_k,
        index_name=searcher.index_name,
    )

    if not log_path.exists():
        print(f"FAIL: log file not created at {log_path}")
        return 1
    lines = log_path.read_text(encoding="utf-8").splitlines()
    start = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i] == "{":
            start = i
            break
    if start is None:
        print("FAIL: no pretty-printed JSON entry found in query log")
        return 1
    try:
        entry = json.loads("\n".join(lines[start:]))
    except json.JSONDecodeError as exc:
        print(f"FAIL: last log entry is not valid JSON: {exc}")
        return 1
    if entry.get("query") != args.query or entry.get("source") != "cli":
        print(f"FAIL: unexpected entry: {str(entry)[:200]}")
        return 1

    print(f"LOG OK: new JSON entry appended to {log_path}")
    print(f"  timestamp={entry['timestamp']}  num_results={entry['num_results']}  merge={entry['merge']}")
    if entry["results"]:
        top = entry["results"][0]
        preview = " ".join(top["content"][:120].split())
        print(f"  top result full content length: {len(top['content'])} chars")
        print(f"  top result preview: {preview}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
