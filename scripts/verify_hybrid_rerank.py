"""Offline verification suite for fixed Hybrid SPLADE + Stage-2 BGE Reranker.

Runs completely offline (uses locally cached SPLADE/BGE-M3 tokenizer and mocked
Pinecone inference/index clients). No network calls or Pinecone mutations.

Usage:
    python scripts\\verify_hybrid_rerank.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_index.embedder import _l2_normalize  # noqa: E402
from rag_index.indexer import PineconeIndexer, _build_chunk_metadata  # noqa: E402
from rag_index.reranker import BGEReranker, _split_into_windows  # noqa: E402
from rag_index.searcher import merge_by_parent, scale_hybrid  # noqa: E402
from rag_index.sparse import LongTextSpladeEncoder  # noqa: E402
from rag_index.token_counter import count_tokens  # noqa: E402


def _l2_norm(vals: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vals))


def _sparse_dot(a: dict, b: dict) -> float:
    b_map = dict(zip(b["indices"], b["values"]))
    return sum(v * b_map.get(i, 0.0) for i, v in zip(a["indices"], a["values"]))


def test_splade_sliding_window_and_norm() -> None:
    print("[1/7] Testing LongTextSpladeEncoder sliding-window coverage & L2 normalization ...")
    enc = LongTextSpladeEncoder(local_files_only=True)

    # Short single-window text
    short_vec = enc.encode_query("DPF regeneration warning lamp")
    assert enc.last_window_count == 1, f"expected 1 window, got {enc.last_window_count}"
    assert len(short_vec["indices"]) > 5
    assert abs(_l2_norm(short_vec["values"]) - 1.0) < 1e-5, "short sparse vector not unit L2"

    # Synthetic >1,200-token chunk with a distinctive rare tail keyword past token 1,000
    filler = "tractor hydraulic engine maintenance filter inspection procedure check oil level. "
    tail_keyword = "tachometer"
    long_text = (filler * 110) + f" Special diagnostic sensor: {tail_keyword} calibration."
    long_toks = enc.tokenizer.encode(long_text, add_special_tokens=False)
    assert len(long_toks) > 1000, f"synthetic chunk too short: {len(long_toks)} tokens"

    long_vec = enc.encode_document(long_text)
    assert enc.last_window_count >= 3, f"expected >=3 windows, got {enc.last_window_count}"
    assert abs(_l2_norm(long_vec["values"]) - 1.0) < 1e-5, "long sparse vector not unit L2"

    kw_ids = enc.tokenizer.encode(tail_keyword, add_special_tokens=False)
    vec_map = dict(zip(long_vec["indices"], long_vec["values"]))
    found_tail = any(tid in vec_map and vec_map[tid] > 0 for tid in kw_ids)
    assert found_tail, f"tail keyword {tail_keyword!r} (ids={kw_ids}) missing past token 1000!"

    # Real >1,500-token chunk from chunks_processed/
    real_chunk = Path("output/parsed/chunks_processed/sections/B_04_safety_decals.md")
    if real_chunk.exists():
        real_text = real_chunk.read_text(encoding="utf-8")
        real_vec = enc.encode_document(real_text)
        assert enc.last_window_count >= 3, f"expected >=3 windows on B_04, got {enc.last_window_count}"
        assert abs(_l2_norm(real_vec["values"]) - 1.0) < 1e-5
        print(
            f"      OK (B_04: {len(real_vec['indices'])} sparse dims, {enc.last_window_count} windows, "
            f"tail keyword preserved past tok 1000)"
        )
    else:
        print("      OK (synthetic long chunk verified)")


def test_dense_l2_normalization() -> None:
    print("[2/7] Testing dense _l2_normalize ...")
    raw = [3.0, 4.0, 0.0, 0.0]
    normed = _l2_normalize(raw)
    assert abs(_l2_norm(normed) - 1.0) < 1e-6
    assert abs(normed[0] - 0.6) < 1e-6 and abs(normed[1] - 0.8) < 1e-6
    assert _l2_normalize([0.0, 0.0]) == [0.0, 0.0]
    print("      OK")


def test_padding_mask_safety() -> None:
    print("[3/7] Testing SPLADE padding mask safety ...")
    enc = LongTextSpladeEncoder(local_files_only=True)
    # Build two texts where the second window is much shorter than the first, forcing heavy padding
    filler = "engine coolant radiator temperature sensor valve pressure. "
    text = (filler * 60) + "battery alternator fuse."
    v1 = enc.encode_document(text)
    assert enc.last_window_count == 2
    assert abs(_l2_norm(v1["values"]) - 1.0) < 1e-5
    # Verify PAD token itself is not dominating
    pad_id = enc.pad_id
    v_map = dict(zip(v1["indices"], v1["values"]))
    assert v_map.get(pad_id, 0.0) < 0.05, f"PAD token leaked weight: {v_map.get(pad_id)}"
    print("      OK")


def test_scale_hybrid_convex_bounds() -> None:
    print("[4/7] Testing scale_hybrid convex combination math ...")
    d_q = _l2_normalize([1.0, 2.0, 3.0, 4.0])
    d_doc = _l2_normalize([1.0, 2.0, 3.0, 4.0])
    s_q = {"indices": [10, 20], "values": [0.6, 0.8]}
    s_doc = {"indices": [10, 20], "values": [0.6, 0.8]}

    for alpha in (0.0, 0.4, 0.6, 1.0):
        sd, ss = scale_hybrid(d_q, s_q, alpha)
        dense_part = sum(a * b for a, b in zip(sd, d_doc))
        sparse_part = _sparse_dot(ss, s_doc) if ss is not None else 0.0
        total = dense_part + sparse_part
        assert abs(total - 1.0) < 1e-5, f"alpha={alpha}: expected total=1.0, got {total}"
        if alpha == 1.0:
            assert ss is None
        if alpha == 0.0:
            assert all(x == 0.0 for x in sd)
    print("      OK (alpha in {0.0, 0.4, 0.6, 1.0} bounded cleanly on [0, 1])")


def test_reranker_windowing_and_aggregation() -> None:
    print("[5/7] Testing BGEReranker long-chunk windowing & max-score aggregation ...")
    real_chunk = Path("output/parsed/chunks_processed/sections/B_04_safety_decals.md")
    long_text = real_chunk.read_text(encoding="utf-8")
    assert count_tokens(long_text) > 1000

    windows = _split_into_windows(long_text, max_tokens=900, overlap=100)
    assert len(windows) >= 2, f"expected >=2 rerank windows, got {len(windows)}"
    for wi, w in enumerate(windows):
        assert w.startswith("# B. SAFETY PRECAUTIONS"), f"window {wi} lost chapter H1 breadcrumb"
        assert "## 4. SAFETY DECALS" in w[:200], f"window {wi} lost section H2 breadcrumb"
        assert count_tokens(w) <= 950, f"window {wi} too long: {count_tokens(w)} tokens"

    # Mock Pinecone inference.rerank
    recorded_calls: list[dict] = []

    class FakeInference:
        def rerank(self, model, query, documents, return_documents=False, top_n=None, parameters=None):
            recorded_calls.append(
                {
                    "model": model,
                    "query": query,
                    "num_docs": len(documents),
                    "parameters": parameters,
                }
            )
            # Assign high score specifically to the LAST window of the long chunk
            data = []
            for i in range(len(documents)):
                sc = 0.92 if i == len(documents) - 1 else (0.15 + 0.05 * i)
                data.append(SimpleNamespace(index=i, score=sc))
            return SimpleNamespace(data=data)

    fake_pc = SimpleNamespace(inference=FakeInference())
    reranker = BGEReranker(backend="pinecone", pc=fake_pc, window_tokens=900, window_overlap=100)

    candidates = [
        {
            "id": "short_chunk",
            "score": 0.72,
            "retrieval_score": 0.72,
            "metadata": {"full_text": "# A. GENERAL\n\n## 1. INTRO\n\nShort unrelated text."},
        },
        {
            "id": "long_chunk",
            "score": 0.65,
            "retrieval_score": 0.65,
            "metadata": {"full_text": long_text},
        },
    ]
    out = reranker.rerank("safety decal warning", candidates, top_n=2)
    assert len(recorded_calls) == 1, f"expected single batch API call, got {len(recorded_calls)}"
    assert recorded_calls[0]["parameters"] == {"truncate": "END"}
    assert recorded_calls[0]["num_docs"] == 1 + len(windows)
    assert out[0]["id"] == "long_chunk", f"expected long_chunk ranked #1 via max window score, got {out[0]['id']}"
    assert abs(out[0]["score"] - 0.92) < 1e-6
    assert abs(out[0]["rerank_score"] - 0.92) < 1e-6
    assert abs(out[0]["retrieval_score"] - 0.65) < 1e-6
    print(f"      OK ({len(windows)} windows scored in 1 batch, max-score aggregation verified)")


def test_indexer_metric_guard() -> None:
    print("[6/7] Testing PineconeIndexer.ensure_index metric guard ...")

    class FakeIndexList:
        def __init__(self, names):
            self._names = names

        def names(self):
            return self._names

    class FakePC:
        def __init__(self, metrics):
            self._metrics = metrics

        def list_indexes(self):
            return FakeIndexList(list(self._metrics.keys()))

        def describe_index(self, name):
            return SimpleNamespace(metric=self._metrics[name])

    fake_pc = FakePC({"bad-cosine": "cosine", "good-dot": "dotproduct"})
    indexer = PineconeIndexer(pc=fake_pc, splade=SimpleNamespace())

    assert indexer.ensure_index("good-dot") == "good-dot"
    raised = False
    try:
        indexer.ensure_index("bad-cosine")
    except ValueError as exc:
        raised = "dotproduct" in str(exc)
    assert raised, "expected ValueError for cosine index in PineconeIndexer.ensure_index"
    print("      OK (rejects cosine, accepts dotproduct)")


def test_merge_by_parent_scores() -> None:
    print("[7/7] Testing merge_by_parent score & metadata preservation ...")
    hits = [
        {
            "id": "sec_c03_h3_01",
            "score": 0.91,
            "rerank_score": 0.91,
            "retrieval_score": 0.68,
            "metadata": {
                "chunk_type": "section",
                "heading_level": 3,
                "heading": "### DPF",
                "parent_heading": "## 3. CONTROL INSTRUMENTS",
                "parent_chunk_file": "sections/C_03_control_instruments.md",
                "chapter": "C. CONTROLS AND INSTRUMENTS",
                "manual_pages": ["C-10"],
                "pdf_pages": ["80"],
                "page_numbers": ["C-10"],
                "sources": ["manual.pdf"],
                "content": "Part 1 DPF content.",
                "has_table": True,
                "table_schema_types": ["dpf_lamp_status"],
                "table_sidecars": ["D_04_operation_of_dpf.json"],
                "table_titles": ["Abnormal Operation During DPF Regeneration Process"],
            },
        },
        {
            "id": "sec_c03_h3_02",
            "score": 0.74,
            "rerank_score": 0.74,
            "retrieval_score": 0.71,
            "metadata": {
                "chunk_type": "section",
                "heading_level": 3,
                "heading": "### Warning lamps",
                "parent_heading": "## 3. CONTROL INSTRUMENTS",
                "parent_chunk_file": "sections/C_03_control_instruments.md",
                "chapter": "C. CONTROLS AND INSTRUMENTS",
                "manual_pages": ["C-11"],
                "pdf_pages": ["81"],
                "page_numbers": ["C-11"],
                "sources": ["manual.pdf"],
                "content": "Part 2 Lamp content.",
                "has_table": False,
            },
        },
    ]
    merged = merge_by_parent(hits, top_k=5)
    assert len(merged) == 1
    m = merged[0]
    assert m["merged"] is True and m["num_merged"] == 2
    assert abs(m["score"] - 0.91) < 1e-6
    assert abs(m["rerank_score"] - 0.91) < 1e-6
    assert abs(m["retrieval_score"] - 0.71) < 1e-6
    assert m["metadata"]["chapter"] == "C. CONTROLS AND INSTRUMENTS"
    assert m["metadata"]["manual_pages"] == ["C-10", "C-11"]
    assert m["metadata"]["has_table"] is True
    assert m["metadata"]["table_schema_types"] == ["dpf_lamp_status"]
    assert m["metadata"]["table_sidecars"] == ["D_04_operation_of_dpf.json"]
    assert m["metadata"]["table_titles"] == ["Abnormal Operation During DPF Regeneration Process"]

    # Also verify _build_chunk_metadata omits table_* keys on non-table chunks and keeps them on table chunks
    non_tbl_md = _build_chunk_metadata({"chunk_file": "sections/A_01.md", "has_table": False}, "full")
    assert non_tbl_md["has_table"] is False
    assert "table_schema_types" not in non_tbl_md
    assert "table_sidecars" not in non_tbl_md
    assert "table_titles" not in non_tbl_md

    tbl_md = _build_chunk_metadata(
        {
            "chunk_file": "sections/J_01.md",
            "has_table": True,
            "table_schema_types": ["specs_table"],
            "table_sidecars": ["J_01_specifications.json"],
            "table_titles": ["Tractor Technical Specifications"],
        },
        "full",
    )
    assert tbl_md["has_table"] is True
    assert tbl_md["table_schema_types"] == ["specs_table"]
    assert tbl_md["table_sidecars"] == ["J_01_specifications.json"]
    assert tbl_md["table_titles"] == ["Tractor Technical Specifications"]
    print("      OK")


def main() -> int:
    test_splade_sliding_window_and_norm()
    test_dense_l2_normalization()
    test_padding_mask_safety()
    test_scale_hybrid_convex_bounds()
    test_reranker_windowing_and_aggregation()
    test_indexer_metric_guard()
    test_merge_by_parent_scores()
    print("=" * 60)
    print("ALL 7 OFFLINE HYBRID + RERANKER VERIFICATION TESTS PASSED")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
