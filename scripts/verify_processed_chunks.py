"""Verify BGE-M3 token-bounded hierarchical chunks under output/parsed/chunks_processed/.

Usage (from repo root):
    python scripts/verify_processed_chunks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rag_index import config  # noqa: E402
from rag_index.noise_filter import filter_noise  # noqa: E402
from rag_index.table_transformer import has_html_table_tags, replace_html_tables_in_text  # noqa: E402
from rag_index.token_counter import count_tokens, get_tokenizer_name  # noqa: E402

SRC_CHUNKS_DIR = REPO_ROOT / config.CHUNKS_DIR
PROC_DIR = REPO_ROOT / config.PROCESSED_CHUNKS_DIR
INDEX_JSONL = PROC_DIR / "index.jsonl"
INDEX_JSON = PROC_DIR / "index.json"


def main() -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    check(get_tokenizer_name() == "BAAI/bge-m3", f"Expected BAAI/bge-m3 tokenizer, got {get_tokenizer_name()}")
    check(INDEX_JSONL.exists(), f"Missing {INDEX_JSONL}")
    check(INDEX_JSON.exists(), f"Missing {INDEX_JSON}")
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1

    jsonl_records = [
        json.loads(ln)
        for ln in INDEX_JSONL.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    manifest = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    json_records = manifest.get("chunks", [])

    # 1. Manifest parity
    check(jsonl_records == json_records, "chunks_processed/index.jsonl != index.json chunks")
    check(
        manifest.get("chunking_metadata", {}).get("tokenizer") == "BAAI/bge-m3",
        f"Unexpected manifest tokenizer: {manifest.get('chunking_metadata')}",
    )

    disk_files = sorted(
        str(p.relative_to(PROC_DIR)).replace("\\", "/")
        for p in list((PROC_DIR / "special").glob("*.md"))
        + list((PROC_DIR / "sections").glob("*.md"))
    )
    manifest_files = sorted(r["chunk_file"] for r in jsonl_records)
    check(
        disk_files == manifest_files,
        f"Disk files ({len(disk_files)}) != manifest files ({len(manifest_files)})",
    )
    check(len(set(manifest_files)) == len(manifest_files), "Duplicate chunk_file paths detected")

    # 2. Verify every processed chunk is within 2048 BGE-M3 tokens and matches recorded token_count
    max_tok = 0
    for rec in jsonl_records:
        cf = rec["chunk_file"]
        check(".md_" not in cf and ".md__" not in cf, f"Malformed double-.md filename: {cf}")
        fpath = PROC_DIR / cf
        check(fpath.exists(), f"Missing file {fpath}")
        if not fpath.exists():
            continue
        text = fpath.read_text(encoding="utf-8").strip()
        if config.TABLE_TRANSFORM_ENABLED:
            check(not has_html_table_tags(text), f"{cf} still contains raw HTML table tags")
        actual_tok = count_tokens(text)
        max_tok = max(max_tok, actual_tok)
        check(0 < actual_tok <= config.MAX_CHUNK_TOKENS, f"{cf} has {actual_tok} BGE-M3 tokens (limit {config.MAX_CHUNK_TOKENS})")
        check(
            rec.get("token_count") == actual_tok,
            f"{cf} manifest token_count={rec.get('token_count')} != actual={actual_tok}",
        )
        if rec.get("chunk_type") == "section":
            chap = rec.get("chapter")
            check(bool(chap), f"{cf} missing chapter metadata")
            check(bool(rec.get("hierarchy")), f"{cf} missing hierarchy metadata")
            if chap:
                expected_h1 = f"# {chap}"
                first_line = text.splitlines()[0].strip() if text else ""
                check(
                    first_line == expected_h1,
                    f"{cf} should start with '{expected_h1}', got '{first_line}'",
                )
                check(
                    text.count(expected_h1) == 1,
                    f"{cf} duplicated chapter heading '{expected_h1}'",
                )
        else:
            first_line = text.splitlines()[0].strip() if text else ""
            check(
                not first_line.startswith("# "),
                f"Special chunk {cf} should not have a chapter H1 line, got '{first_line}'",
            )

    # 3. Verify all source chunks <= 2048 stayed unsplit, and all > 2048 split
    src_records = [
        json.loads(ln)
        for ln in (SRC_CHUNKS_DIR / "index.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    unsplit_files = {r["chunk_file"] for r in jsonl_records if not r.get("split_from")}
    split_parents = {r["parent_chunk_file"] for r in jsonl_records if r.get("split_from")}

    expected_unsplit = 0
    expected_split = 0
    for srec in src_records:
        scf = srec["chunk_file"]
        stext = (SRC_CHUNKS_DIR / scf).read_text(encoding="utf-8").strip()
        if config.NOISE_FILTER_ENABLED:
            stext = filter_noise(stext).strip()
        if config.TABLE_TRANSFORM_ENABLED and "<table" in stext.lower():
            stext, _ = replace_html_tables_in_text(stext, tables_dir=config.TABLES_EXTRACTED_DIR)
            stext = stext.strip()
        if srec.get("chapter"):
            stext = f"# {srec['chapter']}\n\n{stext}"
        stok = count_tokens(stext)
        if stok <= config.MAX_CHUNK_TOKENS:
            expected_unsplit += 1
            check(scf in unsplit_files, f"Source chunk <= 2048 ({stok} tok) should stay unsplit: {scf}")
        else:
            expected_split += 1
            check(scf in split_parents, f"Source chunk > 2048 ({stok} tok) should be split: {scf}")
            check(scf not in unsplit_files, f"Oversized source chunk {scf} should not remain unsplit")

    # 4. Specific hierarchical regression checks
    # 4a. B_02 splits into ### and then #### (preserving preamble items 1-15 + all 7 ####)
    b02_chunks = [r for r in jsonl_records if r.get("parent_chunk_file") == "sections/B_02_safe_operation_of_your_tractor.md"]
    b02_h4 = [r for r in b02_chunks if r.get("heading_level") == 4]
    check(len(b02_h4) == 8, f"Expected 8 level-4 chunks for B_02 (preamble + 7 ####), got {len(b02_h4)}")
    b02_all_text = "\n".join((PROC_DIR / r["chunk_file"]).read_text(encoding="utf-8") for r in b02_chunks)
    check("15. Never remove, modify or repair the ROPS frame." in b02_all_text, "B_02 lost #### preamble item 15!")
    check("#### <THE TRACTOR>" in b02_all_text and "#### <DIESEL FUEL>" in b02_all_text, "B_02 missing #### sub-headings")

    # 4b. E_01 maintenance schedule has keypoints-transformed text and zero raw HTML tables
    e01_chunks = [
        r
        for r in jsonl_records
        if r["chunk_file"] == "sections/E_01_maintenance_schedule.md"
        or r.get("parent_chunk_file") == "sections/E_01_maintenance_schedule.md"
    ]
    check(len(e01_chunks) >= 1, f"Expected at least 1 processed chunk for E_01, got {len(e01_chunks)}")
    e01_all_text = "\n".join((PROC_DIR / r["chunk_file"]).read_text(encoding="utf-8") for r in e01_chunks)
    if config.TABLE_TRANSFORM_ENABLED:
        check(not has_html_table_tags(e01_all_text), "E_01 still contains raw HTML table tags!")
        check(
            "Engine oil and filter" in e01_all_text and "Transmission oil" in e01_all_text,
            "E_01 missing transformed maintenance schedule keypoints!",
        )
    else:
        for r in e01_chunks:
            txt = (PROC_DIR / r["chunk_file"]).read_text(encoding="utf-8")
            check(txt.count("<table") == txt.count("</table>") and txt.count("<table") >= 1, f"{r['chunk_file']} has broken <table> tag!")

    # 4c. No duplicated ## heading on unsplit chunks
    a01_txt = (PROC_DIR / "sections/A_01_exterior_view.md").read_text(encoding="utf-8")
    check(a01_txt.count("## 1. EXTERIOR VIEW") == 1, "A_01_exterior_view.md duplicated its ## heading")

    if errors:
        print(f"FAILED ({len(errors)} error(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"PASS: All {len(jsonl_records)} processed chunks valid under BAAI/bge-m3 "
        f"(unsplit={expected_unsplit}, split_parents={expected_split}, max_tokens={max_tok} <= {config.MAX_CHUNK_TOKENS})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
