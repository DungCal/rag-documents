"""Verify chapter-aware grey-section-bar chunking, metadata manifests, and content fidelity.

Usage (from repo root):
    python scripts/verify_chunks.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = REPO_ROOT / "output" / "parsed" / "chunks"
INDEX_JSONL = CHUNKS_DIR / "index.jsonl"
INDEX_JSON = CHUNKS_DIR / "index.json"

EXPECTED_CHAPTER_COUNTS = {
    "A": 7,
    "B": 5,
    "C": 5,
    "D": 9,
    "E": 6,
    "F": 5,
    "G": 7,
    "H": 7,
    "I": 1,
    "J": 5,
}
EXPECTED_SPECIAL_FILES = [
    "special/foreword.md",
    "special/warning_signs.md",
    "special/table_of_contents.md",
]
EXCLUDED_PAGES = {47, 125, 233, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254}


def main() -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    check(INDEX_JSONL.exists(), f"Missing {INDEX_JSONL}")
    check(INDEX_JSON.exists(), f"Missing {INDEX_JSON}")
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1

    jsonl_records = [
        json.loads(line)
        for line in INDEX_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    json_records = manifest.get("chunks", [])

    # 1. Manifest sync
    check(
        jsonl_records == json_records,
        f"index.jsonl ({len(jsonl_records)}) != index.json chunks ({len(json_records)})",
    )

    specials = [r for r in jsonl_records if r.get("chunk_type") == "special"]
    sections = [r for r in jsonl_records if r.get("chunk_type") == "section"]

    # 2. Exact counts
    check(
        [r["chunk_file"] for r in specials] == EXPECTED_SPECIAL_FILES,
        f"Unexpected special chunks: {[r['chunk_file'] for r in specials]}",
    )
    check(len(sections) == 57, f"Expected 57 section chunks, got {len(sections)}")

    chap_counts = Counter(r.get("chapter_code") for r in sections)
    check(
        dict(chap_counts) == EXPECTED_CHAPTER_COUNTS,
        f"Chapter counts mismatch: got {dict(chap_counts)}, expected {EXPECTED_CHAPTER_COUNTS}",
    )

    # 3. TOC special chunk includes p002..p005
    toc_rec = next((r for r in specials if r["chunk_file"] == "special/table_of_contents.md"), None)
    check(
        toc_rec is not None and toc_rec["pages"] == [2, 3, 4, 5],
        f"TOC pages mismatch: {toc_rec['pages'] if toc_rec else None}",
    )

    # 4. Every chunk file exists, non-empty, has required metadata, no excluded/MEMO pages
    disk_files = sorted(
        str(p.relative_to(CHUNKS_DIR)).replace("\\", "/")
        for p in list((CHUNKS_DIR / "special").glob("*.md"))
        + list((CHUNKS_DIR / "sections").glob("*.md"))
    )
    manifest_files = sorted(r["chunk_file"] for r in jsonl_records)
    check(
        disk_files == manifest_files,
        f"Disk files ({len(disk_files)}) != manifest files ({len(manifest_files)})",
    )

    for rec in jsonl_records:
        fpath = CHUNKS_DIR / rec["chunk_file"]
        check(fpath.exists(), f"Missing chunk file {fpath}")
        if not fpath.exists():
            continue
        text = fpath.read_text(encoding="utf-8")
        check(bool(text.strip()), f"Empty chunk file {rec['chunk_file']}")
        bad_pages = set(rec.get("pages", [])) & EXCLUDED_PAGES
        check(not bad_pages, f"{rec['chunk_file']} contains excluded/MEMO pages {bad_pages}")

        if rec["chunk_type"] == "section":
            for field in (
                "chunk_id",
                "chapter_code",
                "chapter_title",
                "chapter",
                "section_number",
                "section_title",
                "heading",
                "hierarchy",
                "pages",
                "pdf_pages",
                "manual_pages",
            ):
                check(bool(rec.get(field)), f"{rec['chunk_file']} missing metadata field '{field}'")
            check(
                len(rec.get("hierarchy", [])) == 2,
                f"{rec['chunk_file']} expected 2-level hierarchy, got {rec.get('hierarchy')}",
            )

    # 5. Edge-case regression checks
    # 5a. p014 column overflow: ELECTRICAL SYSTEM in A_04, NOT A_05
    a04 = (CHUNKS_DIR / "sections/A_04_introduction_description.md").read_text(encoding="utf-8")
    a05 = (CHUNKS_DIR / "sections/A_05_owner_assistance.md").read_text(encoding="utf-8")
    check("ELECTRICAL SYSTEM" in a04, "A_04 should contain 'ELECTRICAL SYSTEM' from p014 col 1")
    check("ELECTRICAL SYSTEM" not in a05, "A_05 should NOT contain 'ELECTRICAL SYSTEM'")

    # 5b. No chapter divider leakage into preceding section
    a07 = (CHUNKS_DIR / "sections/A_07_seat_adjustment.md").read_text(encoding="utf-8")
    check("B. SAFETY PRECAUTIONS" not in a07, "A_07 leaked Chapter B divider")

    # 5c. False-split sub-headings stay inside parent sections
    c05 = (CHUNKS_DIR / "sections/C_05_cabin.md").read_text(encoding="utf-8")
    check("#### 1. Windshield wiper switch" in c05, "C_05 missing '#### 1. Windshield wiper switch'")
    check("#### 3. Front/Rear work lamp switch" in c05, "C_05 missing '#### 3. Front/Rear work lamp switch'")
    d08 = (CHUNKS_DIR / "sections/D_08_work_procedures.md").read_text(encoding="utf-8")
    check("#### 1. Sequential returning plowing pattern" in d08, "D_08 missing plowing pattern sub-heading")

    # 5d. J_01_specifications.md captured from table_caption & keeps rowspan/colspan HTML
    j01 = (CHUNKS_DIR / "sections/J_01_specifications.md").read_text(encoding="utf-8")
    check(j01.startswith("## 1. SPECIFICATIONS"), "J_01 should start with '## 1. SPECIFICATIONS'")
    check("COOLANT, OILS, REFRIGERANT" in j01, "J_01 missing COOLANT, OILS, REFRIGERANT table")
    check("<table" in j01 and "rowspan=" in j01, "J_01 should preserve complex HTML table")

    # 5e. Image OCR/VLM text (<details>) and chart tables preserved
    a01 = (CHUNKS_DIR / "sections/A_01_exterior_view.md").read_text(encoding="utf-8")
    check("<summary>text_image</summary>" in a01 and "WORKING LAMP" in a01, "A_01 missing text_image OCR content")
    d09 = (CHUNKS_DIR / "sections/D_09_operation_tips.md").read_text(encoding="utf-8")
    check("<summary>bar</summary>" in d09 and "SAE 0W-30" in d09, "D_09 missing viscosity bar chart table")

    # 5f. Admonitions rendered as blockquotes, not headings
    a06 = (CHUNKS_DIR / "sections/A_06_rops_roll_over_protective_structure.md").read_text(encoding="utf-8")
    check("> **DANGER**" in a06, "A_06 should format DANGER as blockquote")
    check("#### DANGER" not in a06 and "## DANGER" not in a06, "A_06 should not emit DANGER as heading")

    # 5g. Chapter I divider intro preserved in I_01
    i01 = (CHUNKS_DIR / "sections/I_01_standard_for_farmwork.md").read_text(encoding="utf-8")
    check("NATIONAL INSTITUTE OF" in i01, "I_01 missing Chapter I divider intro text")

    # 5h. Cross-page merged Engine Troubleshooting table in H_01 + mid-page split H_02 / H_03
    h01 = (CHUNKS_DIR / "sections/H_01_engine_troubleshooting.md").read_text(encoding="utf-8")
    h02 = (CHUNKS_DIR / "sections/H_02_brake_troubleshooting.md").read_text(encoding="utf-8")
    h03 = (CHUNKS_DIR / "sections/H_03_clutch_troubleshooting.md").read_text(encoding="utf-8")
    check("The charge warning lamp comes on" in h01, "H_01 missing merged p221 rows")
    check("Brake does not operate" in h02, "H_02 missing brake troubleshooting rows")
    check("The clutch slips" in h03, "H_03 missing clutch troubleshooting rows")

    if errors:
        print(f"FAILED ({len(errors)} error(s)):")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"PASS: All checks passed "
        f"({len(specials)} special + {len(sections)} section chunks across {len(chap_counts)} chapters)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
