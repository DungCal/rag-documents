"""Build chapter-aware section chunks (.md) and JSON metadata manifests from parsed pages.

Splits body pages strictly on grey rounded section bars ("## <N>. <TITLE>"),
attaches parent chapter divider hierarchy ("A. GENERAL INFORMATION", ...) to each
chunk, separates special front-matter pages (foreword, warning_signs,
table_of_contents), and excludes blank MEMO pages, K. INDEX, and back cover.

Outputs under output/parsed/chunks/:
  - special/*.md
  - sections/{CHAPTER}_{SEQ:02d}_{slug}.md
  - index.jsonl  (JSONL manifest consumed by rag_index/)
  - index.json   (pretty-printed JSON manifest with chapter tree + chunk metadata)

Usage:
    python scripts/merge_and_chunk.py
    python scripts/merge_and_chunk.py --parsed-dir output/parsed
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARSED_DIR = REPO_ROOT / "output" / "parsed"

SECTION_BAR_RE = re.compile(r"^##\s+(\d+)\.\s+(.+)$")
TOC_ENTRY_RE = re.compile(r"^\d+\.\s+.*[A-K]\s*[-–]\s*\d+\s*$")

SPECIAL_ORDER = [
    ("foreword", "FOREWORD"),
    ("warning_signs", "WARNING SIGNS"),
    ("table_of_contents", "TABLE OF CONTENTS"),
]


def load_pages(jsonl_path: Path) -> list[dict]:
    pages: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            md = rec["metadata"]
            pages.append(
                {
                    "page_idx": md["page_idx"],
                    "pdf_page": md.get("pdf_page", md["page_idx"] + 1),
                    "content": rec["page_content"],
                    "page_role": md.get("page_role", "body"),
                    "header": md.get("header"),
                    "footer": md.get("footer"),
                    "page_number": md.get("page_number"),
                    "aside_text": md.get("aside_text"),
                    "manual_page": md.get("manual_page"),
                    "special_slug": md.get("special_slug"),
                    "special_heading": md.get("special_heading"),
                    "exclude_reason": md.get("exclude_reason"),
                    "chapter_code": md.get("chapter_code"),
                    "chapter_title": md.get("chapter_title"),
                    "chapter": md.get("chapter"),
                    "source": md.get("source"),
                    "page_size": md.get("page_size"),
                }
            )
    pages.sort(key=lambda p: p["page_idx"])
    return pages


def slugify(text: str) -> str:
    t = re.sub(r"^#{1,4}\s+", "", text.strip())
    t = re.sub(r"^\d+\.\s+", "", t)
    t = re.sub(r"^[•\-\*▶]\s*", "", t)
    t = re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").lower()
    return t or "section"


def _unique_preserve(items: list) -> list:
    out = []
    seen = set()
    for item in items:
        if item is None:
            continue
        key = json.dumps(item, sort_keys=True) if isinstance(item, (list, dict)) else item
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _extract_divider_intro(content: str) -> str:
    """Return non-TOC introductory prose on a chapter divider page (e.g. Chapter I p226)."""
    lines = content.splitlines()
    kept: list[str] = []
    in_details = False
    for line in lines:
        s = line.strip()
        if s.startswith("<details>"):
            in_details = True
            continue
        if s.startswith("</details>"):
            in_details = False
            continue
        if in_details or not s:
            continue
        if s.startswith("#") or s.startswith("![") or TOC_ENTRY_RE.match(s):
            continue
        # Skip dotted TOC lines even without clean page suffix
        if "...." in s or "····" in s:
            continue
        kept.append(s)
    return "\n\n".join(kept).strip()


def build_index_record(
    *,
    chunk_id: str,
    chunk_file: str,
    chunk_type: str,
    heading: str | None,
    heading_level: int | None,
    pages: list[dict],
    chapter_code: str | None = None,
    chapter_title: str | None = None,
    chapter: str | None = None,
    section_number: str | None = None,
    section_title: str | None = None,
) -> dict:
    hierarchy: list[str] = []
    if chapter:
        hierarchy.append(chapter)
    if section_number and section_title:
        hierarchy.append(f"{section_number}. {section_title}")
    elif heading:
        hierarchy.append(re.sub(r"^#{1,4}\s+", "", heading).strip())

    rec: dict = {
        "chunk_id": chunk_id,
        "chunk_file": chunk_file,
        "chunk_type": chunk_type,
        "chapter_code": chapter_code,
        "chapter_title": chapter_title,
        "chapter": chapter,
        "section_number": section_number,
        "section_title": section_title,
        "heading": heading,
        "heading_level": heading_level,
        "hierarchy": hierarchy,
        "pages": [p["page_idx"] for p in pages],
        "pdf_pages": [p["pdf_page"] for p in pages],
        "manual_pages": _unique_preserve([p.get("manual_page") for p in pages]),
        "headers": _unique_preserve([p.get("header") for p in pages]),
        "footers": _unique_preserve([p.get("footer") for p in pages]),
        "page_numbers": _unique_preserve([p.get("page_number") for p in pages]),
        "sources": _unique_preserve([p.get("source") for p in pages]),
        "page_sizes": _unique_preserve([p.get("page_size") for p in pages]),
    }
    return rec


def build_special_chunks(pages: list[dict], special_dir: Path) -> list[dict]:
    records: list[dict] = []
    for slug, default_heading in SPECIAL_ORDER:
        group = [
            p
            for p in pages
            if p.get("page_role") == "special" and p.get("special_slug") == slug
        ]
        if not group:
            continue
        rel_path = f"special/{slug}.md"
        content = "\n\n".join(p["content"].strip() for p in group if p["content"].strip())
        (special_dir / f"{slug}.md").write_text(content + "\n", encoding="utf-8")
        records.append(
            build_index_record(
                chunk_id=f"special_{slug}",
                chunk_file=rel_path,
                chunk_type="special",
                heading=default_heading,
                heading_level=1,
                pages=group,
            )
        )
    return records


def build_section_chunks(pages: list[dict], sections_dir: Path) -> list[dict]:
    pages_by_idx = {p["page_idx"]: p for p in pages}
    raw_sections: list[dict] = []
    cur: dict | None = None
    active_chapter: dict | None = None
    pending_intro: tuple[str, int] | None = None

    def flush_cur() -> None:
        nonlocal cur
        if cur is not None and any(ln.strip() for ln in cur["lines"]):
            raw_sections.append(cur)
        cur = None

    for page in pages:
        role = page.get("page_role", "body")
        if role in ("special", "memo", "excluded"):
            continue

        if role == "chapter_divider":
            flush_cur()
            active_chapter = {
                "chapter_code": page.get("chapter_code"),
                "chapter_title": page.get("chapter_title"),
                "chapter": page.get("chapter"),
            }
            intro = _extract_divider_intro(page["content"])
            pending_intro = (intro, page["page_idx"]) if intro else None
            continue

        # Body page
        if page.get("chapter_code"):
            active_chapter = {
                "chapter_code": page.get("chapter_code"),
                "chapter_title": page.get("chapter_title"),
                "chapter": page.get("chapter"),
            }

        # Separate content from the previous page with a blank line when continuing a section
        page_lines = page["content"].split("\n")
        if cur is not None and cur["lines"] and cur["lines"][-1].strip():
            first_nonempty = next((ln.strip() for ln in page_lines if ln.strip()), "")
            if first_nonempty and not SECTION_BAR_RE.match(first_nonempty):
                cur["lines"].append("")

        for line in page_lines:
            m = SECTION_BAR_RE.match(line.strip())
            if m:
                flush_cur()
                sec_num = m.group(1)
                sec_title = m.group(2).strip()
                lines_init = [line.strip()]
                pages_init = [page["page_idx"]]
                if pending_intro is not None:
                    intro_text, intro_pidx = pending_intro
                    lines_init.extend(["", intro_text])
                    pages_init.insert(0, intro_pidx)
                    pending_intro = None
                cur = {
                    "chapter_code": active_chapter["chapter_code"] if active_chapter else None,
                    "chapter_title": active_chapter["chapter_title"] if active_chapter else None,
                    "chapter": active_chapter["chapter"] if active_chapter else None,
                    "section_number": sec_num,
                    "section_title": sec_title,
                    "heading": line.strip(),
                    "lines": lines_init,
                    "pages": pages_init,
                }
            else:
                if cur is None:
                    # Only record non-empty preamble lines if they ever occur outside a section
                    if not line.strip():
                        continue
                    cur = {
                        "chapter_code": active_chapter["chapter_code"] if active_chapter else None,
                        "chapter_title": active_chapter["chapter_title"] if active_chapter else None,
                        "chapter": active_chapter["chapter"] if active_chapter else None,
                        "section_number": None,
                        "section_title": None,
                        "heading": None,
                        "lines": [],
                        "pages": [],
                    }
                cur["lines"].append(line)
                cur["pages"].append(page["page_idx"])

    flush_cur()

    records: list[dict] = []
    chap_seq: dict[str, int] = {}
    for sec in raw_sections:
        chap_code = sec["chapter_code"] or "X"
        chap_seq[chap_code] = chap_seq.get(chap_code, 0) + 1
        seq = chap_seq[chap_code]

        if sec["section_title"]:
            slug = slugify(sec["section_title"])
        elif sec["heading"]:
            slug = slugify(sec["heading"])
        else:
            slug = "preamble"

        chunk_id = f"{chap_code}_{seq:02d}_{slug}"
        rel_path = f"sections/{chunk_id}.md"
        content = "\n".join(sec["lines"]).strip()
        (sections_dir / f"{chunk_id}.md").write_text(content + "\n", encoding="utf-8")

        uniq_pages: list[dict] = []
        seen_pidx: set[int] = set()
        for pidx in sec["pages"]:
            if pidx not in seen_pidx:
                seen_pidx.add(pidx)
                uniq_pages.append(pages_by_idx[pidx])

        records.append(
            build_index_record(
                chunk_id=chunk_id,
                chunk_file=rel_path,
                chunk_type="section",
                heading=sec["heading"],
                heading_level=2 if sec["heading"] else None,
                pages=uniq_pages,
                chapter_code=sec["chapter_code"],
                chapter_title=sec["chapter_title"],
                chapter=sec["chapter"],
                section_number=sec["section_number"],
                section_title=sec["section_title"],
            )
        )
    return records


def _clean_md_dir(directory: Path) -> None:
    if not directory.exists():
        return
    for old_file in directory.glob("*.md"):
        old_file.unlink()


def build_chapter_summary(records: list[dict]) -> list[dict]:
    """Build a chapter -> sections tree for index.json readability."""
    chapters: dict[str, dict] = {}
    for rec in records:
        if rec.get("chunk_type") != "section":
            continue
        code = rec.get("chapter_code") or "UNKNOWN"
        entry = chapters.setdefault(
            code,
            {
                "chapter_code": code,
                "chapter_title": rec.get("chapter_title"),
                "chapter": rec.get("chapter"),
                "section_count": 0,
                "sections": [],
            },
        )
        entry["section_count"] += 1
        entry["sections"].append(
            {
                "chunk_id": rec["chunk_id"],
                "chunk_file": rec["chunk_file"],
                "section_number": rec.get("section_number"),
                "section_title": rec.get("section_title"),
                "manual_pages": rec.get("manual_pages", []),
                "pdf_pages": rec.get("pdf_pages", []),
            }
        )
    return list(chapters.values())


def run(parsed_dir: Path) -> list[dict]:
    jsonl_path = parsed_dir / "documents.jsonl"
    merged_path = parsed_dir / "merged.md"
    chunks_dir = parsed_dir / "chunks"
    special_dir = chunks_dir / "special"
    sections_dir = chunks_dir / "sections"
    index_jsonl_path = chunks_dir / "index.jsonl"
    index_json_path = chunks_dir / "index.json"

    pages = load_pages(jsonl_path)

    chunks_dir.mkdir(parents=True, exist_ok=True)
    special_dir.mkdir(parents=True, exist_ok=True)
    sections_dir.mkdir(parents=True, exist_ok=True)
    _clean_md_dir(special_dir)
    _clean_md_dir(sections_dir)

    # Write merged.md excluding blank MEMO noise pages
    merged_pages = [p for p in pages if p.get("page_role") != "memo" and p["content"].strip()]
    merged = "\n\n---\n\n".join(p["content"].strip() for p in merged_pages) + "\n"
    merged_path.write_text(merged, encoding="utf-8")

    records = build_special_chunks(pages, special_dir)
    records.extend(build_section_chunks(pages, sections_dir))

    with open(index_jsonl_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "document_metadata": {
            "source": pages[0]["source"] if pages else None,
            "total_pdf_pages": len(pages),
            "total_chunks": len(records),
            "special_chunks": sum(1 for r in records if r["chunk_type"] == "special"),
            "section_chunks": sum(1 for r in records if r["chunk_type"] == "section"),
            "excluded_pages": [
                {"page_idx": p["page_idx"], "pdf_page": p["pdf_page"], "reason": p.get("exclude_reason")}
                for p in pages
                if p.get("page_role") in ("memo", "excluded")
            ],
        },
        "chapters": build_chapter_summary(records),
        "chunks": records,
    }
    index_json_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Merged {len(merged_pages)} pages -> {merged_path}")
    print(
        f"Wrote {len(records)} chunks "
        f"({manifest['document_metadata']['special_chunks']} special, "
        f"{manifest['document_metadata']['section_chunks']} section) -> {chunks_dir}"
    )
    print(f"Wrote manifests -> {index_jsonl_path} & {index_json_path}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parsed-dir",
        default=str(DEFAULT_PARSED_DIR),
        help="Directory containing documents.jsonl",
    )
    args = parser.parse_args()
    run(Path(args.parsed_dir))


if __name__ == "__main__":
    main()
