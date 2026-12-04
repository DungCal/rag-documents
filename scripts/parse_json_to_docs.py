"""Convert MinerU middle.json into chapter- and section-aware LangChain Documents.

Preserves MinerU's rich Markdown formatting (image OCR/VLM <details>, HTML tables
for rowspan/colspan, chart tables, inline equations) while using page/bbox metadata
to accurately detect:
  - Chapter divider pages (e.g. "A. GENERAL INFORMATION")
  - Grey rounded section bars (e.g. "1. EXTERIOR VIEW", "1. SPECIFICATIONS")
  - Sub-headings (▶ -> ###, •/-/<...> / mixed-case numbered -> ####)
  - Admonition boxes (DANGER / WARNING / CAUTION / IMPORTANT -> blockquotes)
  - Blank MEMO OCR-noise pages, special front-matter pages, and excluded pages
  - Multi-column pre-banner continuations (e.g. p014 column 1 before 5. OWNER ASSISTANCE)

Usage:
    python scripts/parse_json_to_docs.py
    python scripts/parse_json_to_docs.py --input path/to/middle.json --output output/parsed
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
from html.parser import HTMLParser
from pathlib import Path

from langchain_core.documents import Document

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    REPO_ROOT
    / "output"
    / "pipeline_0812_effort-high"
    / "t130sp_na_operator_manual"
    / "hybrid_ocr"
    / "t130sp_na_operator_manual_middle.json"
)
DEFAULT_OUTPUT = REPO_ROOT / "output" / "parsed"

CHAPTER_DIVIDER_RE = re.compile(r"^([A-K])\.\s+(.+)$")
GREY_SECTION_RE = re.compile(r"^(\d+)\.\s+(.+)$")
TRIANGLE_RE = re.compile(r"^▶\s*")
BULLET_HEADING_RE = re.compile(r"^[•\-\*]\s+")
ANGLE_HEADING_RE = re.compile(r"^<[^>]+>$")
ADMONITION_WORDS = {"IMPORTANT", "WARNING", "DANGER", "CAUTION", "NOTE"}

# Running header icon glyphs emitted by MinerU OCR alongside chapter names.
HEADER_ICON_TOKENS = {"#", "!", "+", "6", "图", "[图形图标]", "|"}

SPECIAL_HEADER_MAP = {
    "FOREWORD": ("foreword", "FOREWORD"),
    "WARNING SIGNS": ("warning_signs", "WARNING SIGNS"),
    "TABLE OF CONTENTS": ("table_of_contents", "TABLE OF CONTENTS"),
}


# ---------------------------------------------------------------------------
# Span / line text helpers
# ---------------------------------------------------------------------------


def _image_md_path(path: str) -> str:
    p = path.strip()
    if not p:
        return p
    if p.startswith(("images/", "http://", "https://", "/")):
        return p
    return f"images/{p}"


def extract_line_text(line: dict) -> str:
    """Reconstruct a single MinerU line, preserving inline_equation spans."""
    pieces: list[str] = []
    for span in line.get("spans", []):
        stype = span.get("type")
        content = (span.get("content") or "").strip()
        if not content:
            continue
        if stype == "inline_equation":
            pieces.append(f"${content}$")
        else:
            pieces.append(content)
    return " ".join(pieces).strip()


def extract_block_text(block: dict, sep: str = " ") -> str:
    """Extract joined text across all lines of a leaf block."""
    lines = [extract_line_text(ln) for ln in block.get("lines", [])]
    lines = [ln for ln in lines if ln]
    return sep.join(lines).strip()


# ---------------------------------------------------------------------------
# Section & heading classification
# ---------------------------------------------------------------------------


def is_grey_section_bar(text: str, bbox: list[float], btype: str) -> bool:
    """Return True if a title or table_caption block is a grey rounded section bar.

    Matches all 57 section bars across Chapters A-J (including mid-page banners
    like 3. CLUTCH TROUBLESHOOTING and table_caption 1. SPECIFICATIONS on p235)
    while excluding TOC entries and mixed-case numbered sub-steps.
    """
    t = text.strip()
    if not GREY_SECTION_RE.match(t):
        return False
    # Exclude TOC dotted entries / chapter-page suffix lines
    if "...." in t or "····" in t or re.search(r"[A-K]\s*-\s*\d+$", t):
        return False
    # Grey section bars are ALL CAPS (allowing plural/possessive 's in "DOs & DON'Ts")
    stripped_s = re.sub(r"(?<=[A-Z'])s\b", "", t)
    if any(ch.islower() for ch in stripped_s):
        return False
    if not bbox or len(bbox) < 4:
        return False
    x0, y0 = bbox[0], bbox[1]
    return (35 <= y0 <= 56) or (x0 < 60 and btype == "title")


def is_admonition_title(block: dict) -> bool:
    if block.get("type") != "title":
        return False
    return extract_block_text(block).upper() in ADMONITION_WORDS


def is_small_badge_icon(block: dict) -> bool:
    """Detect tiny standalone warning/info icon images inside admonition boxes."""
    if block.get("type") != "image" or block.get("sub_type") is not None:
        return False
    bbox = block.get("bbox")
    if not bbox or len(bbox) < 4:
        return False
    area = max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])
    if area > 1200:
        return False
    # Ensure it has no OCR/VLM text content
    for sub in block.get("blocks", []):
        for ln in sub.get("lines", []):
            for sp in ln.get("spans", []):
                if (sp.get("content") or "").strip():
                    return False
    return True


def format_heading(text: str, bbox: list[float], btype: str, page_role: str) -> str:
    """Format a heading block according to the PDF's visual hierarchy."""
    t = text.strip()
    if page_role == "chapter_divider" and CHAPTER_DIVIDER_RE.match(t):
        return f"# {t}"
    if page_role == "body" and is_grey_section_bar(t, bbox, btype):
        return f"## {t}"
    if TRIANGLE_RE.match(t):
        return f"### {t}"
    if BULLET_HEADING_RE.match(t) or ANGLE_HEADING_RE.match(t):
        return f"#### {t}"
    if GREY_SECTION_RE.match(t):
        # Mixed-case or non-banner numbered sub-heading (e.g. "1. Windshield wiper switch")
        return f"#### {t}"
    if page_role == "special":
        return f"## {t}"
    return f"#### {t}"


# ---------------------------------------------------------------------------
# HTML table handling
# ---------------------------------------------------------------------------


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell: list[str] = []
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
            self._in_cell = True
        elif tag == "img" and self._in_cell:
            src = dict(attrs).get("src", "")
            if src:
                self._cell.append(f"![]({_image_md_path(src)})")

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._row.append("".join(self._cell).strip())
            self._in_cell = False
        elif tag == "tr":
            if self._row:
                self.rows.append(self._row)

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


def _normalize_html_img_srcs(html: str) -> str:
    return re.sub(
        r'(<img\s+[^>]*src=")([^"]+)(")',
        lambda m: f'{m.group(1)}{_image_md_path(m.group(2))}{m.group(3)}',
        html,
    )


def html_table_to_md(html: str) -> str:
    """Keep raw HTML when rowspan/colspan is present; convert simple tables to Markdown."""
    if re.search(r"\b(rowspan|colspan)\s*=", html, re.IGNORECASE):
        return _normalize_html_img_srcs(html)

    p = _TableParser()
    p.feed(html)
    rows = p.rows
    if not rows:
        return _normalize_html_img_srcs(html)
    widths = max(len(r) for r in rows)
    out = []
    for i, row in enumerate(rows):
        row = [re.sub(r"\s+", " ", c).replace("|", "\\|").strip() for c in row]
        row = row + [""] * (widths - len(row))
        out.append("| " + " | ".join(row) + " |")
        if i == 0:
            out.append("| " + " | ".join(["---"] * widths) + " |")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Block rendering
# ---------------------------------------------------------------------------


def _render_details(summary: str, content: str) -> str:
    return f"<details>\n<summary>{summary}</summary>\n\n{content.strip()}\n</details>"


def _render_blockquote(label: str, body_parts: list[str]) -> str:
    lines = [f"> **{label}**"]
    if body_parts:
        lines.append(">")
        for part in body_parts:
            for ln in part.splitlines():
                lines.append(f"> {ln}" if ln.strip() else ">")
    return "\n".join(lines)


def _reorder_pre_banner_columns(blocks: list[dict], page_role: str) -> list[dict]:
    """If a grey section bar starts in column 2/3 (e.g. p014 at x0=233),
    emit left-column blocks (x1 <= banner_x0) before the banner so they remain
    attached to the preceding section.
    """
    if page_role != "body" or not blocks:
        return blocks

    banner_idx = None
    banner_x0 = None
    for i, b in enumerate(blocks):
        if b.get("type") == "title":
            t = extract_block_text(b)
            if is_grey_section_bar(t, b.get("bbox", []), "title") and b["bbox"][0] > 100:
                banner_idx = i
                banner_x0 = b["bbox"][0]
                break

    if banner_idx is None or banner_x0 is None:
        return blocks

    before: list[dict] = []
    after: list[dict] = []
    for i, b in enumerate(blocks):
        if i == banner_idx:
            after.append(b)
            continue
        bbox = b.get("bbox")
        if bbox and len(bbox) >= 4 and bbox[2] <= banner_x0:
            before.append(b)
        else:
            after.append(b)
    return before + after


def render_block(block: dict, page_role: str) -> list[str]:
    """Render a single MinerU para_block into Markdown parts."""
    texts: list[str] = []
    btype = block.get("type")

    if btype == "title":
        t = extract_block_text(block)
        if t:
            texts.append(format_heading(t, block.get("bbox", []), "title", page_role))

    elif btype == "text":
        t = extract_block_text(block, sep="\n")
        if t:
            texts.append(t)

    elif btype == "list":
        item_lines = []
        for sub in block.get("blocks", []):
            item_lines.extend(render_block(sub, page_role))
        if item_lines:
            texts.append("\n".join(item_lines))

    elif btype == "table":
        sub_blocks = block.get("blocks", [])
        # Skip cross-page merged table stubs whose rows were moved to an earlier page
        body_subs = [sb for sb in sub_blocks if sb.get("type") == "table_body"]
        if body_subs and all(
            sb.get("lines_deleted") and not sb.get("lines") for sb in body_subs
        ):
            return []

        for sub in sub_blocks:
            stype = sub.get("type")
            if stype == "table_caption":
                t = extract_block_text(sub)
                if t:
                    if page_role == "body" and is_grey_section_bar(
                        t, sub.get("bbox", []), "table_caption"
                    ):
                        texts.append(f"## {t}")
                    elif TRIANGLE_RE.match(t):
                        texts.append(f"### {t}")
                    else:
                        texts.append(f"**{t}**")
            elif stype == "table_body":
                for line in sub.get("lines", []):
                    for span in line.get("spans", []):
                        html = span.get("html")
                        if html:
                            texts.append(html_table_to_md(html))
                        elif (span.get("content") or "").strip():
                            texts.append(span["content"].strip())
            elif stype == "table_footnote":
                t = extract_block_text(sub, sep="\n")
                if t:
                    texts.append(t)

    elif btype == "chart":
        sub_type = block.get("sub_type") or "chart"
        for sub in block.get("blocks", []):
            for line in sub.get("lines", []):
                for span in line.get("spans", []):
                    img = span.get("image_path")
                    if img:
                        texts.append(f"![]({_image_md_path(img)})")
                    content = (span.get("content") or "").strip()
                    if content:
                        texts.append(_render_details(sub_type, content))

    elif btype == "image":
        sub_type = block.get("sub_type")
        for sub in block.get("blocks", []):
            stype = sub.get("type")
            if stype == "image_caption":
                t = extract_block_text(sub)
                if t:
                    texts.append(
                        format_heading(t, sub.get("bbox", []), "image_caption", page_role)
                    )
            elif stype == "image_body":
                for line in sub.get("lines", []):
                    for span in line.get("spans", []):
                        img = span.get("image_path")
                        if img:
                            texts.append(f"![]({_image_md_path(img)})")
                        content = (span.get("content") or "").strip()
                        if content:
                            texts.append(_render_details(sub_type or "image", content))
            elif stype == "image_footnote":
                t = extract_block_text(sub, sep="\n")
                if t:
                    texts.append(t)

    return texts


def render_page_blocks(blocks: list[dict], page_role: str) -> str:
    """Render all blocks on a page, handling column order and admonition boxes."""
    ordered = _reorder_pre_banner_columns(blocks, page_role)
    parts: list[str] = []
    i = 0
    n = len(ordered)
    while i < n:
        blk = ordered[i]

        # Skip tiny standalone warning badge icon immediately preceding an admonition title
        if (
            is_small_badge_icon(blk)
            and i + 1 < n
            and is_admonition_title(ordered[i + 1])
        ):
            i += 1
            continue

        # Fold admonition title + its body block into a Markdown blockquote
        if is_admonition_title(blk):
            label = extract_block_text(blk).upper()
            body_parts: list[str] = []
            if i + 1 < n and ordered[i + 1].get("type") in ("text", "list"):
                # Verify same column horizontally before folding
                t_box = blk.get("bbox") or [0, 0, 0, 0]
                b_box = ordered[i + 1].get("bbox") or [0, 0, 0, 0]
                if abs(b_box[0] - t_box[0]) < 80:
                    body_parts = render_block(ordered[i + 1], page_role)
                    i += 1
            parts.append(_render_blockquote(label, body_parts))
            i += 1
            continue

        parts.extend(render_block(blk, page_role))
        i += 1

    return "\n\n".join(p for p in parts if p.strip())


# ---------------------------------------------------------------------------
# Page classification & metadata extraction
# ---------------------------------------------------------------------------


def _clean_header_tokens(raw_headers: list[str]) -> str:
    kept = []
    for h in raw_headers:
        t = h.strip()
        if not t or t in HEADER_ICON_TOKENS:
            continue
        kept.append(t)
    return " ".join(kept).strip()


def _extract_manual_page(
    chapter_code: str | None,
    page_numbers: list[str],
    footers: list[str],
    asides: list[str],
) -> str | None:
    """Normalize mirrored left/right page chrome into canonical '<CHAPTER>-<NUM>'."""
    # Find chapter letter from active chapter_code, asides, footers, or page_numbers
    chap = chapter_code
    if not chap:
        for src in asides + footers + page_numbers:
            m = re.search(r"\b([A-K])\b", src.upper())
            if m:
                chap = m.group(1)
                break

    # Extract numeric page number from page_numbers first, falling back to footers
    num = None
    for src in page_numbers + footers:
        m = re.search(r"\b(\d+)\b", src)
        if m:
            num = m.group(1)
            break

    if chap and num:
        return f"{chap}-{num}"
    if num:
        return num
    return None


def classify_and_extract_metadata(
    page: dict, source: str, active_chapter: dict | None
) -> tuple[dict, dict | None]:
    """Extract page metadata, classify page_role, and update active chapter context."""
    headers, footers, page_numbers, asides = [], [], [], []
    for b in page.get("discarded_blocks", []):
        content = extract_block_text(b)
        if not content:
            continue
        t = b.get("type")
        if t == "header":
            headers.append(content)
        elif t == "footer":
            footers.append(content)
        elif t == "page_number":
            page_numbers.append(content)
        elif t == "aside_text":
            asides.append(content)

    header_clean = _clean_header_tokens(headers)
    header_upper = header_clean.upper()
    blocks = page.get("para_blocks") or page.get("preproc_blocks") or []

    # Inspect first title and first block text for empty-header pages
    first_block_text = extract_block_text(blocks[0]) if blocks else ""
    first_title_text = ""
    for b in blocks:
        if b.get("type") == "title":
            first_title_text = extract_block_text(b)
            break

    page_role = "body"
    special_slug: str | None = None
    special_heading: str | None = None
    exclude_reason: str | None = None
    new_chapter = active_chapter

    # 1. Special front-matter pages (by header or empty-header TOC p002)
    if header_upper in SPECIAL_HEADER_MAP:
        page_role = "special"
        special_slug, special_heading = SPECIAL_HEADER_MAP[header_upper]
    elif not header_clean and first_title_text.upper() == "TABLE OF CONTENTS":
        page_role = "special"
        special_slug, special_heading = SPECIAL_HEADER_MAP["TABLE OF CONTENTS"]

    # 2. Blank MEMO pages (p047, p125, p233)
    elif not header_clean and first_block_text.upper() == "MEMO":
        page_role = "memo"
        exclude_reason = "memo"

    # 3. Excluded pages: K. INDEX body pages & Back Cover
    elif header_upper == "INDEX":
        page_role = "excluded"
        exclude_reason = "index"
    elif header_upper == "TYM":
        page_role = "excluded"
        exclude_reason = "back_cover"

    # 4. Chapter divider pages (e.g. "A. GENERAL INFORMATION" .. "K. INDEX")
    elif not header_clean and CHAPTER_DIVIDER_RE.match(first_title_text):
        m = CHAPTER_DIVIDER_RE.match(first_title_text)
        assert m is not None
        chap_code = m.group(1)
        chap_title = m.group(2).strip()
        page_role = "chapter_divider"
        new_chapter = {
            "chapter_code": chap_code,
            "chapter_title": chap_title,
            "chapter": f"{chap_code}. {chap_title}",
        }

    chap_code = new_chapter["chapter_code"] if new_chapter else None
    manual_page = (
        _extract_manual_page(chap_code, page_numbers, footers, asides)
        if page_role == "body"
        else None
    )

    md: dict = {
        "page_idx": page.get("page_idx"),
        "pdf_page": (page.get("page_idx") or 0) + 1,
        "source": source,
        "page_size": page.get("page_size"),
        "page_role": page_role,
    }
    if header_clean:
        md["header"] = header_clean
    if headers:
        md["header_raw"] = " ".join(headers)
    if footers:
        md["footer"] = " ".join(footers)
    if page_numbers:
        md["page_number"] = " ".join(page_numbers)
    if asides:
        md["aside_text"] = " ".join(asides)
    if manual_page:
        md["manual_page"] = manual_page
    if special_slug:
        md["special_slug"] = special_slug
        md["special_heading"] = special_heading
    if exclude_reason:
        md["exclude_reason"] = exclude_reason
    if new_chapter and page_role in ("chapter_divider", "body"):
        md["chapter_code"] = new_chapter["chapter_code"]
        md["chapter_title"] = new_chapter["chapter_title"]
        md["chapter"] = new_chapter["chapter"]

    return md, new_chapter


def page_to_document(
    page: dict, source: str, active_chapter: dict | None
) -> tuple[Document, dict | None]:
    md, next_chapter = classify_and_extract_metadata(page, source, active_chapter)
    blocks = page.get("para_blocks") or page.get("preproc_blocks") or []
    content = render_page_blocks(blocks, md["page_role"])
    return Document(page_content=content, metadata=md), next_chapter


def json_to_documents(json_path: str | Path, limit: int | None = None) -> list[Document]:
    json_path = Path(json_path)
    source = json_path.stem
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    pages = data["pdf_info"]
    if limit is not None:
        pages = pages[:limit]
    docs: list[Document] = []
    active_chapter: dict | None = None
    for page in pages:
        doc, active_chapter = page_to_document(page, source, active_chapter)
        docs.append(doc)
    return docs


def save_documents(docs: list[Document], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "documents.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(
                json.dumps(
                    {"page_content": d.page_content, "metadata": d.metadata},
                    ensure_ascii=False,
                )
                + "\n"
            )
    with open(out_dir / "documents.pkl", "wb") as f:
        pickle.dump(docs, f)
    md_dir = out_dir / "markdown"
    md_dir.mkdir(parents=True, exist_ok=True)
    for d in docs:
        idx = d.metadata.get("page_idx", 0)
        (md_dir / f"page_{idx:03d}.md").write_text(d.page_content, encoding="utf-8")
    print(f"Saved {len(docs)} docs to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", nargs="?", default=None, help="Path to MinerU middle.json")
    parser.add_argument("limit_pos", nargs="?", type=int, default=None, help="Optional page limit")
    parser.add_argument("--input", "-i", dest="input_path", default=None, help="Path to MinerU middle.json")
    parser.add_argument("--output", "-o", dest="output_dir", default=str(DEFAULT_OUTPUT), help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Optional page limit")
    args = parser.parse_args()

    src = args.input_path or args.src or str(DEFAULT_INPUT)
    limit = args.limit if args.limit is not None else args.limit_pos

    docs = json_to_documents(src, limit=limit)
    save_documents(docs, args.output_dir)
    print(f"Parsed {len(docs)} documents")


if __name__ == "__main__":
    main()
