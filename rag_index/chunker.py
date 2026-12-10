"""BGE-M3 token-aware hierarchical chunk splitting with parent heading context.

Splitting rules (measured with BAAI/bge-m3 tokenizer against MAX_CHUNK_TOKENS=2048):
  1. For each ## section chunk (or special chunk), count BGE-M3 tokens.
  2. If tokens <= MAX_CHUNK_TOKENS: keep as a single chunk.
  3. If tokens > MAX_CHUNK_TOKENS:
     a. Split ## section at ### headings (preserving any preamble before first ###).
     b. Prepend parent ## heading as breadcrumb prefix to each ### sub-chunk.
     c. If any ### sub-chunk still exceeds MAX_CHUNK_TOKENS:
        - Split at #### headings (preserving any preamble before first ####)
          with [##, ###] breadcrumb prefix.
        - If no #### headings exist (or a #### sub-chunk still overflows), fall back
          to paragraph/block-aware RecursiveCharacterTextSplitter sized to
          (MAX_CHUNK_TOKENS - prefix_overhead) so intact blocks (e.g. HTML tables)
          stay unbroken whenever possible.

CLI usage (from repo root):
    python -m rag_index.chunker
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .logging_config import logger
from .noise_filter import filter_noise
from .table_transformer import replace_html_tables_with_metadata
from .token_counter import count_tokens, get_tokenizer_name

HEADING4_RE = re.compile(r"^####\s+(.+)$")
HEADING3_RE = re.compile(r"^###\s+(.+)$")
HEADING2_RE = re.compile(r"^##\s+(.+)$")


# ---------------------------------------------------------------------------
# Index / chunk I/O
# ---------------------------------------------------------------------------


def load_index_records(index_jsonl: str | Path) -> list[dict]:
    records = []
    with open(index_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_chunks(records: list[dict]):
    """Yield one dict per (chunk_file, index record) with full metadata + content."""
    base = Path(config.CHUNKS_DIR)
    for rec in records:
        rel = rec.get("chunk_file")
        if not rel:
            continue
        path = base / rel
        if not path.exists():
            continue
        yield {
            **rec,
            "content": path.read_text(encoding="utf-8").strip(),
        }


def _slugify_part(text: str, max_len: int = 44) -> str:
    """Create a filesystem-safe slug for a sub-heading filename suffix."""
    t = re.sub(r"^#{1,6}\s+", "", text.strip())
    t = re.sub(r"^[▶•\-\*]\s*", "", t)
    t = re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_").lower()
    if len(t) > max_len:
        t = t[:max_len].rstrip("_")
    return t or "part"


def _strip_md_ext(rel_path: str) -> tuple[str, str]:
    """Split 'sections/A_01_foo.md' -> ('sections', 'A_01_foo')."""
    norm = rel_path.replace("\\", "/")
    if "/" in norm:
        folder, name = norm.rsplit("/", 1)
    else:
        folder, name = "", norm
    if name.endswith(".md"):
        name = name[:-3]
    return folder, name


def _make_child_chunk_file(parent_rel_path: str, suffix: str) -> str:
    folder, stem = _strip_md_ext(parent_rel_path)
    filename = f"{stem}__{suffix}.md"
    return f"{folder}/{filename}" if folder else filename


def _strip_leading_hashes(heading: str) -> str:
    return re.sub(r"^#{1,6}\s+", "", heading.strip()).strip()


# ---------------------------------------------------------------------------
# Noise pre-filtering & text formatting helpers
# ---------------------------------------------------------------------------


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        v_clean = (v or "").strip()
        if v_clean and v_clean not in seen:
            seen.add(v_clean)
            out.append(v_clean)
    return out


def _assign_table_metadata(chunk: dict, candidates: list[dict]) -> None:
    """Assign leaf-level table metadata based on which replaced tables actually appear in the chunk."""
    full_text = chunk.get("full_text") or ""
    matched: list[dict] = []
    for cand in candidates:
        rendered = (cand.get("rendered_keypoints") or "").strip()
        if not rendered:
            continue
        if rendered in full_text:
            matched.append(cand)
            continue
        # Fallback if a very large table was recursively split across multiple leaf chunks
        kp_lines = [ln.strip() for ln in rendered.splitlines() if ln.strip()]
        if any(ln in full_text for ln in kp_lines):
            matched.append(cand)

    if matched:
        chunk["has_table"] = True
        chunk["table_schema_types"] = _dedupe_preserve_order([m.get("schema_type", "") for m in matched])
        chunk["table_sidecars"] = _dedupe_preserve_order([m.get("sidecar_file", "") for m in matched])
        chunk["table_titles"] = _dedupe_preserve_order([m.get("table_title", "") for m in matched])
    else:
        chunk["has_table"] = False
        chunk["table_schema_types"] = None
        chunk["table_sidecars"] = None
        chunk["table_titles"] = None


def prefilter_content(chunk: dict) -> dict:
    """Apply noise filter and HTML-table keypoints replacement in-place and return chunk."""
    if config.NOISE_FILTER_ENABLED:
        chunk["content"] = filter_noise(chunk["content"]).strip()
    chunk["_matched_tables"] = []
    if config.TABLE_TRANSFORM_ENABLED and "<table" in chunk["content"].lower():
        transformed, matched = replace_html_tables_with_metadata(
            chunk["content"],
            tables_dir=config.TABLES_EXTRACTED_DIR,
        )
        if matched:
            chunk["content"] = transformed.strip()
            chunk["_matched_tables"] = matched
            logger.debug(
                "Replaced %d HTML table(s) with keypoints in %s",
                len(matched),
                chunk.get("chunk_file"),
            )
    return chunk


def _chapter_heading(chunk: dict) -> str | None:
    """Return top-level '# <CHAPTER>' heading for section chunks, or None for special chunks."""
    chapter = (chunk.get("chapter") or "").strip()
    if not chapter:
        return None
    return chapter if chapter.startswith("#") else f"# {chapter}"


def _chunk_text(chunk: dict) -> str:
    """Build full text for a chunk with top-level # chapter heading (if any), no duplicates."""
    chapter_h1 = _chapter_heading(chunk)
    heading = (chunk.get("heading") or "").strip()
    content = (chunk.get("content") or "").strip()
    body = content
    if heading and not content:
        body = heading
    elif heading and content:
        first_line = content.splitlines()[0].strip()
        if not (
            first_line == heading
            or _strip_leading_hashes(first_line).upper() == _strip_leading_hashes(heading).upper()
        ):
            body = f"{heading}\n\n{content}".strip()
    return _build_prefixed_text([chapter_h1] if chapter_h1 else [], body)


def _build_prefixed_text(ancestors: list[str], body: str) -> str:
    """Join non-empty ancestor breadcrumb headings with body text (prefix-only, no duplicates)."""
    parts: list[str] = []
    for h in ancestors:
        h_clean = (h or "").strip()
        if h_clean and (not parts or parts[-1] != h_clean):
            parts.append(h_clean)
    body_clean = (body or "").strip()
    if body_clean:
        # Avoid duplicating the last ancestor heading if body already starts with it
        first_line = body_clean.splitlines()[0].strip()
        if parts and first_line == parts[-1]:
            parts.pop()
        parts.append(body_clean)
    return "\n\n".join(parts).strip()


def _build_full_text_with_parent(
    parent_heading: str, content: str, next_heading: str | None = None
) -> str:
    """Backwards-compatible helper: prepend parent heading breadcrumb (prefix-only)."""
    _ = next_heading  # intentionally unused (prefix-only design avoids next-topic pollution)
    return _build_prefixed_text([parent_heading] if parent_heading else [], content)


def _strip_leading_heading_line(text: str, heading: str | None) -> str:
    """Remove a leading heading line matching `heading` from preamble/body text."""
    lines = text.splitlines()
    if not lines or not heading:
        return text.strip()
    first = lines[0].strip()
    if (
        first == heading.strip()
        or _strip_leading_hashes(first).upper() == _strip_leading_hashes(heading).upper()
    ):
        return "\n".join(lines[1:]).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Intact-block / recursive fallback splitter for token overflow
# ---------------------------------------------------------------------------


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=count_tokens,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)


def recursive_split_chunk(chunk: dict) -> list[dict]:
    """Split a leaf chunk that still exceeds MAX_CHUNK_TOKENS using BGE-M3 token counts.

    Sizes effective budget to (MAX_CHUNK_TOKENS - prefix_overhead) so intact blocks
    such as HTML tables stay whole whenever they fit within 2048 tokens.
    """
    ancestors: list[str] = list(chunk.get("ancestor_headings") or [])
    chapter_h1 = _chapter_heading(chunk)
    if chapter_h1 and (not ancestors or ancestors[0] != chapter_h1):
        ancestors.insert(0, chapter_h1)
    heading = (chunk.get("heading") or "").strip()
    if heading and (not ancestors or ancestors[-1] != heading):
        ancestors.append(heading)

    body = _strip_leading_heading_line(chunk.get("content", ""), heading)
    if not body:
        body = chunk.get("content", "").strip()

    prefix_text = _build_prefixed_text(ancestors, "")
    overhead = count_tokens(prefix_text) + 8 if prefix_text else 8

    # Prefer intact paragraph/table boundaries without overlap when HTML tables are present
    has_html_table = "<table" in body.lower()
    overlap = 0 if has_html_table else min(config.RECURSIVE_OVERLAP, 100)

    budget = min(config.MAX_CHUNK_TOKENS, max(config.RECURSIVE_CHUNK_SIZE, config.MAX_CHUNK_TOKENS))
    effective_size = max(256, budget - overhead)

    parts = _split_text(body, chunk_size=effective_size, overlap=overlap)

    # Tighten slightly if any prefixed part still edges past MAX_CHUNK_TOKENS
    for _ in range(3):
        if not parts:
            break
        worst = max(count_tokens(_build_prefixed_text(ancestors, p)) for p in parts)
        if worst <= config.MAX_CHUNK_TOKENS:
            break
        effective_size = max(128, effective_size - (worst - config.MAX_CHUNK_TOKENS) - 32)
        parts = _split_text(body, chunk_size=effective_size, overlap=overlap)

    if len(parts) <= 1:
        full_text = _build_prefixed_text(ancestors, body)
        return [{**chunk, "full_text": full_text, "token_count": count_tokens(full_text)}]

    root_parent_file = chunk.get("parent_chunk_file") or chunk["chunk_file"]
    root_parent_heading = chunk.get("parent_heading") or chunk.get("heading")

    result: list[dict] = []
    for i, text in enumerate(parts):
        full_text = _build_prefixed_text(ancestors, text)
        child_file = _make_child_chunk_file(chunk["chunk_file"], f"part{i:02d}")
        result.append(
            {
                **chunk,
                "parent_heading": root_parent_heading,
                "parent_chunk_file": root_parent_file,
                "ancestor_headings": ancestors,
                "chunk_file": child_file,
                "split_from": chunk["chunk_file"],
                "content": text.strip(),
                "full_text": full_text,
                "token_count": count_tokens(full_text),
            }
        )

    logger.debug(
        "Recursive split %s -> %d parts (effective_size=%d, overhead=%d, overlap=%d)",
        chunk["chunk_file"],
        len(result),
        effective_size,
        overhead,
        overlap,
    )
    return result


# ---------------------------------------------------------------------------
# #### (level-4) splitting
# ---------------------------------------------------------------------------


def split_at_h4(chunk: dict) -> list[dict]:
    """Split an oversized level-3 chunk at #### headings into level-4 sub-chunks.

    Preserves any preamble text before the first #### heading as a level-4 preamble chunk.
    """
    lines = chunk["content"].split("\n")
    h3_heading = chunk.get("heading")
    root_parent_file = chunk.get("parent_chunk_file") or chunk["chunk_file"]
    root_parent_heading = chunk.get("parent_heading")
    base_ancestors = list(chunk.get("ancestor_headings") or [])
    if h3_heading and (not base_ancestors or base_ancestors[-1] != h3_heading):
        base_ancestors.append(h3_heading)
    base_hierarchy = list(chunk.get("hierarchy") or [])

    starts: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = HEADING4_RE.match(line.strip())
        if m:
            starts.append((i, m.group(1).strip()))

    if not starts:
        return [chunk]

    children: list[dict] = []

    # Preserve preamble content before the first #### heading
    preamble = "\n".join(lines[: starts[0][0]]).strip()
    preamble = _strip_leading_heading_line(preamble, h3_heading)
    if preamble:
        full_text = _build_prefixed_text(base_ancestors, preamble)
        children.append(
            {
                **chunk,
                "chunk_type": "section",
                "heading_level": 4,
                "heading": h3_heading,
                "parent_heading": root_parent_heading,
                "parent_chunk_file": root_parent_file,
                "ancestor_headings": base_ancestors,
                "hierarchy": base_hierarchy,
                "chunk_file": _make_child_chunk_file(chunk["chunk_file"], "h4_00_preamble"),
                "split_from": chunk["chunk_file"],
                "content": preamble,
                "full_text": full_text,
                "token_count": count_tokens(full_text),
            }
        )

    for idx, (start_i, h4_title) in enumerate(starts, 1):
        end_i = starts[idx][0] if idx < len(starts) else len(lines)
        body = "\n".join(lines[start_i + 1 : end_i]).strip()
        h4_heading = f"#### {h4_title}"
        body_with_heading = f"{h4_heading}\n\n{body}".strip() if body else h4_heading
        full_text = _build_prefixed_text(base_ancestors, body_with_heading)
        slug = _slugify_part(h4_title)
        child_hierarchy = base_hierarchy + [h4_title]

        children.append(
            {
                **chunk,
                "chunk_type": "section",
                "heading_level": 4,
                "heading": h4_heading,
                "parent_heading": root_parent_heading,
                "parent_chunk_file": root_parent_file,
                "ancestor_headings": base_ancestors,
                "hierarchy": child_hierarchy,
                "chunk_file": _make_child_chunk_file(chunk["chunk_file"], f"h4_{idx:02d}_{slug}"),
                "split_from": chunk["chunk_file"],
                "content": body,
                "full_text": full_text,
                "token_count": count_tokens(full_text),
            }
        )

    if len(children) > 1:
        logger.debug("Split %s at #### -> %d sub-chunks", chunk["chunk_file"], len(children))
    return children


# ---------------------------------------------------------------------------
# Token overflow dispatcher
# ---------------------------------------------------------------------------


def handle_token_overflow(chunk: dict) -> list[dict]:
    """If a chunk exceeds MAX_CHUNK_TOKENS under BGE-M3, recursively split it.

    - Level-3 (###) chunks first try splitting at #### headings.
    - Level-4, special, or chunks without smaller headings fall back to
      paragraph/block-aware recursive splitting.
    """
    text = chunk.get("full_text") or _chunk_text(chunk)
    tokens = count_tokens(text)

    if tokens <= config.MAX_CHUNK_TOKENS:
        return [{**chunk, "full_text": text, "token_count": tokens}]

    level = chunk.get("heading_level")
    if level == 3:
        h4_parts = split_at_h4(chunk)
        if len(h4_parts) > 1:
            result: list[dict] = []
            for part in h4_parts:
                result.extend(handle_token_overflow(part))
            return result

    logger.info(
        "Chunk %s tokens=%d > %d (no smaller headings), splitting by paragraph/block",
        chunk["chunk_file"],
        tokens,
        config.MAX_CHUNK_TOKENS,
    )
    return recursive_split_chunk(chunk)


# ---------------------------------------------------------------------------
# ### (level-3) splitting with parent heading breadcrumb
# ---------------------------------------------------------------------------


def split_section_at_h3(section: dict) -> list[dict]:
    """Split an oversized level-2 section chunk at ### headings into level-3 sub-chunks."""
    lines = section["content"].split("\n")
    parent_heading = section.get("heading")  # e.g. "## 2. SAFE OPERATION OF YOUR TRACTOR"
    parent_chunk_file = section.get("chunk_file")
    chapter_h1 = _chapter_heading(section)
    base_ancestors = [h for h in (chapter_h1, parent_heading) if h]
    base_hierarchy = list(section.get("hierarchy") or [])

    starts: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = HEADING3_RE.match(line.strip())
        if m:
            starts.append((i, m.group(1).strip()))

    if not starts:
        return handle_token_overflow(section)

    children: list[dict] = []

    # Preserve preamble content before first ### (stripping leading ## section line)
    raw_preamble = "\n".join(lines[: starts[0][0]]).strip()
    preamble = _strip_leading_heading_line(raw_preamble, parent_heading)
    if preamble:
        preamble_full = _build_prefixed_text(base_ancestors, preamble)
        preamble_chunk = {
            **section,
            "chunk_type": "section",
            "heading_level": 3,
            "heading": None,
            "parent_heading": parent_heading,
            "parent_chunk_file": parent_chunk_file,
            "ancestor_headings": base_ancestors,
            "hierarchy": base_hierarchy,
            "chunk_file": _make_child_chunk_file(parent_chunk_file, "h3_00_preamble"),
            "split_from": parent_chunk_file,
            "content": preamble,
            "full_text": preamble_full,
            "token_count": count_tokens(preamble_full),
        }
        children.extend(handle_token_overflow(preamble_chunk))

    for idx, (start_i, h3_title) in enumerate(starts, 1):
        end_i = starts[idx][0] if idx < len(starts) else len(lines)
        body = "\n".join(lines[start_i + 1 : end_i]).strip()
        h3_heading = f"### {h3_title}"
        body_with_heading = f"{h3_heading}\n\n{body}".strip() if body else h3_heading
        full_text = _build_prefixed_text(base_ancestors, body_with_heading)
        slug = _slugify_part(h3_title)
        child_hierarchy = base_hierarchy + [h3_title]

        child = {
            **section,
            "chunk_type": "section",
            "heading_level": 3,
            "heading": h3_heading,
            "parent_heading": parent_heading,
            "parent_chunk_file": parent_chunk_file,
            "ancestor_headings": base_ancestors,
            "hierarchy": child_hierarchy,
            "chunk_file": _make_child_chunk_file(parent_chunk_file, f"h3_{idx:02d}_{slug}"),
            "split_from": parent_chunk_file,
            "content": body,
            "full_text": full_text,
            "token_count": count_tokens(full_text),
        }
        children.extend(handle_token_overflow(child))

    if len(children) > 1:
        logger.debug("Split %s -> %d sub-chunks", parent_chunk_file, len(children))
    return children


# ---------------------------------------------------------------------------
# Main chunk builder & processed output writer
# ---------------------------------------------------------------------------


def build_all_chunks(write_output: bool | None = None) -> list[dict]:
    """Build the full BGE-M3 token-bounded hierarchical chunk set."""
    records = load_index_records(config.INDEX_JSONL)
    logger.info(
        "Loaded %d index records from %s (tokenizer=%s, max_tokens=%d)",
        len(records),
        config.INDEX_JSONL,
        get_tokenizer_name(),
        config.MAX_CHUNK_TOKENS,
    )

    chunks: list[dict] = []
    kept_unsplit = 0
    split_sources = 0

    for doc in load_chunks(records):
        prefilter_content(doc)
        full_text = _chunk_text(doc)
        tokens = count_tokens(full_text)

        if tokens <= config.MAX_CHUNK_TOKENS:
            chunks.append({**doc, "full_text": full_text, "token_count": tokens})
            kept_unsplit += 1
        else:
            split_sources += 1
            if doc.get("chunk_type") == "section":
                chunks.extend(split_section_at_h3(doc))
            else:
                chunks.extend(handle_token_overflow({**doc, "full_text": full_text}))

    total = len(chunks)
    for i, chunk in enumerate(chunks, 1):
        full_text = chunk.get("full_text") or _chunk_text(chunk)
        tokens = count_tokens(full_text)
        chunk["full_text"] = full_text
        chunk["token_count"] = tokens
        candidates = chunk.pop("_matched_tables", None) or []
        _assign_table_metadata(chunk, candidates)
        logger.info(
            "Chunk %d/%d: %s (type=%s, level=%s, tokens=%d, has_table=%s)",
            i,
            total,
            chunk.get("chunk_file"),
            chunk.get("chunk_type"),
            chunk.get("heading_level"),
            tokens,
            chunk["has_table"],
        )

    over_limit = sum(1 for c in chunks if c["token_count"] > config.MAX_CHUNK_TOKENS)
    logger.info(
        "Summary: %d source chunks (%d unsplit, %d split) -> %d output chunks | over_limit=%d",
        len(records),
        kept_unsplit,
        split_sources,
        total,
        over_limit,
    )
    if over_limit:
        logger.warning("%d chunks still exceed %d BGE-M3 tokens after splitting", over_limit, config.MAX_CHUNK_TOKENS)

    should_write = config.WRITE_PROCESSED_CHUNKS if write_output is None else write_output
    if should_write:
        try:
            write_processed_chunks(chunks)
        except Exception as e:
            logger.error("Failed to write processed chunks: %s", e)

    return chunks


def write_processed_chunks(chunks: list[dict], base_dir: Path | None = None) -> None:
    """Write all processed chunks (.md) plus index.jsonl and index.json manifests."""
    if base_dir is None:
        base_dir = Path(config.PROCESSED_CHUNKS_DIR)

    base_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("sections", "special"):
        sub_dir = base_dir / sub
        if sub_dir.exists():
            for old_file in sub_dir.glob("*.md"):
                old_file.unlink()

    written = 0
    index_records: list[dict] = []

    for chunk in chunks:
        rel_path = chunk["chunk_file"].replace("\\", "/")
        out_path = base_dir / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        content = (chunk.get("full_text") or chunk.get("content") or "").strip()
        out_path.write_text(content + "\n", encoding="utf-8")
        written += 1

        token_count = chunk.get("token_count")
        if token_count is None:
            token_count = count_tokens(content)

        rec: dict = {
            "chunk_file": rel_path,
            "chunk_type": chunk.get("chunk_type"),
            "chapter_code": chunk.get("chapter_code"),
            "chapter_title": chunk.get("chapter_title"),
            "chapter": chunk.get("chapter"),
            "section_number": chunk.get("section_number"),
            "section_title": chunk.get("section_title"),
            "hierarchy": chunk.get("hierarchy", []),
            "heading": chunk.get("heading"),
            "heading_level": chunk.get("heading_level"),
            "parent_heading": chunk.get("parent_heading"),
            "parent_chunk_file": chunk.get("parent_chunk_file"),
            "split_from": chunk.get("split_from"),
            "pages": chunk.get("pages", []),
            "pdf_pages": chunk.get("pdf_pages", []),
            "manual_pages": chunk.get("manual_pages", []),
            "headers": chunk.get("headers", []),
            "footers": chunk.get("footers", []),
            "page_numbers": chunk.get("page_numbers", []),
            "sources": chunk.get("sources", []),
            "page_sizes": chunk.get("page_sizes", []),
            "token_count": token_count,
            "has_table": bool(chunk.get("has_table", False)),
        }
        if rec["has_table"]:
            if chunk.get("table_schema_types"):
                rec["table_schema_types"] = list(chunk["table_schema_types"])
            if chunk.get("table_sidecars"):
                rec["table_sidecars"] = list(chunk["table_sidecars"])
            if chunk.get("table_titles"):
                rec["table_titles"] = list(chunk["table_titles"])
        index_records.append(rec)

    index_jsonl_path = base_dir / "index.jsonl"
    with open(index_jsonl_path, "w", encoding="utf-8") as f:
        for rec in index_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    token_counts = [r["token_count"] for r in index_records]
    level_counts: dict[str, int] = {}
    for r in index_records:
        key = str(r.get("heading_level"))
        level_counts[key] = level_counts.get(key, 0) + 1

    manifest = {
        "chunking_metadata": {
            "tokenizer": get_tokenizer_name(),
            "max_chunk_tokens": config.MAX_CHUNK_TOKENS,
            "total_chunks": len(index_records),
            "chunks_with_tables": sum(1 for r in index_records if r.get("has_table")),
            "by_heading_level": level_counts,
            "token_stats": {
                "min": min(token_counts) if token_counts else 0,
                "max": max(token_counts) if token_counts else 0,
                "avg": round(sum(token_counts) / len(token_counts), 1) if token_counts else 0,
                "total": sum(token_counts),
                "over_limit": sum(1 for t in token_counts if t > config.MAX_CHUNK_TOKENS),
            },
        },
        "chunks": index_records,
    }
    index_json_path = base_dir / "index.json"
    index_json_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    logger.info("Wrote %d processed chunks to %s", written, base_dir)
    logger.info("Wrote manifests -> %s & %s", index_jsonl_path, index_json_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override MAX_CHUNK_TOKENS (default from config: 2048)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override PROCESSED_CHUNKS_DIR (default: output/parsed/chunks_processed)",
    )
    args = parser.parse_args()

    if args.max_tokens is not None:
        config.MAX_CHUNK_TOKENS = args.max_tokens
    if args.output_dir is not None:
        config.PROCESSED_CHUNKS_DIR = args.output_dir

    build_all_chunks(write_output=True)


if __name__ == "__main__":
    main()
