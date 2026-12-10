"""Pure-stdlib HTML table detection, hashing, sidecar loading, and keypoints replacement.

Replaces raw HTML ``<table>...</table>`` blocks in chunk text with clean,
self-contained factual ``keypoints`` sentences loaded from domain-specific JSON
sidecars under ``output/parsed/tables_extracted/``.

Lookup is content-addressed by the SHA-256 hash of each normalized HTML table,
so it works identically whether applied to source sections in
``output/parsed/chunks/`` (inside ``rag_index/chunker.py``) or directly to
processed chunks in ``output/parsed/chunks_processed/``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path

logger = logging.getLogger("rag_index.table_transformer")

DEFAULT_TABLES_EXTRACTED_DIR = os.getenv("TABLES_EXTRACTED_DIR", "output/parsed/tables_extracted")

HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
HTML_TABLE_TAG_RE = re.compile(r"</?(?:table|tr|td|th|thead|tbody|tfoot)\b", re.IGNORECASE)

_TABLE_CACHE: dict[Path, dict[str, dict]] = {}


def normalize_table_html(html: str) -> str:
    """Normalize whitespace inside a raw HTML table for stable content hashing."""
    return re.sub(r"\s+", " ", html.strip())


def table_html_sha256(html: str) -> str:
    """Return the SHA-256 hex digest of a normalized HTML table block."""
    normalized = normalize_table_html(html)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def find_html_tables(text: str) -> list[str]:
    """Return all raw ``<table>...</table>`` blocks in ``text`` in document order."""
    return HTML_TABLE_RE.findall(text)


def has_html_table_tags(text: str) -> bool:
    """Return True if ``text`` contains any raw HTML table tags."""
    return bool(HTML_TABLE_TAG_RE.search(text))


def clear_table_cache() -> None:
    """Clear the in-memory sidecar cache (useful for tests or after writing new JSONs)."""
    _TABLE_CACHE.clear()


def load_extracted_tables(
    tables_dir: str | Path | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, dict]:
    """Load all extracted table JSON sidecars and index table entries by ``table_sha256``.

    Returns a mapping ``{table_sha256: table_entry_dict}``. Each entry also has
    ``_sidecar_file`` attached for diagnostics.
    """
    base = Path(tables_dir if tables_dir is not None else DEFAULT_TABLES_EXTRACTED_DIR)
    resolved = base.resolve()
    if use_cache and resolved in _TABLE_CACHE:
        return _TABLE_CACHE[resolved]

    table_map: dict[str, dict] = {}
    if not base.exists():
        logger.warning("Extracted tables directory does not exist: %s", base)
        return table_map

    for json_path in sorted(base.glob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        tables = data.get("tables")
        if not isinstance(tables, list):
            raise ValueError(f"Sidecar {json_path} missing list field 'tables'")
        for entry in tables:
            sha = entry.get("table_sha256")
            if not sha or not isinstance(sha, str):
                raise ValueError(f"Sidecar {json_path} has table entry missing 'table_sha256'")
            enriched = {
                **entry,
                "_sidecar_file": json_path.name,
                "_schema_type": data.get("schema_type"),
            }
            if sha in table_map:
                logger.warning(
                    "Duplicate table_sha256 %s in %s (already loaded from %s)",
                    sha[:12],
                    json_path.name,
                    table_map[sha].get("_sidecar_file"),
                )
            table_map[sha] = enriched

    if use_cache:
        _TABLE_CACHE[resolved] = table_map
    return table_map


def render_keypoints(table_entry: dict) -> str:
    """Render a table entry's ``keypoints`` as clean bulleted sentences (no Markdown tables)."""
    raw_keypoints = table_entry.get("keypoints") or []
    keypoints = [str(kp).strip() for kp in raw_keypoints if str(kp).strip()]
    if not keypoints:
        raise ValueError(
            f"Table entry {table_entry.get('table_title')!r} "
            f"(sidecar={table_entry.get('_sidecar_file')!r}) has no keypoints"
        )
    return "\n".join(f"- {kp}" for kp in keypoints)


def replace_html_tables_with_metadata(
    text: str,
    table_map: dict[str, dict] | None = None,
    *,
    tables_dir: str | Path | None = None,
    strict: bool = False,
) -> tuple[str, list[dict]]:
    """Replace every matched ``<table>...</table>`` block in ``text`` with rendered keypoints
    and return metadata records for every matched table.

    Args:
        text: Input Markdown chunk text.
        table_map: Optional pre-loaded ``{sha256: table_entry}`` mapping.
        tables_dir: Directory to load sidecar JSONs from if ``table_map`` is None.
        strict: If True, raise ``KeyError`` when an HTML table has no matching sidecar.

    Returns:
        Tuple of ``(transformed_text, matched_tables)`` where each item in
        ``matched_tables`` has ``table_sha256``, ``table_title``, ``schema_type``,
        ``sidecar_file``, and ``rendered_keypoints``.
    """
    if "<table" not in text.lower():
        return text, []

    mapping = table_map if table_map is not None else load_extracted_tables(tables_dir)
    matched: list[dict] = []

    def _sub(match: re.Match[str]) -> str:
        raw_html = match.group(0)
        sha = table_html_sha256(raw_html)
        entry = mapping.get(sha)
        if entry is None:
            msg = f"No extracted table sidecar found for table_sha256={sha}"
            if strict:
                raise KeyError(msg)
            logger.warning("%s; leaving raw HTML table unchanged", msg)
            return raw_html
        rendered = render_keypoints(entry)
        matched.append(
            {
                "table_sha256": sha,
                "table_title": str(entry.get("table_title") or "").strip(),
                "schema_type": str(entry.get("_schema_type") or "").strip(),
                "sidecar_file": str(entry.get("_sidecar_file") or "").strip(),
                "rendered_keypoints": rendered,
            }
        )
        return rendered

    transformed = HTML_TABLE_RE.sub(_sub, text)
    return transformed, matched


def replace_html_tables_in_text(
    text: str,
    table_map: dict[str, dict] | None = None,
    *,
    tables_dir: str | Path | None = None,
    strict: bool = False,
) -> tuple[str, int]:
    """Replace every matched ``<table>...</table>`` block in ``text`` with rendered keypoints.

    Args:
        text: Input Markdown chunk text.
        table_map: Optional pre-loaded ``{sha256: table_entry}`` mapping.
        tables_dir: Directory to load sidecar JSONs from if ``table_map`` is None.
        strict: If True, raise ``KeyError`` when an HTML table has no matching sidecar.

    Returns:
        Tuple of ``(transformed_text, replaced_count)``.
    """
    transformed, matched = replace_html_tables_with_metadata(
        text,
        table_map=table_map,
        tables_dir=tables_dir,
        strict=strict,
    )
    return transformed, len(matched)
