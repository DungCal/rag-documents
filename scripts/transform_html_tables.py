"""Filter, extract, apply, and verify HTML-table transformations for RAG chunks.

Pure Python standard-library CLI supporting four workflows:
  1. ``--scan``        List all .md chunks containing raw HTML tables & sidecar status.
  2. ``--extract-llm`` Call an OpenAI-compatible LLM endpoint using
                       ``schema/extraction_table_prompt.txt`` (plus optional domain hints
                       from ``schema/tractor_json_schema.json``) for future PDF manuals.
  3. ``--apply``       Replace HTML tables in target .md chunks with rendered ``keypoints``
                       from ``output/parsed/tables_extracted/*.json``.
  4. ``--verify``      Validate all JSON sidecars, verify SHA-256 coverage against source
                       tables, and assert zero raw HTML table tags remain in processed chunks.

Examples (from repo root):
    python scripts/transform_html_tables.py --scan
    python scripts/transform_html_tables.py --apply
    python scripts/transform_html_tables.py --verify
    LLM_BASE_URL=https://api.openai.com/v1 LLM_API_KEY=... LLM_MODEL=gpt-4o-mini \\
        python scripts/transform_html_tables.py --extract-llm --only J_01_specifications.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "output" / "parsed" / "chunks_processed"
DEFAULT_SOURCE_DIR = REPO_ROOT / "output" / "parsed" / "chunks"
DEFAULT_TABLES_DIR = REPO_ROOT / "output" / "parsed" / "tables_extracted"
DEFAULT_PROMPT_PATH = REPO_ROOT / "schema" / "extraction_table_prompt.txt"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schema" / "tractor_json_schema.json"


def _load_table_transformer():
    """Load rag_index/table_transformer.py without triggering optional ML package imports."""
    tt_path = REPO_ROOT / "rag_index" / "table_transformer.py"
    spec = importlib.util.spec_from_file_location("table_transformer", tt_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {tt_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tt = _load_table_transformer()


def _iter_md_files(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []
    return sorted(base_dir.rglob("*.md"))


def _infer_schema_type(rel_path: str) -> str:
    low = rel_path.lower()
    if "troubleshooting" in low:
        return "symptom_fault_matrix"
    if "maintenance_schedule" in low:
        return "periodic_schedule"
    if "led_blinking" in low or "error_code" in low:
        return "error_codes_and_led_blinks"
    if "cluster" in low:
        return "cluster_gauges_and_warning_lamps"
    if "dpf" in low:
        return "dpf_lamp_status"
    if "pto" in low:
        return "operation_logic_table"
    return "specs_table"


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


def _call_openai_compat(
    *,
    prompt: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int = 120,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise technical manual table extractor. "
                    "Return valid JSON only, preserving every numeric value, unit, "
                    "tolerance, symbol, and condition verbatim without hallucinating."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM HTTP {exc.code} from {url}: {err_body[:400]}") from exc

    content = body["choices"][0]["message"]["content"]
    parsed = json.loads(_strip_json_fences(content))
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    keypoints = parsed.get("keypoints")
    if not isinstance(keypoints, list) or not any(str(k).strip() for k in keypoints):
        raise ValueError("LLM response JSON missing non-empty 'keypoints' list")
    return parsed


def cmd_scan(input_dir: Path, tables_dir: Path) -> int:
    table_map = tt.load_extracted_tables(tables_dir, use_cache=False)
    md_files = _iter_md_files(input_dir)
    found_files = 0
    found_tables = 0
    mapped_tables = 0

    for md in md_files:
        text = md.read_text(encoding="utf-8")
        tables = tt.find_html_tables(text)
        has_any_tag = tt.has_html_table_tags(text)
        if not tables and not has_any_tag:
            continue
        found_files += 1
        rel = md.relative_to(input_dir).as_posix()
        if not tables and has_any_tag:
            print(f"[BROKEN_TAG] {rel} (contains raw table tag without complete <table>...</table>)")
            continue
        for idx, tbl in enumerate(tables):
            found_tables += 1
            sha = tt.table_html_sha256(tbl)
            entry = table_map.get(sha)
            status = f"MAPPED ({entry['_sidecar_file']})" if entry else "UNMAPPED"
            if entry:
                mapped_tables += 1
            print(f"{rel} [table {idx}] sha={sha[:12]} status={status}")

    print(
        f"\nScan summary ({input_dir}): {found_files} file(s) with HTML tables, "
        f"{found_tables} table(s) total, {mapped_tables} mapped in {tables_dir}."
    )
    return 0


def cmd_extract_llm(
    input_dir: Path,
    tables_dir: Path,
    prompt_path: Path,
    schema_path: Path,
    only: list[str] | None,
    force: bool,
    base_url: str,
    api_key: str,
    model: str,
) -> int:
    if not base_url or not model:
        print(
            "ERROR: --extract-llm requires --llm-base-url (or LLM_BASE_URL) "
            "and --llm-model (or LLM_MODEL).",
            file=sys.stderr,
        )
        return 2

    prompt_tpl = prompt_path.read_text(encoding="utf-8")
    schema_hint = schema_path.read_text(encoding="utf-8") if schema_path.exists() else ""
    tables_dir.mkdir(parents=True, exist_ok=True)
    only_set = set(only or [])

    extracted_files = 0
    for md in _iter_md_files(input_dir):
        rel = md.relative_to(input_dir).as_posix()
        if only_set and md.name not in only_set and rel not in only_set:
            continue
        text = md.read_text(encoding="utf-8")
        tables = tt.find_html_tables(text)
        if not tables:
            continue

        out_path = tables_dir / f"{md.stem}.json"
        if out_path.exists() and not force:
            print(f"SKIP {rel} -> {out_path.name} already exists (use --force to overwrite)")
            continue

        schema_type = _infer_schema_type(rel)
        table_entries: list[dict] = []
        for idx, raw_html in enumerate(tables):
            sha = tt.table_html_sha256(raw_html)
            chunk_for_prompt = (
                f"Chunk file: {rel}\nTable index: {idx}\nTarget domain schema: {schema_type}\n\n"
                f"HTML TABLE:\n{raw_html}\n\n"
                f"SURROUNDING CHUNK CONTEXT:\n{text[:3000]}"
            )
            prompt = prompt_tpl.replace("{raw_chunk}", chunk_for_prompt)
            if schema_hint and schema_type != "specs_table":
                prompt += (
                    f"\n\nDomain reference schema (use matching fields for '{schema_type}' "
                    f"and always include 'keypoints'):\n{schema_hint}"
                )

            print(f"Extracting {rel} [table {idx}, sha={sha[:12]}] via {model} ...")
            result = _call_openai_compat(
                prompt=prompt,
                base_url=base_url,
                api_key=api_key,
                model=model,
            )
            entry = {
                "table_index": idx,
                "table_title": result.get("table_title") or f"{md.stem} table {idx}",
                "table_sha256": sha,
                **result,
            }
            table_entries.append(entry)

        envelope = {
            "source_chunk_file": rel,
            "source_section_file": rel.split("__")[0] + ".md" if "__" in rel else rel,
            "schema_type": schema_type,
            "tables": table_entries,
        }
        out_path.write_text(json.dumps(envelope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        extracted_files += 1
        print(f"WROTE {out_path} ({len(table_entries)} table(s))")

    print(f"\nLLM extraction complete: wrote {extracted_files} sidecar file(s) to {tables_dir}.")
    return 0


def cmd_apply(
    input_dir: Path,
    tables_dir: Path,
    output_dir: Path | None,
    rebuild_via_chunker: bool,
    strict: bool,
) -> int:
    if rebuild_via_chunker:
        sys.path.insert(0, str(REPO_ROOT))
        try:
            from rag_index import config as rag_config
            from rag_index.chunker import build_all_chunks
        except ImportError as exc:
            print(
                f"ERROR: --rebuild-via-chunker requires full rag_index dependencies "
                f"(transformers/dotenv): {exc}",
                file=sys.stderr,
            )
            return 2

        rag_config.TABLE_TRANSFORM_ENABLED = True
        rag_config.TABLES_EXTRACTED_DIR = str(tables_dir)
        if output_dir is not None:
            rag_config.PROCESSED_CHUNKS_DIR = str(output_dir)
        chunks = build_all_chunks(write_output=True)
        print(f"Rebuilt {len(chunks)} processed chunks via rag_index.chunker with keypoints replacement.")
        return 0

    table_map = tt.load_extracted_tables(tables_dir, use_cache=False)
    if not table_map:
        print(f"ERROR: No extracted table sidecars loaded from {tables_dir}", file=sys.stderr)
        return 1

    target_root = output_dir if output_dir is not None else input_dir
    updated_files = 0
    replaced_tables = 0

    for md in _iter_md_files(input_dir):
        text = md.read_text(encoding="utf-8")
        if "<table" not in text.lower():
            continue
        transformed, count = tt.replace_html_tables_in_text(
            text,
            table_map=table_map,
            strict=strict,
        )
        if count > 0:
            rel = md.relative_to(input_dir)
            dest = target_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(transformed.strip() + "\n", encoding="utf-8")
            updated_files += 1
            replaced_tables += count
            print(f"APPLIED {rel.as_posix()} ({count} table(s) -> keypoints)")

    print(
        f"\nApply complete: updated {updated_files} file(s) ({replaced_tables} table(s) replaced) "
        f"in {target_root}."
    )
    print(
        "NOTE: Re-run `python -m rag_index.chunker` in your BGE-M3 environment to refresh "
        "exact BAAI/bge-m3 token_count values in index.jsonl / index.json before re-indexing."
    )
    return 0


def cmd_verify(input_dir: Path, source_dir: Path, tables_dir: Path) -> int:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    sidecars = sorted(tables_dir.glob("*.json")) if tables_dir.exists() else []
    check(len(sidecars) > 0, f"No sidecar JSON files found in {tables_dir}")

    sidecar_hashes: dict[str, str] = {}
    total_keypoints = 0
    for sc in sidecars:
        try:
            data = json.loads(sc.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{sc.name}: invalid JSON ({exc})")
            continue

        for req_field in ("source_chunk_file", "schema_type", "tables"):
            check(bool(data.get(req_field)), f"{sc.name}: missing required field '{req_field}'")

        tables = data.get("tables") or []
        check(isinstance(tables, list) and len(tables) > 0, f"{sc.name}: 'tables' must be non-empty list")
        for idx, entry in enumerate(tables):
            sha = entry.get("table_sha256")
            check(isinstance(sha, str) and len(sha) == 64, f"{sc.name}[{idx}]: invalid table_sha256")
            kps = entry.get("keypoints")
            check(
                isinstance(kps, list) and len(kps) > 0 and all(isinstance(k, str) and k.strip() for k in kps),
                f"{sc.name}[{idx}]: 'keypoints' must be a non-empty list of non-empty strings",
            )
            if isinstance(kps, list):
                total_keypoints += len(kps)
                for kp in kps:
                    check(
                        not tt.has_html_table_tags(kp),
                        f"{sc.name}[{idx}]: keypoint contains raw HTML table tag: {kp[:80]}",
                    )
            if isinstance(sha, str):
                check(sha not in sidecar_hashes, f"Duplicate table_sha256 {sha[:12]} in {sc.name}")
                sidecar_hashes[sha] = sc.name

    # Cross-check every HTML table in output/parsed/chunks/ is covered by a sidecar
    source_table_hashes: list[tuple[str, str]] = []
    for src_md in _iter_md_files(source_dir):
        rel = src_md.relative_to(source_dir).as_posix()
        for raw_tbl in tt.find_html_tables(src_md.read_text(encoding="utf-8")):
            sha = tt.table_html_sha256(raw_tbl)
            source_table_hashes.append((rel, sha))
            check(
                sha in sidecar_hashes,
                f"Source HTML table in {rel} (sha={sha[:12]}) missing from {tables_dir}",
            )

    # Assert zero raw HTML table tags remain in output/parsed/chunks_processed/
    remaining_html_files: list[str] = []
    for proc_md in _iter_md_files(input_dir):
        text = proc_md.read_text(encoding="utf-8")
        if tt.has_html_table_tags(text):
            remaining_html_files.append(proc_md.relative_to(input_dir).as_posix())
    check(
        len(remaining_html_files) == 0,
        f"{len(remaining_html_files)} file(s) in {input_dir} still contain raw HTML table tags: "
        f"{remaining_html_files}",
    )

    if errors:
        print(f"FAIL ({len(errors)} error(s)):")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"PASS: {len(sidecars)} sidecar JSONs valid ({len(sidecar_hashes)} tables, "
        f"{total_keypoints} keypoints), all {len(source_table_hashes)} source HTML table hashes matched, "
        f"0 raw HTML table tags remaining in {input_dir}."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="Scan chunks for raw HTML tables")
    mode.add_argument("--extract-llm", action="store_true", help="Extract tables via OpenAI-compatible LLM")
    mode.add_argument("--apply", action="store_true", help="Replace HTML tables with keypoints in chunks")
    mode.add_argument("--verify", action="store_true", help="Verify sidecars and processed chunks")

    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--prompt-path", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--schema-path", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--only", nargs="*", default=None, help="Filter specific filenames for --extract-llm")
    parser.add_argument("--force", action="store_true", help="Overwrite existing sidecars in --extract-llm")
    parser.add_argument(
        "--rebuild-via-chunker",
        action="store_true",
        help="In --apply mode, rebuild chunks_processed via rag_index.chunker.build_all_chunks()",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        default=True,
        help="Fail if an HTML table has no matching sidecar during --apply (default: True)",
    )
    parser.add_argument("--llm-base-url", default=os.getenv("LLM_BASE_URL", ""))
    parser.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", ""))
    parser.add_argument("--llm-model", default=os.getenv("LLM_MODEL", ""))
    args = parser.parse_args()

    if args.scan:
        return cmd_scan(args.input_dir, args.tables_dir)
    if args.extract_llm:
        return cmd_extract_llm(
            input_dir=args.input_dir,
            tables_dir=args.tables_dir,
            prompt_path=args.prompt_path,
            schema_path=args.schema_path,
            only=args.only,
            force=args.force,
            base_url=args.llm_base_url,
            api_key=args.llm_api_key,
            model=args.llm_model,
        )
    if args.apply:
        return cmd_apply(
            input_dir=args.input_dir,
            tables_dir=args.tables_dir,
            output_dir=args.output_dir,
            rebuild_via_chunker=args.rebuild_via_chunker,
            strict=args.strict,
        )
    if args.verify:
        return cmd_verify(args.input_dir, args.source_dir, args.tables_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
