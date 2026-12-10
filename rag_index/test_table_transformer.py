"""Pure-stdlib unit & corpus integrity tests for rag_index.table_transformer.

Usage (from repo root):
    python rag_index/test_table_transformer.py -v
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES_EXTRACTED_DIR = REPO_ROOT / "output" / "parsed" / "tables_extracted"
SOURCE_CHUNKS_DIR = REPO_ROOT / "output" / "parsed" / "chunks"
PROCESSED_CHUNKS_DIR = REPO_ROOT / "output" / "parsed" / "chunks_processed"


def _load_table_transformer():
    tt_path = REPO_ROOT / "rag_index" / "table_transformer.py"
    spec = importlib.util.spec_from_file_location("table_transformer_under_test", tt_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tt = _load_table_transformer()


class TestTableTransformerCore(unittest.TestCase):
    def test_normalize_and_sha256_deterministic(self):
        html_a = '<table><tr><td rowspan="2">A</td><td>1</td></tr></table>'
        html_b = '  <table><tr><td   rowspan="2">A</td><td>1</td></tr></table>\n'
        self.assertEqual(tt.normalize_table_html(html_a), tt.normalize_table_html(html_b))
        self.assertEqual(tt.table_html_sha256(html_a), tt.table_html_sha256(html_b))
        self.assertEqual(len(tt.table_html_sha256(html_a)), 64)

    def test_render_keypoints_bullets_only_no_markdown_table(self):
        entry = {
            "table_title": "Engine Specs",
            "keypoints": [
                "The tractor engine manufacturer is Deutz.",
                "The tractor engine model is TCD3.6L4-CFXT95(U).",
            ],
        }
        rendered = tt.render_keypoints(entry)
        self.assertEqual(
            rendered,
            "- The tractor engine manufacturer is Deutz.\n"
            "- The tractor engine model is TCD3.6L4-CFXT95(U).",
        )
        self.assertNotIn("| --- |", rendered)
        self.assertFalse(tt.has_html_table_tags(rendered))

    def test_render_keypoints_raises_on_empty(self):
        with self.assertRaises(ValueError):
            tt.render_keypoints({"table_title": "Empty", "keypoints": []})

    def test_replace_multiple_tables_preserves_surrounding_text(self):
        tbl1 = "<table><tr><td>A</td><td>1</td></tr></table>"
        tbl2 = "<table><tr><td>B</td><td>2</td></tr></table>"
        doc = (
            "# J. APPENDIX\n\n"
            "## 1. SPECIFICATIONS\n\n"
            f"{tbl1}\n\n"
            "### ▶ COOLANT, OILS, REFRIGERANT\n\n"
            f"{tbl2}\n\n"
            "※ Footnote preserved."
        )
        table_map = {
            tt.table_html_sha256(tbl1): {"table_title": "T1", "keypoints": ["Fact A is 1."]},
            tt.table_html_sha256(tbl2): {"table_title": "T2", "keypoints": ["Fact B is 2."]},
        }
        out, count = tt.replace_html_tables_in_text(doc, table_map=table_map, strict=True)
        self.assertEqual(count, 2)
        self.assertFalse(tt.has_html_table_tags(out))
        self.assertIn("# J. APPENDIX", out)
        self.assertIn("### ▶ COOLANT, OILS, REFRIGERANT", out)
        self.assertIn("- Fact A is 1.", out)
        self.assertIn("- Fact B is 2.", out)
        self.assertIn("※ Footnote preserved.", out)

    def test_unmapped_table_strict_vs_non_strict(self):
        doc = "Intro\n\n<table><tr><td>X</td></tr></table>\n\nOutro"
        with self.assertRaises(KeyError):
            tt.replace_html_tables_in_text(doc, table_map={}, strict=True)

        out, count = tt.replace_html_tables_in_text(doc, table_map={}, strict=False)
        self.assertEqual(count, 0)
        self.assertEqual(out, doc)

    def test_load_extracted_tables_from_directory(self):
        tbl = "<table><tr><td>K</td><td>V</td></tr></table>"
        sha = tt.table_html_sha256(tbl)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.json"
            p.write_text(
                json.dumps(
                    {
                        "source_chunk_file": "sections/sample.md",
                        "schema_type": "specs_table",
                        "tables": [
                            {
                                "table_index": 0,
                                "table_title": "Sample",
                                "table_sha256": sha,
                                "keypoints": ["K is V."],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded = tt.load_extracted_tables(tmp, use_cache=False)
            self.assertIn(sha, loaded)
            self.assertEqual(loaded[sha]["_sidecar_file"], "sample.json")
            self.assertEqual(loaded[sha]["_schema_type"], "specs_table")

    def test_replace_html_tables_with_metadata_returns_sidecar_info(self):
        tbl1 = "<table><tr><td>A</td><td>1</td></tr></table>"
        tbl2 = "<table><tr><td>B</td><td>2</td></tr></table>"
        doc = f"Intro\n\n{tbl1}\n\nMid\n\n{tbl2}"
        table_map = {
            tt.table_html_sha256(tbl1): {
                "table_title": "Table One",
                "_schema_type": "specs_table",
                "_sidecar_file": "one.json",
                "keypoints": ["A is 1."],
            },
            tt.table_html_sha256(tbl2): {
                "table_title": "Table Two",
                "_schema_type": "periodic_schedule",
                "_sidecar_file": "two.json",
                "keypoints": ["B is 2."],
            },
        }
        out, matched = tt.replace_html_tables_with_metadata(doc, table_map=table_map, strict=True)
        self.assertEqual(len(matched), 2)
        self.assertEqual(matched[0]["schema_type"], "specs_table")
        self.assertEqual(matched[0]["sidecar_file"], "one.json")
        self.assertEqual(matched[0]["table_title"], "Table One")
        self.assertIn(matched[0]["rendered_keypoints"], out)
        self.assertEqual(matched[1]["schema_type"], "periodic_schedule")
        self.assertEqual(matched[1]["sidecar_file"], "two.json")
        self.assertIn(matched[1]["rendered_keypoints"], out)


class TestCorpusExtractionIntegrity(unittest.TestCase):
    def test_all_16_sidecars_valid_and_match_all_18_source_tables(self):
        sidecars = sorted(TABLES_EXTRACTED_DIR.glob("*.json"))
        self.assertEqual(len(sidecars), 16, f"Expected 16 sidecar JSONs, got {len(sidecars)}")

        table_map = tt.load_extracted_tables(TABLES_EXTRACTED_DIR, use_cache=False)
        self.assertEqual(len(table_map), 18, f"Expected 18 unique table hashes, got {len(table_map)}")

        # Verify every HTML table across output/parsed/chunks/ is matched and renders cleanly
        source_tables_found = 0
        for md in sorted(SOURCE_CHUNKS_DIR.rglob("*.md")):
            text = md.read_text(encoding="utf-8")
            tables = tt.find_html_tables(text)
            if not tables:
                continue
            source_tables_found += len(tables)
            transformed, replaced = tt.replace_html_tables_in_text(
                text, table_map=table_map, strict=True
            )
            self.assertEqual(replaced, len(tables), f"Mismatch in {md.name}")
            self.assertFalse(tt.has_html_table_tags(transformed), f"HTML tags remained in {md.name}")
            self.assertNotIn("<img", transformed.lower(), f"Raw <img> remained in {md.name}")
            self.assertNotIn("<eq>", transformed.lower(), f"Raw <eq> remained in {md.name}")

        self.assertEqual(source_tables_found, 18)

    def test_processed_chunks_have_zero_html_tables(self):
        for md in sorted(PROCESSED_CHUNKS_DIR.rglob("*.md")):
            text = md.read_text(encoding="utf-8")
            self.assertFalse(
                tt.has_html_table_tags(text),
                f"Processed chunk still contains raw HTML table tags: {md.relative_to(PROCESSED_CHUNKS_DIR)}",
            )


if __name__ == "__main__":
    unittest.main()
