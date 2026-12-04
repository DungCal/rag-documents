"""Stage-2 cross-encoder reranker with zero-truncation windowing for long chunks.

Supports two backends configured via ``config.RERANKER_BACKEND``:
- ``"pinecone"`` (default): Pinecone hosted Inference API using ``bge-reranker-v2-m3``
  (GPU-accelerated, zero local weights needed, ``max_sequence_length=1024``).
- ``"local"``: Local HuggingFace ``AutoModelForSequenceClassification`` fallback for
  GPU hosts with downloaded ``BAAI/bge-reranker-v2-m3`` weights.

Chunks longer than ``RERANK_WINDOW_TOKENS`` (default 900 BGE-M3 tokens) are split
into overlapping windows with preserved Markdown heading breadcrumbs (``# / ## / ###``),
scored in a single batch call, and aggregated back per chunk via ``max(window_score)``.
"""

from __future__ import annotations

import re
import time
from typing import Any

from pinecone import Pinecone
from pinecone.errors import PineconeError

from . import config
from .logging_config import logger
from .token_counter import count_tokens, get_tokenizer

HEADING_LINE_RE = re.compile(r"^#{1,6}\s+.+$")
PINECONE_RERANK_MAX_BATCH = 100
RERANK_MAX_RETRIES = 4


def _extract_passage_text(hit: dict) -> str:
    """Return full heading-prefixed text for cross-encoder scoring."""
    md = hit.get("metadata") or {}
    full_text = (md.get("full_text") or "").strip()
    if full_text:
        return full_text

    # Backwards-compatible fallback for indexes created before full_text metadata was stored.
    content = (md.get("content") or "").strip()
    prefix_lines: list[str] = []
    chapter = (md.get("chapter") or "").strip()
    if chapter and not content.startswith(f"# {chapter}"):
        prefix_lines.append(chapter if chapter.startswith("#") else f"# {chapter}")
    parent_heading = (md.get("parent_heading") or "").strip()
    heading = (md.get("heading") or "").strip()
    if parent_heading and parent_heading not in content[:200]:
        prefix_lines.append(parent_heading)
    if heading and heading != parent_heading and heading not in content[:200]:
        prefix_lines.append(heading)
    if prefix_lines:
        return "\n\n".join(prefix_lines + ([content] if content else []))
    return content


def _split_header_and_body(text: str) -> tuple[str, str]:
    """Separate leading Markdown heading lines (# .. ####) from the chunk body."""
    lines = text.splitlines()
    header_lines: list[str] = []
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if HEADING_LINE_RE.match(stripped):
            header_lines.append(stripped)
            idx += 1
            # Consume blank separator lines immediately following heading lines
            while idx < len(lines) and not lines[idx].strip():
                idx += 1
        else:
            break
    header = "\n\n".join(header_lines).strip()
    body = "\n".join(lines[idx:]).strip()
    return header, body


def _split_into_windows(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Split text > max_tokens into overlapping BGE-M3 token windows with heading breadcrumbs."""
    text = (text or "").strip()
    if not text:
        return [""]
    if count_tokens(text) <= max_tokens:
        return [text]

    header, body = _split_header_and_body(text)
    if not body:
        # Degenerate case: only heading lines
        body = text
        header = ""

    tok = get_tokenizer()
    header_tokens = count_tokens(header) if header else 0
    # Leave headroom for special tokens + separator newlines
    body_budget = max(128, max_tokens - header_tokens - 16)
    effective_overlap = min(overlap, max(0, body_budget // 3))
    step = max(64, body_budget - effective_overlap)

    body_ids = tok.encode(body, add_special_tokens=False)
    if len(body_ids) <= body_budget:
        return [text]

    windows: list[str] = []
    start = 0
    n = len(body_ids)
    while start < n:
        end = min(start + body_budget, n)
        chunk_body = tok.decode(body_ids[start:end], skip_special_tokens=True).strip()
        if header and chunk_body:
            windows.append(f"{header}\n\n{chunk_body}")
        elif chunk_body:
            windows.append(chunk_body)
        if end >= n:
            break
        start += step

    return windows or [text]


class BGEReranker:
    """Cross-encoder reranker backed by Pinecone hosted bge-reranker-v2-m3 or local HF model."""

    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        pc: Any | None = None,
        window_tokens: int | None = None,
        window_overlap: int | None = None,
    ):
        self.backend = (backend or config.RERANKER_BACKEND).lower()
        if self.backend not in ("pinecone", "local"):
            raise ValueError(f"Unsupported reranker backend: {self.backend!r} (expected 'pinecone' or 'local')")

        self.window_tokens = window_tokens if window_tokens is not None else config.RERANK_WINDOW_TOKENS
        self.window_overlap = window_overlap if window_overlap is not None else config.RERANK_WINDOW_OVERLAP

        self._local_tokenizer = None
        self._local_model = None
        self._device = None

        if self.backend == "pinecone":
            self.model = model or config.PINECONE_RERANK_MODEL
            self.pc = pc if pc is not None else Pinecone(api_key=api_key or config.PINECONE_API_KEY)
        else:
            self.model = model or config.BGE_RERANKER_MODEL
            self.pc = pc

    def _ensure_local_model(self) -> None:
        if self._local_model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._local_tokenizer = AutoTokenizer.from_pretrained(self.model)
        self._local_model = AutoModelForSequenceClassification.from_pretrained(self.model).to(self._device)
        self._local_model.eval()

    def _score_pinecone_batch(self, query: str, batch: list[str]) -> list[float]:
        last_exc: Exception | None = None
        for attempt in range(RERANK_MAX_RETRIES):
            try:
                resp = self.pc.inference.rerank(
                    model=self.model,
                    query=query,
                    documents=batch,
                    return_documents=False,
                    top_n=len(batch),
                    parameters={"truncate": "END"},
                )
                scores = [0.0] * len(batch)
                for item in resp.data:
                    idx = item.index if hasattr(item, "index") else item["index"]
                    sc = item.score if hasattr(item, "score") else item["score"]
                    if 0 <= idx < len(batch):
                        scores[idx] = float(sc)
                return scores
            except PineconeError as exc:
                last_exc = exc
                if attempt < RERANK_MAX_RETRIES - 1:
                    delay = 1.5 * (2**attempt)
                    logger.warning(
                        "Pinecone rerank failed (%s), retry %d/%d in %.1fs",
                        str(exc)[:120],
                        attempt + 1,
                        RERANK_MAX_RETRIES,
                        delay,
                    )
                    time.sleep(delay)
        raise last_exc  # type: ignore[misc]

    def _score_pinecone(self, query: str, passages: list[str]) -> list[float]:
        all_scores: list[float] = []
        for start in range(0, len(passages), PINECONE_RERANK_MAX_BATCH):
            batch = passages[start : start + PINECONE_RERANK_MAX_BATCH]
            all_scores.extend(self._score_pinecone_batch(query, batch))
        return all_scores

    def _score_local(self, query: str, passages: list[str]) -> list[float]:
        import torch

        self._ensure_local_model()
        pairs = [(query, p) for p in passages]
        scores: list[float] = []
        batch_size = 16
        with torch.no_grad():
            for start in range(0, len(pairs), batch_size):
                sub = pairs[start : start + batch_size]
                inputs = self._local_tokenizer(
                    sub,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._local_model(**inputs).logits.view(-1)
                probs = torch.sigmoid(logits).cpu().tolist()
                scores.extend(float(p) for p in probs)
        return scores

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_n: int | None = None,
    ) -> list[dict]:
        """Rerank Stage-1 candidate hits and return top_n sorted by cross-encoder score."""
        if not candidates:
            return []

        window_texts: list[str] = []
        window_owners: list[int] = []
        for cand_idx, hit in enumerate(candidates):
            passage = _extract_passage_text(hit)
            windows = _split_into_windows(
                passage,
                max_tokens=self.window_tokens,
                overlap=self.window_overlap,
            )
            for w in windows:
                window_texts.append(w)
                window_owners.append(cand_idx)

        t0 = time.perf_counter()
        if self.backend == "pinecone":
            window_scores = self._score_pinecone(query, window_texts)
        else:
            window_scores = self._score_local(query, window_texts)
        elapsed = time.perf_counter() - t0

        best_scores = [float("-inf")] * len(candidates)
        for owner_idx, sc in zip(window_owners, window_scores):
            if sc > best_scores[owner_idx]:
                best_scores[owner_idx] = sc

        reranked: list[dict] = []
        for cand_idx, hit in enumerate(candidates):
            retrieval_score = float(hit.get("retrieval_score", hit.get("score", 0.0)))
            rerank_score = best_scores[cand_idx] if best_scores[cand_idx] != float("-inf") else 0.0
            reranked.append(
                {
                    **hit,
                    "score": rerank_score,
                    "rerank_score": rerank_score,
                    "retrieval_score": retrieval_score,
                }
            )

        reranked.sort(key=lambda r: (r["rerank_score"], r["retrieval_score"]), reverse=True)
        logger.debug(
            "Reranked %d candidates (%d windows) via %s/%s in %.3fs",
            len(candidates),
            len(window_texts),
            self.backend,
            self.model,
            elapsed,
        )
        return reranked[:top_n] if top_n is not None else reranked
