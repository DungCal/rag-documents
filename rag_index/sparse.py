"""Long-text sliding-window SPLADE encoder with L2 normalization.

Fixes two limitations of ``pinecone_text.sparse.SpladeEncoder``:
1. Default ``max_seq_length=256`` silently truncates long chunks (up to 2,048 tokens).
   This encoder uses ``max_seq_length=512`` with overlapping sliding windows and
   element-wise max-pooling across windows (matching SPLADE's token-level max-pool).
2. Unnormalized SPLADE weights produce dot products of ~5-35+, overwhelming dense
   BGE-M3 cosine similarities (~0.5-0.85) in Pinecone ``dotproduct`` indexes.
   L2-normalizing both document and query sparse vectors places sparse dot products
   cleanly on ``[0, 1]`` for balanced ``alpha * dense + (1 - alpha) * sparse`` fusion.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from . import config
from .logging_config import logger


def _load_splade_components(model_name: str, local_files_only: bool) -> tuple:
    """Load tokenizer and MLM model, preferring the local HF cache."""
    if local_files_only:
        try:
            tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForMaskedLM.from_pretrained(model_name, local_files_only=True)
            return tok, model
        except OSError:
            logger.warning(
                "SPLADE model '%s' not fully cached locally; falling back to HuggingFace Hub",
                model_name,
            )
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    return tok, model


def _l2_normalize_sparse(indices: list[int], values: list[float]) -> dict:
    """L2-normalize a sparse vector so ``dot(s_q, s_d)`` lies in ``[0, 1]``."""
    if not indices or not values:
        return {"indices": [], "values": []}
    tensor = torch.tensor(values, dtype=torch.float32)
    norm = float(torch.linalg.vector_norm(tensor).item())
    if norm <= 0.0:
        return {"indices": [], "values": []}
    normed = (tensor / norm).tolist()
    return {"indices": indices, "values": normed}


class LongTextSpladeEncoder:
    """Sliding-window, padding-masked, L2-normalized SPLADE sparse encoder."""

    def __init__(
        self,
        model_name: str | None = None,
        max_seq_length: int | None = None,
        window_stride: int | None = None,
        device: str | None = None,
        local_files_only: bool | None = None,
        min_weight: float = 1e-6,
    ):
        self.model_name = model_name or config.SPLADE_MODEL
        self.max_seq_length = max_seq_length if max_seq_length is not None else config.SPLADE_MAX_SEQ_LENGTH
        self.window_stride = window_stride if window_stride is not None else config.SPLADE_WINDOW_STRIDE
        self.local_files_only = (
            config.SPLADE_LOCAL_FILES_ONLY if local_files_only is None else local_files_only
        )
        self.min_weight = min_weight

        if not 4 <= self.max_seq_length <= 512:
            raise ValueError(f"max_seq_length must be in [4, 512], got {self.max_seq_length}")
        max_body = self.max_seq_length - 2
        if not 0 <= self.window_stride < max_body:
            raise ValueError(
                f"window_stride must be in [0, {max_body - 1}], got {self.window_stride}"
            )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer, self.model = _load_splade_components(
            self.model_name, local_files_only=self.local_files_only
        )
        # Allow tokenizing long chunks before sliding-window slicing without warnings.
        self.tokenizer.model_max_length = int(1e9)
        self.model.to(self.device)
        self.model.eval()

        self.cls_id = self.tokenizer.cls_token_id
        self.sep_id = self.tokenizer.sep_token_id
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.last_window_count = 0

    def _split_token_windows(self, token_ids: list[int]) -> list[list[int]]:
        """Split a flat list of content token IDs into overlapping <= (max_seq_length - 2) windows."""
        max_body = self.max_seq_length - 2
        if not token_ids:
            return [[]]
        if len(token_ids) <= max_body:
            return [token_ids]

        step = max_body - self.window_stride
        windows: list[list[int]] = []
        start = 0
        n = len(token_ids)
        while start < n:
            end = min(start + max_body, n)
            windows.append(token_ids[start:end])
            if end >= n:
                break
            start += step
        return windows

    def _encode_single(self, text: str) -> dict:
        text = (text or "").strip()
        if not text:
            self.last_window_count = 0
            return {"indices": [], "values": []}

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            self.last_window_count = 0
            return {"indices": [], "values": []}

        windows = self._split_token_windows(token_ids)
        self.last_window_count = len(windows)

        # Wrap each window in [CLS] ... [SEP] and right-pad to batch max length.
        wrapped = [[self.cls_id, *w, self.sep_id] for w in windows]
        max_len = max(len(seq) for seq in wrapped)
        padded_ids = [seq + [self.pad_id] * (max_len - len(seq)) for seq in wrapped]
        attn_masks = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in wrapped]

        input_ids = torch.tensor(padded_ids, dtype=torch.long, device=self.device)
        attention_mask = torch.tensor(attn_masks, dtype=torch.long, device=self.device)

        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            # SPLADE activation: log(1 + ReLU(logits)), strictly masked on non-padding tokens.
            inter = torch.log1p(torch.relu(logits)) * attention_mask.unsqueeze(-1).to(logits.dtype)
            window_max = inter.max(dim=1).values  # (num_windows, vocab_size)
            doc_vec = window_max.max(dim=0).values  # (vocab_size,)

        nz_indices = torch.where(doc_vec > self.min_weight)[0]
        if nz_indices.numel() == 0:
            return {"indices": [], "values": []}

        nz_values = doc_vec[nz_indices]
        norm = torch.linalg.vector_norm(nz_values)
        if float(norm.item()) <= 0.0:
            return {"indices": [], "values": []}
        normed_values = nz_values / norm

        return {
            "indices": nz_indices.cpu().tolist(),
            "values": normed_values.cpu().tolist(),
        }

    def encode_document(self, text: str) -> dict:
        """Encode a single document chunk into an L2-normalized SPLADE sparse vector."""
        return self._encode_single(text)

    def encode_query(self, text: str) -> dict:
        """Encode a single search query into an L2-normalized SPLADE sparse vector."""
        return self._encode_single(text)

    def encode_documents(self, texts: str | list[str]) -> dict | list[dict]:
        """Encode one or more documents (compatible with pinecone-text API)."""
        if isinstance(texts, str):
            return self.encode_document(texts)
        return [self.encode_document(t) for t in texts]

    def encode_queries(self, texts: str | list[str]) -> dict | list[dict]:
        """Encode one or more queries (compatible with pinecone-text API)."""
        if isinstance(texts, str):
            return self.encode_query(texts)
        return [self.encode_query(t) for t in texts]
