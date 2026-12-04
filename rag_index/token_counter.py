"""Token counting with the BAAI/bge-m3 HuggingFace tokenizer for chunk size enforcement."""

from __future__ import annotations

from functools import lru_cache

from transformers import AutoTokenizer

from . import config


@lru_cache(maxsize=1)
def get_tokenizer():
    """Load the configured BGE-M3 tokenizer (preferring local HuggingFace cache)."""
    model_name = config.BGE_M3_MODEL
    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_name, token=config.HF_TOKEN)
    # Disable sequence-length warning when counting tokens of large unsplit sections.
    tok.model_max_length = int(1e9)
    return tok


def get_tokenizer_name() -> str:
    return config.BGE_M3_MODEL


def count_tokens(text: str) -> int:
    """Return the exact BGE-M3 token count for text (including BOS/EOS special tokens)."""
    if not text or not text.strip():
        return 0
    return len(get_tokenizer().encode(text, add_special_tokens=True))
