"""Shared streaming integrity helpers for model/checkpoint artifacts."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a SHA-256 digest without loading the whole artifact into memory."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 4096 <= chunk_size <= 16 * 1024 * 1024:
        raise ValueError("chunk_size must be an integer between 4096 and 16777216")
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = ["sha256_file"]
