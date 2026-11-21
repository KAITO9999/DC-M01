"""Provenance-aware family-held-out corpus validation for NCM experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = frozenset({"text", "family_id", "source_id", "license", "provenance"})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_ncm_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = Path(path)
    raw = source.read_bytes()
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source} must be UTF-8 JSONL") from exc
    rows: list[dict[str, Any]] = []
    text_hashes: set[str] = set()
    family_ids: set[str] = set()
    source_ids: set[str] = set()
    licenses: set[str] = set()
    for line_number, line in enumerate(decoded.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{line_number} is invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_number} must be a JSON object")
        missing = REQUIRED_FIELDS.difference(row)
        if missing:
            raise ValueError(f"{source}:{line_number} is missing fields: {sorted(missing)}")
        for field in ("text", "family_id", "source_id", "license"):
            value = row[field]
            if not isinstance(value, str) or not value.strip() or len(value) > 8192:
                raise ValueError(f"{source}:{line_number} field {field} must be non-empty bounded text")
        if len(row["text"].encode("utf-8")) > 1_000_000:
            raise ValueError(f"{source}:{line_number} text exceeds 1 MiB")
        if not isinstance(row["provenance"], dict) or not row["provenance"]:
            raise ValueError(f"{source}:{line_number} provenance must be a non-empty object")
        if not isinstance(row.get("verified", False), bool):
            raise ValueError(f"{source}:{line_number} verified flag must be boolean")
        text_hash = _sha256_bytes(row["text"].encode("utf-8"))
        if text_hash in text_hashes:
            raise ValueError(f"{source}:{line_number} duplicates text already present in this split")
        text_hashes.add(text_hash)
        family_ids.add(row["family_id"])
        source_ids.add(row["source_id"])
        licenses.add(row["license"])
        rows.append(row)
    if not rows:
        raise ValueError(f"{source} contains no NCM text rows")
    return rows, {
        "path_name": source.name,
        "sha256": _sha256_bytes(raw),
        "row_count": len(rows),
        "family_ids": sorted(family_ids),
        "source_ids": sorted(source_ids),
        "licenses": sorted(licenses),
        "text_sha256": sorted(text_hashes),
    }


def validate_ncm_splits(
    train_path: str | Path,
    valid_path: str | Path,
    test_path: str | Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Require pairwise-disjoint template/source families and exact text hashes."""
    loaded: dict[str, list[dict[str, Any]]] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for split, path in (("train", train_path), ("valid", valid_path), ("test", test_path)):
        rows, manifest = read_ncm_jsonl(path)
        loaded[split] = rows
        manifests[split] = manifest

    split_names = ("train", "valid", "test")
    for index, left in enumerate(split_names):
        for right in split_names[index + 1:]:
            family_overlap = set(manifests[left]["family_ids"]).intersection(manifests[right]["family_ids"])
            source_overlap = set(manifests[left]["source_ids"]).intersection(manifests[right]["source_ids"])
            text_overlap = set(manifests[left]["text_sha256"]).intersection(manifests[right]["text_sha256"])
            if family_overlap:
                raise ValueError(
                    f"template/source family leakage between {left} and {right}: "
                    f"{sorted(family_overlap)[:8]}"
                )
            if source_overlap:
                raise ValueError(
                    f"source leakage between {left} and {right}: "
                    f"{sorted(source_overlap)[:8]}"
                )
            if text_overlap:
                raise ValueError(f"exact text leakage between {left} and {right}")

    manifest = {
        "schema_version": 1,
        "kind": "ncm_byte_corpus_family_split",
        "split_policy": "family_source_and_exact_text_disjoint",
        "splits": manifests,
        "row_counts": {name: manifests[name]["row_count"] for name in split_names},
        "total_rows": sum(manifests[name]["row_count"] for name in split_names),
        "corpus_fingerprint": _sha256_bytes(
            json.dumps(manifests, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
    }
    return loaded, manifest


__all__ = ["REQUIRED_FIELDS", "read_ncm_jsonl", "validate_ncm_splits"]
