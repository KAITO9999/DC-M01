"""Allowlisted, bounded acquisition of external training data.

The model proposes research gaps; this host-side broker enforces sources, format,
licensing metadata, and size limits before anything reaches the candidate dataset.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.ai.native.teacher_data import TeacherDataset
from src.foundations.runtime.feature_freeze import FeatureFreezeController, FeatureFrozenError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class AcquisitionError(RuntimeError):
    pass


class AcquisitionBroker:
    MAX_BYTES = 5 * 1024 * 1024
    MAX_ROWS = 5000

    def __init__(
        self,
        *,
        sources_path: str | Path = PROJECT_ROOT / "configs" / "acquisition_sources.json",
        dataset: TeacherDataset | None = None,
        freeze_policy: FeatureFreezeController | None = None,
    ) -> None:
        self.sources_path = Path(sources_path)
        self.dataset = dataset or TeacherDataset(PROJECT_ROOT / "data" / "teacher_candidates.jsonl")
        self.freeze_policy = freeze_policy or FeatureFreezeController()

    def _sources(self) -> dict[str, Any]:
        if not self.sources_path.is_file():
            return {}
        value = json.loads(self.sources_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or not isinstance(value.get("sources", []), list):
            raise AcquisitionError("acquisition source config must contain a sources array")
        return {
            item["id"]: item
            for item in value["sources"]
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }

    @staticmethod
    def _validate_source_url(url: str, source: dict[str, Any]) -> None:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise AcquisitionError("only credential-free HTTPS source URLs are accepted")
        allowed_hosts = source.get("allowed_hosts")
        path_prefixes = source.get("allowed_path_prefixes", ["/"])
        if not isinstance(allowed_hosts, list) or parsed.hostname.lower() not in {
            str(host).lower() for host in allowed_hosts
        }:
            raise AcquisitionError("URL host is not in the source allowlist")
        if not isinstance(path_prefixes, list) or not any(
            isinstance(prefix, str) and parsed.path.startswith(prefix)
            for prefix in path_prefixes
        ):
            raise AcquisitionError("URL path is not in the source allowlist")
        if parsed.port not in (None, 443):
            raise AcquisitionError("non-standard HTTPS ports are not accepted")
        if parsed.query or parsed.fragment:
            raise AcquisitionError("query strings and fragments are not allowed in acquisition URLs")

    @staticmethod
    def _license_fields(source: dict[str, Any]) -> tuple[str, str]:
        license_name = source.get("license")
        attribution = source.get("attribution")
        if not isinstance(license_name, str) or not license_name.strip():
            raise AcquisitionError("source must declare a license before retrieval")
        if not isinstance(attribution, str) or not attribution.strip():
            raise AcquisitionError("source must declare attribution before retrieval")
        return license_name.strip(), attribution.strip()

    def _validated_source(self, source_id: str, url: str) -> tuple[dict[str, Any], str, str, int]:
        source = self._sources().get(source_id)
        if source is None:
            raise AcquisitionError(f"source is not allowlisted: {source_id}")
        self._validate_source_url(url, source)
        license_name, attribution = self._license_fields(source)
        maximum = source.get("max_bytes", self.MAX_BYTES)
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 1024 <= maximum <= self.MAX_BYTES:
            raise AcquisitionError(f"source max_bytes must be between 1024 and {self.MAX_BYTES}")
        return source, license_name, attribution, maximum

    def acquire_jsonl(self, *, source_id: str, url: str) -> dict[str, Any]:
        self._validated_source(source_id, url)
        try:
            self.freeze_policy.require_enabled("web.http")
        except FeatureFrozenError as exc:
            raise AcquisitionError("external HTTP acquisition is frozen") from exc
        raise AcquisitionError("external HTTP acquisition has no approved transport")

    def ingest_jsonl_payload(
        self,
        *,
        source_id: str,
        url: str,
        body: bytes,
        content_type: str,
    ) -> dict[str, Any]:
        """Ingest a bounded local payload already present on this device; performs no network I/O."""
        source, license_name, attribution, maximum = self._validated_source(source_id, url)
        if not isinstance(body, bytes) or len(body) > maximum:
            raise AcquisitionError("dataset payload is not bytes or exceeds the source size limit")
        if content_type not in {"application/jsonl", "application/x-ndjson", "application/json", "text/plain"}:
            raise AcquisitionError(f"unsupported dataset content type: {content_type}")
        try:
            decoded = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AcquisitionError("source must be UTF-8") from exc
        lines = [line for line in decoded.splitlines() if line.strip()]
        if len(lines) > self.MAX_ROWS:
            raise AcquisitionError("source contains too many rows")
        source_sha256 = hashlib.sha256(body).hexdigest()
        created = []
        rejected = []
        for index, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise TypeError("row must be a JSON object")
                prompt = row.get("prompt")
                answer = row.get("completion", row.get("answer"))
                if not isinstance(prompt, str) or not isinstance(answer, str):
                    raise TypeError("row requires string prompt and completion")
                task_id = row.get("task_id") or f"{source_id}:{source_sha256[:16]}:{index}"
                metadata = {
                    "acquisition": "local_jsonl_v1", "source_id": source_id,
                    "source_sha256": source_sha256, "source_row": index,
                    "license": license_name, "attribution": attribution,
                    "acquired_at_unix": time.time(), "network_access_performed": False,
                }
                if isinstance(row.get("expected_answer"), str):
                    metadata["expected_answer"] = row["expected_answer"]
                created.append(self.dataset.ingest(
                    prompt=prompt, answer=answer, teacher_id=f"dataset:{source_id}",
                    model_version=str(source.get("dataset_version", "unversioned")),
                    source=f"local-import:{url}", task_id=str(task_id), metadata=metadata,
                )["id"])
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                rejected.append({"row": index, "reason": str(exc)[:500]})
        return {
            "source_id": source_id, "source_sha256": source_sha256,
            "license": license_name, "attribution": attribution,
            "rows_seen": len(lines), "candidates_created": len(created),
            "candidate_ids": created, "rejected_rows": rejected,
            "auto_approved": 0, "network_access_performed": False,
        }

    def suggest_from_gaps(self, *, gaps: list[str], planner) -> dict[str, Any]:
        """Ask a SAF-selected planner to propose tasks; never let it fetch by itself."""
        if not callable(planner):
            raise AcquisitionError("acquisition planner must be selected by SAF before use")
        if not isinstance(gaps, list) or len(gaps) > 32 or any(not isinstance(gap, str) or not gap.strip() for gap in gaps):
            raise ValueError("gaps must contain at most 32 non-empty strings")
        allowed_sources = [
            {
                "id": source["id"],
                "title": source.get("title", source["id"]),
                "license": source.get("license"),
                "allowed_hosts": source.get("allowed_hosts", []),
            }
            for source in self._sources().values()
        ]
        proposal = planner({
            "task": "propose_dataset_queries",
            "gaps": gaps,
            "allowed_sources": allowed_sources,
            "constraints": [
                "Do not invent a source URL.",
                "Return proposals only for listed source IDs.",
                "Do not return copyrighted text or personal data.",
                "The host validates every URL and license before fetching.",
            ],
        })
        if not isinstance(proposal, dict):
            raise AcquisitionError("SAF planner must return a JSON object")
        proposals = proposal.get("proposals")
        if not isinstance(proposals, list) or len(proposals) > 32:
            raise AcquisitionError("SAF planner returned an invalid proposals list")
        validated = []
        for item in proposals:
            if not isinstance(item, dict):
                continue
            source_id, url = item.get("source_id"), item.get("url")
            source = self._sources().get(source_id) if isinstance(source_id, str) else None
            if not source or not isinstance(url, str):
                continue
            self._validate_source_url(url, source)
            self._license_fields(source)
            validated.append({"source_id": source_id, "url": url, "purpose": str(item.get("purpose", ""))[:300]})
        return {"proposals": validated, "fetch_performed": False, "requires_explicit_acquisition": True}
