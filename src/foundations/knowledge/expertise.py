"""Local, provenance-aware expertise packages with a restrictive license allow-list.

This registry reads knowledge assets only. It does not execute package code or fetch
remote content; network ingestion belongs to a separately authenticated host adapter.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

ALLOWED_LICENSES = frozenset({"0BSD", "Unlicense", "CC0-1.0"})


class ExpertiseRegistry:
    MAX_MANIFEST_BYTES = 128 * 1024
    MAX_ARTIFACT_BYTES = 2 * 1024 * 1024

    def __init__(self, registry_root: str | Path) -> None:
        self.root = Path(registry_root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        if self.index_path.exists():
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("schema_version") != 1 or not isinstance(payload.get("packages"), dict):
                raise ValueError("invalid expertise registry")
            self._packages = payload["packages"]
        else:
            self._packages: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _safe_artifact(package: Path, relative: str) -> Path:
        if not isinstance(relative, str) or not relative or "\\" in relative:
            raise PermissionError("artifact path must be a relative POSIX path")
        logical = PurePosixPath(relative)
        if logical.is_absolute() or any(part in {"", ".", ".."} for part in logical.parts):
            raise PermissionError("artifact path traversal is not allowed")
        candidate = package
        for part in logical.parts:
            candidate = candidate / part
            if candidate.is_symlink():
                raise PermissionError("symlink artifacts are not allowed")
        resolved = candidate.resolve(strict=True)
        if resolved != package and package not in resolved.parents:
            raise PermissionError("artifact escapes package root")
        if not resolved.is_file():
            raise ValueError("artifact must be a regular file")
        return resolved

    def _save(self) -> None:
        payload = json.dumps({"schema_version": 1, "packages": self._packages},
                             ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=".expertise-", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.index_path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def register_local(self, package_dir: str | Path) -> dict[str, Any]:
        package = Path(package_dir).expanduser().resolve(strict=True)
        if package.is_symlink() or not package.is_dir():
            raise PermissionError("expertise package must be a regular directory")
        manifest_path = self._safe_artifact(package, "manifest.json")
        if manifest_path.stat().st_size > self.MAX_MANIFEST_BYTES:
            raise ValueError("expertise manifest exceeds its size limit")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise ValueError("unsupported expertise manifest schema")
        package_id = manifest.get("id")
        domain = manifest.get("domain")
        license_id = manifest.get("license")
        if not isinstance(package_id, str) or not package_id or len(package_id) > 96:
            raise ValueError("manifest id must be a bounded non-empty string")
        if not isinstance(domain, str) or not domain.strip() or len(domain) > 128:
            raise ValueError("manifest domain must be a bounded non-empty string")
        if license_id not in ALLOWED_LICENSES:
            raise ValueError(f"license is not in the no-attribution allow-list: {license_id!r}")
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise ValueError("manifest requires at least one artifact")
        records = []
        seen = set()
        for artifact in artifacts:
            if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
                raise ValueError("artifact records require a relative path")
            relative = artifact["path"]
            if relative in seen:
                raise ValueError("duplicate artifact path")
            seen.add(relative)
            path = self._safe_artifact(package, relative)
            if path.stat().st_size > self.MAX_ARTIFACT_BYTES:
                raise ValueError(f"artifact exceeds the size limit: {relative}")
            digest = self._sha256(path)
            expected = artifact.get("sha256")
            if expected is not None and expected != digest:
                raise ValueError(f"artifact hash mismatch: {relative}")
            kind = artifact.get("kind", "knowledge")
            if not isinstance(kind, str) or not kind:
                raise ValueError("artifact kind must be a non-empty string")
            records.append({
                "path": relative,
                "kind": kind,
                "sha256": digest,
                "size_bytes": path.stat().st_size,
            })
        tags = manifest.get("tags", [])
        if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
            raise ValueError("manifest tags must be strings")
        entrypoints = manifest.get("entrypoints", [])
        if not isinstance(entrypoints, list) or any(not isinstance(item, str) for item in entrypoints):
            raise ValueError("manifest entrypoints must be strings")
        record = {
            "id": package_id,
            "domain": domain.strip(),
            "license": license_id,
            "package_path": str(package),
            "artifacts": records,
            "tags": tags,
            "entrypoints": entrypoints,
            "code_execution_enabled": False,
        }
        self._packages[package_id] = record
        self._save()
        return dict(record)

    def resolve(self, domain: str) -> list[dict[str, Any]]:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError("domain must be non-empty")
        result = []
        for record in self._packages.values():
            if record["domain"].casefold() != domain.strip().casefold():
                continue
            package = Path(record["package_path"]).resolve(strict=True)
            for artifact in record["artifacts"]:
                if artifact["kind"] != "knowledge":
                    continue
                path = self._safe_artifact(package, artifact["path"])
                if self._sha256(path) != artifact["sha256"]:
                    raise ValueError(f"registered expertise artifact changed: {artifact['path']}")
                if path.stat().st_size > self.MAX_ARTIFACT_BYTES:
                    raise ValueError("registered expertise artifact exceeds its read limit")
                result.append({
                    "package_id": record["id"],
                    "domain": record["domain"],
                    "license": record["license"],
                    "path": artifact["path"],
                    "sha256": artifact["sha256"],
                    "content": path.read_text(encoding="utf-8"),
                    "provenance": "local_registered_package",
                    "code_executed": False,
                })
        return result
