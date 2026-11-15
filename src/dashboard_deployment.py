"""Safe, atomic deployment of DC-M dashboard assets to Android shared storage."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

ASSETS = ("admin.html", "training-status.html", "open.html")
MANIFEST_NAME = ".dc-m-deploy-manifest.json"

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()

def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as output, source.open("rb") as input_stream:
            for chunk in iter(lambda: input_stream.read(65536), b""):
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

def deploy_dashboard_assets(project_root: str | Path, target_dir: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root).resolve()
    target = (Path(target_dir) if target_dir is not None else Path.home() / "storage" / "shared" / "DC-M_AI").expanduser()
    if not target.is_dir():
        return {"status": "target_unavailable", "target": str(target), "deployed": [], "conflicts": []}
    manifest_path = target / MANIFEST_NAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            manifest = {}
    except (OSError, json.JSONDecodeError):
        manifest = {}
    managed = manifest.get("files", {})
    if not isinstance(managed, dict):
        managed = {}
    deployed: list[str] = []
    unchanged: list[str] = []
    conflicts: list[str] = []
    new_manifest = dict(managed)
    for name in ASSETS:
        source = root / "dashboard" / name
        if not source.is_file():
            conflicts.append(f"{name}:source_missing")
            continue
        source_hash = _sha256(source)
        destination = target / name
        if destination.is_file():
            current_hash = _sha256(destination)
            if current_hash == source_hash:
                unchanged.append(name)
                new_manifest[name] = {"sha256": source_hash}
                continue
            previous = managed.get(name)
            previous_hash = previous.get("sha256") if isinstance(previous, dict) else None
            if previous_hash is None or current_hash != previous_hash:
                conflicts.append(f"{name}:user_file_or_user_modified")
                continue
        try:
            _atomic_copy(source, destination)
            deployed.append(name)
            new_manifest[name] = {"sha256": source_hash}
        except OSError as exc:
            conflicts.append(f"{name}:write_failed:{type(exc).__name__}")
    if deployed or unchanged:
        fd, temporary_name = tempfile.mkstemp(prefix=".dc-m-manifest.", suffix=".tmp", dir=target)
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"schema_version": 1, "files": new_manifest}, stream, ensure_ascii=False, sort_keys=True, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, manifest_path)
        finally:
            temporary.unlink(missing_ok=True)
    status = "deployed" if deployed else "unchanged" if unchanged and not conflicts else "conflict" if conflicts else "nothing_to_deploy"
    return {"status": status, "target": str(target), "deployed": deployed, "unchanged": unchanged, "conflicts": conflicts}

__all__ = ["ASSETS", "MANIFEST_NAME", "deploy_dashboard_assets"]
