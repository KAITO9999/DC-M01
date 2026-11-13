"""Hash-verified manifest for reproducible DC-M native state restoration."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

COMPONENTS = (
    "model_checkpoint", "tokenizer", "optimizer", "workbench", "task_tree",
    "effective_neuron_topology", "effective_neuron_state", "config", "dataset", "tool_traces",
)
REQUIRED_COMPONENTS = frozenset({"model_checkpoint", "tokenizer", "effective_neuron_topology", "effective_neuron_state", "config"})
RESTORE_ORDER = (
    "code_revision", "config", "model_checkpoint", "tokenizer", "optimizer",
    "effective_neuron_topology", "effective_neuron_state", "workbench", "task_tree",
    "tool_traces", "dataset",
)


class NativeCheckpointManifest:
    SCHEMA_VERSION = 1

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def build(cls, *, components: Mapping[str, str | os.PathLike[str] | None],
              code_revision: str, architecture_signature: str) -> dict[str, Any]:
        if not isinstance(components, Mapping) or set(components) != set(COMPONENTS):
            raise ValueError(f"components must contain exactly {list(COMPONENTS)}")
        if not isinstance(code_revision, str) or not code_revision.strip():
            raise ValueError("code_revision must be non-empty")
        if not isinstance(architecture_signature, str) or not architecture_signature.strip():
            raise ValueError("architecture_signature must be non-empty")
        artifacts = {}
        missing_required = []
        for name in COMPONENTS:
            raw_path = components[name]
            if raw_path is None:
                artifacts[name] = None
                if name in REQUIRED_COMPONENTS:
                    missing_required.append(name)
                continue
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"checkpoint component {name} does not exist: {path}")
            artifacts[name] = {"path": str(path), "size_bytes": path.stat().st_size,
                               "sha256": cls._sha256(path)}
        missing_full = [name for name in COMPONENTS if artifacts[name] is None]
        return {
            "schema_version": cls.SCHEMA_VERSION,
            "code_revision": code_revision.strip(),
            "architecture_signature": architecture_signature.strip(),
            "components": artifacts,
            "restore_order": list(RESTORE_ORDER),
            "required_components_present": not missing_required,
            "full_state_complete": not missing_full,
            "missing_required_components": missing_required,
            "missing_optional_state": [name for name in missing_full if name not in REQUIRED_COMPONENTS],
        }

    @classmethod
    def verify(cls, manifest: Mapping[str, Any], *, require_full_state: bool = False) -> dict[str, Any]:
        if not isinstance(manifest, Mapping) or manifest.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("unsupported native checkpoint manifest schema")
        if manifest.get("restore_order") != list(RESTORE_ORDER):
            raise ValueError("checkpoint restore order is incompatible")
        for field in ("code_revision", "architecture_signature"):
            if not isinstance(manifest.get(field), str) or not manifest[field].strip():
                raise ValueError(f"checkpoint manifest {field} is invalid")
        components = manifest.get("components")
        if not isinstance(components, Mapping) or set(components) != set(COMPONENTS):
            raise ValueError("checkpoint component manifest is invalid")
        verified, missing, changed = [], [], []
        for name in COMPONENTS:
            artifact = components[name]
            if artifact is None:
                missing.append(name)
                continue
            if not isinstance(artifact, Mapping) or set(artifact) != {"path", "size_bytes", "sha256"}:
                raise ValueError(f"checkpoint artifact {name} metadata is invalid")
            if not isinstance(artifact["path"], str) or not artifact["path"]:
                raise ValueError(f"checkpoint artifact {name} path is invalid")
            if not isinstance(artifact["sha256"], str) or len(artifact["sha256"]) != 64 or any(char not in "0123456789abcdef" for char in artifact["sha256"]):
                raise ValueError(f"checkpoint artifact {name} SHA-256 is invalid")
            path = Path(artifact["path"])
            if not path.is_file():
                missing.append(name)
                continue
            if isinstance(artifact["size_bytes"], bool) or not isinstance(artifact["size_bytes"], int) or artifact["size_bytes"] < 0:
                raise ValueError(f"checkpoint artifact {name} size is invalid")
            if path.stat().st_size != artifact["size_bytes"] or cls._sha256(path) != artifact["sha256"]:
                changed.append(name)
            else:
                verified.append(name)
        missing_required = sorted(REQUIRED_COMPONENTS.intersection(missing))
        full = not missing
        if manifest.get("required_components_present") is not (not missing_required):
            raise ValueError("checkpoint required-component flag does not match its artifacts")
        if manifest.get("full_state_complete") is not full:
            raise ValueError("checkpoint full-state flag does not match its artifacts")
        if changed:
            raise ValueError(f"checkpoint artifacts changed since manifest creation: {changed}")
        if missing_required:
            raise ValueError(f"required checkpoint artifacts are missing: {missing_required}")
        if require_full_state and not full:
            raise ValueError(f"full checkpoint state is incomplete; missing={missing}")
        return {"status": "verified_full" if full else "verified_partial",
                "verified_components": verified, "missing_components": missing,
                "full_state_complete": full, "restore_order": list(RESTORE_ORDER)}

    @classmethod
    def write(cls, path: str | os.PathLike[str], manifest: Mapping[str, Any]) -> dict[str, Any]:
        cls.verify(manifest, require_full_state=False)
        target = Path(path).expanduser().resolve()
        if not target.parent.is_dir():
            raise FileNotFoundError(target.parent)
        fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(dict(manifest), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return {"path": str(target), "sha256": cls._sha256(target),
                "verification": cls.verify(manifest, require_full_state=False)}

    @classmethod
    def read(cls, path: str | os.PathLike[str], *, require_full_state: bool = False) -> dict[str, Any]:
        with Path(path).expanduser().open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        cls.verify(manifest, require_full_state=require_full_state)
        return manifest


class NativeCheckpointRestoreCoordinator:
    """Preflight and transactionally restore manifest components in declared order.

    The coordinator deliberately delegates serialization to component-specific
    loaders. It snapshots every target before the first mutation and rolls back
    in reverse order if any loader fails.
    """

    @classmethod
    def restore(
        cls,
        manifest: Mapping[str, Any],
        *,
        loaders: Mapping[str, Any],
        snapshotters: Mapping[str, Any],
        restorers: Mapping[str, Any],
        expected_code_revision: str | None = None,
        expected_architecture_signature: str | None = None,
        require_full_state: bool = True,
    ) -> dict[str, Any]:
        verification = NativeCheckpointManifest.verify(manifest, require_full_state=require_full_state)
        if expected_code_revision is not None and manifest["code_revision"] != expected_code_revision:
            raise ValueError("checkpoint code revision does not match the requested revision")
        if (expected_architecture_signature is not None
                and manifest["architecture_signature"] != expected_architecture_signature):
            raise ValueError("checkpoint architecture signature does not match the requested architecture")

        present = {name for name, artifact in manifest["components"].items() if artifact is not None}
        for label, callbacks in (("loaders", loaders), ("snapshotters", snapshotters), ("restorers", restorers)):
            if not isinstance(callbacks, Mapping) or set(callbacks) != present:
                raise ValueError(f"{label} must provide exactly the present checkpoint components")
            if any(not callable(callback) for callback in callbacks.values()):
                raise TypeError(f"{label} values must be callable")

        ordered = [name for name in RESTORE_ORDER if name in present]
        # Capture all rollback states before invoking any loader.
        rollback_states = {name: snapshotters[name]() for name in ordered}
        attempted: list[str] = []
        try:
            for name in ordered:
                attempted.append(name)
                loaders[name](Path(manifest["components"][name]["path"]))
        except BaseException as error:
            rollback_errors: list[str] = []
            for name in reversed(attempted):
                try:
                    restorers[name](rollback_states[name])
                except Exception as rollback_error:  # noqa: BLE001 -- rollback must continue for every component.
                    rollback_errors.append(f"{name}: {type(rollback_error).__name__}: {rollback_error}")
            if rollback_errors:
                error.add_note("checkpoint restore rollback failures: " + "; ".join(rollback_errors))
            raise

        return {
            "status": "restored_full" if verification["full_state_complete"] else "restored_partial",
            "restored_components": ordered,
            "skipped_components": verification["missing_components"],
            "rollback_available": True,
            "verification": verification,
        }


__all__ = ["COMPONENTS", "REQUIRED_COMPONENTS", "RESTORE_ORDER", "NativeCheckpointManifest", "NativeCheckpointRestoreCoordinator"]
