"""Trusted provider manifests and deterministic capability registry.

Dynamic providers are discovered from providers.d/<id>/provider.json. Their code is
never imported until explicitly trusted by SHA-256, and changes revoke that trust.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import types
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROVIDER_DIR = PROJECT_ROOT / "providers.d"
TRUST_PATH = PROJECT_ROOT / "configs" / "provider_trust.json"
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ProviderManifest:
    id: str
    title: str
    family: str
    capabilities: tuple[str, ...]
    status: str = "implemented"
    entrypoint: str | None = None
    integration: str = ""
    runtime_available: bool = True
    trusted: bool = True
    source_path: str | None = None
    code_sha256: str | None = None

    def __post_init__(self) -> None:
        if not _ID_RE.fullmatch(self.id):
            raise ValueError("provider id must match [a-z0-9][a-z0-9._-]{0,63}")
        if self.family not in {"native", "external", "tool"}:
            raise ValueError("provider family must be native, external, or tool")
        if self.status not in {"implemented", "experimental", "planned", "runtime-limited"}:
            raise ValueError("unsupported provider status")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("provider capabilities must be unique")
        if any(not isinstance(item, str) or not item.strip() for item in self.capabilities):
            raise ValueError("provider capabilities must be non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["capabilities"] = list(self.capabilities)
        return row


class ProviderRegistry:
    def __init__(self, manifests: Iterable[ProviderManifest] = ()) -> None:
        self._providers: dict[str, ProviderManifest] = {}
        for manifest in manifests:
            self.register(manifest)

    def register(self, manifest: ProviderManifest) -> None:
        if not isinstance(manifest, ProviderManifest):
            raise TypeError("manifest must be ProviderManifest")
        if manifest.id in self._providers:
            raise ValueError(f"provider already registered: {manifest.id}")
        self._providers[manifest.id] = manifest

    def get(self, provider_id: str) -> ProviderManifest:
        try:
            return self._providers[provider_id]
        except KeyError as exc:
            raise KeyError(f"unknown provider: {provider_id}") from exc

    def list(self) -> list[dict[str, Any]]:
        return [self._providers[key].to_dict() for key in sorted(self._providers)]

    def resolve(self, provider_id: str, capability: str) -> ProviderManifest:
        provider = self.get(provider_id)
        if not provider.trusted:
            raise RuntimeError(f"provider is discovered but not trusted: {provider_id}")
        if not provider.runtime_available:
            raise RuntimeError(f"provider is not available in this runtime: {provider_id}")
        if capability not in provider.capabilities:
            raise RuntimeError(f"provider {provider_id} does not expose capability: {capability}")
        if provider.status == "planned":
            raise RuntimeError(f"provider capability is planned, not executable: {provider_id}/{capability}")
        if not provider.entrypoint:
            raise RuntimeError(f"provider has no executable entrypoint: {provider_id}")
        return provider


def _read_trust(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("provider trust store must be a JSON object")
    return value


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _plugin_fingerprint(provider_root: Path) -> str:
    root = provider_root.resolve()
    if provider_root.is_symlink() or not root.is_dir():
        raise ValueError("provider directory must be a real directory")
    files = [root / "provider.json"]
    for candidate in root.rglob("*.py"):
        if candidate.is_symlink() or not candidate.resolve().is_relative_to(root):
            raise ValueError("provider code cannot contain symlinks or escape its directory")
        files.append(candidate)
    files = sorted(set(files), key=lambda item: item.relative_to(root).as_posix())
    if not 1 <= len(files) <= 257:
        raise ValueError("provider package must contain 1..256 Python files plus its manifest")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        if not path.is_file():
            raise ValueError(f"provider file is missing: {path.name}")
        raw = path.read_bytes()
        total_bytes += len(raw)
        if total_bytes > 10 * 1024 * 1024:
            raise ValueError("provider package exceeds 10 MiB")
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def _dynamic_manifest(provider_root: Path, trust: dict[str, Any]) -> ProviderManifest:
    manifest_path = provider_root / "provider.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"provider manifest must be an object: {manifest_path}")
    provider_id = raw.get("id")
    if not isinstance(provider_id, str) or not _ID_RE.fullmatch(provider_id):
        raise ValueError(f"invalid provider id in {manifest_path}")
    if provider_root.name != provider_id:
        raise ValueError(f"provider directory must match manifest id: {provider_id}")
    entrypoint = raw.get("entrypoint")
    if not isinstance(entrypoint, str) or ":" not in entrypoint:
        raise ValueError(f"entrypoint must be 'relative_file.py:callable': {provider_id}")
    relative_file, callable_name = entrypoint.rsplit(":", 1)
    if not callable_name.isidentifier():
        raise ValueError(f"entrypoint callable must be a Python identifier: {provider_id}")
    target = (provider_root / relative_file).resolve()
    if not target.is_relative_to(provider_root.resolve()) or target.suffix != ".py" or not target.is_file():
        raise ValueError(f"provider entrypoint must be a Python file within its provider directory: {provider_id}")
    digest = _plugin_fingerprint(provider_root)
    trusted_row = trust.get(provider_id, {})
    trusted = isinstance(trusted_row, dict) and trusted_row.get("sha256") == digest
    capabilities = raw.get("capabilities", [])
    if not isinstance(capabilities, list):
        raise TypeError(f"provider capabilities must be a list: {provider_id}")
    return ProviderManifest(
        id=provider_id,
        title=str(raw.get("title") or provider_id),
        family=str(raw.get("family") or "external"),
        capabilities=tuple(capabilities),
        status=str(raw.get("status") or "experimental"),
        entrypoint=entrypoint,
        integration=str(raw.get("integration") or "Dynamic local provider."),
        runtime_available=trusted,
        trusted=trusted,
        source_path=str(provider_root.resolve()),
        code_sha256=digest,
    )

def builtin_registry(root: str | Path | None = None) -> ProviderRegistry:
    """Return built-ins plus dynamically discovered, hash-trusted local providers."""
    project = Path(root).resolve() if root is not None else PROJECT_ROOT
    builtins = ProviderRegistry((
        ProviderManifest(
            id="tinychargru", title="TinyCharGRU", family="native",
            capabilities=("chat", "train", "online_correction", "native_state"),
            status="implemented", entrypoint="src.ai.native.provider:create_session",
            integration="Native char-GRU provider; lifecycle is owned by ProviderSupervisor.",
        ),
        ProviderManifest(
            id="native-masked-diffusion", title="HMDLM / BLT-D masked-diffusion candidate", family="native",
            capabilities=("chat", "inference_only", "byte_latent", "discrete_diffusion",
                          "hierarchical_masked_diffusion", "hnet_optional"),
            status="experimental", entrypoint="src.ai.native.diffusion_provider:create_session",
            integration="Explicitly selected experimental masked-diffusion provider. Loads provenance-bearing HMDLM or independent BLT-D candidate checkpoints; H-Net remains a separate optional structural segmenter. Training and promotion remain separate.",
        ),
        ProviderManifest(
            id="tinychargru-numpy", title="TinyCharGRU Torch-free NumPy worker", family="native",
            capabilities=("chat", "inference_only", "torch_free_worker"),
            status="experimental", entrypoint="src.ai.native.numpy_worker_provider:create_session",
            integration="Opt-in inference-only provider. ProviderSupervisor owns the session; a supervised child process runs the NumPy export without importing Torch. Training and tool execution are not exposed.",
        ),
        ProviderManifest(
            id="qwen35-memory", title="Qwen3.5-0.8B under DC-M01 memory control", family="external",
            capabilities=("chat", "observed_state", "logical_memory", "persisted_history",
                          "external_slot_state", "dc_m01_tool_context", "immutable_model_metadata"),
            status="experimental", entrypoint="src.ai.external.provider:create_session",
            integration="Qwen3.5 dense hybrid-attention model; DC-M01 owns system policy, memory retrieval, history, verified tool context, and commit. Model metadata is immutable and excluded from episodic history/MoE routing.",
        ),
        ProviderManifest(
            id="smollm2-memory", title="SmolLM2 through DC-M logical memory", family="external",
            capabilities=("chat", "observed_state", "logical_memory", "persisted_history",
                          "external_slot_state"),
            status="experimental", entrypoint="src.ai.external.provider:create_session",
            integration="External llama-server process with DC-M logical memory and opaque slot-state save/restore.",
        ),
        ProviderManifest(
            id="external-teacher", title="External teacher output intake", family="external",
            capabilities=("teacher_artifact_ingest", "provenance"),
            status="experimental", entrypoint="src.ai.native.teacher_data:TeacherDataset",
            integration="Teacher outputs are candidate records; ingestion does not certify truth.",
        ),
    ))
    providers_dir = project / "providers.d"
    if providers_dir.is_dir():
        trust = _read_trust(project / "configs" / "provider_trust.json")
        for path in sorted(providers_dir.iterdir()):
            if not path.is_dir() or path.is_symlink():
                continue
            try:
                builtins.register(_dynamic_manifest(path, trust))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                # A malformed plugin is visible as a discovery error in diagnostics,
                # never imported or allowed to block built-in providers.
                continue
    return builtins


def trust_provider(provider_id: str, root: str | Path | None = None) -> dict[str, Any]:
    """Explicitly trust the current entrypoint bytes for one local provider."""
    project = Path(root).resolve() if root is not None else PROJECT_ROOT
    provider_root = project / "providers.d" / provider_id
    manifest = _dynamic_manifest(provider_root, {})
    trust_path = project / "configs" / "provider_trust.json"
    trust = _read_trust(trust_path)
    trust[provider_id] = {
        "sha256": manifest.code_sha256,
        "trusted_at_unix": time.time(),
        "entrypoint": manifest.entrypoint,
        "package_scope": "manifest plus all .py files under this provider directory",
    }
    _write_json_atomic(trust_path, trust)
    return {"provider_id": provider_id, "trusted": True, "sha256": manifest.code_sha256}


def load_provider_factory(manifest: ProviderManifest, root: str | Path | None = None) -> Callable[..., Any]:
    """Load trusted provider code as a package so its relative imports remain local."""
    if not manifest.trusted or not manifest.runtime_available:
        raise RuntimeError(f"provider cannot be imported before trust: {manifest.id}")
    if not manifest.entrypoint:
        raise RuntimeError(f"provider entrypoint missing: {manifest.id}")
    if manifest.source_path:
        provider_root = Path(manifest.source_path).resolve()
        current_digest = _plugin_fingerprint(provider_root)
        if current_digest != manifest.code_sha256:
            raise RuntimeError(f"provider package changed after registration: {manifest.id}")
        relative_file, callable_name = manifest.entrypoint.rsplit(":", 1)
        target = (provider_root / relative_file).resolve()
        if not target.is_relative_to(provider_root) or not target.is_file():
            raise RuntimeError("provider entrypoint escaped its trusted directory")
        parent_name = "dc_m_dynamic_plugins"
        parent = sys.modules.get(parent_name)
        if parent is None:
            parent = types.ModuleType(parent_name)
            parent.__path__ = []
            sys.modules[parent_name] = parent
        package_name = f"{parent_name}.{manifest.id.replace('-', '_')}_{current_digest[:10]}"
        package = sys.modules.get(package_name)
        if package is None:
            package = types.ModuleType(package_name)
            package.__path__ = [str(provider_root)]
            package.__package__ = package_name
            sys.modules[package_name] = package
        relative_module = Path(relative_file).with_suffix("").as_posix().replace("/", ".")
        module_name = f"{package_name}.{relative_module}"
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, target)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"cannot load provider module: {manifest.id}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
    else:
        module_name, callable_name = manifest.entrypoint.rsplit(":", 1)
        module = importlib.import_module(module_name)
    factory = getattr(module, callable_name, None)
    if not callable(factory):
        raise TypeError(f"provider factory is not callable: {manifest.id}/{callable_name}")
    return factory
