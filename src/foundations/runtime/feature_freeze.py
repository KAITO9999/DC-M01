"""Host-owned persistent feature freeze policy with fail-closed capability checks."""
from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class FeatureFrozenError(PermissionError):
    """An operation is blocked by the host feature-freeze policy."""


class HardFrozenFeatureError(FeatureFrozenError):
    """A hard-frozen feature cannot be enabled through the regular control API."""


FEATURE_REGISTRY: dict[str, dict[str, Any]] = {
    "agent.autonomous_tools": {
        "default_frozen": True, "hard": False,
        "description": "External provider model-selected file, command, and remote tool dispatch; host mediation remains required.",
    },
    "runtime.context.configure": {
        "default_frozen": False, "hard": False,
        "description": "Trusted-host context-profile and local model-runtime reconfiguration.",
    },
    "model.session_state.manage": {
        "default_frozen": True, "hard": False,
        "description": "Host-approved mutation of persistent logical memory and opaque model-session state, including edit, forget, erase, and delete.",
    },
    "tools.files.read": {
        "default_frozen": False, "hard": False,
        "description": "Read files inside the configured application workspace.",
    },
    "tools.files.write": {
        "default_frozen": True, "hard": False,
        "description": "Create or edit files inside the configured application workspace.",
    },
    "tools.files.delete": {
        "default_frozen": True, "hard": False,
        "description": "Delete files inside the configured application workspace.",
    },
    "tools.command.execute": {
        "default_frozen": True, "hard": False,
        "description": "Run host-approved argv commands without a shell.",
    },
    "tools.remote.mcp": {
        "default_frozen": True, "hard": False,
        "description": "Call authenticated, capability-scoped remote MCP adapters.",
    },
    "web.http": {
        "default_frozen": True, "hard": True,
        "description": "Outbound HTTP is hard-frozen for the current development phase.",
    },
    "learning.dataset.acquire": {
        "default_frozen": True, "hard": False,
        "description": "Host-approved, source-allowlisted, bounded HTTPS acquisition of immutable training-data files only; not a general HTTP capability.",
    },
    "web.search.readonly": {
        "default_frozen": True, "hard": False,
        "description": "Fixed-host, GET-only search queries; no page controls, comments, replies, or destination fetches.",
    },
    "model.weight_mutation": {
        "default_frozen": True, "hard": False,
        "description": "Mutating source or active model weights requires explicit host approval.",
    },
    "model.student_training": {
        "default_frozen": True, "hard": False,
        "description": "Run recurrent-student training jobs.",
    },
    "model.student_promotion": {
        "default_frozen": True, "hard": False,
        "description": "Promote a trained student to an active inference profile.",
    },
    "media.snapshot": {
        "default_frozen": True, "hard": False,
        "description": "Local-only bounded recent-frame GIF generation; no network stream or media-provided code.",
    },
    "media.decode": {
        "default_frozen": True, "hard": False,
        "description": "Decode image, audio, GIF, or video inputs for model interpretation.",
    },
    "media.generate_2d": {
        "default_frozen": True, "hard": False,
        "description": "Generate or edit 2D scenes, images, and animation representations.",
    },
    "media.generate_2_5d": {
        "default_frozen": True, "hard": False,
        "description": "Generate or edit layered 2.5D scenes with explicit depth and camera relationships.",
    },
    "media.generate_3d": {
        "default_frozen": True, "hard": False,
        "description": "Generate or edit 3D scene and animation representations.",
    },
    "media.decode_pdf": {
        "default_frozen": True, "hard": False,
        "description": "Extract bounded PDF text, render pages and perform OCR for model interpretation.",
    },
    "media.generate_video": {
        "default_frozen": True, "hard": False,
        "description": "Generate or revise bounded video clips from approved media plans and providers.",
    },
    "media.generate_animation": {
        "default_frozen": True, "hard": False,
        "description": "Generate or revise keyframes, timing, interpolation and animation exports.",
    },
    "teacher.inference": {
        "default_frozen": True, "hard": False,
        "description": "Call a separately approved external teacher or evaluator model.",
    },
    "teacher.output.training_ingest": {
        "default_frozen": True, "hard": False,
        "description": "Admit external teacher outputs into a DC-M training candidate after rights and provenance checks.",
    },
    "evaluation.external_model": {
        "default_frozen": True, "hard": False,
        "description": "Use an external model as a blind evaluation judge under an approved evaluation protocol.",
    },
    "expertise.remote_ingest": {
        "default_frozen": True, "hard": False,
        "description": "Acquire external domain expertise packages for local adaptation.",
    },
    "compute.gpu.execute": {
        "default_frozen": True, "hard": False,
        "description": "Schedule model or numeric work on a verified GPU executor.",
    },
    "compute.npu.execute": {
        "default_frozen": True, "hard": False,
        "description": "Schedule model or numeric work on a verified NPU executor.",
    },
}


class FeatureFreezeController:
    """Persist host decisions; unknown capabilities are always denied.

    This is a feature gate, not an OS sandbox or authorization replacement.
    Tool adapters must check it immediately before their side effect.
    """

    SCHEMA_VERSION = 1
    MAX_REASON_CHARS = 300
    MAX_ACTOR_CHARS = 80
    _lock = threading.RLock()

    def __init__(self, path: str | Path | None = None) -> None:
        default_root = Path(__file__).resolve().parents[3]
        configured_path = os.environ.get("DCM01_FEATURE_FREEZE_PATH")
        selected_path = path if path is not None else configured_path
        self.path = Path(selected_path) if selected_path is not None else default_root / "configs" / "feature_freeze.json"
        self.path = self.path.expanduser().resolve()

    @staticmethod
    def _default_state() -> dict[str, Any]:
        now = time.time()
        features: dict[str, Any] = {}
        for name, meta in FEATURE_REGISTRY.items():
            frozen = bool(meta["default_frozen"])
            if name == "web.http":
                reason = "hard freeze: arbitrary outbound HTTP is disabled"
            elif name == "learning.dataset.acquire":
                reason = "default frozen: host-approved pinned-source HTTPS only; general web.http remains hard-frozen"
            elif name == "web.search.readonly":
                reason = "read-only search remains frozen until checklist, model reflection, and security gates pass"
            elif name == "media.snapshot":
                reason = "local snapshot generation remains frozen until decoder and output validation pass"
            elif name == "model.weight_mutation":
                reason = "default frozen: model weights remain immutable until host approval"
            elif frozen:
                reason = "default frozen until explicitly enabled by the host"
            else:
                reason = "enabled read-only capability"
            features[name] = {
                "frozen": frozen, "hard": bool(meta["hard"]),
                "reason": reason, "updated_at": now, "updated_by": "system_default",
            }
        return {
            "schema_version": FeatureFreezeController.SCHEMA_VERSION,
            "global_frozen": False,
            "global_reason": "normal operation; only individually enabled features may run",
            "updated_at": now,
            "features": features,
        }

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with lock_path.open("a+b") as stream:
            try:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            except ImportError:
                pass
            try:
                yield
            finally:
                try:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                except ImportError:
                    pass

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.path.exists():
            return self._default_state()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load feature-freeze policy: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("feature-freeze policy has an unsupported schema")
        if not isinstance(raw.get("global_frozen"), bool):
            raise ValueError("global_frozen must be boolean")  # noqa: TRY004 -- persisted policy schema validation keeps ValueError API
        if not isinstance(raw.get("global_reason"), str):
            raise ValueError("global_reason must be text")  # noqa: TRY004 -- persisted policy schema validation keeps ValueError API
        saved = raw.get("features")
        if not isinstance(saved, dict):
            raise ValueError("features must be an object")  # noqa: TRY004 -- persisted policy schema validation keeps ValueError API
        unknown = set(saved) - set(FEATURE_REGISTRY)
        if unknown:
            raise ValueError(f"feature-freeze policy contains unknown features: {sorted(unknown)}")

        state = self._default_state()
        state["global_frozen"] = raw["global_frozen"]
        state["global_reason"] = raw["global_reason"]
        state["updated_at"] = raw.get("updated_at", state["updated_at"])
        for name, record in saved.items():
            if not isinstance(record, dict) or not isinstance(record.get("frozen"), bool):
                raise ValueError(f"invalid freeze record for {name}")  # noqa: TRY004 -- persisted policy schema validation keeps ValueError API
            hard = bool(FEATURE_REGISTRY[name]["hard"])
            if record.get("hard", hard) is not hard:
                raise ValueError(f"hard-freeze classification cannot be changed for {name}")
            if hard and not record["frozen"]:
                raise HardFrozenFeatureError(f"{name} is hard-frozen and cannot be enabled")
            reason = record.get("reason", "")
            actor = record.get("updated_by", "unknown")
            updated_at = record.get("updated_at", state["updated_at"])
            if not isinstance(reason, str) or len(reason) > self.MAX_REASON_CHARS:
                raise ValueError(f"invalid reason for {name}")
            if not isinstance(actor, str) or len(actor) > self.MAX_ACTOR_CHARS:
                raise ValueError(f"invalid actor for {name}")
            if isinstance(updated_at, bool) or not isinstance(updated_at, (int, float)):
                raise ValueError(f"invalid updated_at for {name}")  # noqa: TRY004 -- persisted policy schema validation keeps ValueError API
            state["features"][name] = {
                "frozen": record["frozen"], "hard": hard,
                "reason": reason, "updated_at": float(updated_at), "updated_by": actor,
            }
        return state

    def _save_unlocked(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=".feature-freeze-", suffix=".tmp", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            try:
                directory_fd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def status(self) -> dict[str, Any]:
        with self._lock, self._file_lock():
            return copy.deepcopy(self._load_unlocked())

    def is_frozen(self, feature: str) -> bool:
        if not isinstance(feature, str) or feature not in FEATURE_REGISTRY:
            raise KeyError(f"unregistered feature: {feature!r}")
        state = self.status()
        return bool(state["global_frozen"] or state["features"][feature]["frozen"])

    def require_enabled(self, feature: str) -> None:
        if not isinstance(feature, str) or feature not in FEATURE_REGISTRY:
            raise KeyError(f"unregistered feature: {feature!r}")
        with self._lock, self._file_lock():
            state = self._load_unlocked()
            record = state["features"][feature]
            if state["global_frozen"]:
                raise FeatureFrozenError(
                    f"{feature} is blocked by global freeze: {state['global_reason']}"
                )
            if record["frozen"]:
                raise FeatureFrozenError(f"{feature} is frozen: {record['reason']}")

    def set_frozen(
        self, feature: str, frozen: bool, *, reason: str, actor: str = "host",
    ) -> dict[str, Any]:
        if not isinstance(feature, str) or feature not in FEATURE_REGISTRY:
            raise KeyError(f"unregistered feature: {feature!r}")
        if not isinstance(frozen, bool):
            raise TypeError("frozen must be boolean")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > self.MAX_REASON_CHARS:
            raise ValueError("reason must be non-empty and at most 300 characters")
        if not isinstance(actor, str) or not actor.strip() or len(actor) > self.MAX_ACTOR_CHARS:
            raise ValueError("actor must be non-empty and at most 80 characters")
        if FEATURE_REGISTRY[feature]["hard"] and not frozen:
            raise HardFrozenFeatureError(f"{feature} is hard-frozen")
        with self._lock, self._file_lock():
            state = self._load_unlocked()
            state["features"][feature].update({
                "frozen": frozen, "reason": reason.strip(),
                "updated_at": time.time(), "updated_by": actor.strip(),
            })
            state["updated_at"] = time.time()
            self._save_unlocked(state)
            return copy.deepcopy(state["features"][feature])

    def set_global_frozen(
        self, frozen: bool, *, reason: str, actor: str = "host",
    ) -> dict[str, Any]:
        if not isinstance(frozen, bool):
            raise TypeError("frozen must be boolean")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > self.MAX_REASON_CHARS:
            raise ValueError("reason must be non-empty and at most 300 characters")
        if not isinstance(actor, str) or not actor.strip() or len(actor) > self.MAX_ACTOR_CHARS:
            raise ValueError("actor must be non-empty and at most 80 characters")
        with self._lock, self._file_lock():
            state = self._load_unlocked()
            state["global_frozen"] = frozen
            state["global_reason"] = reason.strip()
            state["updated_at"] = time.time()
            self._save_unlocked(state)
            return {
                "global_frozen": frozen,
                "global_reason": state["global_reason"],
                "updated_at": state["updated_at"],
                "updated_by": actor.strip(),
            }
