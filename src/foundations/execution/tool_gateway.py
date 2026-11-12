"""Bounded file, command and remote capability adapters.

The file root is an application-level path boundary, not an OS process sandbox.
Commands are disabled by default and only run as argv with a host-owned allow-list.
Remote transport is injected; this module opens no network connection itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from src.foundations.runtime.feature_freeze import (
    FeatureFreezeController,
    FeatureFrozenError,
)


class ToolAuthorizationError(PermissionError):
    """A requested tool action exceeded its configured capability or freeze policy."""


def _require_feature(policy: FeatureFreezeController, feature: str) -> None:
    try:
        policy.require_enabled(feature)
    except FeatureFrozenError as exc:
        raise ToolAuthorizationError(str(exc)) from exc


class FileToolSandbox:
    MAX_FILE_BYTES = 1 * 1024 * 1024
    MAX_LIST_ITEMS = 512

    def __init__(self, root: str | Path, *, max_file_bytes: int = MAX_FILE_BYTES,
                 freeze_policy: FeatureFreezeController | None = None) -> None:
        if isinstance(max_file_bytes, bool) or not isinstance(max_file_bytes, int) or max_file_bytes < 1:
            raise ValueError("max_file_bytes must be a positive integer")
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise PermissionError("file workspace root must be a regular directory")
        self.max_file_bytes = max_file_bytes
        self.freeze_policy = freeze_policy or FeatureFreezeController()

    def _relative(self, value: str, *, allow_dot: bool = False) -> PurePosixPath:
        if not isinstance(value, str) or not value or "\x00" in value or "\\" in value:
            raise PermissionError("path must be a non-empty relative POSIX path")
        candidate = PurePosixPath(value)
        if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
            if allow_dot and value == ".":
                return candidate
            raise PermissionError("absolute paths, traversal and dot segments are not allowed")
        if candidate.parts and ":" in candidate.parts[0]:
            raise PermissionError("drive-qualified paths are not allowed")
        return candidate

    def _resolve(self, value: str, *, allow_missing: bool = False, allow_dot: bool = False) -> Path:
        relative = self._relative(value, allow_dot=allow_dot)
        current = self.root
        if str(relative) == ".":
            return current
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PermissionError("symbolic links are not allowed inside the file workspace")
        resolved = current.resolve(strict=not allow_missing)
        if resolved != self.root and self.root not in resolved.parents:
            raise PermissionError("path escapes the file workspace")
        return current

    def _bounded_text(self, content: str) -> bytes:
        if not isinstance(content, str):
            raise TypeError("file content must be text")
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise ValueError("file content exceeds the configured size limit")
        return encoded

    def create_file(self, path: str, content: str) -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.files.write")
        data = self._bounded_text(content)
        destination = self._resolve(path, allow_missing=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination = self._resolve(path, allow_missing=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(destination, flags, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            try:
                destination.unlink()
            except FileNotFoundError:
                pass
            raise
        return {"status": "created", "path": self._relative(path).as_posix(),
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def read_file(self, path: str) -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.files.read")
        target = self._resolve(path)
        if not target.is_file():
            raise FileNotFoundError(path)
        data = target.read_bytes()
        if len(data) > self.max_file_bytes:
            raise ValueError("file exceeds the configured read limit")
        try:
            content = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("binary files are not supported by the text file tool") from exc
        return {"path": self._relative(path).as_posix(), "content": content,
                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def edit_file(
        self,
        path: str,
        *,
        expected_sha256: str,
        old_text: str,
        new_text: str,
    ) -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.files.write")
        if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
            raise ValueError("expected_sha256 must be a SHA-256 digest")
        target = self._resolve(path)
        if not target.is_file():
            raise FileNotFoundError(path)
        previous = target.read_bytes()
        actual = hashlib.sha256(previous).hexdigest()
        if actual != expected_sha256:
            raise RuntimeError("file changed since it was read; refusing a stale edit")
        try:
            content = previous.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("binary files cannot be edited as text") from exc
        if not isinstance(old_text, str) or not old_text:
            raise ValueError("old_text must be a non-empty exact match")
        if not isinstance(new_text, str) or content.count(old_text) != 1:
            raise ValueError("old_text must match exactly once")
        updated = content.replace(old_text, new_text, 1)
        data = self._bounded_text(updated)
        fd, temporary = tempfile.mkstemp(prefix=".dcm-tool-edit-", suffix=".tmp", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected_sha256:
                raise RuntimeError("file changed during edit; refusing to overwrite")
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return {"status": "edited", "path": self._relative(path).as_posix(),
                "content": updated, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    def delete_file(self, path: str, *, confirmed: bool = False) -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.files.delete")
        if confirmed is not True:
            raise ToolAuthorizationError("file deletion requires explicit confirmation")
        target = self._resolve(path)
        if not target.is_file():
            raise FileNotFoundError(path)
        target.unlink()
        return {"status": "deleted", "path": self._relative(path).as_posix()}

    def list_files(self, path: str = ".") -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.files.read")
        base = self._resolve(path, allow_dot=True)
        if not base.is_dir():
            raise NotADirectoryError(path)
        result: list[str] = []
        for current, directories, filenames in os.walk(base, followlinks=False):
            current_path = Path(current)
            directories[:] = sorted(
                name for name in directories if not (current_path / name).is_symlink()
            )
            for name in sorted(filenames):
                file_path = current_path / name
                if file_path.is_symlink() or not file_path.is_file():
                    continue
                result.append(file_path.relative_to(self.root).as_posix())
                if len(result) > self.MAX_LIST_ITEMS:
                    raise ValueError("file listing exceeds the configured item limit")
        return {"files": sorted(result), "count": len(result)}


class CommandToolRunner:
    """Run only exact host-approved argv prefixes; no shell and no default tools."""

    FORBIDDEN_EXECUTABLES = frozenset({
        "sh", "bash", "zsh", "fish", "dash", "ash", "cmd", "powershell", "pwsh",
    })
    OUTPUT_LIMIT_BYTES = 64 * 1024
    MAX_TIMEOUT_SECONDS = 60

    def __init__(self, *, allowed_commands: Mapping[str, Sequence[str]] | None = None,
                 freeze_policy: FeatureFreezeController | None = None) -> None:
        self.allowed_commands = {
            key: tuple(value) for key, value in (allowed_commands or {}).items()
        }
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        for name, prefix in self.allowed_commands.items():
            if (not isinstance(name, str) or not name or not prefix
                    or any(not isinstance(part, str) or not part for part in prefix)):
                raise ValueError("command allow-list entries must contain a name and argv prefix")

    def run(
        self,
        name: str,
        argv: Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout_seconds: float = 10,
    ) -> dict[str, Any]:
        _require_feature(self.freeze_policy, "tools.command.execute")
        if not isinstance(name, str) or not name or name in self.FORBIDDEN_EXECUTABLES:
            raise ToolAuthorizationError("command executable is not permitted")
        if name not in self.allowed_commands:
            raise ToolAuthorizationError(f"command is not in the host allow-list: {name}")
        if not isinstance(argv, (list, tuple)) or any(not isinstance(arg, str) or "\x00" in arg for arg in argv):
            raise ValueError("argv must be a sequence of text arguments")
        if any(arg in {"-c", "--command", "/c", "-Command"} for arg in argv):
            raise ToolAuthorizationError("shell/eval command arguments are not permitted")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not 0 < timeout_seconds <= self.MAX_TIMEOUT_SECONDS:
            raise ValueError("timeout_seconds is outside the permitted range")
        prefix = self.allowed_commands[name]
        candidate = (name, *argv)
        if candidate[:len(prefix)] != prefix:
            raise ToolAuthorizationError("argv does not match the host-approved command prefix")
        executable = shutil.which(name)
        if executable is None:
            raise FileNotFoundError(f"approved executable is not installed: {name}")
        resolved_cwd = Path(cwd).expanduser().resolve() if cwd is not None else None
        if resolved_cwd is not None and not resolved_cwd.is_dir():
            raise NotADirectoryError(resolved_cwd)
        _require_feature(self.freeze_policy, "tools.command.execute")
        completed = subprocess.run(
            [executable, *argv],
            cwd=str(resolved_cwd) if resolved_cwd else None,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=float(timeout_seconds),
            check=False,
            shell=False,
        )
        stdout = completed.stdout[:self.OUTPUT_LIMIT_BYTES].decode("utf-8", "replace")
        stderr = completed.stderr[:self.OUTPUT_LIMIT_BYTES].decode("utf-8", "replace")
        return {
            "returncode": int(completed.returncode),
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": len(completed.stdout) > self.OUTPUT_LIMIT_BYTES,
            "stderr_truncated": len(completed.stderr) > self.OUTPUT_LIMIT_BYTES,
            "shell": False,
            "command": name,
        }


class RemoteToolAdapter:
    """Capability-scoped remote call contract; transport must be supplied by a trusted host."""

    MAX_ARGUMENT_BYTES = 8192
    MAX_REQUEST_IDS = 1024

    def __init__(
        self,
        *,
        peer_id: str,
        authenticated: bool,
        granted_capabilities: set[str] | frozenset[str],
        transport: Callable[[dict[str, Any]], Any],
        freeze_policy: FeatureFreezeController | None = None,
    ) -> None:
        if not isinstance(peer_id, str) or not peer_id.strip():
            raise ValueError("peer_id must be non-empty")
        if not isinstance(authenticated, bool):
            raise TypeError("authenticated must be boolean")
        if not isinstance(granted_capabilities, (set, frozenset)):
            raise TypeError("granted_capabilities must be a set")
        if not callable(transport):
            raise TypeError("transport must be callable")
        if any(not isinstance(value, str) or not value for value in granted_capabilities):
            raise ValueError("capability names must be non-empty strings")
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.peer_id = peer_id
        self.authenticated = authenticated
        self.granted_capabilities = frozenset(granted_capabilities)
        self.transport = transport
        self._recent_ids: deque[str] = deque()
        self._recent_set: set[str] = set()

    def call(self, capability: str, arguments: Mapping[str, Any], *, request_id: str) -> Any:
        _require_feature(self.freeze_policy, "tools.remote.mcp")
        if not self.authenticated:
            raise ToolAuthorizationError("remote peer is not mutually authenticated")
        if capability not in self.granted_capabilities:
            raise ToolAuthorizationError(f"remote capability is not granted: {capability}")
        if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
            raise ValueError("request_id must be a non-empty bounded string")
        if request_id in self._recent_set:
            raise ToolAuthorizationError("request_id replay was rejected")
        if not isinstance(arguments, Mapping):
            raise TypeError("remote arguments must be an object")
        try:
            encoded = json.dumps(dict(arguments), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("remote arguments must be finite JSON-compatible data") from exc
        if len(encoded.encode("utf-8")) > self.MAX_ARGUMENT_BYTES:
            raise ValueError("remote arguments exceed the configured size limit")
        _require_feature(self.freeze_policy, "tools.remote.mcp")
        envelope = {
            "schema_version": 1,
            "peer_id": self.peer_id,
            "request_id": request_id,
            "capability": capability,
            "arguments": json.loads(encoded),
        }
        self._recent_ids.append(request_id)
        self._recent_set.add(request_id)
        if len(self._recent_ids) > self.MAX_REQUEST_IDS:
            expired = self._recent_ids.popleft()
            self._recent_set.discard(expired)
        return self.transport(envelope)
