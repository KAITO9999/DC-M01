"""Policy-only command boundary for a future isolated educational Linux workspace.

This module classifies proposals and persists the policy toggle. It never starts
a process. PRoot is not considered an OS-enforced security boundary.
"""
from __future__ import annotations

import copy
import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
INPUT_LANGUAGES = [
    "C", "C++", "Rust", "Shell", "Python", "Java", "JavaScript",
    "TypeScript", "WebGPU/WGSL", "mcaddon",
]
KNOWN_COMMANDS = frozenset({
    "pwd", "ls", "cat", "mkdir", "touch", "cp", "mv", "rm", "rmdir",
    "find", "grep", "sed", "awk", "head", "tail", "wc", "sort", "uniq",
    "cut", "tr", "diff", "python3", "node", "npm", "rustc", "cargo",
    "clang", "clang++", "javac", "java", "tsc",
})
DEFAULT_ALLOWLIST = ["pwd", "ls", "cat", "mkdir", "touch", "find", "grep", "head", "tail", "wc"]
HARD_DENY_COMMANDS = frozenset({
    "sh", "bash", "zsh", "fish", "dash", "ash", "cmd", "powershell", "pwsh",
    "history", "fc", "sudo", "su", "doas", "runuser", "mount", "umount",
    "chroot", "proot", "proot-distro", "env", "printenv", "ps", "top", "htop",
    "pgrep", "pidof", "lsof", "curl", "wget", "ssh", "scp", "sftp", "nc",
    "netcat", "telnet", "busybox", "login", "passwd", "getprop", "settings",
    "rm", "mv", "rmdir", "dd", "kill", "pkill", "chmod", "chown", "ln",
})
SENSITIVE_PATH_PARTS = frozenset({
    ".bash_history", ".zsh_history", "fish_history", ".ssh", ".gnupg",
    ".termux", "proc", "sys", "dev", "secrets", "credentials",
})
SHELL_CONTROL_CHARACTERS = frozenset({";", "&", "|", ">", "<", "`", "$", "\n", "\r", "\x00"})

DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "mode": "allowlist",
    "allowlist": list(DEFAULT_ALLOWLIST),
    "denylist": sorted(HARD_DENY_COMMANDS),
    "known_commands": sorted(KNOWN_COMMANDS),
    "input_languages": list(INPUT_LANGUAGES),
    "execution_enabled": False,
    "os_sandbox_status": "unverified",
    "network_mode": "readonly_search_only",
    "workspace_root": "workspace/virtual_linux",
}


class VirtualLinuxPolicyError(ValueError):
    """Invalid virtual Linux policy or command request."""


def _validate_policy(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != set(DEFAULT_POLICY):
        raise VirtualLinuxPolicyError("policy fields do not match the supported schema")
    version = value["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise VirtualLinuxPolicyError("unsupported virtual Linux policy schema")
    if not isinstance(value["mode"], str) or value["mode"] not in {"allowlist", "denylist"}:
        raise VirtualLinuxPolicyError("mode must be allowlist or denylist")
    for name in ("allowlist", "denylist", "known_commands", "input_languages"):
        items = value[name]
        if not isinstance(items, list) or any(not isinstance(item, str) or not item for item in items):
            raise VirtualLinuxPolicyError(f"{name} must be a list of non-empty strings")
        if len(items) != len(set(items)):
            raise VirtualLinuxPolicyError(f"{name} must not contain duplicates")
    if not set(value["known_commands"]).issubset(KNOWN_COMMANDS):
        raise VirtualLinuxPolicyError("known_commands may only narrow the built-in registry")
    if not set(value["allowlist"]).issubset(value["known_commands"]):
        raise VirtualLinuxPolicyError("allowlist contains unknown commands")
    if not HARD_DENY_COMMANDS.issubset(set(value["denylist"])):
        raise VirtualLinuxPolicyError("hard-deny commands cannot be removed")
    if value["input_languages"] != INPUT_LANGUAGES:
        raise VirtualLinuxPolicyError("input language registry is fixed")
    if value["execution_enabled"] is not False:
        raise VirtualLinuxPolicyError("process execution cannot be enabled by this policy store")
    if value["os_sandbox_status"] != "unverified":
        raise VirtualLinuxPolicyError("OS sandbox status requires a separately verified backend")
    if value["network_mode"] != "readonly_search_only":
        raise VirtualLinuxPolicyError("network access is fixed to read-only search")
    if value["workspace_root"] != "workspace/virtual_linux":
        raise VirtualLinuxPolicyError("workspace root is fixed")
    return copy.deepcopy(value)


def _sensitive_argument(value: str) -> bool:
    normalized = value.replace("\\", "/").lower()
    if normalized.startswith(("/", "~")):
        return True
    parts = {part for part in normalized.split("/") if part}
    return ".." in parts or bool(parts.intersection(SENSITIVE_PATH_PARTS))


class VirtualLinuxPolicyStore:
    """Persist the whitelist/blacklist toggle; never executes a command."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser()

    def read(self) -> dict[str, Any]:
        if self.path.is_symlink():
            raise PermissionError("virtual Linux policy path must not be a symlink")
        if not self.path.exists():
            return copy.deepcopy(DEFAULT_POLICY)
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VirtualLinuxPolicyError("virtual Linux policy cannot be read") from exc
        return _validate_policy(saved)

    def write(self, value: dict[str, Any]) -> dict[str, Any]:
        normalized = _validate_policy(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise PermissionError("virtual Linux policy path must not be a symlink")
        fd, temporary = tempfile.mkstemp(
            prefix=".virtual-linux-", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(normalized, stream, ensure_ascii=False, sort_keys=True, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return normalized

    def set_mode(self, mode: str) -> dict[str, Any]:
        if not isinstance(mode, str) or mode not in {"allowlist", "denylist"}:
            raise ValueError("mode must be allowlist or denylist")
        current = self.read()
        current["mode"] = mode
        return self.write(current)

    def decide(self, command_line: str) -> dict[str, Any]:
        """Return a policy decision; even accepted proposals cannot be executed."""
        if not isinstance(command_line, str) or not command_line.strip() or len(command_line) > 2048:
            return self._decision(False, "INVALID_REQUEST")
        if any(character in command_line for character in SHELL_CONTROL_CHARACTERS):
            return self._decision(False, "COMMAND_SYNTAX_BLOCKED")
        try:
            argv = shlex.split(command_line, posix=True)
        except ValueError:
            return self._decision(False, "COMMAND_SYNTAX_BLOCKED")
        if not argv:
            return self._decision(False, "INVALID_REQUEST")
        executable = argv[0]
        if "/" in executable or "\\" in executable:
            return self._decision(False, "COMMAND_NOT_AVAILABLE")
        if executable in HARD_DENY_COMMANDS:
            return self._decision(False, "COMMAND_BLOCKED")
        if any(_sensitive_argument(argument) for argument in argv[1:]):
            return self._decision(False, "COMMAND_BLOCKED")
        if any(argument in {"-c", "--command", "-e", "--eval"} for argument in argv[1:]):
            return self._decision(False, "COMMAND_SYNTAX_BLOCKED")
        policy = self.read()
        if executable not in policy["known_commands"]:
            return self._decision(False, "COMMAND_NOT_AVAILABLE")
        if executable in policy["denylist"]:
            return self._decision(False, "COMMAND_BLOCKED")
        if policy["mode"] == "allowlist" and executable not in policy["allowlist"]:
            return self._decision(False, "COMMAND_NOT_ALLOWLISTED")
        return self._decision(True, "POLICY_ACCEPTED_NOT_EXECUTABLE")

    @staticmethod
    def _decision(allowed: bool, reason_code: str) -> dict[str, Any]:
        return {
            "policy_allowed": allowed,
            "execution_allowed": False,
            "status": "planned_only" if allowed else "unavailable",
            "reason_code": reason_code,
            "os_sandbox_verified": False,
        }


__all__ = [
    "DEFAULT_POLICY", "HARD_DENY_COMMANDS", "INPUT_LANGUAGES",
    "KNOWN_COMMANDS", "VirtualLinuxPolicyError", "VirtualLinuxPolicyStore",
]
