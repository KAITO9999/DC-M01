"""Policy registry for the educational virtual Linux command gateway.

This is application-level command mediation, not an OS security sandbox. Commands
run only after policy, capability and host feature-gate checks.
"""
from __future__ import annotations

import copy
import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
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
DEFAULT_ALLOWLIST = [
    "pwd", "ls", "cat", "mkdir", "touch", "find", "grep", "head", "tail", "wc",
]
HARD_DENY_COMMANDS = frozenset({
    "sh", "bash", "zsh", "fish", "dash", "ash", "cmd", "powershell", "pwsh",
    "history", "fc", "sudo", "su", "doas", "runuser", "mount", "umount",
    "chroot", "proot", "proot-distro", "env", "printenv", "ps", "top", "htop",
    "pgrep", "pidof", "lsof", "curl", "wget", "ssh", "scp", "sftp", "nc",
    "netcat", "telnet", "busybox", "login", "passwd", "getprop", "settings",
    "rm", "mv", "rmdir", "chmod", "chown", "ln", "dd", "kill", "pkill",
    "awk", "sed", "npm", "cp", "sort", "uniq", "cut", "tr",
})
SENSITIVE_PATH_PARTS = frozenset({
    ".bash_history", ".zsh_history", "fish_history", ".ssh", ".gnupg",
    ".termux", ".git", ".config", ".cache", "proc", "sys", "dev",
    "secrets", "credentials", "downloads", "storage",
})
SHELL_CONTROL_CHARACTERS = frozenset({
    ";", "&", "|", ">", "<", "`", "$", "\n", "\r", "\x00",
})
COMMAND_PERMISSION = {
    "pwd": "filesystem.read",
    "ls": "filesystem.read",
    "cat": "filesystem.read",
    "find": "filesystem.read",
    "grep": "filesystem.read",
    "head": "filesystem.read",
    "tail": "filesystem.read",
    "wc": "filesystem.read",
    "sort": "filesystem.read",
    "uniq": "filesystem.read",
    "cut": "filesystem.read",
    "tr": "filesystem.read",
    "diff": "filesystem.read",
    "mkdir": "filesystem.write",
    "touch": "filesystem.write",
    "python3": "process.execute",
    "node": "process.execute",
    "java": "process.execute",
    "rustc": "compiler.execute",
    "cargo": "compiler.execute",
    "clang": "compiler.execute",
    "clang++": "compiler.execute",
    "javac": "compiler.execute",
    "tsc": "compiler.execute",
    "npm": "package.install",
}
DEFAULT_PERMISSIONS = {
    "filesystem.read": True,
    "filesystem.write": True,
    "process.execute": False,
    "compiler.execute": False,
    "package.install": False,
    "network.search": True,
    "network.http": False,
    "device.inspect": True,
    "model.inspect": True,
    "memory.inspect": True,
}
DEFAULT_RESOURCE_LIMITS = {
    "max_runtime_seconds": 15,
    "max_output_bytes": 32768,
    "max_file_size_mb": 64,
    "max_open_files": 64,
}
DEFAULT_POLICY: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "mode": "allowlist",
    "allowlist": list(DEFAULT_ALLOWLIST),
    "denylist": sorted(HARD_DENY_COMMANDS | {"cp"}),
    "known_commands": sorted(KNOWN_COMMANDS),
    "input_languages": list(INPUT_LANGUAGES),
    "execution_enabled": True,
    "os_sandbox_status": "not_used",
    "network_mode": "readonly_search_only",
    "workspace_root": "workspace/virtual_linux",
    "permissions": dict(DEFAULT_PERMISSIONS),
    "resource_limits": dict(DEFAULT_RESOURCE_LIMITS),
}


class VirtualLinuxPolicyError(ValueError):
    """Invalid virtual Linux policy or command request."""


def _migrate_policy_v1(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise VirtualLinuxPolicyError("unsupported virtual Linux policy schema")
    migrated = copy.deepcopy(DEFAULT_POLICY)
    for key in (
        "mode", "allowlist", "known_commands", "input_languages",
        "execution_enabled", "network_mode", "workspace_root",
    ):
        if key in value:
            migrated[key] = copy.deepcopy(value[key])
    migrated["denylist"] = sorted(set(value.get("denylist", [])) | HARD_DENY_COMMANDS)
    # The former unverified OS-sandbox marker is now explicitly not used.
    migrated["os_sandbox_status"] = "not_used"
    return migrated


def _validate_policy(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise VirtualLinuxPolicyError("policy must be an object")
    if value.get("schema_version") == 1:
        value = _migrate_policy_v1(value)
    if set(value) != set(DEFAULT_POLICY):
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
    if not isinstance(value["execution_enabled"], bool):
        raise VirtualLinuxPolicyError("execution_enabled must be a boolean")
    if value["os_sandbox_status"] not in {"not_used", "unverified"}:
        raise VirtualLinuxPolicyError("OS sandbox status requires a separately verified backend")
    if value["network_mode"] != "readonly_search_only":
        raise VirtualLinuxPolicyError("network access is fixed to read-only search")
    if value["workspace_root"] != "workspace/virtual_linux":
        raise VirtualLinuxPolicyError("workspace root is fixed")
    permissions = value["permissions"]
    if not isinstance(permissions, dict) or set(permissions) != set(DEFAULT_PERMISSIONS):
        raise VirtualLinuxPolicyError("permissions do not match the supported capability registry")
    if any(not isinstance(flag, bool) for flag in permissions.values()):
        raise VirtualLinuxPolicyError("permission values must be booleans")
    if permissions["network.http"] is not False:
        raise VirtualLinuxPolicyError("direct HTTP is hard-disabled")
    if permissions["package.install"] is not False:
        raise VirtualLinuxPolicyError("package installation is disabled in this phase")
    limits = value["resource_limits"]
    if not isinstance(limits, dict) or set(limits) != set(DEFAULT_RESOURCE_LIMITS):
        raise VirtualLinuxPolicyError("resource_limits do not match the supported schema")
    bounds = {
        "max_runtime_seconds": (1, 60),
        "max_output_bytes": (1024, 1024 * 1024),
        "max_file_size_mb": (1, 256),
        "max_open_files": (8, 256),
    }
    for name, (minimum, maximum) in bounds.items():
        number = limits[name]
        if isinstance(number, bool) or not isinstance(number, int) or not minimum <= number <= maximum:
            raise VirtualLinuxPolicyError(f"resource_limits.{name} must be an integer in [{minimum}, {maximum}]")
    return copy.deepcopy(value)


def _sensitive_argument(value: str) -> bool:
    normalized = value.replace("\\", "/").lower()
    if normalized.startswith(("/", "~")):
        return True
    parts = {part for part in normalized.split("/") if part}
    return ".." in parts or bool(parts.intersection(SENSITIVE_PATH_PARTS))


class VirtualLinuxPolicyStore:
    """Persist command mode, capability permissions and bounded execution settings."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path).expanduser()

    def read(self) -> dict[str, Any]:
        if self.path.is_symlink():
            raise PermissionError("virtual Linux policy path must not be a symlink")
        if not self.path.exists():
            return copy.deepcopy(DEFAULT_POLICY)
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise VirtualLinuxPolicyError("virtual Linux policy cannot be read") from exc
        return _validate_policy(saved)

    def write(self, value: dict[str, Any]) -> dict[str, Any]:
        normalized = _validate_policy(value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise PermissionError("virtual Linux policy path must not be a symlink")
        fd, temporary = tempfile.mkstemp(
            prefix=".virtual-linux-", suffix=".tmp", dir=self.path.parent,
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

    def set_permission(self, name: str, enabled: bool, *, host_confirmed: bool = False) -> dict[str, Any]:
        if not isinstance(host_confirmed, bool) or not host_confirmed:
            raise PermissionError("permission changes require explicit host confirmation")
        if name not in DEFAULT_PERMISSIONS or not isinstance(enabled, bool):
            raise ValueError("unknown permission or non-boolean value")
        current = self.read()
        current["permissions"][name] = enabled
        return self.write(current)

    def set_execution_enabled(self, enabled: bool, *, host_confirmed: bool = False) -> dict[str, Any]:
        if not isinstance(host_confirmed, bool) or not host_confirmed:
            raise PermissionError("execution changes require explicit host confirmation")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        current = self.read()
        current["execution_enabled"] = enabled
        return self.write(current)

    def decide(self, command_line: str) -> dict[str, Any]:
        """Classify a single command; this method never executes it."""
        if not isinstance(command_line, str) or not command_line.strip() or len(command_line) > 2048:
            return self._decision(False, False, "INVALID_REQUEST")
        if any(character in command_line for character in SHELL_CONTROL_CHARACTERS):
            return self._decision(False, False, "COMMAND_SYNTAX_BLOCKED")
        try:
            argv = shlex.split(command_line, posix=True)
        except ValueError:
            return self._decision(False, False, "COMMAND_SYNTAX_BLOCKED")
        if not argv:
            return self._decision(False, False, "INVALID_REQUEST")
        executable = argv[0]
        if "/" in executable or "\\" in executable:
            return self._decision(False, False, "COMMAND_NOT_AVAILABLE")
        if executable in HARD_DENY_COMMANDS:
            return self._decision(False, False, "COMMAND_BLOCKED")
        if any(_sensitive_argument(argument) for argument in argv[1:]):
            return self._decision(False, False, "COMMAND_BLOCKED")
        if any(argument in {"-c", "--command", "-e", "--eval", "--exec"} for argument in argv[1:]):
            return self._decision(False, False, "COMMAND_SYNTAX_BLOCKED")
        policy = self.read()
        if executable not in policy["known_commands"]:
            return self._decision(False, False, "COMMAND_NOT_AVAILABLE")
        if executable in policy["denylist"]:
            return self._decision(False, False, "COMMAND_BLOCKED")
        if policy["mode"] == "allowlist" and executable not in policy["allowlist"]:
            return self._decision(False, False, "COMMAND_NOT_ALLOWLISTED")
        permission = COMMAND_PERMISSION.get(executable, "filesystem.read")
        permission_granted = bool(policy["permissions"].get(permission, False))
        if not permission_granted:
            return self._decision(True, False, "PERMISSION_DENIED", permission, permission_granted=False)
        if not policy["execution_enabled"]:
            return self._decision(True, False, "EXECUTION_DISABLED", permission, permission_granted=True)
        risk = (
            "read_only" if permission == "filesystem.read"
            else "workspace_write" if permission == "filesystem.write"
            else "process_execution" if permission == "process.execute"
            else "compiler_execution" if permission == "compiler.execute"
            else "package_or_network"
        )
        return self._decision(True, True, "POLICY_ACCEPTED", permission, risk)

    @staticmethod
    def _decision(
        command_allowed: bool,
        execution_allowed: bool,
        reason_code: str,
        permission: str | None = None,
        risk_level: str = "blocked",
        *,
        permission_granted: bool | None = None,
    ) -> dict[str, Any]:
        return {
            "policy_allowed": command_allowed,
            "permission_granted": execution_allowed if permission_granted is None else permission_granted,
            "execution_allowed": execution_allowed,
            "status": "policy_accepted" if execution_allowed else "blocked",
            "reason_code": reason_code,
            "required_permission": permission,
            "risk_level": risk_level,
            "os_sandbox_verified": False,
            "security_posture": "application_policy_only_not_a_security_boundary",
        }


__all__ = [
    "COMMAND_PERMISSION", "DEFAULT_ALLOWLIST", "DEFAULT_PERMISSIONS",
    "DEFAULT_POLICY", "DEFAULT_RESOURCE_LIMITS", "HARD_DENY_COMMANDS",
    "INPUT_LANGUAGES", "KNOWN_COMMANDS", "VirtualLinuxPolicyError",
    "VirtualLinuxPolicyStore",
]
