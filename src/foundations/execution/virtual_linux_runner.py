"""Kernel-isolated in-process command runner for the virtual Linux workspace.

A trusted Python child installs Landlock and seccomp before running allowlisted
Python scripts or built-in file commands. No external binary is launched afterward.
"""
from __future__ import annotations

import json
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any, ClassVar

from src.foundations.execution.sandbox_profile import DEFAULT_PROFILE
from src.foundations.execution.virtual_linux import (
    VirtualLinuxPolicyStore,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class VirtualLinuxCommandExecutor:
    OUTPUT_CHUNK_BYTES = 4096
    MAX_ARGUMENTS = 64
    MAX_ARGUMENT_LENGTH = 2048
    ALLOWED_SIMPLE_FLAGS: ClassVar[dict[str, set[str]]] = {
        "ls": {"-a", "-l", "-la", "-al", "-h", "-1", "--"},
        "grep": {"-n", "-i", "-v", "-F", "-r", "--"},
        "wc": {"-l", "-w", "-c", "--"},
    }
    FORBIDDEN_FIND_OPERATORS: ClassVar[set[str]] = {
        "-exec", "-execdir", "-ok", "-okdir", "-delete", "-fls", "-fprint",
        "-fprintf", "-printf", "-quit",
    }

    def __init__(
        self,
        policy_store: VirtualLinuxPolicyStore,
        workspace_root: str | Path,
        *,
        freeze_policy: FeatureFreezeController | None = None,
        resource_profile_provider=None,
    ) -> None:
        if not isinstance(policy_store, VirtualLinuxPolicyStore):
            raise TypeError("policy_store must be a VirtualLinuxPolicyStore")
        requested_root = Path(workspace_root).expanduser()
        if requested_root.is_symlink():
            raise PermissionError("virtual Linux workspace root must not be a symlink")
        requested_root.mkdir(parents=True, exist_ok=True)
        self.workspace_root = requested_root.resolve()
        if not self.workspace_root.is_dir():
            raise NotADirectoryError(self.workspace_root)
        self.policy_store = policy_store
        self.freeze_policy = freeze_policy or FeatureFreezeController()
        self.resource_profile_provider = resource_profile_provider or (lambda: dict(DEFAULT_PROFILE))
        self._temporary_root = self.workspace_root / ".runtime-tmp"
        self._temporary_root.mkdir(exist_ok=True)

    @staticmethod
    def _inside(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _resolve_path(self, value: str, cwd: Path, *, allow_missing: bool = True) -> Path:
        if not isinstance(value, str) or not value or "\x00" in value:
            raise PermissionError("invalid workspace path")
        candidate_path = Path(value)
        if candidate_path.is_absolute() or value.startswith("~") or ".." in candidate_path.parts:
            raise PermissionError("absolute paths and traversal are not permitted")
        candidate = cwd / candidate_path
        current = self.workspace_root
        relative = candidate.relative_to(self.workspace_root)
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise PermissionError("symlink paths are not permitted")
        resolved = candidate.resolve(strict=not allow_missing)
        if not self._inside(resolved, self.workspace_root):
            raise PermissionError("path resolves outside the virtual Linux workspace")
        if not allow_missing and not resolved.exists():
            raise FileNotFoundError(resolved)
        return resolved

    def _resolve_cwd(self, cwd: str | Path | None) -> Path:
        value = "." if cwd is None else str(cwd)
        resolved = self._resolve_path(value, self.workspace_root, allow_missing=False)
        if not resolved.is_dir():
            raise NotADirectoryError(resolved)
        return resolved

    def _validate_arguments(self, name: str, args: list[str], cwd: Path) -> None:
        if len(args) > self.MAX_ARGUMENTS or any(
            len(arg) > self.MAX_ARGUMENT_LENGTH or "\x00" in arg for arg in args
        ):
            raise ValueError("command arguments exceed the configured bounds")

        def paths(values: list[str], *, must_exist: bool) -> None:
            if not values:
                raise ValueError(f"{name} requires a workspace-relative path")
            for value in values:
                if value.startswith("-"):
                    raise PermissionError(f"unsupported {name} option: {value}")
                self._resolve_path(value, cwd, allow_missing=not must_exist)

        if name == "pwd":
            if args:
                raise PermissionError("pwd does not accept arguments")
        elif name == "ls":
            path_args = [arg for arg in args if not arg.startswith("-") and arg != "--"]
            if any(arg not in self.ALLOWED_SIMPLE_FLAGS["ls"] for arg in args if arg.startswith("-")):
                raise PermissionError("ls option is not allow-listed")
            for value in path_args:
                self._resolve_path(value, cwd, allow_missing=False)
        elif name == "cat":
            paths(args, must_exist=True)
        elif name in {"mkdir", "touch"}:
            values = list(args)
            if name == "mkdir" and values and values[0] == "-p":
                values.pop(0)
            paths(values, must_exist=False)
        elif name == "find":
            values = list(args)
            root = "."
            if values and not values[0].startswith("-"):
                root = values.pop(0)
            self._resolve_path(root, cwd, allow_missing=False)
            index = 0
            while index < len(values):
                operator = values[index]
                if operator in self.FORBIDDEN_FIND_OPERATORS:
                    raise PermissionError("find execution/deletion operators are forbidden")
                if operator in {"-maxdepth", "-mindepth"}:
                    if index + 1 >= len(values) or not values[index + 1].isdigit():
                        raise ValueError("find depth options require a non-negative integer")
                    if int(values[index + 1]) > 12:
                        raise ValueError("find depth exceeds the configured limit")
                    index += 2
                elif operator in {"-type"}:
                    if index + 1 >= len(values) or values[index + 1] not in {"f", "d"}:
                        raise ValueError("find -type only supports f or d")
                    index += 2
                elif operator in {"-name", "-iname"}:
                    if index + 1 >= len(values) or values[index + 1].startswith("-"):
                        raise ValueError("find name filters require a pattern")
                    index += 2
                elif operator in {"-print"}:
                    index += 1
                else:
                    raise PermissionError(f"find operator is not allow-listed: {operator}")
        elif name == "grep":
            values = list(args)
            while values and values[0] in self.ALLOWED_SIMPLE_FLAGS["grep"]:
                values.pop(0)
            if values and values[0] == "--":
                values.pop(0)
            if len(values) < 2:
                raise ValueError("grep requires a pattern and at least one path")
            values.pop(0)  # pattern is data, not a path
            paths(values, must_exist=True)
        elif name in {"head", "tail"}:
            values = list(args)
            if values and values[0] == "-n":
                if len(values) < 3 or not values[1].isdigit() or int(values[1]) > 500:
                    raise ValueError(f"{name} -n must be within [1, 500]")
                values = values[2:]
            paths(values, must_exist=True)
        elif name == "wc":
            values = [arg for arg in args if arg not in self.ALLOWED_SIMPLE_FLAGS["wc"]]
            if any(arg.startswith("-") for arg in values):
                raise PermissionError("wc option is not allow-listed")
            if values:
                paths(values, must_exist=True)
        elif name == "diff":
            if len(args) != 2:
                raise ValueError("diff requires exactly two paths")
            paths(args, must_exist=True)
        elif name in {"sort", "uniq", "cut", "tr"}:
            if any(arg.startswith("-") and arg not in {"-n", "-r", "-f", "-d", "-c"} for arg in args):
                raise PermissionError(f"{name} option is not allow-listed")
            if any(arg.startswith("/") or ".." in Path(arg).parts for arg in args):
                raise PermissionError("path escapes are not permitted")
        elif name == "python3":
            if not args:
                raise ValueError("python3 requires a script or an approved module")
            if args[0] == "-m":
                if len(args) < 2 or args[1] not in {"compileall", "unittest", "py_compile"}:
                    raise PermissionError("python3 module is not allow-listed")
                for index, arg in enumerate(args[2:], start=2):
                    if arg in {"-s", "--start-directory", "-p", "--pattern"} and index + 1 < len(args):
                        self._resolve_path(args[index + 1], cwd, allow_missing=False)
            else:
                if args[0].startswith("-"):
                    raise PermissionError("python3 interpreter flags are not allow-listed")
                self._resolve_path(args[0], cwd, allow_missing=False)
        elif name == "node":
            if not args or args[0].startswith("-"):
                raise PermissionError("node requires a workspace script path")
            self._resolve_path(args[0], cwd, allow_missing=False)
        elif name == "java":
            if len(args) < 2 or args[0] != "-jar":
                raise PermissionError("java only supports -jar with a workspace artifact")
            self._resolve_path(args[1], cwd, allow_missing=False)
        elif name == "cargo":
            if not args or args[0] not in {"check", "test", "build"}:
                raise PermissionError("cargo only supports check, test and build")
            if any(arg in {"--config", "--registry", "--index", "--git"} for arg in args[1:]):
                raise PermissionError("cargo external configuration and sources are blocked")
            if "--manifest-path" in args:
                index = args.index("--manifest-path")
                if index + 1 >= len(args):
                    raise ValueError("--manifest-path requires a path")
                self._resolve_path(args[index + 1], cwd, allow_missing=False)
        elif name in {"rustc", "clang", "clang++", "javac", "tsc"}:
            if not args:
                raise ValueError(f"{name} requires source input")
            if any(arg in {"-load", "-plugin", "-fplugin"} for arg in args):
                raise PermissionError("compiler plugins are not allow-listed")
            source_candidates = [arg for arg in args if not arg.startswith("-") and Path(arg).suffix]
            if not source_candidates:
                raise ValueError(f"{name} requires a source file")
            for value in source_candidates:
                self._resolve_path(value, cwd, allow_missing=False)
            if "-o" in args:
                index = args.index("-o")
                if index + 1 >= len(args):
                    raise ValueError("-o requires a workspace-relative output path")
                self._resolve_path(args[index + 1], cwd, allow_missing=True)
        else:
            raise PermissionError(f"command has no argument policy: {name}")

    def _workspace_size(self) -> int:
        total = 0
        for directory, dirs, files in os.walk(self.workspace_root, followlinks=False):
            dirs[:] = [name for name in dirs if not (Path(directory) / name).is_symlink()]
            for name in files:
                path = Path(directory) / name
                if path.is_symlink():
                    continue
                try:
                    total += path.stat().st_size
                except OSError:
                    continue
        return total

    @staticmethod
    def _process_rss_bytes(pid: int) -> int | None:
        try:
            for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _run_process(
        self,
        command_name: str,
        argv: list[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        max_output_bytes: int,
        profile: dict[str, Any],
        policy_limits: dict[str, Any],
    ) -> tuple[int | None, str, str, str, dict[str, Any], bool, bool, bool, bool, int, float]:
        read_fd, write_fd = os.pipe()
        start = time.monotonic()
        helper_path = Path(__file__).with_name("virtual_linux_child.py")
        prefix_lib = str((Path(sys.prefix) / "lib").resolve())
        python_paths = sysconfig.get_paths()
        read_only_roots = list(dict.fromkeys([
            prefix_lib,
            *[
                str(Path(p).resolve())
                for key in ("stdlib", "platstdlib", "purelib", "platlib")
                if (p := python_paths.get(key)) and Path(p).is_dir()
            ],
            "/system", "/apex", "/vendor", "/system_ext",
            "/proc/self", "/proc/thread-self",
        ]))
        config = json.dumps({
            "memory_mb": int(profile["memory_mb"]),
            "cpu_cores": int(profile["cpu_cores"]),
            "cpu_seconds": int(policy_limits["max_runtime_seconds"]),
            "file_size_mb": int(policy_limits["max_file_size_mb"]),
            "open_files": int(policy_limits["max_open_files"]),
            "workspace_root": str(self.workspace_root.resolve()),
            "read_only_roots": read_only_roots,
            "is_android": bool(
                sys.platform == "android"
                or hasattr(sys, "getandroidapilevel")
                or os.environ.get("ANDROID_ROOT")
            ),
        }, separators=(",", ":"))
        from src.foundations.execution.cpu_thread_budget import cpu_thread_environment
        thread_environment = cpu_thread_environment(int(profile["cpu_cores"]))
        child_python = sys.executable or shutil.which("python3")
        if not child_python or not helper_path.is_file():
            os.close(read_fd)
            os.close(write_fd)
            raise OSError("trusted virtual Linux child bootstrap is unavailable")
        try:
            process = subprocess.Popen(
                [child_python, str(helper_path), config, str(write_fd), command_name, *argv],
                cwd=str(cwd),
                env={
                    "PATH": str(Path(sys.prefix) / "bin"),
                    "HOME": ".",
                    "TMPDIR": str(self._temporary_root),
                    "LANG": "C.UTF-8",
                    "LC_ALL": "C.UTF-8",
                    "PYTHONNOUSERSITE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    **thread_environment,
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                close_fds=True,
                pass_fds=(write_fd,),
                start_new_session=True,
            )
        except BaseException:
            os.close(read_fd)
            os.close(write_fd)
            raise
        os.close(write_fd)
        selector = selectors.DefaultSelector()
        selector.register(read_fd, selectors.EVENT_READ)
        raw_report = bytearray()
        report_deadline = time.monotonic() + 2.0
        while len(raw_report) < 12 and time.monotonic() < report_deadline:
            events = selector.select(max(0.0, report_deadline - time.monotonic()))
            if not events:
                break
            chunk = os.read(read_fd, 12 - len(raw_report))
            if not chunk:
                break
            raw_report.extend(chunk)
        selector.unregister(read_fd)
        selector.close()
        os.close(read_fd)
        if len(raw_report) != 12:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            detail = ""
            if process.stderr is not None:
                detail = process.stderr.read().decode("utf-8", "replace")[:2000]
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
            raise PermissionError(
                "kernel sandbox failed to report complete enforcement status"
                + (f"; {detail}" if detail else "")
            )
        report_names = (
            "cpu_affinity", "memory_rlimit", "cpu_time_rlimit",
            "file_size_rlimit", "open_files_rlimit", "core_dump_disabled",
            "no_new_privs", "landlock_filesystem", "landlock_network",
            "seccomp_filter", "host_command_allowlist", "process_creation_guard",
        )
        applied: dict[str, Any] = {
            name: bool(raw_report[index]) for index, name in enumerate(report_names)
        }
        required = (
            "no_new_privs", "landlock_filesystem", "landlock_network",
            "seccomp_filter", "host_command_allowlist", "process_creation_guard",
        )
        missing = [name for name in required if not applied[name]]
        if missing:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            detail = ""
            if process.stderr is not None:
                try:
                    detail = process.stderr.read().decode("utf-8", "replace")[:200]
                except OSError:
                    pass
            raise PermissionError(
                "kernel sandbox enforcement incomplete: "
                + ", ".join(missing) + (f"; {detail}" if detail else "")
            )

        memory_limit_bytes = int(profile["memory_mb"]) * 1024 * 1024
        storage_limit_bytes = int(profile["storage_mb"]) * 1024 * 1024
        initial_rss = self._process_rss_bytes(process.pid)
        memory_monitor = initial_rss is not None
        peak_rss_bytes = initial_rss or 0
        applied["memory_monitor"] = memory_monitor
        applied["aggregate_storage_quota"] = True
        if not memory_monitor and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise PermissionError("kernel sandbox active but parent RSS monitor is unavailable")

        output_selector = selectors.DefaultSelector()
        assert process.stdout is not None and process.stderr is not None
        output_selector.register(process.stdout, selectors.EVENT_READ, "stdout")
        output_selector.register(process.stderr, selectors.EVENT_READ, "stderr")
        output = {"stdout": bytearray(), "stderr": bytearray()}
        total_bytes = 0
        timed_out = False
        output_limited = False
        memory_limited = False
        storage_limited = False
        last_memory_check = 0.0
        last_storage_check = time.monotonic()
        while output_selector.get_map():
            now = time.monotonic()
            remaining = timeout_seconds - (now - start)
            if remaining <= 0:
                timed_out = True
                break
            if memory_monitor and now - last_memory_check >= 0.05:
                current_rss = self._process_rss_bytes(process.pid)
                last_memory_check = now
                if current_rss is not None:
                    peak_rss_bytes = max(peak_rss_bytes, current_rss)
                    if current_rss > memory_limit_bytes:
                        memory_limited = True
                        break
            if now - last_storage_check >= 0.5:
                last_storage_check = now
                if self._workspace_size() > storage_limit_bytes:
                    storage_limited = True
                    break
            events = output_selector.select(min(0.05, remaining))
            for key, _ in events:
                try:
                    chunk = os.read(key.fileobj.fileno(), self.OUTPUT_CHUNK_BYTES)
                except OSError:
                    chunk = b""
                if not chunk:
                    output_selector.unregister(key.fileobj)
                    continue
                available = max_output_bytes - total_bytes
                if len(chunk) > available:
                    if available > 0:
                        output[key.data].extend(chunk[:available])
                        total_bytes += available
                    output_limited = True
                    break
                output[key.data].extend(chunk)
                total_bytes += len(chunk)
            if output_limited:
                break
            if process.poll() is not None and not output_selector.get_map():
                break
        if timed_out or output_limited or memory_limited or storage_limited:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        output_selector.close()
        elapsed = time.monotonic() - start
        status = (
            "timeout" if timed_out else
            "output_limit" if output_limited else
            "memory_limit" if memory_limited else
            "workspace_budget_exceeded" if storage_limited else
            "completed"
        )
        return (
            process.returncode,
            output["stdout"].decode("utf-8", "replace"),
            output["stderr"].decode("utf-8", "replace"),
            status, applied, timed_out, output_limited,
            memory_limited, storage_limited, peak_rss_bytes, elapsed,
        )

    def execute(
        self,
        command_line: str,
        *,
        cwd: str | Path | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        decision = self.policy_store.decide(command_line)
        if not decision["policy_allowed"] or not decision["execution_allowed"]:
            return {**decision, "status": "blocked", "stdout": "", "stderr": "", "shell": False}
        try:
            argv = shlex.split(command_line, posix=True)
            name, args = argv[0], argv[1:]
            resolved_cwd = self._resolve_cwd(cwd)
            self._validate_arguments(name, args, resolved_cwd)
        except PermissionError as exc:
            reason = "PATH_OUTSIDE_WORKSPACE" if "path" in str(exc).lower() or "symlink" in str(exc).lower() else "ARGUMENT_BLOCKED"
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": reason, "detail": str(exc)[:300],
                "stdout": "", "stderr": "", "shell": False,
            }
        except (ValueError, FileNotFoundError, NotADirectoryError) as exc:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "INVALID_ARGUMENTS", "detail": str(exc)[:300],
                "stdout": "", "stderr": "", "shell": False,
            }

        permission = decision["required_permission"]
        feature = (
            "tools.files.read" if permission == "filesystem.read"
            else "tools.files.write" if permission == "filesystem.write"
            else "tools.command.execute"
        )
        try:
            self.freeze_policy.require_enabled(feature)
        except PermissionError as exc:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "HOST_FEATURE_FROZEN", "detail": str(exc)[:300],
                "stdout": "", "stderr": "", "shell": False,
            }

        policy = self.policy_store.read()
        limits = policy["resource_limits"]
        profile = self.resource_profile_provider()
        if isinstance(profile, dict) and isinstance(profile.get("profile"), dict):
            profile = profile["profile"]
        if not isinstance(profile, dict):
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "RESOURCE_PROFILE_UNAVAILABLE",
                "stdout": "", "stderr": "", "shell": False,
            }
        selected_profile = dict(DEFAULT_PROFILE)
        selected_profile.update({
            key: profile[key] for key in ("memory_mb", "cpu_cores", "storage_mb")
            if key in profile
        })
        for key in ("memory_mb", "cpu_cores", "storage_mb"):
            value = selected_profile[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                return {
                    **decision, "execution_allowed": False, "status": "blocked",
                    "reason_code": "RESOURCE_PROFILE_INVALID",
                    "stdout": "", "stderr": "", "shell": False,
                }
        before_bytes = self._workspace_size()
        if before_bytes > selected_profile["storage_mb"] * 1024 * 1024:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "WORKSPACE_STORAGE_BUDGET_EXCEEDED",
                "stdout": "", "stderr": "", "shell": False,
            }
        max_timeout = float(limits["max_runtime_seconds"])
        if timeout_seconds is None:
            effective_timeout = max_timeout
        elif isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "INVALID_TIMEOUT", "stdout": "", "stderr": "", "shell": False,
            }
        else:
            effective_timeout = min(float(timeout_seconds), max_timeout)
        if name in {"node", "java", "cargo", "rustc", "clang", "clang++", "javac", "tsc"}:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "MULTI_PROCESS_RUNTIME_NOT_SUPPORTED",
                "detail": "This single-process sandbox currently supports Python and bounded file utilities; use the host build route for compilers and other runtimes.",
                "stdout": "", "stderr": "", "shell": False,
            }
        if name not in {"python3", "pwd", "touch", "mkdir", "cat", "ls", "find", "grep", "head", "tail", "wc"}:
            return {
                **decision, "execution_allowed": False, "status": "blocked",
                "reason_code": "IN_PROCESS_COMMAND_NOT_SUPPORTED",
                "detail": "This sandbox supports only Python and bounded in-process file commands; host binaries are never launched.",
                "stdout": "", "stderr": "", "shell": False,
            }
        try:
            (returncode, stdout, stderr, process_status, applied, timed_out,
             output_limited, memory_limited, storage_limited,
             peak_rss_bytes, elapsed) = self._run_process(
                name, args, cwd=resolved_cwd,
                timeout_seconds=effective_timeout,
                max_output_bytes=limits["max_output_bytes"],
                profile=selected_profile, policy_limits=limits,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            isolation_unavailable = "kernel sandbox" in str(exc).lower() or "rss monitor" in str(exc).lower()
            return {
                **decision, "execution_allowed": False,
                "status": "blocked" if isolation_unavailable else "failed",
                "reason_code": "OS_ISOLATION_UNAVAILABLE" if isolation_unavailable else "PROCESS_START_FAILED",
                "detail": f"{type(exc).__name__}: {exc}"[:300],
                "stdout": "", "stderr": "", "shell": False,
            }
        after_bytes = self._workspace_size()
        if process_status == "completed" and returncode != 0:
            process_status = "failed"
        if after_bytes > selected_profile["storage_mb"] * 1024 * 1024:
            storage_limited = True
            process_status = "workspace_budget_exceeded"
        storage_delta_mb = max(0, after_bytes - before_bytes) / (1024 * 1024)
        resource_usage = {
            "wall_time": round(elapsed, 6),
            "storage": round(storage_delta_mb, 6),
            "memory_peak_mb": round(peak_rss_bytes / (1024 * 1024), 6) if applied.get("memory_monitor") else None,
        }
        resource_budgets = {
            "wall_time": float(effective_timeout),
            "memory": float(selected_profile["memory_mb"]),
            "storage": float(selected_profile["storage_mb"]),
        }
        return {
            **decision,
            "status": process_status,
            "reason_code": (
                "TIMEOUT" if timed_out else "OUTPUT_LIMIT" if output_limited
                else "MEMORY_BUDGET_EXCEEDED" if memory_limited
                else "WORKSPACE_STORAGE_BUDGET_EXCEEDED" if storage_limited or after_bytes > selected_profile["storage_mb"] * 1024 * 1024
                else "COMPLETED" if returncode == 0 else "COMMAND_FAILED"
            ),
            "command": name,
            "argv": args,
            "cwd": resolved_cwd.relative_to(self.workspace_root).as_posix() or ".",
            "returncode": returncode,
            "stdout": stdout,
            "stderr": stderr,
            "duration_seconds": round(elapsed, 6),
            "workspace_bytes_before": before_bytes,
            "workspace_bytes_after": after_bytes,
            "resource_usage": resource_usage,
            "resource_budgets": resource_budgets,
            "resource_measurement_provenance": {
                "wall_time": "measured",
                "storage_delta": "measured_workspace_delta",
                "cpu": "unavailable",
                "memory_peak": "proc_status_rss_sampled" if applied.get("memory_monitor") else "unavailable_short_lived_process",
                "gpu": "unavailable",
                "npu": "unavailable",
                "temperature": "unavailable",
            },
            "output_bytes": len(stdout.encode("utf-8", "replace")) + len(stderr.encode("utf-8", "replace")),
            "workspace_scoped": bool(applied.get("landlock_filesystem", False)),
            "shell": False,
            "enforcement": {
                **{key: bool(applied.get(key, False)) for key in (
                    "memory_rlimit", "cpu_time_rlimit", "file_size_rlimit",
                    "open_files_rlimit", "core_dump_disabled", "cpu_affinity",
                    "no_new_privs", "landlock_filesystem", "landlock_network",
                    "seccomp_filter", "host_command_allowlist", "process_creation_guard",
                    "memory_monitor", "aggregate_storage_quota",
                )},
                "memory_limit": bool(applied.get("memory_rlimit") or applied.get("memory_monitor")),
                "timeout_kill": timed_out,
                "output_cap": output_limited,
                "process_isolation": bool(
                    applied.get("no_new_privs") and applied.get("landlock_filesystem")
                    and applied.get("seccomp_filter") and applied.get("process_creation_guard")
                ),
                "filesystem_isolation": bool(applied.get("landlock_filesystem")),
                "network_isolation": bool(applied.get("landlock_network") and applied.get("seccomp_filter")),
                "cpu_frequency_limit": False,
                "gpu_compute_limit": False,
                "gpu_memory_limit": False,
            },
            "security_posture": "kernel_enforced_landlock_seccomp",
        }


__all__ = ["VirtualLinuxCommandExecutor"]
