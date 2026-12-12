"""Trusted in-process command runtime behind Landlock + seccomp.

The parent starts this helper before the boundary is installed. The helper
then applies rlimits, no_new_privs, filesystem/network rules and seccomp, and
runs only its small built-in/Python command set without a post-boundary exec.
"""
from __future__ import annotations

import ctypes
import errno
import fnmatch
import json
import os
import platform
import re
import runpy
import stat
import sys
from datetime import datetime
from pathlib import Path


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_ushort),
        ("jt", ctypes.c_ubyte),
        ("jf", ctypes.c_ubyte),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ushort),
        ("filter", ctypes.POINTER(_SockFilter)),
    ]


# Landlock filesystem rights (ABI 6).
_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_BLOCK = 1 << 11
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_IOCTL_DEV = 1 << 15
_FS_ALL = (1 << 16) - 1
_FS_READ_ONLY = _FS_READ_FILE | _FS_READ_DIR
_FS_WORKSPACE = (
    _FS_WRITE_FILE | _FS_READ_FILE | _FS_READ_DIR
    | _FS_REMOVE_DIR | _FS_REMOVE_FILE | _FS_MAKE_DIR
    | _FS_MAKE_REG | _FS_MAKE_SYM | _FS_REFER | _FS_TRUNCATE
)
_NET_BIND_TCP = 1 << 0
_NET_CONNECT_TCP = 1 << 1
_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
_SCOPE_SIGNAL = 1 << 1

_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_O_PATH = getattr(os, "O_PATH", 0x200000)
_CLONE_THREAD = 0x00010000
_SUPPORTED_COMMANDS = {"python3", "pwd", "touch", "mkdir", "cat", "ls", "find", "grep", "head", "tail", "wc"}

_BPF_LD = 0x00
_BPF_W = 0x00
_BPF_ABS = 0x20
_BPF_JMP = 0x05
_BPF_JEQ = 0x10
_BPF_JSET = 0x40
_BPF_K = 0x00
_BPF_RET = 0x06
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_PR_SET_NO_NEW_PRIVS = 38
_PR_GET_NO_NEW_PRIVS = 39
_PR_SET_SECCOMP = 22
_PR_GET_SECCOMP = 21
_SECCOMP_MODE_FILTER = 2


def _libc():
    library = ctypes.CDLL(None, use_errno=True)
    library.syscall.restype = ctypes.c_long
    library.prctl.restype = ctypes.c_int
    return library


def _add_landlock_path_rule(libc, ruleset_fd: int, path: str, rights: int) -> None:
    descriptor = os.open(path, _O_PATH | os.O_CLOEXEC)
    try:
        rule = _LandlockPathBeneathAttr(rights, descriptor, 0)
        result = libc.syscall(
            445, ruleset_fd, _LANDLOCK_RULE_PATH_BENEATH,
            ctypes.byref(rule), 0,
        )
        if result != 0:
            raise OSError(ctypes.get_errno(), f"Landlock rule failed: {path}")
    finally:
        os.close(descriptor)


def _apply_landlock(libc, config: dict) -> tuple[bool, bool]:
    abi = libc.syscall(
        444, ctypes.c_void_p(), ctypes.c_size_t(0),
        ctypes.c_uint(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    if abi < 6:
        raise OSError(errno.ENOTSUP, f"Landlock ABI 6 required; found {abi}")

    ruleset_attr = _LandlockRulesetAttr(
        _FS_ALL,
        _NET_BIND_TCP | _NET_CONNECT_TCP,
        _SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL,
    )
    ruleset_fd = libc.syscall(
        444, ctypes.byref(ruleset_attr),
        ctypes.sizeof(_LandlockRulesetAttr), ctypes.c_uint(0),
    )
    if ruleset_fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")

    try:
        # Permit path traversal only along the ancestors of approved roots.
        # READ_FILE remains limited to the workspace and explicit runtime files.
        workspace = os.path.realpath(config["workspace_root"])
        if not os.path.isdir(workspace):
            raise OSError(errno.ENOENT, "sandbox workspace is unavailable")
        read_roots = [
            os.path.realpath(path)
            for path in config.get("read_only_roots", ())
            if os.path.exists(path)
        ]
        traversal_dirs = {"/"}
        for permitted_path in [workspace, *read_roots]:
            directory = Path(permitted_path)
            traversal_dirs.update(str(parent) for parent in directory.parents)
            traversal_dirs.add(str(directory))
        for directory in sorted(traversal_dirs, key=lambda value: (len(Path(value).parts), value)):
            if os.path.isdir(directory):
                _add_landlock_path_rule(libc, ruleset_fd, directory, _FS_EXECUTE)
        _add_landlock_path_rule(
            libc, ruleset_fd, workspace, _FS_WORKSPACE | _FS_EXECUTE,
        )
        for path in read_roots:
            _add_landlock_path_rule(
                libc, ruleset_fd, path, _FS_READ_ONLY | _FS_EXECUTE,
            )
        device_rights = {
            "/dev/null": _FS_READ_FILE | _FS_WRITE_FILE,
            "/dev/zero": _FS_READ_FILE,
            "/dev/random": _FS_READ_FILE,
            "/dev/urandom": _FS_READ_FILE,
        }
        for path, rights in device_rights.items():
            if os.path.exists(path):
                _add_landlock_path_rule(libc, ruleset_fd, path, rights)
        if libc.syscall(446, ruleset_fd, 0) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset_fd)

    return True, True


def _seccomp_syscalls(machine: str) -> tuple[int, int, list[int], list[int], int]:
    """Return audit arch, clone nr, denied syscall list, clone3 nr, clone-thread bit."""
    if machine in {"aarch64", "arm64"}:
        audit_arch = 0xC00000B7
        clone_nr = 220
        clone3_nr = 435
        denied = [
            # All socket creation and network operations.
            198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 242,
            # Namespace, mount, root and privilege changes.
            39, 40, 41, 51, 91, 97, 104, 105, 106, 117, 142, 143, 144, 145, 146, 147, 149,
            161, 162, 268,
            # Cross-process inspection/control and kernel interfaces.
            218, 219, 241, 264, 265, 270, 271, 272, 273, 274, 277, 280, 282,
            424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 438, 440, 442,
            # Prevent process replacement and alternate executable paths.
            221, 261, 279, 281,
            # System administration.
            224, 225,
            # Prevent changing the affinity/resource ceiling after setup.
            122,
        ]
        return audit_arch, clone_nr, denied, [clone3_nr], _CLONE_THREAD

    if machine in {"x86_64", "amd64"}:
        audit_arch = 0xC000003E
        clone_nr = 56
        clone3_nr = 435
        denied = [
            # All socket creation and network operations.
            41, 53, 49, 50, 43, 42, 51, 52, 44, 45, 54, 55, 48, 46, 47, 288,
            # Namespace, mount, root and privilege changes.
            155, 161, 165, 166, 101, 105, 106, 113, 114, 117, 119, 126,
            155, 169, 170, 171, 175, 176, 272, 308,
            # Cross-process inspection/control and kernel interfaces.
            248, 249, 250, 298, 303, 304, 310, 311, 312, 313, 314, 321, 323,
            424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 438, 440, 442,
            # Prevent process replacement and alternate executable paths.
            59, 302, 319, 322,
            # System administration.
            167, 168, 246,
            # Process creation alternatives and affinity changes.
            57, 58, 203,
        ]
        return audit_arch, clone_nr, denied, [clone3_nr], _CLONE_THREAD

    raise OSError(errno.ENOTSUP, f"unsupported seccomp architecture: {machine}")


def _apply_seccomp(libc) -> tuple[bool, bool]:
    audit_arch, clone_nr, denied_syscalls, clone3_syscalls, clone_thread_bit = _seccomp_syscalls(
        platform.machine()
    )
    instructions = [
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 4),
        _SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, 1, 0, audit_arch),
        _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 0),
        # Permit thread creation only; process forks and clone3 are denied.
        _SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 4, clone_nr),
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 16),
        _SockFilter(_BPF_JMP | _BPF_JSET | _BPF_K, 0, 1, clone_thread_bit),
        _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ALLOW),
        _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM),
        _SockFilter(_BPF_LD | _BPF_W | _BPF_ABS, 0, 0, 0),
    ]
    for syscall_number in dict.fromkeys([*denied_syscalls, *clone3_syscalls]):
        instructions.extend((
            _SockFilter(_BPF_JMP | _BPF_JEQ | _BPF_K, 0, 1, syscall_number),
            _SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM),
        ))
    instructions.append(_SockFilter(_BPF_RET | _BPF_K, 0, 0, _SECCOMP_RET_ALLOW))

    filters = (_SockFilter * len(instructions))(*instructions)
    program = _SockFprog(
        len(instructions),
        ctypes.cast(filters, ctypes.POINTER(_SockFilter)),
    )
    if libc.prctl(
        _PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0,
    ) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_SECCOMP failed")
    return True, libc.prctl(_PR_GET_SECCOMP, 0, 0, 0, 0) == _SECCOMP_MODE_FILTER


def _apply_resource_limits(config: dict, flags: bytearray) -> None:
    try:
        if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
            available = sorted(os.sched_getaffinity(0))
            selected = set(available[:max(1, min(int(config["cpu_cores"]), len(available)))])
            os.sched_setaffinity(0, selected)
            flags[0] = 1
    except (OSError, ValueError):
        pass

    try:
        import resource

        limits = [
            (2, resource.RLIMIT_CPU, int(config["cpu_seconds"])),
            (3, resource.RLIMIT_FSIZE, int(config["file_size_mb"]) * 1024 * 1024),
            (4, resource.RLIMIT_NOFILE, int(config["open_files"])),
            (5, resource.RLIMIT_CORE, 0),
        ]
        # Android's dynamic linker/Python runtime can hang after exec with RLIMIT_AS.
        # The parent applies a /proc RSS monitor instead; do not claim RLIMIT_AS.
        if not hasattr(sys, "getandroidapilevel"):
            limits.insert(0, (1, resource.RLIMIT_AS, int(config["memory_mb"]) * 1024 * 1024))
        for index, resource_id, limit in limits:
            try:
                _, hard = resource.getrlimit(resource_id)
                bounded = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
                resource.setrlimit(resource_id, (bounded, bounded))
                flags[index] = 1
            except (OSError, ValueError, AttributeError):
                continue
    except ImportError:
        pass


def _walk_workspace(root: Path, *, max_depth: int = 12, max_entries: int = 4096):
    yielded = 0
    if root.is_file():
        yield root, 0
        return
    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        depth = len(current_path.relative_to(root).parts)
        directories[:] = sorted(
            name for name in directories
            if not (current_path / name).is_symlink()
        ) if depth < max_depth else []
        entries = [
            *((current_path / name, depth + 1) for name in directories),
            *((current_path / name, depth + 1) for name in sorted(files)
              if not (current_path / name).is_symlink()),
        ]
        for entry, entry_depth in entries:
            yielded += 1
            if yielded > max_entries:
                raise ValueError("workspace traversal exceeds the entry limit")
            yield entry, entry_depth


def _display_path(path: Path, root_arg: str) -> str:
    if root_arg == ".":
        relative = path.as_posix()
        return "." if relative == "." else f"./{relative}"
    return path.as_posix()


def main() -> int:
    if len(sys.argv) < 4:
        return 64
    config = json.loads(sys.argv[1])
    report_fd = int(sys.argv[2])
    command_name = sys.argv[3]
    arguments = sys.argv[4:]
    environment = dict(os.environ)
    current_directory = os.getcwd()
    flags = bytearray(12)

    _apply_resource_limits(config, flags)

    libc = _libc()
    try:
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0:
            flags[6] = int(libc.prctl(_PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) == 1)
        if flags[6]:
            fs_applied, net_applied = _apply_landlock(libc, config)
            flags[7] = int(fs_applied)
            flags[8] = int(net_applied)
            # The parent policy and this child dispatch allowlist must both agree.
            # No external executable is launched after the kernel boundary is active.
            flags[10] = int(command_name in _SUPPORTED_COMMANDS)
        if flags[6] and flags[7] and flags[8] and flags[10]:
            seccomp_applied, seccomp_verified = _apply_seccomp(libc)
            flags[9] = int(seccomp_applied and seccomp_verified)
            flags[11] = int(seccomp_applied and seccomp_verified)
    except Exception as exc:
        # Preserve the concrete setup failure for parent-side diagnostics.
        os.write(2, f"sandbox setup: {type(exc).__name__}: {exc}\n".encode())

    try:
        os.write(report_fd, flags)
    finally:
        try:
            os.close(report_fd)
        except OSError:
            pass

    required = all(flags[index] for index in (6, 7, 8, 9, 10, 11))
    if not required:
        os.write(2, b"kernel sandbox setup failed; refusing to execute target\n")
        return 126

    os.umask(0o077)
    os.environ.clear()
    os.environ.update(environment)
    sys.dont_write_bytecode = True
    if current_directory not in sys.path:
        sys.path.insert(0, current_directory)
    try:
        if command_name == "python3":
            if not arguments:
                raise ValueError("python3 requires a script or approved module")
            if arguments[0] == "-m":
                if len(arguments) < 2:
                    raise ValueError("python3 -m requires a module name")
                module = arguments[1]
                sys.argv = [module, *arguments[2:]]
                runpy.run_module(module, run_name="__main__", alter_sys=True)
            else:
                script = arguments[0]
                sys.argv = [script, *arguments[1:]]
                runpy.run_path(script, run_name="__main__")
            return 0
        if command_name == "pwd":
            print(current_directory)
            return 0
        if command_name == "touch":
            for value in arguments:
                path = Path(value)
                if path.exists():
                    os.utime(path, None)
                else:
                    path.touch()
            return 0
        if command_name == "mkdir":
            values = list(arguments)
            parents = bool(values and values[0] == "-p")
            if parents:
                values.pop(0)
            for value in values:
                Path(value).mkdir(parents=parents, exist_ok=parents)
            return 0
        if command_name == "cat":
            for value in arguments:
                sys.stdout.write(Path(value).read_text(encoding="utf-8", errors="replace"))
            return 0
        if command_name == "ls":
            flags = {value for value in arguments if value in {"-a", "-l", "-la", "-al", "-h", "-1"}}
            values = [value for value in arguments if value not in flags and value != "--"]
            targets = values or ["."]
            show_hidden = bool(flags & {"-a", "-la", "-al"})
            long_format = bool(flags & {"-l", "-la", "-al"})
            human_sizes = "-h" in flags

            def display_entry(entry: Path, display_name: str | None = None) -> None:
                label = entry.name if display_name is None else display_name
                if not long_format:
                    print(label)
                    return
                info = entry.lstat()
                size = float(info.st_size)
                if human_sizes:
                    unit = "B"
                    for candidate in ("B", "K", "M", "G"):
                        unit = candidate
                        if size < 1024 or candidate == "G":
                            break
                        size /= 1024
                    size_text = f"{size:.1f}{unit}" if unit != "B" else f"{int(size)}B"
                else:
                    size_text = str(info.st_size)
                modified = datetime.fromtimestamp(info.st_mtime).strftime("%b %d %H:%M")
                print(f"{stat.filemode(info.st_mode)} {info.st_nlink:3d} {size_text:>8} {modified} {label}")

            for index, value in enumerate(targets):
                path = Path(value)
                if len(targets) > 1:
                    print(f"{value}:")
                if not path.is_dir():
                    display_entry(path)
                    continue
                if show_hidden:
                    display_entry(path / ".", ".")
                    display_entry(path / "..", "..")
                entries = sorted(path.iterdir(), key=lambda item: item.name)
                for entry in entries:
                    if entry.name.startswith(".") and not show_hidden:
                        continue
                    display_entry(entry)
                if index + 1 < len(targets):
                    print()
            return 0
        if command_name == "find":
            values = list(arguments)
            root_arg = values.pop(0) if values and not values[0].startswith("-") else "."
            root = Path(root_arg)
            max_depth, min_depth = 12, 0
            type_filter = None
            name_filter = None
            case_insensitive = False
            index = 0
            while index < len(values):
                option = values[index]
                if option in {"-maxdepth", "-mindepth"}:
                    number = int(values[index + 1])
                    if option == "-maxdepth": max_depth = number
                    else: min_depth = number
                    index += 2
                elif option == "-type":
                    type_filter = values[index + 1]
                    index += 2
                elif option in {"-name", "-iname"}:
                    name_filter = values[index + 1]
                    case_insensitive = option == "-iname"
                    index += 2
                elif option == "-print":
                    index += 1
                else:
                    raise PermissionError(f"find operator is not allow-listed: {option}")
            entries = [(root, 0), *_walk_workspace(root, max_depth=max_depth)] if root.is_dir() else [(root, 0)]
            for entry, depth in entries:
                if depth < min_depth or depth > max_depth:
                    continue
                if type_filter == "f" and not entry.is_file(): continue
                if type_filter == "d" and not entry.is_dir(): continue
                candidate = entry.name.casefold() if case_insensitive else entry.name
                pattern = name_filter.casefold() if case_insensitive and name_filter else name_filter
                if pattern and not fnmatch.fnmatchcase(candidate, pattern): continue
                print(_display_path(entry, root_arg))
            return 0
        if command_name == "grep":
            values = list(arguments)
            flags = set()
            while values and values[0] in {"-n", "-i", "-v", "-F", "-r"}:
                flags.add(values.pop(0))
            if values and values[0] == "--": values.pop(0)
            pattern = values.pop(0)
            paths = [Path(value) for value in values]
            files = []
            for path in paths:
                if path.is_dir():
                    if "-r" not in flags:
                        raise IsADirectoryError(path)
                    files.extend(entry for entry, _ in _walk_workspace(path)
                                 if entry.is_file())
                else:
                    files.append(path)
            if len(files) > 512:
                raise ValueError("grep file count exceeds the configured limit")
            regex = None if "-F" in flags else re.compile(pattern, re.IGNORECASE if "-i" in flags else 0)
            matched = False
            for path in files:
                content = path.read_text(encoding="utf-8", errors="replace")
                for line_number, line in enumerate(content.splitlines(), 1):
                    found = pattern.casefold() in line.casefold() if regex is None and "-i" in flags else (
                        pattern in line if regex is None else regex.search(line) is not None
                    )
                    if "-v" in flags: found = not found
                    if not found: continue
                    matched = True
                    prefix = f"{path}:" if len(files) > 1 or "-r" in flags else ""
                    if "-n" in flags: prefix += f"{line_number}:"
                    print(f"{prefix}{line}")
            return 0 if matched else 1
        if command_name in {"head", "tail"}:
            values = list(arguments)
            count = 10
            if values and values[0] == "-n":
                count = int(values[1]); values = values[2:]
            for index, value in enumerate(values):
                path = Path(value)
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                selected = lines[:count] if command_name == "head" else lines[-count:] if count else []
                if len(values) > 1: print(f"==> {value} <==")
                for line in selected: print(line)
                if index + 1 < len(values): print()
            return 0
        if command_name == "wc":
            values = list(arguments)
            flags = {value for value in values if value in {"-l", "-w", "-c"}}
            paths = [Path(value) for value in values if value not in {"-l", "-w", "-c", "--"}]
            if not flags: flags = {"-l", "-w", "-c"}
            totals = {"-l": 0, "-w": 0, "-c": 0}
            for path in paths:
                data = path.read_bytes()
                text = data.decode("utf-8", "replace")
                counts = {"-l": data.count(b"\n"), "-w": len(text.split()), "-c": len(data)}
                for key in flags: totals[key] += counts[key]
                print(" ".join(str(counts[key]) for key in ("-l", "-w", "-c") if key in flags) + f" {path}")
            if len(paths) > 1:
                print(" ".join(str(totals[key]) for key in ("-l", "-w", "-c") if key in flags) + " total")
            return 0
        raise PermissionError(f"command has no in-process implementation: {command_name}")
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1


if __name__ == "__main__":
    raise SystemExit(main())
