"""Trusted child bootstrap that applies per-process limits before exec."""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    if len(sys.argv) < 4:
        return 64
    config = json.loads(sys.argv[1])
    report_fd = int(sys.argv[2])
    executable = sys.argv[3]
    arguments = [executable, *sys.argv[4:]]
    environment = dict(os.environ)
    flags = bytearray(6)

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
        # Do not report a memory cap as enforced on Android; use a host-side isolated
        # service/cgroup when a real per-process memory quota is required.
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

    try:
        os.write(report_fd, flags)
    finally:
        try:
            os.close(report_fd)
        except OSError:
            pass
    os.execve(executable, arguments, environment)
    return 126


if __name__ == "__main__":
    raise SystemExit(main())
