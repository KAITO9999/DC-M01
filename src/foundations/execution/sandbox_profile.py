"""Host-validated resource request profile; this is not an OS sandbox."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_PROFILE = {
    "memory_mb": 1024,
    "cpu_cores": 2,
    "cpu_frequency_mhz": 1700,
    "gpu_percent": 30,
    "gpu_memory_mb": 2048,
    "storage_mb": 1024,
}
_ALLOWED_FIELDS = frozenset(DEFAULT_PROFILE)


class SandboxProfileError(ValueError):
    """The requested resource profile is malformed or exceeds host capacity."""


def host_capacity(root: str | Path) -> dict[str, Any]:
    """Return conservative live capacity facts from the current process namespace."""
    available_memory = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available_memory = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    disk_root = Path(root)
    while not disk_root.exists() and disk_root != disk_root.parent:
        disk_root = disk_root.parent
    disk = shutil.disk_usage(disk_root)
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_count = os.cpu_count() or 1
    return {
        "available_memory_mb": available_memory // (1024 * 1024) if available_memory else None,
        "free_disk_mb": disk.free // (1024 * 1024),
        "online_cpu_count": max(1, int(cpu_count)),
        # The current Termux/PRoot process cannot reliably reserve Adreno VRAM.
        "gpu_available": None,
        "gpu_memory_mb": None,
    }


def _bounded_int(profile: dict[str, Any], name: str, minimum: int, maximum: int) -> int:
    value = profile.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise SandboxProfileError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def validate_sandbox_profile(
    profile: dict[str, Any],
    capacity: dict[str, Any],
) -> dict[str, Any]:
    """Validate requests and clearly distinguish requested values from enforcement."""
    if not isinstance(profile, dict):
        raise SandboxProfileError("profile must be a JSON object")
    if not isinstance(capacity, dict):
        raise SandboxProfileError("host capacity must be a JSON object")
    unknown = set(profile) - _ALLOWED_FIELDS
    if unknown:
        raise SandboxProfileError(f"unknown resource fields: {', '.join(sorted(unknown))}")
    normalized = dict(DEFAULT_PROFILE)
    normalized.update(profile)

    memory_mb = _bounded_int(normalized, "memory_mb", 128, 1024 * 1024)
    cpu_cores = _bounded_int(normalized, "cpu_cores", 1, 256)
    cpu_frequency_mhz = _bounded_int(normalized, "cpu_frequency_mhz", 300, 6000)
    gpu_percent = _bounded_int(normalized, "gpu_percent", 0, 100)
    gpu_memory_mb = _bounded_int(normalized, "gpu_memory_mb", 0, 1024 * 1024)
    storage_mb = _bounded_int(normalized, "storage_mb", 64, 1024 * 1024)

    available_memory = capacity.get("available_memory_mb")
    if available_memory is None:
        raise SandboxProfileError("available memory could not be measured; refusing an unbounded request")
    if memory_mb > int(available_memory):
        raise SandboxProfileError(
            f"memory_mb ({memory_mb}) exceeds available memory ({available_memory} MB)"
        )
    free_disk = capacity.get("free_disk_mb")
    if free_disk is None:
        raise SandboxProfileError("free disk could not be measured; refusing an unbounded request")
    if storage_mb > int(free_disk):
        raise SandboxProfileError(
            f"storage_mb ({storage_mb}) exceeds free disk ({free_disk} MB)"
        )
    online_cpus = capacity.get("online_cpu_count")
    if online_cpus is None:
        raise SandboxProfileError("online CPU capacity could not be measured")
    if cpu_cores > int(online_cpus):
        raise SandboxProfileError(
            f"cpu_cores ({cpu_cores}) exceeds online CPU count ({online_cpus})"
        )
    actual_gpu_memory = capacity.get("gpu_memory_mb")
    if capacity.get("gpu_available") is True and actual_gpu_memory is not None:
        if gpu_memory_mb > int(actual_gpu_memory):
            raise SandboxProfileError(
                f"gpu_memory_mb ({gpu_memory_mb}) exceeds available GPU memory ({actual_gpu_memory} MB)"
            )

    return {
        "schema_version": 1,
        "status": "validated_request_only",
        "profile": {
            "memory_mb": memory_mb,
            "cpu_cores": cpu_cores,
            "cpu_frequency_mhz": cpu_frequency_mhz,
            "gpu_percent": gpu_percent,
            "gpu_memory_mb": gpu_memory_mb,
            "storage_mb": storage_mb,
        },
        "capacity": dict(capacity),
        "enforcement": {
            "process_isolation": False,
            "memory_limit": False,
            "cpu_affinity": False,
            "cpu_frequency": False,
            "gpu_compute_limit": False,
            "gpu_memory_limit": False,
            "storage_quota": False,
            "web_search_readonly": True,
            "direct_http": False,
            "downloads": False,
        },
        "security_note": (
            "PRoot is not a kernel security boundary. These values are validated "
            "requests only; no cgroup, namespace, SELinux policy, GPU reservation, "
            "or filesystem quota has been applied."
        ),
    }


def resource_reward_decay(
    verified_task_reward: float,
    usage: dict[str, float],
    *,
    decay_rate: float = 0.8,
) -> dict[str, float]:
    """Apply exponential efficiency decay after task quality is independently verified.

    Usage values are fractions of the task's allocated CPU, RAM, storage and GPU
    budgets. This never grants success: it only scales an already verified reward.
    """
    import math

    if isinstance(verified_task_reward, bool) or not isinstance(verified_task_reward, (int, float)):
        raise TypeError("verified_task_reward must be a finite number")
    if not math.isfinite(float(verified_task_reward)):
        raise ValueError("verified_task_reward must be finite")
    if not isinstance(usage, dict) or set(usage) != {"cpu", "memory", "storage", "gpu"}:
        raise ValueError("usage must contain cpu, memory, storage and gpu fractions")
    fractions = []
    for name, value in usage.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"usage.{name} must be a finite number")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"usage.{name} must be in [0, 1]")
        fractions.append(number)
    if isinstance(decay_rate, bool) or not isinstance(decay_rate, (int, float)):
        raise TypeError("decay_rate must be a finite positive number")
    if not math.isfinite(float(decay_rate)) or decay_rate < 0.0:
        raise ValueError("decay_rate must be finite and non-negative")
    cost_index = sum(fractions) / len(fractions)
    factor = math.exp(-float(decay_rate) * cost_index)
    return {
        "cost_index": round(cost_index, 6),
        "decay_factor": round(factor, 6),
        "adjusted_reward": round(float(verified_task_reward) * factor, 6),
    }


class SandboxProfileStore:
    """Atomic persistence for the dashboard's requested resource profile."""

    def __init__(self, path: str | Path, capacity_provider=host_capacity):
        self.path = Path(path)
        self.capacity_provider = capacity_provider

    def read(self) -> dict[str, Any]:
        capacity = self.capacity_provider(self.path.parent)
        if self.path.is_symlink():
            raise PermissionError("profile path must not be a symlink")
        if self.path.exists():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(saved, dict):
                raise SandboxProfileError("saved profile must be a JSON object")
            profile = saved.get("profile", saved)
        else:
            profile = DEFAULT_PROFILE
        return validate_sandbox_profile(profile, capacity)

    def write(self, profile: dict[str, Any]) -> dict[str, Any]:
        result = validate_sandbox_profile(
            profile, self.capacity_provider(self.path.parent)
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise PermissionError("profile path must not be a symlink")
        descriptor, temporary = tempfile.mkstemp(
            prefix=".sandbox-profile-", suffix=".tmp", dir=self.path.parent
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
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
        return result
