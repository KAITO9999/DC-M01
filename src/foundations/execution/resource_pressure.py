"""Read-only resource pressure signals for adaptive maintenance decisions."""
from __future__ import annotations

import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

_PSI_AVG10 = re.compile(r"(?:^|\s)avg10=(\d+(?:\.\d+)?)")
_TOP_CPU = re.compile(r"(?im)^\s*(\d+(?:\.\d+)?)%cpu\s+.*?(\d+(?:\.\d+)?)%idle\b")


def _read_psi(path: Path) -> float | None:
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("some "):
            match = _PSI_AVG10.search(line)
            if match:
                value = float(match.group(1))
                return value if 0.0 <= value <= 100.0 else None
    return None



def _temperature_c(raw: str) -> float | None:
    try:
        value = float(raw.strip())
    except ValueError:
        return None
    if not (-20_000 <= value <= 150_000):
        return None
    return value / 1000.0 if abs(value) >= 1000 else value


def _read_thermal_sensors(sys_root: Path) -> dict[str, Any]:
    root = sys_root / "class" / "thermal"
    domains: dict[str, list[float]] = {
        "device": [], "battery": [], "cpu": [], "gpu": [], "npu": [], "soc_other": [],
    }
    sensors: list[dict[str, Any]] = []
    excluded_sensors = 0
    try:
        zones = sorted(root.glob("thermal_zone*"), key=lambda path: path.name)[:128]
    except OSError:
        zones = []
    for zone in zones:
        try:
            sensor_type = (zone / "type").read_text(encoding="ascii").strip()[:96]
            lowered = sensor_type.casefold()
            # Some Qualcomm zones expose a fixed hardware trip threshold as `temp`,
            # not a live measurement (for example cpu-hw-trip-* = 105000 m°C).
            if "trip" in lowered or "limit" in lowered:
                excluded_sensors += 1
                continue
            temperature = _temperature_c((zone / "temp").read_text(encoding="ascii"))
        except OSError:
            continue
        if temperature is None or temperature < 0.0:
            continue
        if lowered.startswith(("cpu-", "cpullc")):
            domain = "cpu"
        elif "gpu" in lowered or lowered.startswith("gpuss"):
            domain = "gpu"
        elif "battery" in lowered or lowered in {"batt", "batt_therm"}:
            domain = "battery"
        elif any(token in lowered for token in ("npu", "htp", "cdsp", "adsp", "dsp")):
            domain = "npu"
        elif lowered in {"sys-therm-0", "skin", "case", "xo-therm", "system"}:
            domain = "device"
        elif lowered.startswith(("qmx", "nsphvx", "nsphmx", "mdmss")):
            domain = "soc_other"
        else:
            continue
        domains[domain].append(temperature)
        if len(sensors) < 64:
            sensors.append({"type": sensor_type, "domain": domain, "temperature_c": round(temperature, 3)})
    return {
        "temperature_by_domain_c": {key: round(max(values), 3) for key, values in domains.items() if values},
        "thermal_sensors": sensors,
        "thermal_sensor_count": len(sensors),
        "excluded_non_live_thermal_sensor_count": excluded_sensors,
    }


def _read_gpu_utilization(sys_root: Path) -> tuple[float | None, str]:
    candidates = (
        sys_root / "class" / "kgsl" / "kgsl-3d0" / "gpu_busy_percentage",
        sys_root / "devices" / "platform" / "soc" / "3d00000.qcom,kgsl-3d0" / "kgsl" / "kgsl-3d0" / "gpu_busy_percentage",
    )
    for path in candidates:
        try:
            value = float(path.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
        if math.isfinite(value) and 0.0 <= value <= 100.0:
            return round(value, 3), "kgsl_gpu_busy_percentage"
    return None, "unavailable_or_permission_denied"


def read_resource_pressure(
    root: str | os.PathLike[str] = ".",
    *,
    proc_root: str | os.PathLike[str] = "/proc",
    sys_root: str | os.PathLike[str] = "/sys",
    previous_cpu_counters: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Read resource headroom without periodic polling or fabricated zero values.

    CPU detection preference: PSI, normalized load average, proc-stat counter
    delta between actual maintenance calls, then one bounded `top` snapshot.
    """
    proc_path = Path(proc_root)
    sys_path = Path(sys_root)
    mem_total = mem_available = None
    swap_total = swap_free = None
    try:
        for line in (proc_path / "meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                mem_available = int(line.split()[1]) * 1024
            elif line.startswith("SwapTotal:"):
                swap_total = int(line.split()[1]) * 1024
            elif line.startswith("SwapFree:"):
                swap_free = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass

    storage_total = storage_free = None
    try:
        stat = os.statvfs(root)
        storage_total = stat.f_blocks * stat.f_frsize
        storage_free = stat.f_bavail * stat.f_frsize
    except OSError:
        pass

    ram_percent = 100.0 * mem_available / mem_total if mem_total and mem_available is not None else None
    storage_percent = 100.0 * storage_free / storage_total if storage_total and storage_free is not None else None
    psi_root = proc_path / "pressure"
    cpu_psi = _read_psi(psi_root / "cpu")
    memory_psi = _read_psi(psi_root / "memory")
    io_psi = _read_psi(psi_root / "io")

    cpu_load_per_core = None
    load_1m = None
    try:
        load_1m = os.getloadavg()[0]
    except (AttributeError, OSError):
        try:
            load_1m = float((proc_path / "loadavg").read_text(encoding="ascii").split()[0])
        except (OSError, ValueError, IndexError):
            pass
    if load_1m is not None:
        cpu_load_per_core = max(0.0, float(load_1m) / max(1, os.cpu_count() or 1))

    cpu_counters = None
    cpu_utilization_pct = None
    cpu_utilization_source = None
    try:
        cpu_line = next(line for line in (proc_path / "stat").read_text(encoding="ascii").splitlines() if line.startswith("cpu "))
        fields = [int(value) for value in cpu_line.split()[1:]]
        if len(fields) >= 4:
            cpu_counters = {"total": sum(fields), "idle": fields[3] + (fields[4] if len(fields) > 4 else 0)}
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    if cpu_counters is not None and isinstance(previous_cpu_counters, dict):
        total_delta = cpu_counters["total"] - previous_cpu_counters.get("total", cpu_counters["total"])
        idle_delta = cpu_counters["idle"] - previous_cpu_counters.get("idle", cpu_counters["idle"])
        if total_delta > 0 and 0 <= idle_delta <= total_delta:
            cpu_utilization_pct = round(100.0 * (total_delta - idle_delta) / total_delta, 3)
            cpu_utilization_source = "proc_stat_delta"

    cpu_busy_source = "unavailable"
    if cpu_psi is not None:
        cpu_busy = cpu_psi >= 25.0
        cpu_busy_source = "psi"
    elif cpu_load_per_core is not None:
        cpu_busy = cpu_load_per_core >= 0.85
        cpu_busy_source = "load_average_fallback"
    else:
        if cpu_utilization_pct is None:
            try:
                top_result = subprocess.run(
                    ["top", "-b", "-n", "1"], capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=1.5, check=False,
                )
                summary = _TOP_CPU.search(top_result.stdout)
                if top_result.returncode == 0 and summary:
                    total_capacity = float(summary.group(1))
                    idle_capacity = float(summary.group(2))
                    if total_capacity > 0 and 0 <= idle_capacity <= total_capacity:
                        cpu_utilization_pct = round(100.0 * (total_capacity - idle_capacity) / total_capacity, 3)
                        cpu_utilization_source = "top_snapshot"
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        if cpu_utilization_pct is not None:
            cpu_busy = cpu_utilization_pct >= 85.0
            cpu_busy_source = cpu_utilization_source or "unavailable"
        else:
            cpu_busy = None

    thermal = _read_thermal_sensors(sys_path)
    gpu_utilization, gpu_utilization_source = _read_gpu_utilization(sys_path)
    android_thermal = None
    android_thermal_error = None
    try:
        from src.foundations.compute.litert_npu_sidecar import LiteRTNpuSidecarClient
        android_thermal = LiteRTNpuSidecarClient(timeout=0.2).thermal_snapshot()
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        # The APK service is optional; unavailable IPC must not block telemetry.
        android_thermal_error = f"{type(exc).__name__}: {exc}"[:256]

    storage_critical = (
        storage_free is not None and storage_free <= 2 * 1024**3
        or storage_percent is not None and storage_percent <= 1.5
    )
    storage_elevated = (
        storage_free is not None and storage_free <= 4 * 1024**3
        or storage_percent is not None and storage_percent <= 3.5
    )
    critical = (
        (ram_percent is not None and ram_percent <= 8.0)
        or storage_critical
        or (memory_psi is not None and memory_psi >= 20.0)
        or (io_psi is not None and io_psi >= 30.0)
    )
    elevated = critical or (
        (ram_percent is not None and ram_percent <= 15.0)
        or storage_elevated
        or (memory_psi is not None and memory_psi >= 10.0)
        or (io_psi is not None and io_psi >= 15.0)
    )
    return {
        "ram_total_bytes": mem_total,
        "ram_available_bytes": mem_available,
        "ram_available_percent": None if ram_percent is None else round(ram_percent, 3),
        "swap_total_bytes": swap_total,
        "swap_free_bytes": swap_free,
        "storage_total_bytes": storage_total,
        "storage_free_bytes": storage_free,
        "storage_free_percent": None if storage_percent is None else round(storage_percent, 3),
        "cpu_pressure_pct": None if cpu_psi is None else round(cpu_psi, 3),
        "cpu_load_per_core_1m": None if cpu_load_per_core is None else round(cpu_load_per_core, 4),
        "cpu_utilization_pct": cpu_utilization_pct,
        "gpu_utilization_pct": gpu_utilization,
        "npu_utilization_pct": None,
        "compute_utilization_pct": {"cpu": cpu_utilization_pct, "gpu": gpu_utilization, "npu": None},
        "gpu_utilization_source": gpu_utilization_source,
        "npu_utilization_source": "not_exposed_by_current_telemetry_probe",
        "android_thermal": android_thermal,
        "android_thermal_error": android_thermal_error,
        **thermal,
        "cpu_counters": cpu_counters,
        "memory_pressure_pct": None if memory_psi is None else round(memory_psi, 3),
        "io_pressure_pct": None if io_psi is None else round(io_psi, 3),
        "pressure_level": "critical" if critical else "elevated" if elevated else "normal",
        "cpu_busy": cpu_busy,
        "cpu_busy_source": cpu_busy_source,
        "telemetry_source": "proc_meminfo_statvfs_psi_loadavg_procstat_top_sysfs_thermal_kgsl",
    }


__all__ = ["read_resource_pressure"]
