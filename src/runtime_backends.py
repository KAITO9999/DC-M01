"""Runtime detection, memory-first routing, and persistent settings for DC-M01."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.foundations.runtime.context_budget import ContextBudgetSettings

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS_PATH = ROOT / "configs" / "runtime.json"

BACKENDS: dict[str, dict[str, str]] = {
    "AUTO": {"compute_backend": "AUTO", "memory_mode": "adaptive"},
    "CPU": {"compute_backend": "CPU", "memory_mode": "standard"},
    "GPU": {"compute_backend": "GPU", "memory_mode": "standard"},
    "NPU": {"compute_backend": "NPU", "memory_mode": "standard"},
    "DC_CPU": {"compute_backend": "CPU", "memory_mode": "adaptive"},
    "DC_GPU": {"compute_backend": "GPU", "memory_mode": "adaptive"},
    "DC_NPU": {"compute_backend": "NPU", "memory_mode": "adaptive"},
}


class BackendRegistry:
    def get(self, name: str) -> dict[str, str]:
        try:
            return dict(BACKENDS[name])
        except KeyError as exc:
            raise ValueError(f"Unknown backend: {name}") from exc

    def names(self) -> list[str]:
        return list(BACKENDS)


class RuntimeSettings:
    def __init__(self, path: str | Path = DEFAULT_SETTINGS_PATH):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {
                "schema_version": 1, "configured_backend": "CPU", "provider_id": "tinychargru",
                "memory_executor": "AUTO",
                "model_id": "tiny-char-gru", "memory_first": True,
                "suppress_gpu_warning": False, "test_model_id": "standard",
                "user_selected_backend": False, "fallback_notice_consumed": False,
                "context_reallocation_enabled": True, "context_exploration_enabled": False,
                "curiosity_enabled": True, "curiosity_budget": 1,
                "context_budget": ContextBudgetSettings().to_dict(),
            }
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Runtime settings must be a JSON object")  # noqa: TRY004 -- preserve established ValueError validation API.
        defaults = {
            "schema_version": 1, "configured_backend": "CPU", "provider_id": "tinychargru",
            "memory_executor": "AUTO",
            "model_id": "tiny-char-gru", "memory_first": True,
            "suppress_gpu_warning": False, "test_model_id": "standard",
            "user_selected_backend": False, "fallback_notice_consumed": False,
            "context_reallocation_enabled": True, "context_exploration_enabled": False,
            "curiosity_enabled": True, "curiosity_budget": 1,
            "context_budget": ContextBudgetSettings().to_dict(),
        }
        for key, default in defaults.items():
            value.setdefault(key, default)
        # Older configs used DC_* to combine backend selection with memory mode.
        # Keep the explicit compute target but route memory mode through memory_first.
        legacy = {"DC_CPU": "CPU", "DC_GPU": "GPU", "DC_NPU": "NPU"}
        if value.get("configured_backend") in legacy:
            value["configured_backend"] = legacy[value["configured_backend"]]
        if value["configured_backend"] not in BACKENDS:
            raise ValueError("Invalid configured_backend in runtime settings")
        provider_id = value.get("provider_id", "tinychargru")
        try:
            from src.core_runtime.providers import builtin_registry
            builtin_registry().resolve(provider_id, "chat")
        except (KeyError, RuntimeError, TypeError) as exc:
            raise ValueError(f"Invalid provider_id in runtime settings: {provider_id}") from exc
        value["provider_id"] = provider_id
        context_budget = value.get("context_budget", {})
        if not isinstance(context_budget, dict):
            raise ValueError("context_budget must be a JSON object")  # noqa: TRY004 - preserve established validation API.
        value["context_budget"] = ContextBudgetSettings.from_mapping(
            context_budget, auto_adjust=True
        ).to_dict()
        value["memory_executor"] = str(value["memory_executor"]).upper()
        if value["memory_executor"] not in {"AUTO", "CPU", "RUST", "OPENCL", "WGPU"}:
            raise ValueError("Invalid memory_executor in runtime settings")
        return value

    def save(self, value: dict[str, Any]) -> None:
        if not isinstance(value, dict):
            raise TypeError("Runtime settings must be a dictionary")
        if value.get("configured_backend", "CPU") not in BACKENDS:
            raise ValueError("Invalid configured_backend")
        provider_id = value.setdefault("provider_id", "tinychargru")
        try:
            from src.core_runtime.providers import builtin_registry
            builtin_registry().resolve(provider_id, "chat")
        except (KeyError, RuntimeError, TypeError) as exc:
            raise ValueError(f"Invalid provider_id: {provider_id}") from exc
        if str(value.get("memory_executor", "AUTO")).upper() not in {"AUTO", "CPU", "RUST", "OPENCL", "WGPU"}:
            raise ValueError("Invalid memory_executor")
        value["memory_executor"] = str(value.get("memory_executor", "AUTO")).upper()
        context_budget = value.get("context_budget", {})
        if not isinstance(context_budget, dict):
            raise ValueError("context_budget must be a JSON object")  # noqa: TRY004 - preserve established validation API.
        value["context_budget"] = ContextBudgetSettings.from_mapping(
            context_budget, auto_adjust=True
        ).to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        fd, temporary = tempfile.mkstemp(prefix=".runtime-", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        current = self.load()
        current.update(patch)
        self.save(current)
        return current


def _vulkan_device_summary() -> tuple[bool, str]:
    executable = shutil.which("vulkaninfo")
    if not executable:
        return False, "vulkaninfo_not_installed"
    try:
        result = subprocess.run([executable, "--summary"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"vulkan_probe_error:{type(exc).__name__}"
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0 or "deviceName" not in output:
        return False, "vulkan_device_not_connected"
    device = re.search(r"deviceName\s*=\s*(.+)", output)
    driver = re.search(r"driverName\s*=\s*(.+)", output)
    return True, f"{device.group(1).strip() if device else 'Vulkan device detected'}; {driver.group(1).strip() if driver else 'driver unknown'}"


def _opencl_npu_status() -> str:
    clinfo = shutil.which("clinfo")
    if not clinfo:
        return "404_error"
    try:
        result = subprocess.run([clinfo, "-l"], capture_output=True, text=True, timeout=4, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return "404_error"
    output = result.stdout + result.stderr
    if result.returncode == 0 and ("Platform #" in output or "Platform Name" in output):
        return "WARNING"
    return "404_error"


def _vulkan_model_backend_ready() -> tuple[bool, str]:
    executable = ROOT / "build" / "vulkan_gru_infer"
    shader = ROOT / "build" / "gru_infer.spv"
    if not executable.is_file() or not shader.is_file():
        return False, "vulkan_driver_seen_but_dc_model_kernel_missing"
    if not (ROOT / "checkpoints" / "dc_m01_tiny.pt").is_file():
        return False, "checkpoint_missing"
    try:
        from src.vulkan_gru_backend import probe_inference
        return probe_inference()
    except Exception as exc:  # noqa: BLE001 -- convert optional adapter/worker failures into explicit fallback state.
        return False, f"vulkan_model_probe_error:{type(exc).__name__}"


def _litert_sidecar_status(*, gpu_allowed: bool, npu_allowed: bool) -> dict[str, str]:
    """Observe the already-installed Android LiteRT sidecar without starting it."""
    from src.foundations.compute.litert_npu_sidecar import LiteRTNpuSidecarClient

    try:
        report = LiteRTNpuSidecarClient(timeout=0.75).probe()
    except Exception as exc:  # noqa: BLE001 -- a stopped/unsupported sidecar is an optional capability.
        return {
            "LiteRT_Sidecar": f"NOT_READY:{type(exc).__name__}",
            "LiteRT_CPU": "NOT_READY",
            "LiteRT_GPU": "NOT_READY",
            "LiteRT_NPU": "NOT_READY",
        }

    available = report.get("available_accelerators")
    available_set = {item for item in available if isinstance(item, str)} if isinstance(available, list) else set()
    cpu_ready = report.get("cpu_available") is True and "CPU" in available_set
    gpu_execution = (
        report.get("gpu_execution_fully_confirmed") is True
        and "GPU" in available_set
    )
    npu_ready = report.get("npu_available") is True and "NPU" in available_set
    return {
        "LiteRT_Sidecar": "ONLINE",
        "LiteRT_CPU": "OK" if cpu_ready else "NOT_READY",
        "LiteRT_GPU": (
            "FEATURE_FROZEN" if not gpu_allowed and gpu_execution
            else "OK" if gpu_allowed and gpu_execution else "NOT_READY"
        ),
        "LiteRT_NPU": (
            "FEATURE_FROZEN" if not npu_allowed and npu_ready
            else "OK" if npu_allowed and npu_ready else "NOT_READY"
        ),
    }


def detect_backends(run_compute_probe: bool = True, *, freeze_policy=None) -> dict[str, str]:
    from src.foundations.runtime.feature_freeze import FeatureFreezeController

    policy = freeze_policy or FeatureFreezeController()
    gpu_allowed = not policy.is_frozen("compute.gpu.execute")
    npu_allowed = not policy.is_frozen("compute.npu.execute")
    machine = platform.machine().lower()
    cpu_ok = (
        shutil.which("python") is not None
        and (machine.startswith(("aarch64", "arm", "x86_64", "amd64")) or platform.system() in {"Linux", "Android"})
    )
    if gpu_allowed:
        device_seen, device_detail = _vulkan_device_summary()
    else:
        device_seen, device_detail = False, "gpu_execution_blocked_by_feature_freeze"
    if not gpu_allowed:
        gpu_status = "FEATURE_FROZEN"
        opencl_status = {"available": False, "detail": "feature_frozen"}
    elif not device_seen:
        gpu_status = "404_error"
    elif not run_compute_probe:
        gpu_status = "WARNING"
    else:
        ready, detail = _vulkan_model_backend_ready()
        gpu_status = "OK" if ready else "WARNING"
        if not ready:
            device_detail = detail
    if gpu_allowed:
        from src.foundations.compute.executor import OpenCLExecutor
        opencl_status = OpenCLExecutor().probe()
    vendor_status = opencl_status.get("vendor_driver")
    litert_status = (
        _litert_sidecar_status(gpu_allowed=gpu_allowed, npu_allowed=npu_allowed)
        if run_compute_probe else {
            "LiteRT_Sidecar": "NOT_PROBED", "LiteRT_CPU": "NOT_PROBED",
            "LiteRT_GPU": "NOT_PROBED", "LiteRT_NPU": "NOT_PROBED",
        }
    )
    return {
        "Termux_CPU": "OK" if cpu_ok else "WARNING",
        "Vulkan_GPU": gpu_status,
        "OpenCL_Compute": "OK" if opencl_status.get("available") else "404_error",
        "OpenCL_Detail": str(opencl_status.get("reason") or opencl_status.get("detail") or ("device_available" if opencl_status.get("available") else "unknown")),
        "OpenCL_Vendor_Driver": "PRESENT" if vendor_status and vendor_status.get("present") else "NOT_PROBED" if vendor_status is None else "NOT_FOUND",
        "OpenCL_Vendor_Load": str(vendor_status.get("status", "unknown") if vendor_status else "not_probed"),
        "NNAPI_Status": "DEPRECATED_ANDROID_15_LEGACY_COMPATIBILITY_ONLY",
        "NPU_Runtime": "NOT_INTEGRATED",
        "OpenCL_NPU": "DEPRECATED_NOT_AN_NPU_INDICATOR",
        "adaptive_memory": "OK",
        "DC-M_backend": device_detail,
        **litert_status,
    }


def resolve_backend(configured_backend: str, status: dict[str, str], user_selected: bool = False) -> dict[str, Any]:
    if configured_backend not in BACKENDS:
        raise ValueError(f"Unknown backend: {configured_backend}")
    spec = BACKENDS[configured_backend]
    requested_compute = spec["compute_backend"]
    if requested_compute == "AUTO":
        # TinyCharGRU Vulkan is the only integrated accelerator model route.
        # NPU remains excluded until its executor is genuinely connected to inference.
        if status.get("Vulkan_GPU") == "OK":
            effective, fallback, reason = "GPU", False, "auto_gpu_parity_and_performance_verified"
        else:
            effective, fallback = "CPU", True
            reason = (
                "gpu_execution_feature_frozen"
                if status.get("Vulkan_GPU") == "FEATURE_FROZEN"
                else "no_verified_faster_compatible_gpu;cpu_fallback"
            )
    else:
        key = {"CPU": "Termux_CPU", "GPU": "Vulkan_GPU", "NPU": "NPU_Runtime"}[requested_compute]
        if status.get(key) == "OK":
            effective, fallback, reason = configured_backend, False, "requested_backend_available"
        elif spec["memory_mode"] == "adaptive":
            if status.get("Vulkan_GPU") == "OK":
                effective, reason = "DC_GPU", "adaptive_gpu_selected"
            elif status.get("NPU_Runtime") == "OK":
                effective, reason = "DC_NPU", "adaptive_npu_selected"
            else:
                effective = "DC_CPU"
                reason = "gpu_path_warning" if requested_compute == "GPU" else "npu_not_detected"
            fallback = effective != configured_backend
        else:
            effective, fallback = "CPU", True
            reason = "gpu_path_warning" if requested_compute == "GPU" else "npu_not_detected"
    return {
        "configured_backend": configured_backend,
        "effective_backend": effective,
        "fallback": fallback,
        "reason": reason,
        "persisted_user_setting_changed": False,
        "user_selected": user_selected,
        "memory_mode": BACKENDS[effective]["memory_mode"],
        "compute_backend": BACKENDS[effective]["compute_backend"],
    }
