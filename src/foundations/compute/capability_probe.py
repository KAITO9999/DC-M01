"""Conservative compute-runtime capability discovery for Linux/Android hosts."""
from __future__ import annotations

import ctypes
import fnmatch
import os
import re
import subprocess
from pathlib import Path
from typing import Any

DEFAULT_LIBRARY_ROOTS = (
    Path("/vendor/lib64"),
    Path("/vendor/lib"),
    Path("/system/lib64"),
    Path("/system/lib"),
    Path("/data/data/com.termux/files/usr/lib"),
)

_QNN_PATTERNS = ("*qnn*", "*snpe*htp*", "*hexagon*", "*htp*skel*")
_NNAPI_PATTERNS = ("libneuralnetworks.so", "libneuralnetworks_packageinfo.so")


def _is_shared_library(filename: str) -> bool:
    lowered = filename.casefold()
    return lowered.endswith((".dylib", ".dll")) or re.search(r"\.so(?:\.\d+)*$", lowered) is not None


def _find_candidate_libraries(roots: tuple[Path, ...], patterns: tuple[str, ...]) -> list[str]:
    found: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for current, dirs, files in os.walk(root):
            depth = len(Path(current).relative_to(root).parts)
            if depth >= 3:
                dirs[:] = []
            for filename in files:
                path = Path(current) / filename
                if not _is_shared_library(filename):
                    continue
                if any(fnmatch.fnmatch(filename.casefold(), pattern.casefold()) for pattern in patterns):
                    found.add(str(path))
    return sorted(found)


def _opencl_status(output: str | None, error: str | None = None) -> dict[str, Any]:
    if output is None:
        return {"status": "probe_unavailable", "platform_count": None, "error": error}
    match = re.search(r"Number of platforms\s+(\d+)", output)
    if match is None:
        return {"status": "unknown", "platform_count": None, "detail": output[:512]}
    count = int(match.group(1))
    return {
        "status": "available" if count > 0 else "no_platform",
        "platform_count": count,
        "detail": output[:512],
    }


_NNAPI_DEVICE_TYPES = {
    0: "unknown",
    1: "other",
    2: "cpu",
    3: "gpu",
    4: "accelerator",
}


def probe_nnapi_devices(*, library_name: str = "libneuralnetworks.so") -> dict[str, Any]:
    """Enumerate Android NNAPI devices without claiming that a model was dispatched."""
    try:
        library = ctypes.CDLL(library_name)
    except OSError as exc:
        return {
            "status": "runtime_not_loadable",
            "runtime_library": library_name,
            "device_count": None,
            "devices": [],
            "accelerator_count": 0,
            "execution_verified": False,
            "deprecated": True,
            "deprecated_since_android": 15,
            "recommended_for_new_projects": False,
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
        }

    try:
        get_count = library.ANeuralNetworks_getDeviceCount
        get_device = library.ANeuralNetworks_getDevice
        get_name = library.ANeuralNetworksDevice_getName
        get_type = library.ANeuralNetworksDevice_getType
        get_count.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        get_count.restype = ctypes.c_int32
        get_device.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        get_device.restype = ctypes.c_int32
        get_name.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
        get_name.restype = ctypes.c_int32
        get_type.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
        get_type.restype = ctypes.c_int32
    except AttributeError as exc:
        return {
            "status": "runtime_api_incomplete",
            "runtime_library": library_name,
            "device_count": None,
            "devices": [],
            "accelerator_count": 0,
            "execution_verified": False,
            "deprecated": True,
            "deprecated_since_android": 15,
            "recommended_for_new_projects": False,
            "error": f"missing NNAPI symbol: {exc}",
        }

    count = ctypes.c_uint32()
    count_status = int(get_count(ctypes.byref(count)))
    if count_status != 0:
        return {
            "status": "device_enumeration_failed",
            "runtime_library": library_name,
            "device_count": None,
            "devices": [],
            "accelerator_count": 0,
            "execution_verified": False,
            "deprecated": True,
            "deprecated_since_android": 15,
            "recommended_for_new_projects": False,
            "error_code": count_status,
        }

    devices: list[dict[str, Any]] = []
    enumeration_errors: list[dict[str, int]] = []
    for index in range(min(int(count.value), 256)):
        device = ctypes.c_void_p()
        status = int(get_device(index, ctypes.byref(device)))
        if status != 0 or not device.value:
            enumeration_errors.append({"index": index, "error_code": status or -1})
            continue
        name = ctypes.c_char_p()
        device_type = ctypes.c_int32()
        name_status = int(get_name(device, ctypes.byref(name)))
        type_status = int(get_type(device, ctypes.byref(device_type)))
        row: dict[str, Any] = {
            "index": index,
            "name": name.value.decode("utf-8", errors="replace") if name_status == 0 and name.value else None,
            "type": _NNAPI_DEVICE_TYPES.get(device_type.value) if type_status == 0 else None,
            "type_code": device_type.value if type_status == 0 else None,
        }
        for symbol, key, ctype in (
            ("ANeuralNetworksDevice_getVersion", "driver_version", ctypes.c_char_p),
            ("ANeuralNetworksDevice_getFeatureLevel", "feature_level", ctypes.c_int64),
        ):
            getter = getattr(library, symbol, None)
            if getter is None:
                continue
            getter.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctype)]
            getter.restype = ctypes.c_int32
            output = ctype()
            getter_status = int(getter(device, ctypes.byref(output)))
            if getter_status == 0:
                raw = output.value
                row[key] = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        devices.append(row)

    accelerators = [row for row in devices if row.get("type") == "accelerator"]
    if not devices:
        status = "no_devices"
    elif accelerators:
        status = "accelerator_enumerated_not_execution_verified"
    elif all("reference" in str(row.get("name", "")).casefold() for row in devices):
        status = "reference_device_only"
    else:
        status = "no_accelerator_device_exposed"
    return {
        "status": status,
        "runtime_library": library_name,
        "device_count": int(count.value),
        "devices": devices,
        "accelerator_count": len(accelerators),
        "enumeration_errors": enumeration_errors,
        "execution_verified": False,
        "deprecated": True,
        "deprecated_since_android": 15,
        "recommended_for_new_projects": False,
        "migration_recommendation": "LiteRT GPU delegate / Qualcomm QNN; retain NNAPI only for explicit legacy compatibility",
        "note": "Device enumeration is not proof of model compilation or execution on that device.",
    }


def probe_qnn_client_runtime(
    *, library_names: tuple[str, ...] = ("libQnnHtp.so", "libQnnSystem.so", "libQnnCpu.so", "libSNPE.so"),
) -> dict[str, Any]:
    """Check client-side QNN/SNPE runtime loadability, not vendor DSP skeleton presence."""
    loadable: list[str] = []
    errors: dict[str, str] = {}
    for name in library_names:
        try:
            ctypes.CDLL(name)
            loadable.append(name)
        except OSError as exc:
            errors[name] = f"{type(exc).__name__}: {str(exc)[:160]}"
    return {
        "status": "client_runtime_loadable" if loadable else "client_runtime_not_loadable",
        "loadable_libraries": loadable,
        "checked_libraries": list(library_names),
        "errors": errors,
        "execution_verified": False,
    }


def probe_termux_npu_access(
    *,
    device_nodes: tuple[str, ...] = (
        "/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/fastrpc-adsp-secure",
    ),
    client_libraries: tuple[str, ...] = (
        "/vendor/lib64/libSNPE.so", "/vendor/lib64/libQnnHtp.so",
        "/vendor/lib64/libQnnSystem.so",
    ),
) -> dict[str, Any]:
    """Probe Termux's real NPU access boundary without issuing DSP work.

    Vendor files and device-node names are discovery hints only. A usable route
    requires both a loadable client stack and permission to open the FastRPC node;
    a successful check still does not prove model dispatch/parity.
    """
    try:
        context = Path("/proc/self/attr/current").read_text(encoding="utf-8").strip("\x00\n")
    except OSError:
        context = None
    try:
        permitted = os.environ.get("LD_LIBRARY_PATH", "")
        linker_paths = [item for item in permitted.split(":") if item]
    except OSError:
        linker_paths = []
    nodes: list[dict[str, Any]] = []
    for node in device_nodes:
        try:
            os.stat(node)
            exists: bool | None = True
        except FileNotFoundError:
            exists = False
        except PermissionError:
            exists = None
        record: dict[str, Any] = {"path": node, "exists": exists, "readable": os.access(node, os.R_OK),
                                  "writable": os.access(node, os.W_OK), "open_status": "not_attempted"}
        try:
            descriptor = os.open(node, os.O_RDWR | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0))
            os.close(descriptor)
            record["open_status"] = "opened_and_closed_no_dispatch"
        except OSError as exc:
            record["open_status"] = "denied_or_unavailable"
            record["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        nodes.append(record)
    libraries: list[dict[str, Any]] = []
    for library_path in client_libraries:
        record = {"path": library_path, "exists": Path(library_path).is_file(), "load_status": "not_attempted"}
        if record["exists"]:
            try:
                loaded = ctypes.CDLL(library_path)
                libraries.append({**record, "load_status": "loadable"})
                # Retain the object until process exit; no exported API is called.
                del loaded
            except OSError as exc:
                message = str(exc)[:240]
                libraries.append({**record, "load_status": "blocked_or_missing_dependency", "error": message,
                                  "namespace_blocked": "namespace" in message.casefold()})
        else:
            libraries.append(record)
    node_open = any(row["open_status"] == "opened_and_closed_no_dispatch" for row in nodes)
    client_loadable = any(row["load_status"] == "loadable" for row in libraries)
    ready = node_open and client_loadable
    return {
        "status": "candidate_accessible_no_dispatch_tested" if ready else "termux_npu_access_blocked_or_incomplete",
        "security_context": context,
        "linker_library_path": linker_paths,
        "fastrpc_nodes": nodes,
        "client_libraries": libraries,
        "fastrpc_node_open": node_open,
        "qnn_client_library_loadable": client_loadable,
        "executor_ready": False,
        "model_dispatch_verified": False,
        "reason": "Termux discovery never registers a QNN executor without an explicit model compile, HTP dispatch and output-parity test.",
    }


def probe_compute_capabilities(
    *,
    library_roots: tuple[str | Path, ...] | None = None,
    clinfo_output: str | None = None,
    clinfo_error: str | None = None,
    cpu_count: int | None = None,
    nnapi_device_report: dict[str, Any] | None = None,
    qnn_runtime_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Report candidate runtimes separately from verified execution capability.

    QNN/NNAPI library presence is intentionally not interpreted as a working NPU route.
    """
    roots = tuple(Path(root) for root in library_roots) if library_roots is not None else DEFAULT_LIBRARY_ROOTS
    if clinfo_output is None and clinfo_error is None:
        try:
            result = subprocess.run(
                ["clinfo"], capture_output=True, text=True, timeout=3, check=False,
            )
            clinfo_output = result.stdout + result.stderr
        except (OSError, subprocess.TimeoutExpired) as exc:
            clinfo_error = f"{type(exc).__name__}: {str(exc)[:160]}"
    qnn_candidates = _find_candidate_libraries(roots, _QNN_PATTERNS)
    nnapi_candidates = _find_candidate_libraries(roots, _NNAPI_PATTERNS)
    nnapi_devices = nnapi_device_report if nnapi_device_report is not None else probe_nnapi_devices()
    qnn_runtime = qnn_runtime_report if qnn_runtime_report is not None else probe_qnn_client_runtime()
    logical_cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return {
        "schema_version": 1,
        "cpu": {"status": "available", "logical_cpu_count": logical_cpus},
        "opencl": _opencl_status(clinfo_output, clinfo_error),
        "android_nnapi": {
            **nnapi_devices,
            "candidate_libraries": nnapi_candidates[:32],
            "candidate_library_status": "candidate_library_found" if nnapi_candidates else "not_detected",
        },
        "termux_npu_access": probe_termux_npu_access(),
        "qualcomm_qnn_htp": {
            **qnn_runtime,
            "status": (
                "candidate_libraries_found_but_client_runtime_unavailable"
                if qnn_candidates and qnn_runtime.get("status") != "client_runtime_loadable"
                else "client_runtime_loadable_candidate_files_found"
                if qnn_candidates and qnn_runtime.get("status") == "client_runtime_loadable"
                else qnn_runtime.get("status", "not_detected")
            ),
            "candidate_libraries": qnn_candidates[:64],
            "note": "Vendor service/stub/skeleton files are not equivalent to a loadable QNN client runtime; no HTP model dispatch or latency is verified.",
        },
        "ranked_routes": "Only routes with measured execution results are ranked by backend_benchmark.",
    }


def main() -> None:
    import json

    print(json.dumps(probe_compute_capabilities(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
