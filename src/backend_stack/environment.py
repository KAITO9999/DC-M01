"""Runtime environment classification without confusing Android with generic Linux."""
from __future__ import annotations

import os
import platform as host_platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EnvironmentInfo:
    platform_id: str
    architecture: str
    execution_layer: str
    is_android: bool
    is_proot: bool
    is_container: bool
    system_name: str


def _normalize_architecture(value: str) -> str:
    value = str(value or "unknown").strip().lower()
    return {
        "amd64": "x86_64",
        "x64": "x86_64",
        "arm64": "aarch64",
        "armv8l": "aarch64",
    }.get(value, value)


def detect_environment(
    *,
    system: str | None = None,
    machine: str | None = None,
    sys_platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    execution_layer_hint: str | None = None,
    mountinfo: str | None = None,
) -> EnvironmentInfo:
    """Classify host family first, then process/container layer.

    Android Python processes normally report Linux or Android. Proot may hide
    environment variables; mount metadata is therefore also used to distinguish
    a Proot root from the host Termux process.
    """
    env = dict(os.environ if environ is None else environ)
    system_name = str(system or host_platform.system() or "unknown")
    system_lower = system_name.lower()
    machine_value = _normalize_architecture(machine or host_platform.machine())
    sys_value = str(sys_platform or sys.platform).lower()
    prefix = str(env.get("PREFIX", "")).lower()

    android_markers = any(
        key in env for key in ("ANDROID_ROOT", "ANDROID_DATA", "TERMUX_VERSION")
    ) or "/data/data/com.termux/" in prefix or system_lower == "android"
    is_android = bool(android_markers)

    if mountinfo is None:
        try:
            with open("/proc/self/mountinfo", encoding="utf-8") as mount_file:
                mountinfo = mount_file.read()
        except OSError:
            mountinfo = ""
    mount_lower = str(mountinfo).lower()
    proot_mount_marker = (
        "proot-" in mount_lower
        or "proot-distro" in mount_lower
        or "proot_rootfs" in mount_lower
    )
    proot_markers = any(
        key in env for key in (
            "PROOT_DISTRO", "PROOT_TMP_DIR", "PROOT_HOST", "PROOT_USER",
            "DC_M01_PROOT",
        )
    )
    hinted = str(execution_layer_hint or env.get("DC_M01_EXECUTION_LAYER", "")).lower()
    is_proot = is_android and (
        proot_markers or proot_mount_marker or hinted == "proot"
    )

    container_markers = any(
        key in env for key in ("container", "KUBERNETES_SERVICE_HOST", "WSL_INTEROP")
    )
    is_container = not is_android and bool(container_markers)

    if is_android:
        platform_id = "android"
        execution_layer = "android_proot" if is_proot else "android_native"
    elif system_lower == "windows" or sys_value.startswith("win"):
        platform_id = "windows"
        execution_layer = "container" if is_container else "desktop"
    elif system_lower in {"darwin", "mac", "macos"}:
        platform_id = "macos"
        execution_layer = "container" if is_container else "desktop"
    elif system_lower == "linux" or sys_value.startswith("linux"):
        platform_id = "linux"
        execution_layer = "wsl" if "WSL_INTEROP" in env else (
            "container" if is_container else "desktop"
        )
    else:
        platform_id = "unknown"
        execution_layer = "unknown"

    return EnvironmentInfo(
        platform_id=platform_id,
        architecture=machine_value,
        execution_layer=execution_layer,
        is_android=is_android,
        is_proot=is_proot,
        is_container=is_container,
        system_name=system_name,
    )
