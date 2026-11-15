"""Extract a minimal, validated SM8850 / Hexagon-v81 QAIRT runtime archive.

The full Qualcomm SDK is user-supplied. This helper never downloads the SDK,
accepts license terms, or copies proprietary files into the Git repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

EXPECTED_QAIRT_VERSION = "2.50.0.260828"
LITERT_NPU_RUNTIME_VERSION = "2.3.2"
TARGET_SOC_MODEL = "SM8850"
TARGET_HEXAGON_ARCH = "v81"
ELF_MACHINE_AARCH64 = 183
ELF_MACHINE_HEXAGON = 164
MAX_LIBRARY_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024

REQUIRED_QAIRT_FILES: dict[str, int] = {
    "lib/aarch64-android/libQnnHtp.so": ELF_MACHINE_AARCH64,
    "lib/aarch64-android/libQnnSystem.so": ELF_MACHINE_AARCH64,
    "lib/aarch64-android/libQnnHtpV81Stub.so": ELF_MACHINE_AARCH64,
    "lib/aarch64-android/libQnnHtpPrepare.so": ELF_MACHINE_AARCH64,
    "lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so": ELF_MACHINE_HEXAGON,
}


class QualcommNpuRuntimeError(RuntimeError):
    """Raised when a compatible, complete Qualcomm NPU runtime cannot be exported."""


def _elf_machine(path: Path, expected_machine: int) -> int:
    with path.open("rb") as source:
        header = source.read(64)
    if len(header) < 20 or header[:4] != b"\x7fELF":
        raise QualcommNpuRuntimeError(f"{path.name} is not a valid ELF shared library")
    expected_class = 1 if expected_machine == ELF_MACHINE_HEXAGON else 2
    minimum_header_size = 52 if expected_class == 1 else 64
    if len(header) < minimum_header_size:
        raise QualcommNpuRuntimeError(f"{path.name} has a truncated ELF header")
    if header[4] != expected_class or header[5] != 1 or header[6] != 1:
        expected_format = "32-bit" if expected_class == 1 else "64-bit"
        raise QualcommNpuRuntimeError(
            f"{path.name} must be a valid {expected_format} little-endian ELF library"
        )
    elf_type = struct.unpack_from("<H", header, 16)[0]
    if elf_type != 3:
        raise QualcommNpuRuntimeError(f"{path.name} is not an ELF shared object")
    return struct.unpack_from("<H", header, 18)[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_runtime_bundle(
    qairt_archive: str | Path,
    output_archive: str | Path,
    *,
    accept_qualcomm_license: bool,
    qairt_version: str = EXPECTED_QAIRT_VERSION,
) -> dict[str, Any]:
    """Create a small ZIP containing only the five validated QNN v81 libraries."""
    if not accept_qualcomm_license:
        raise QualcommNpuRuntimeError(
            "Qualcomm SDK license acceptance is required before exporting runtime files"
        )
    if qairt_version != EXPECTED_QAIRT_VERSION:
        raise QualcommNpuRuntimeError(
            f"QAIRT {EXPECTED_QAIRT_VERSION} is pinned for LiteRT "
            f"{LITERT_NPU_RUNTIME_VERSION}; got {qairt_version}"
        )

    source_path = Path(qairt_archive).expanduser().resolve()
    output_path = Path(output_archive).expanduser().resolve()
    if not source_path.is_file():
        raise QualcommNpuRuntimeError(f"QAIRT SDK archive does not exist: {source_path}")
    if source_path == output_path:
        raise QualcommNpuRuntimeError("output archive must not overwrite the original SDK archive")

    prefix = f"qairt/{EXPECTED_QAIRT_VERSION}/"
    selected: dict[str, zipfile.ZipInfo] = {}
    try:
        source_zip = zipfile.ZipFile(source_path, "r")
    except (OSError, zipfile.BadZipFile) as error:
        raise QualcommNpuRuntimeError(f"cannot open QAIRT SDK ZIP: {error}") from error

    with source_zip:
        names = [info for info in source_zip.infolist() if not info.is_dir()]
        for relative_path in REQUIRED_QAIRT_FILES:
            suffix = prefix + relative_path
            matches = [
                info
                for info in names
                if info.filename.replace("\\", "/").endswith(suffix)
            ]
            if not matches:
                raise QualcommNpuRuntimeError(
                    f"QAIRT {EXPECTED_QAIRT_VERSION} archive is missing {relative_path}"
                )
            if len(matches) != 1:
                raise QualcommNpuRuntimeError(
                    f"QAIRT archive contains ambiguous entries for {relative_path}"
                )
            selected[relative_path] = matches[0]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="dcm01-qairt-export-", dir=output_path.parent
        ) as temporary:
            staging = Path(temporary)
            extracted: dict[str, Path] = {}
            total_bytes = 0

            for relative_path, info in selected.items():
                if info.file_size <= 0 or info.file_size > MAX_LIBRARY_BYTES:
                    raise QualcommNpuRuntimeError(
                        f"{Path(relative_path).name} has an invalid or oversized archive entry"
                    )
                target = staging / Path(relative_path).name
                copied = 0
                with source_zip.open(info, "r") as source, target.open("wb") as destination:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block:
                            break
                        copied += len(block)
                        if copied > MAX_LIBRARY_BYTES:
                            raise QualcommNpuRuntimeError(
                                f"{target.name} exceeds the per-library size limit"
                            )
                        destination.write(block)
                if copied != info.file_size:
                    raise QualcommNpuRuntimeError(
                        f"{target.name} extracted size does not match the SDK directory"
                    )
                total_bytes += copied
                if total_bytes > MAX_TOTAL_BYTES:
                    raise QualcommNpuRuntimeError(
                        "required QAIRT runtime libraries exceed the total size limit"
                    )
                expected_machine = REQUIRED_QAIRT_FILES[relative_path]
                actual_machine = _elf_machine(target, expected_machine)
                if actual_machine != expected_machine:
                    expected_name = (
                        "AArch64" if expected_machine == ELF_MACHINE_AARCH64 else "Hexagon"
                    )
                    raise QualcommNpuRuntimeError(
                        f"{target.name} has ELF machine {actual_machine}; "
                        f"expected {expected_name} ({expected_machine})"
                    )
                extracted[relative_path] = target

            temporary_output = staging / "runtime-bundle.zip"
            with zipfile.ZipFile(
                temporary_output, "w", compression=zipfile.ZIP_STORED
            ) as bundle:
                for relative_path, target in extracted.items():
                    archive_name = prefix + relative_path
                    bundle.write(target, arcname=archive_name)

            os.replace(temporary_output, output_path)

            files = [
                {
                    "name": target.name,
                    "source": relative_path,
                    "size_bytes": target.stat().st_size,
                    "sha256": _sha256(target),
                    "elf_machine": REQUIRED_QAIRT_FILES[relative_path],
                }
                for relative_path, target in extracted.items()
            ]

    return {
        "runtime": "qualcomm-qnn-htp",
        "soc_model": TARGET_SOC_MODEL,
        "hexagon_arch": TARGET_HEXAGON_ARCH,
        "qairt_version": EXPECTED_QAIRT_VERSION,
        "litert_npu_runtime_version": LITERT_NPU_RUNTIME_VERSION,
        "output_archive": str(output_path),
        "files": files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract the minimal Qualcomm SM8850 / Hexagon-v81 runtime bundle."
    )
    parser.add_argument("--qairt-archive", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--qairt-version", default=EXPECTED_QAIRT_VERSION)
    parser.add_argument(
        "--accept-qualcomm-license",
        action="store_true",
        help="Confirm that you have reviewed and accepted Qualcomm's applicable SDK terms.",
    )
    arguments = parser.parse_args()

    try:
        manifest = create_runtime_bundle(
            arguments.qairt_archive,
            arguments.output,
            accept_qualcomm_license=arguments.accept_qualcomm_license,
            qairt_version=arguments.qairt_version,
        )
    except QualcommNpuRuntimeError as error:
        parser.error(str(error))
        return 2

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
