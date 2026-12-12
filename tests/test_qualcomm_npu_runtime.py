import tempfile
import unittest
import zipfile
from pathlib import Path

from src.foundations.compute.qualcomm_npu_runtime import (
    EXPECTED_QAIRT_VERSION,
    REQUIRED_QAIRT_FILES,
    QualcommNpuRuntimeError,
    create_runtime_bundle,
    install_runtime_archive,
)


class QualcommNpuRuntimeBundleTests(unittest.TestCase):
    @staticmethod
    def _fake_elf(machine: int, elf_class: int | None = None) -> bytes:
        header = bytearray(64)
        header[:4] = b"\x7fELF"
        header[4] = elf_class or (1 if machine == 164 else 2)
        header[5] = 1
        header[6] = 1
        header[16:18] = (3).to_bytes(2, "little")
        header[18:20] = machine.to_bytes(2, "little")
        return bytes(header)

    def _create_sdk_archive(
        self,
        path: Path,
        *,
        omit: str | None = None,
        wrong_machine: str | None = None,
        wrong_class: str | None = None,
    ):
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for relative_path, machine in REQUIRED_QAIRT_FILES.items():
                if relative_path == omit:
                    continue
                if relative_path == wrong_machine:
                    machine = 62
                elf_class = 2 if relative_path == wrong_class else None
                archive.writestr(
                    f"qairt/{EXPECTED_QAIRT_VERSION}/{relative_path}",
                    self._fake_elf(machine, elf_class),
                )

    def test_requires_explicit_qualcomm_license_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            self._create_sdk_archive(source)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "license"):
                create_runtime_bundle(
                    source,
                    output,
                    accept_qualcomm_license=False,
                )

            self.assertFalse(output.exists())

    def test_exports_only_the_five_sm8850_hexagon_v81_libraries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            self._create_sdk_archive(source)

            manifest = create_runtime_bundle(
                source,
                output,
                accept_qualcomm_license=True,
            )

            self.assertEqual(manifest["hexagon_arch"], "v81")
            self.assertEqual(manifest["soc_model"], "SM8850")
            self.assertEqual(manifest["qairt_version"], EXPECTED_QAIRT_VERSION)
            self.assertEqual(len(manifest["files"]), len(REQUIRED_QAIRT_FILES))
            with zipfile.ZipFile(output) as bundle:
                self.assertEqual(
                    set(bundle.namelist()),
                    {
                        f"qairt/{EXPECTED_QAIRT_VERSION}/{relative_path}"
                        for relative_path in REQUIRED_QAIRT_FILES
                    },
                )
            self.assertTrue(source.is_file())

    def test_rejects_missing_library_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            omitted = next(iter(REQUIRED_QAIRT_FILES))
            self._create_sdk_archive(source, omit=omitted)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "missing"):
                create_runtime_bundle(
                    source,
                    output,
                    accept_qualcomm_license=True,
                )

            self.assertFalse(output.exists())

    def test_rejects_wrong_elf_machine_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            wrong = next(iter(REQUIRED_QAIRT_FILES))
            self._create_sdk_archive(source, wrong_machine=wrong)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "ELF machine"):
                create_runtime_bundle(
                    source,
                    output,
                    accept_qualcomm_license=True,
                )

            self.assertFalse(output.exists())

    def test_rejects_hexagon_skeleton_with_aarch64_elf_class(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            skeleton = "lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so"
            self._create_sdk_archive(source, wrong_class=skeleton)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "32-bit"):
                create_runtime_bundle(
                    source,
                    output,
                    accept_qualcomm_license=True,
                )

            self.assertFalse(output.exists())

    def test_rejects_unpinned_qairt_version(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            output = root / "dcm01-qairt-runtime.zip"
            self._create_sdk_archive(source)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "2.50.0.260828"):
                create_runtime_bundle(
                    source,
                    output,
                    accept_qualcomm_license=True,
                    qairt_version="2.47.0.260601",
                )

            self.assertFalse(output.exists())

    def test_does_not_overwrite_source_archive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "qairt-sdk.zip"
            self._create_sdk_archive(source)

            with self.assertRaisesRegex(QualcommNpuRuntimeError, "must not overwrite"):
                create_runtime_bundle(
                    source,
                    source,
                    accept_qualcomm_license=True,
                )


    def test_installs_runtime_tree_atomically_and_preserves_memory_domains(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "dcm01-qairt-v81-runtime.zip"
            destination = root / "runtime" / EXPECTED_QAIRT_VERSION
            self._create_sdk_archive(source)

            manifest = install_runtime_archive(source, destination)

            self.assertTrue((destination / "lib/aarch64-android/libQnnHtp.so").is_file())
            self.assertTrue((destination / "lib/hexagon-v81/unsigned/libQnnHtpV81Skel.so").is_file())
            self.assertTrue(source.is_file())
            nodes = manifest["memory_topology"]["logical_allocator_nodes"]
            self.assertTrue({"HOST_RAM", "GPU0_VRAM", "HTP0", "HTP0_REPACK", "NPU0_VTCM"}.issubset(nodes))
            self.assertEqual(manifest["memory_topology"]["physical_backing"], "LPDDR5X_SHARED")
            self.assertIn("do not sum logical allocator budgets", manifest["memory_topology"]["physical_capacity_accounting"])

            repeated = install_runtime_archive(source, destination)
            self.assertEqual(repeated["archive_sha256"], manifest["archive_sha256"])

    def test_does_not_replace_a_different_existing_runtime_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "dcm01-qairt-v81-runtime.zip"
            destination = root / "runtime" / EXPECTED_QAIRT_VERSION
            self._create_sdk_archive(source)
            destination.mkdir(parents=True)
            marker = destination / "keep-existing.txt"
            marker.write_text("preserve", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "preserved"):
                install_runtime_archive(source, destination)

            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
