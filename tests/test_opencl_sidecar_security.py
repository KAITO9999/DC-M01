import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANDROID_NS = "{http://schemas.android.com/apk/res/android}"


class OpenCLSidecarSecurityTests(unittest.TestCase):
    def test_manifest_declares_optional_vendor_library_and_termux_visibility(self):
        manifest = ET.parse(
            ROOT / "android/opencl-sidecar/app/src/main/AndroidManifest.xml"
        ).getroot()
        application = manifest.find("application")
        self.assertIsNotNone(application)
        libraries = {
            item.get(ANDROID_NS + "name"): item.get(ANDROID_NS + "required")
            for item in application.findall("uses-native-library")
        }
        self.assertEqual(libraries.get("libOpenCL.so"), "false")
        self.assertEqual(libraries.get("libcdsprpc.so"), "false")

        queries = manifest.find("queries")
        self.assertIsNotNone(queries)
        packages = [
            item.get(ANDROID_NS + "name")
            for item in queries.findall("package")
        ]
        self.assertIn("com.termux", packages)

    def test_service_is_not_exported_and_uses_user_visible_special_use(self):
        manifest = ET.parse(
            ROOT / "android/opencl-sidecar/app/src/main/AndroidManifest.xml"
        ).getroot()
        service = manifest.find("application/service")
        self.assertIsNotNone(service)
        self.assertEqual(service.get(ANDROID_NS + "exported"), "false")
        self.assertEqual(service.get(ANDROID_NS + "foregroundServiceType"), "specialUse")
        self.assertTrue(
            any(
                item.get(ANDROID_NS + "name") == "android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE"
                for item in service.findall("property")
            )
        )

    def test_litert_npu_endpoint_is_uid_gated_bounded_and_npu_only(self):
        source = (
            ROOT / "android/opencl-sidecar/app/src/main/java/org/dcm01/openclsidecar/LiteRTNpuSidecar.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("LocalServerSocket", source)
        self.assertIn("socket.peerCredentials.uid != allowedUid", source)
        self.assertIn("MAX_MODEL_BYTES", source)
        self.assertIn("MAX_TENSOR_ELEMENTS", source)
        self.assertIn("MAX_FRAME_BYTES", source)
        self.assertIn("OP_RUN -> writeResponse(output, 0, runModel(payload, Accelerator.NPU))", source)
        self.assertIn("Accelerator.NPU -> CompiledModel.Options(", source)
        npu_branch = source.split("Accelerator.NPU -> CompiledModel.Options(", 1)[1].split(
            "Accelerator.GPU ->", 1,
        )[0]
        self.assertIn("QualcommNpuRuntimePolicy.requestedAcceleratorSet(Accelerator.NPU)", npu_branch)
        policy = (
            ROOT / "android/opencl-sidecar/app/src/main/java/org/dcm01/openclsidecar/QualcommNpuRuntimePolicy.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("fun requestedAcceleratorSet(accelerator: Accelerator): Set<Accelerator> = setOf(accelerator)", policy)
        self.assertIn("PowerManager", source)
        self.assertIn("getThermalHeadroom", source)
        self.assertNotIn("java.net.ServerSocket", source)

        gradle = (ROOT / "android/opencl-sidecar/app/build.gradle.kts").read_text(encoding="utf-8")
        self.assertIn("com.google.ai.edge.litert:litert:2.3.2", gradle)

    def test_native_server_has_uid_gate_bounded_protocol_and_no_network_listener(self):
        source = (
            ROOT / "android/opencl-sidecar/app/src/main/cpp/opencl_sidecar.cpp"
        ).read_text(encoding="utf-8")
        self.assertIn("SO_PEERCRED", source)
        self.assertIn("credential_size != sizeof(credentials)", source)
        self.assertIn("credentials.uid != allowed_uid", source)
        self.assertIn("kMaxFrameBytes", source)
        self.assertIn("kMaxVectorElements", source)
        self.assertIn("kMaxMatrixDimension", source)
        self.assertIn("dlopen(\"libOpenCL.so\"", source)
        self.assertIn("CL_DEVICE_TYPE_GPU", source)
        self.assertIn("no OpenCL GPU device was exposed", source)
        self.assertNotIn("AF_INET", source)
        self.assertIn("kProbe", source)
        self.assertIn("kVectorAdd", source)
        self.assertIn("kMatmul", source)


if __name__ == "__main__":
    unittest.main()
