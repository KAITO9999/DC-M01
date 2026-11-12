import unittest

from src.backend_stack import (
    BackendCandidate,
    BackendExecutionRouter,
    RouteMeasurement,
    backend_candidates,
    detect_environment,
)


class BackendEnvironmentTests(unittest.TestCase):
    def test_android_is_detected_even_when_python_reports_linux_under_proot(self):
        env = detect_environment(
            system="Linux",
            machine="aarch64",
            sys_platform="linux",
            environ={
                "ANDROID_ROOT": "/system",
                "ANDROID_DATA": "/data",
                "PREFIX": "/data/data/com.termux/files/usr",
                "TERMUX_VERSION": "0.118.3",
                "PROOT_DISTRO": "debian",
            },
        )
        self.assertEqual(env.platform_id, "android")
        self.assertEqual(env.architecture, "aarch64")
        self.assertTrue(env.is_android)
        self.assertTrue(env.is_proot)
        self.assertEqual(env.execution_layer, "android_proot")

    def test_windows_pc_is_not_misclassified_as_android(self):
        env = detect_environment(
            system="Windows",
            machine="AMD64",
            sys_platform="win32",
            environ={},
        )
        self.assertEqual(env.platform_id, "windows")
        self.assertEqual(env.architecture, "x86_64")
        self.assertFalse(env.is_android)
        self.assertEqual(env.execution_layer, "desktop")

    def test_linux_container_keeps_linux_host_family_and_container_layer(self):
        env = detect_environment(
            system="Linux",
            machine="x86_64",
            sys_platform="linux",
            environ={"container": "podman"},
        )
        self.assertEqual(env.platform_id, "linux")
        self.assertTrue(env.is_container)
        self.assertEqual(env.execution_layer, "container")


class BackendCatalogTests(unittest.TestCase):
    def test_android_catalog_separates_rust_kotlin_gpu_apis_and_npu(self):
        env = detect_environment(
            system="Linux",
            machine="aarch64",
            sys_platform="linux",
            environ={"ANDROID_ROOT": "/system", "TERMUX_VERSION": "0.118.3"},
        )
        rows = {item.backend_id: item for item in backend_candidates(env)}
        self.assertIn("android.cpu.rust_neon", rows)
        self.assertIn("android.gpu.wgpu_vulkan", rows)
        self.assertIn("android.gpu.jetpack_webgpu_kotlin", rows)
        self.assertIn("android.gpu.vulkan_ndk", rows)
        self.assertIn("android.gpu.gles31_kotlin", rows)
        self.assertIn("android.gpu.opencl", rows)
        self.assertIn("android.npu.qualcomm_qnn_htp", rows)
        self.assertEqual(rows["android.gpu.gles31_kotlin"].language, "kotlin")
        self.assertEqual(rows["android.gpu.jetpack_webgpu_kotlin"].language, "kotlin")
        self.assertEqual(rows["android.npu.qualcomm_qnn_htp"].device_class, "npu")
        self.assertEqual(rows["android.cpu.rust_neon"].priority, 0)
        self.assertEqual(rows["android.cpu.python_reference"].integration_status, "implemented")

    def test_pc_catalog_includes_vendor_specific_and_portable_backends(self):
        env = detect_environment(
            system="Linux",
            machine="x86_64",
            sys_platform="linux",
            environ={},
        )
        ids = {item.backend_id for item in backend_candidates(env)}
        self.assertIn("pc.cpu.rust_native", ids)
        self.assertIn("pc.gpu.cuda", ids)
        self.assertIn("pc.gpu.rocm_hip", ids)
        self.assertIn("pc.gpu.sycl_level_zero", ids)
        self.assertIn("pc.gpu.vulkan", ids)
        self.assertIn("pc.gpu.wgpu_native", ids)
        self.assertIn("pc.npu.openvino", ids)
        self.assertNotIn("android.gpu.gles31_kotlin", ids)

    def test_android_nnapi_is_legacy_and_not_an_early_default(self):
        env = detect_environment(
            system="Linux",
            machine="aarch64",
            sys_platform="linux",
            environ={"ANDROID_ROOT": "/system"},
        )
        rows = {item.backend_id: item for item in backend_candidates(env)}
        nnapi = rows["android.npu.nnapi_legacy"]
        self.assertEqual(nnapi.integration_status, "legacy")
        self.assertGreater(nnapi.priority, rows["android.npu.qualcomm_qnn_htp"].priority)


class BackendFallbackTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [
            BackendCandidate(
                backend_id="gpu.primary",
                device_class="gpu",
                platform_id="test",
                runtime="vulkan",
                language="rust",
                priority=0,
                operations=("vector_add",),
                integration_status="implemented",
                ready=True,
            ),
            BackendCandidate(
                backend_id="cpu.secondary",
                device_class="cpu",
                platform_id="test",
                runtime="rust",
                language="rust",
                priority=10,
                operations=("vector_add",),
                integration_status="implemented",
                ready=True,
            ),
        ]
        self.router = BackendExecutionRouter()

    def test_runtime_error_moves_to_next_backend_and_returns_verified_result(self):
        reference = lambda payload: [x + y for x, y in zip(payload[0], payload[1])]
        executors = {
            "gpu.primary": lambda payload: (_ for _ in ()).throw(RuntimeError("device lost")),
            "cpu.secondary": lambda payload: [x + y for x, y in zip(payload[0], payload[1])],
        }
        result = self.router.execute(
            "vector_add",
            ([1.0, 2.0], [3.0, 4.0]),
            self.candidates,
            executors,
            reference_executor=reference,
            workload_fingerprint="same-workload",
        )
        self.assertEqual(result.backend_id, "cpu.secondary")
        self.assertEqual(result.output, [4.0, 6.0])
        self.assertTrue(result.verified)
        self.assertTrue(result.parity_checked)
        self.assertEqual([item.status for item in result.attempts], ["execution_error", "success"])

    def test_parity_failure_is_rejected_and_next_candidate_is_tried(self):
        reference = lambda payload: [payload[0] + payload[1]]
        candidates = [
            BackendCandidate("gpu.bad", "gpu", "test", "vulkan", "rust", 0,
                             ("add",), "implemented", True),
            BackendCandidate("gpu.good", "gpu", "test", "wgpu", "rust", 1,
                             ("add",), "implemented", True),
        ]
        result = self.router.execute(
            "add", (2, 3), candidates,
            {
                "gpu.bad": lambda payload: [99],
                "gpu.good": lambda payload: [payload[0] + payload[1]],
            },
            reference_executor=reference,
        )
        self.assertEqual(result.backend_id, "gpu.good")
        self.assertEqual([item.status for item in result.attempts],
                         ["parity_mismatch", "success"])

    def test_only_qualified_measurements_for_same_workload_change_candidate_order(self):
        candidates = [
            BackendCandidate("gpu.fast_unrelated", "gpu", "test", "vulkan", "rust", 0,
                             ("add",), "implemented", True),
            BackendCandidate("gpu.slow_measured", "gpu", "test", "opencl", "rust", 1,
                             ("add",), "implemented", True),
        ]
        measurements = [
            RouteMeasurement("gpu.fast_unrelated", "other-workload", 0.1, 0.2),
            RouteMeasurement("gpu.slow_measured", "target-workload", 2.0, 3.0),
        ]
        result = self.router.execute(
            "add", (2, 3), candidates,
            {
                "gpu.fast_unrelated": lambda payload: [payload[0] + payload[1]],
                "gpu.slow_measured": lambda payload: [payload[0] + payload[1]],
            },
            reference_executor=lambda payload: [payload[0] + payload[1]],
            measurements=measurements,
            workload_fingerprint="target-workload",
        )
        self.assertEqual(result.backend_id, "gpu.slow_measured")

    def test_unready_and_unsupported_candidates_are_skipped(self):
        candidates = [
            BackendCandidate("gpu.not_ready", "gpu", "test", "vulkan", "rust", 0,
                             ("add",), "planned", False),
            BackendCandidate("gpu.wrong_ops", "gpu", "test", "wgpu", "rust", 1,
                             ("mul",), "implemented", True),
        ]
        result = self.router.execute(
            "add", (1, 2), candidates, {},
            reference_executor=lambda payload: [sum(payload)],
        )
        self.assertEqual(result.backend_id, "CPU_REFERENCE")
        self.assertTrue(result.fallback)
        self.assertTrue(result.verified)
        self.assertEqual(result.attempts, ())

    def test_reference_is_used_after_all_accelerators_fail(self):
        result = self.router.execute(
            "vector_add",
            ([1], [2]),
            self.candidates,
            {
                "gpu.primary": lambda payload: [999],
                "cpu.secondary": lambda payload: (_ for _ in ()).throw(OSError("offline")),
            },
            reference_executor=lambda payload: [a + b for a, b in zip(*payload)],
        )
        self.assertEqual(result.backend_id, "CPU_REFERENCE")
        self.assertEqual(result.output, [3])
        self.assertTrue(result.fallback)
        self.assertTrue(result.verified)

    def test_qualified_backend_skips_reference_until_periodic_audit(self):
        reference_calls = []
        def reference(payload):
            reference_calls.append(payload)
            return [payload[0] + payload[1]]
        candidates = [BackendCandidate("gpu.primary", "gpu", "test", "vulkan", "rust", 0, ("add",), "implemented", True)]
        executor_calls = []
        def gpu(payload):
            executor_calls.append(payload)
            return [payload[0] + payload[1]]
        execute = lambda: self.router.execute(
            "add", (4, 7), candidates, {"gpu.primary": gpu},
            reference_executor=reference,
            workload_fingerprint="model-driver-dtype-shape-v1",
            audit_interval=3,
        )
        first = execute()
        second = execute()
        third = execute()
        fourth = execute()
        self.assertTrue(first.parity_checked)
        self.assertFalse(second.parity_checked)
        self.assertFalse(third.parity_checked)
        self.assertTrue(fourth.parity_checked)
        self.assertEqual(len(reference_calls), 2)
        self.assertEqual(len(executor_calls), 4)

    def test_periodic_parity_mismatch_quarantines_backend_and_tries_next(self):
        reference = lambda payload: [payload[0] + payload[1]]
        gpu_calls = []
        def unstable_gpu(payload):
            gpu_calls.append(payload)
            return [payload[0] + payload[1]] if len(gpu_calls) == 1 else [-999]
        candidates = [
            BackendCandidate("gpu.primary", "gpu", "test", "vulkan", "rust", 0,
                             ("add",), "implemented", True),
            BackendCandidate("gpu.backup", "gpu", "test", "wgpu", "rust", 1,
                             ("add",), "implemented", True),
        ]
        executors = {
            "gpu.primary": unstable_gpu,
            "gpu.backup": lambda payload: [payload[0] + payload[1]],
        }
        first = self.router.execute(
            "add", (5, 6), candidates, executors,
            reference_executor=reference, workload_fingerprint="periodic-audit",
            audit_interval=1,
        )
        second = self.router.execute(
            "add", (5, 6), candidates, executors,
            reference_executor=reference, workload_fingerprint="periodic-audit",
            audit_interval=1,
        )
        self.assertEqual(first.backend_id, "gpu.primary")
        self.assertEqual(second.backend_id, "gpu.backup")
        self.assertIn("parity_mismatch", [attempt.status for attempt in second.attempts])
        third = self.router.execute(
            "add", (5, 6), candidates, executors,
            reference_executor=reference, workload_fingerprint="periodic-audit",
            audit_interval=1,
        )
        self.assertEqual(third.backend_id, "gpu.backup")
        self.assertEqual(gpu_calls, [(5, 6), (5, 6)])

    def test_cached_backend_runtime_failure_tries_next_backend_before_cpu(self):
        candidates = [
            BackendCandidate("gpu.primary", "gpu", "test", "vulkan", "rust", 0,
                             ("add",), "implemented", True),
            BackendCandidate("gpu.backup", "gpu", "test", "wgpu", "rust", 1,
                             ("add",), "implemented", True),
        ]
        primary_calls = []
        backup_calls = []
        reference_calls = []
        def primary(payload):
            primary_calls.append(payload)
            if len(primary_calls) > 1:
                raise RuntimeError("device lost")
            return [sum(payload)]
        def backup(payload):
            backup_calls.append(payload)
            return [sum(payload)]
        def reference(payload):
            reference_calls.append(payload)
            return [sum(payload)]
        executors = {"gpu.primary": primary, "gpu.backup": backup}
        run = lambda: self.router.execute(
            "add", (3, 8), candidates, executors,
            reference_executor=reference,
            workload_fingerprint="primary-failure-fallback",
            audit_interval=100,
        )
        self.assertEqual(run().backend_id, "gpu.primary")
        result = run()
        self.assertEqual(result.backend_id, "gpu.backup")
        self.assertEqual(
            [attempt.status for attempt in result.attempts],
            ["execution_error", "success"],
        )
        self.assertEqual(len(reference_calls), 2)
        self.assertEqual(len(backup_calls), 1)

    def test_reliability_is_prioritized_over_a_small_speed_gain(self):
        candidates = [
            self.candidates[0],
            BackendCandidate("gpu.stable", "gpu", "test", "wgpu", "rust", 1,
                             ("add",), "implemented", True),
        ]
        report = [
            RouteMeasurement("gpu.primary", "balanced", 1.0, 2.0, 0.80),
            RouteMeasurement("gpu.stable", "balanced", 1.4, 1.8, 0.999),
        ]
        result = self.router.execute(
            "add", (5, 2), candidates,
            {
                "gpu.primary": lambda payload: [sum(payload)],
                "gpu.stable": lambda payload: [sum(payload)],
            },
            reference_executor=lambda payload: [sum(payload)],
            measurements=report,
            workload_fingerprint="balanced",
        )
        self.assertEqual(result.backend_id, "gpu.stable")


if __name__ == "__main__":
    unittest.main()
