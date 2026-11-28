import tempfile
import unittest
from pathlib import Path

from src.capability_routing import (
    BackendCapabilityRegistry,
    BackendRewardRouter,
    RouteBenchmark,
    make_route_profile_id,
)


class CapabilityRoutingTests(unittest.TestCase):
    def test_route_profiles_separate_model_versions_and_workload_shapes(self):
        fingerprint = "a" * 64
        short_16 = make_route_profile_id(fingerprint, "model_inference", input_tokens=16, max_new_tokens=24)
        short_20 = make_route_profile_id(fingerprint, "model_inference", input_tokens=20, max_new_tokens=24)
        short_8 = make_route_profile_id(fingerprint, "model_inference", input_tokens=16, max_new_tokens=8)
        longer_prompt = make_route_profile_id(fingerprint, "model_inference", input_tokens=80, max_new_tokens=24)
        another_model = make_route_profile_id("b" * 64, "model_inference", input_tokens=16, max_new_tokens=24)
        self.assertEqual(short_16, short_20)
        self.assertNotEqual(short_16, short_8)
        self.assertNotEqual(short_16, longer_prompt)
        self.assertNotEqual(short_16, another_model)
        with self.assertRaises(ValueError):
            make_route_profile_id(fingerprint, "model_inference", input_tokens=True, max_new_tokens=24)

    def test_npu_is_not_claimed_routable_without_integrated_executor(self):
        registry = BackendCapabilityRegistry()
        capabilities = registry.describe({"Termux_CPU": "OK", "Vulkan_GPU": "OK", "OpenCL_NPU": "OK", "NPU_Runtime": "NOT_INTEGRATED"})
        by_backend = {item["backend"]: item for item in capabilities}
        self.assertTrue(by_backend["CPU"]["available"])
        self.assertTrue(by_backend["GPU"]["available"])
        self.assertFalse(by_backend["NPU"]["available"])
        self.assertIn("executor_not_integrated", by_backend["NPU"]["reason"])

    def test_capability_support_lists_task_families_not_backend_names(self):
        rows = BackendCapabilityRegistry().describe({"Termux_CPU": "OK", "Vulkan_GPU": "OK", "OpenCL_NPU": "OK", "NPU_Runtime": "NOT_INTEGRATED"})
        by_backend = {row["backend"]: row for row in rows}
        self.assertIn("model_inference", by_backend["CPU"]["supports"])
        self.assertIn("snapshot_sampling", by_backend["CPU"]["supports"])
        self.assertEqual(by_backend["GPU"]["supports"], ["model_inference"])
        self.assertNotIn("GPU", by_backend["CPU"]["supports"])
        self.assertFalse(by_backend["NPU"]["available"])

    def test_route_policy_explores_unmeasured_then_selects_rewarded_fast_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            available = ["CPU", "GPU"]
            self.assertEqual(router.choose("model_inference", available), "CPU")
            router.observe("model_inference", "CPU", 4.0, execution_ok=True, output_equivalent=True)
            router.observe("model_inference", "GPU", 18.0, execution_ok=True, output_equivalent=True)
            self.assertEqual(router.choose("model_inference", available), "CPU")
            self.assertGreater(router.score("model_inference", "CPU"), router.score("model_inference", "GPU"))
            restored = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            self.assertEqual(restored.choose("model_inference", available), "CPU")

    def test_unverified_or_mismatched_output_never_gets_speed_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            router.observe("model_inference", "GPU", 2.0, execution_ok=True, output_equivalent=False)
            self.assertLess(router.score("model_inference", "GPU"), 0)
            self.assertNotIn("GPU", router.eligible_measured("model_inference", ["CPU", "GPU"]))
            router.observe("model_inference", "CPU", 4.0, execution_ok=True, output_equivalent=None)
            self.assertEqual(router.sample_count("model_inference", "CPU"), 0)

    def test_execution_failures_reduce_reward_and_are_not_counted_as_speed_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            router.observe("model_inference", "CPU", 4.0, execution_ok=True, output_equivalent=True)
            failed = router.observe("model_inference", "CPU", 4.0, execution_ok=False, output_equivalent=False)
            self.assertEqual(failed["sample_count"], 1)
            self.assertEqual(failed["last_reward"], -1.0)
            self.assertAlmostEqual(failed["speed_reward"], 0.5)

    def test_gpu_without_cpu_reference_is_unverified_and_gets_no_speed_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            report = RouteBenchmark(router).run(
                {"GPU": lambda prompt: "some output"}, prompts=["same prompt"], repeats=2)
            self.assertIsNone(report["reference_backend"])
            self.assertFalse(report["all_outputs_equivalent"])
            self.assertEqual(report["results"]["GPU"]["sample_count"], 0)
            self.assertEqual(router.sample_count("model_inference", "GPU"), 0)
            self.assertFalse(router.needs_measurement("model_inference", "GPU"))
            self.assertEqual(router.choose("model_inference", ["CPU", "GPU"]), "CPU")

    def test_unmeasured_route_is_only_explorable_before_any_failed_or_unverified_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            self.assertTrue(router.needs_measurement("model_inference", "GPU"))
            router.observe("model_inference", "GPU", 3.0, execution_ok=True, output_equivalent=None)
            self.assertFalse(router.needs_measurement("model_inference", "GPU"))
            router.observe("model_inference", "CPU", 3.0, execution_ok=False, output_equivalent=False)
            self.assertFalse(router.needs_measurement("model_inference", "CPU"))

    def test_interleaved_benchmark_uses_identical_prompts_and_records_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            router = BackendRewardRouter(Path(tmp) / "routes.json", Path(tmp) / "audit.jsonl")
            events = []
            def executor(name, ms, output):
                def run(prompt):
                    events.append((name, prompt))
                    return output
                return run
            report = RouteBenchmark(router).run(
                {"CPU": executor("CPU", 1, "same"), "GPU": executor("GPU", 2, "same")},
                prompts=["p1", "p2"], repeats=2,
            )
            self.assertEqual(report["task_family"], "model_inference")
            self.assertTrue(report["all_outputs_equivalent"])
            self.assertEqual(router.sample_count("model_inference", "CPU"), 4)
            self.assertEqual(router.sample_count("model_inference", "GPU"), 4)
            prompt_sets = {backend: {prompt for seen_backend, prompt in events if seen_backend == backend}
                           for backend in ("CPU", "GPU")}
            self.assertEqual(prompt_sets["CPU"], prompt_sets["GPU"])


    def test_litert_npu_is_available_only_for_compiled_tensor_graphs(self):
        registry = BackendCapabilityRegistry()
        status = {
            "Termux_CPU": "OK",
            "Vulkan_GPU": "404_error",
            "NPU_Runtime": "NOT_INTEGRATED",
            "LiteRT_CPU": "OK",
            "LiteRT_NPU": "OK",
        }
        rows = {row["backend"]: row for row in registry.describe(status)}

        self.assertTrue(rows["NPU"]["available"])
        self.assertEqual(rows["NPU"]["supports"], ["compiled_tensor_graph"])
        self.assertFalse(rows["NPU"]["executor_by_task"].get("model_inference"))
        self.assertEqual(
            registry.available_backends("compiled_tensor_graph", status),
            ["CPU", "NPU"],
        )
        self.assertEqual(
            registry.available_backends("model_inference", status),
            ["CPU"],
        )

    def test_legacy_npu_runtime_detection_does_not_promote_tensor_graph_npu(self):
        status = {
            "Termux_CPU": "OK",
            "Vulkan_GPU": "404_error",
            "NPU_Runtime": "OK",
            "LiteRT_NPU": "NOT_READY",
        }
        rows = {row["backend"]: row for row in BackendCapabilityRegistry().describe(status)}
        self.assertFalse(rows["NPU"]["available"])
        self.assertEqual(rows["NPU"]["supports"], [])
        self.assertNotIn("NPU", BackendCapabilityRegistry().available_backends("compiled_tensor_graph", status))


    def test_litert_cpu_does_not_promote_unavailable_termux_cpu_tasks(self):
        registry = BackendCapabilityRegistry()
        status = {
            "Termux_CPU": "WARNING",
            "Vulkan_GPU": "404_error",
            "NPU_Runtime": "NOT_INTEGRATED",
            "LiteRT_CPU": "OK",
            "LiteRT_NPU": "NOT_READY",
        }
        rows = {row["backend"]: row for row in registry.describe(status)}
        self.assertTrue(rows["CPU"]["available"])
        self.assertEqual(rows["CPU"]["supports"], ["compiled_tensor_graph"])
        self.assertEqual(rows["CPU"]["executor_by_task"], {
            "compiled_tensor_graph": "litert_cpu_sidecar",
        })
        self.assertEqual(
            registry.available_backends("compiled_tensor_graph", status),
            ["CPU"],
        )
        self.assertEqual(
            registry.available_backends("model_inference", status),
            [],
        )


if __name__ == "__main__":
    unittest.main()
