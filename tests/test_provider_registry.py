import unittest

from src.ai.model_contract import (
    DCM_SHARED_HOST_CAPABILITIES,
    ModelIntegrationContract,
    compare_model_routes,
)
from src.core_runtime.providers import (
    ProviderManifest,
    ProviderRegistry,
    builtin_registry,
)


class ProviderRegistryTests(unittest.TestCase):
    def test_builtin_registry_separates_native_and_external_capabilities(self):
        registry = builtin_registry()
        native = registry.get("tinychargru")
        external = registry.get("smollm2-memory")
        self.assertEqual(native.family, "native")
        self.assertIn("train", native.capabilities)
        self.assertEqual(external.family, "external")
        self.assertNotIn("direct_kv_import", external.capabilities)
        self.assertEqual(external.entrypoint, "src.ai.external.provider:create_session")
        self.assertEqual(external.status, "experimental")


    def test_qwen_provider_is_separate_from_native_and_legacy_smol_routes(self):
        registry = builtin_registry()
        qwen = registry.get("qwen35-memory")
        self.assertEqual(qwen.family, "external")
        self.assertEqual(qwen.status, "experimental")
        self.assertIn("logical_memory", qwen.capabilities)
        self.assertIn("immutable_model_metadata", qwen.capabilities)
        self.assertEqual(qwen.entrypoint, "src.ai.external.provider:create_session")
        self.assertEqual(registry.get("smollm2-memory").status, "experimental")
        self.assertEqual(registry.get("tinychargru").family, "native")

    def test_model_contract_exposes_shared_host_route_and_native_qwen_gaps(self):
        native = ModelIntegrationContract(
            provider_id="tinychargru", model_family="native_character_gru",
            memory_route="dc_m_native_memory_first_or_model_native",
            state_ownership="dc_m_owned_gru_hidden_state_and_checkpoint",
            training_route="native_sft_and_correction_driven_online_update",
            inference_backends=("cpu", "vulkan_tinychargru"),
            capabilities=(*DCM_SHARED_HOST_CAPABILITIES, "native_model_state", "native_checkpoint", "native_sft", "online_correction"),
        )
        qwen = ModelIntegrationContract(
            provider_id="qwen35-memory", model_family="qwen35_hybrid_transformer",
            memory_route="dc_m_logical_memory_adapter",
            state_ownership="llama_cpp_opaque_recurrent_kv_state",
            training_route="teacher_text_intake_then_native_student_sft; qwen_finetune_unconnected",
            inference_backends=("llama_cpp_cpu",),
            capabilities=(*DCM_SHARED_HOST_CAPABILITIES, "external_opaque_slot_state", "immutable_model_metadata"),
        )
        report = compare_model_routes(native, qwen)
        self.assertEqual(report["shared_host_capabilities"], sorted(DCM_SHARED_HOST_CAPABILITIES))
        self.assertIn("native_sft", report["native_only_capabilities"])
        self.assertFalse(report["same_training_route"])
        self.assertFalse(report["same_state_ownership"])
        self.assertFalse(report["same_inference_backends"])
        self.assertFalse(report["parity_claim"])

    def test_duplicate_provider_id_is_rejected(self):
        registry = ProviderRegistry()
        manifest = ProviderManifest("demo", "Demo", "native", ("chat",))
        registry.register(manifest)
        with self.assertRaises(ValueError):
            registry.register(manifest)

    def test_provider_lookup_fails_closed(self):
        with self.assertRaises(KeyError):
            builtin_registry().get("missing-provider")

    def test_list_is_deterministic_and_machine_readable(self):
        rows = builtin_registry().list()
        self.assertEqual([row["id"] for row in rows], sorted(row["id"] for row in rows))
        self.assertTrue(all("capabilities" in row and "status" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
