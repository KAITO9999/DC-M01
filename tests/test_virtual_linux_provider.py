import tempfile
import unittest
from pathlib import Path

from src.ai.native.provider import NativeProviderSession
from src.foundations.execution.virtual_linux import VirtualLinuxPolicyStore


class FakeRuntime:
    def __init__(self):
        self.turn_count = 0
        self.last_input_coverage = {}
        self.last_curiosity = {}
        self.last_runtime_context = None

    def respond(self, prompt, *, runtime_context=None):
        self.last_runtime_context = runtime_context
        self.turn_count += 1
        return "test answer"

    def close(self):
        return None


class VirtualLinuxProviderTests(unittest.TestCase):
    def _session(self, store):
        return NativeProviderSession(
            FakeRuntime(), backend="CPU", route="DC_MEMORY", model_id="test",
            checkpoint_path=Path("checkpoint.pt"), virtual_linux_policy=store,
        )

    def test_host_can_inspect_policy_and_request_command_plan_without_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            session = self._session(store)
            result = session.handle({"action": "virtual_linux_plan", "command": "pwd"})
            self.assertTrue(result["policy_allowed"])
            self.assertTrue(result["execution_allowed"])
            self.assertFalse(result["os_sandbox_verified"])

    def test_host_can_switch_allowlist_to_denylist_and_inspect_permissions(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            session = self._session(store)
            result = session.handle({"action": "virtual_linux_policy", "mode": "denylist"})
            self.assertEqual(result["mode"], "denylist")
            self.assertTrue(result["execution_enabled"])
            self.assertFalse(result["permissions"]["process.execute"])
            self.assertEqual(store.read()["mode"], "denylist")

    def test_status_surfaces_logical_policy_not_os_sandbox(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            capabilities = self._session(store).handle({"action": "status"})["host_tool_capabilities"]
            self.assertTrue(capabilities["virtual_linux_policy_available"])
            self.assertEqual(capabilities["virtual_linux_policy_mode"], "allowlist")
            self.assertTrue(capabilities["virtual_linux_execution_enabled"])
            self.assertFalse(capabilities["virtual_linux_os_sandbox_verified"])
            self.assertFalse(capabilities["virtual_linux_autonomous_dispatch_connected"])


    def test_resource_awareness_is_exposed_and_byte_tokenizer_context_is_injected(self):
        from src.ai.native.model import ByteTokenizer
        from src.foundations.execution.resource_awareness import build_runtime_awareness

        with tempfile.TemporaryDirectory():
            runtime = FakeRuntime()
            snapshot = build_runtime_awareness(
                thinking={"phase": "inference", "turn_count": 0},
                cognition={"known_ratio": 1.0},
                memory={"kv_cache": {"size": 0, "capacity": 8}},
                model={"model_id": "test", "vocab_size": 260},
                device={"cpu_count": 4, "gpu_status": "unverified"},
            )
            session = NativeProviderSession(
                runtime, backend="CPU", route="DC_MEMORY", model_id="test",
                checkpoint_path=Path("checkpoint.pt"), tokenizer=ByteTokenizer(),
                awareness_provider=lambda: snapshot,
            )
            result = session.handle({"action": "chat", "prompt": "hello"})
            self.assertEqual(result["answer"], "test answer")
            self.assertTrue(result["runtime_awareness_conditioning"]["ready"])
            self.assertIn("DCM_RUNTIME_STATE", runtime.last_runtime_context)

    def test_current_narrow_vocabulary_does_not_receive_unrepresentable_state_context(self):
        from src.ai.native.model import CharTokenizer
        from src.foundations.execution.resource_awareness import build_runtime_awareness

        with tempfile.TemporaryDirectory():
            runtime = FakeRuntime()
            tokenizer = CharTokenizer("0123456789値数対応")
            snapshot = build_runtime_awareness(
                thinking={"phase": "inference"},
                cognition={"known_ratio": 1.0},
                memory={"active_bytes": 10},
                model={"model_id": "test"},
                device={"cpu_count": 4},
            )
            session = NativeProviderSession(
                runtime, backend="CPU", route="DC_MEMORY", model_id="test",
                checkpoint_path=Path("checkpoint.pt"), tokenizer=tokenizer,
                awareness_provider=lambda: snapshot,
            )
            result = session.handle({"action": "chat", "prompt": "値"})
            self.assertFalse(result["runtime_awareness_conditioning"]["ready"])
            self.assertIsNone(runtime.last_runtime_context)

    def test_virtual_linux_execute_uses_the_command_gateway(self):
        from src.foundations.execution.virtual_linux_runner import (
            VirtualLinuxCommandExecutor,
        )
        from src.foundations.runtime.feature_freeze import FeatureFreezeController

        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            freeze = FeatureFreezeController(Path(temp) / "freeze.json")
            executor = VirtualLinuxCommandExecutor(
                store, Path(temp) / "workspace", freeze_policy=freeze,
            )
            session = NativeProviderSession(
                FakeRuntime(), backend="CPU", route="DC_MEMORY", model_id="test",
                checkpoint_path=Path("checkpoint.pt"), virtual_linux_policy=store,
                virtual_linux_executor=executor,
            )
            result = session.handle({"action": "virtual_linux_execute", "command": "pwd"})
            self.assertEqual(result["status"], "completed")
            self.assertFalse(result["shell"])

    def test_unexpected_command_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            session = self._session(VirtualLinuxPolicyStore(Path(temp) / "policy.json"))
            with self.assertRaisesRegex(PermissionError, "unexpected fields"):
                session.handle({"action": "virtual_linux_plan", "command": "pwd", "cwd": "/"})


if __name__ == "__main__":
    unittest.main()
