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
            self.assertFalse(result["execution_allowed"])
            self.assertFalse(result["os_sandbox_verified"])

    def test_host_can_switch_allowlist_to_denylist_but_not_enable_execution(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            session = self._session(store)
            result = session.handle({"action": "virtual_linux_policy", "mode": "denylist"})
            self.assertEqual(result["mode"], "denylist")
            self.assertFalse(result["execution_enabled"])
            self.assertEqual(store.read()["mode"], "denylist")

    def test_status_surfaces_logical_policy_not_os_sandbox(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            capabilities = self._session(store).handle({"action": "status"})["host_tool_capabilities"]
            self.assertTrue(capabilities["virtual_linux_policy_available"])
            self.assertEqual(capabilities["virtual_linux_policy_mode"], "allowlist")
            self.assertFalse(capabilities["virtual_linux_execution_enabled"])

    def test_unexpected_command_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            session = self._session(VirtualLinuxPolicyStore(Path(temp) / "policy.json"))
            with self.assertRaisesRegex(PermissionError, "unexpected fields"):
                session.handle({"action": "virtual_linux_plan", "command": "pwd", "cwd": "/"})


if __name__ == "__main__":
    unittest.main()
