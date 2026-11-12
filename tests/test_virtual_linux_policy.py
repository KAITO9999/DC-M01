import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.virtual_linux import (
    DEFAULT_POLICY,
    VirtualLinuxPolicyStore,
)


class VirtualLinuxPolicyTests(unittest.TestCase):
    def test_default_mode_is_closed_allowlist_and_does_not_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            policy = store.read()
            self.assertEqual(policy["mode"], "allowlist")
            self.assertFalse(policy["execution_enabled"])
            self.assertEqual(policy["network_mode"], "readonly_search_only")
            self.assertEqual(policy["input_languages"], DEFAULT_POLICY["input_languages"])
            self.assertNotIn("python3", policy["allowlist"])
            self.assertNotIn("node", policy["allowlist"])

    def test_allowlist_denies_unlisted_and_history_access_even_when_named(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            self.assertTrue(store.decide("pwd")["policy_allowed"])
            self.assertFalse(store.decide("wget https://example.org")["policy_allowed"])
            result = store.decide("cat ~/.bash_history")
            self.assertFalse(result["policy_allowed"])
            self.assertEqual(result["reason_code"], "COMMAND_BLOCKED")
            for command in (
                "rm -rf workspace", "mv safe escaped", "python3 /tmp/run.py",
                "cat ../outside.txt", "cat /etc/passwd", "cat .ssh/id_ed25519",
            ):
                self.assertFalse(store.decide(command)["policy_allowed"], command)

    def test_blacklist_mode_still_requires_known_command_and_keeps_hard_blocks(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            store.set_mode("denylist")
            self.assertTrue(store.decide("clang --version")["policy_allowed"])
            self.assertFalse(store.decide("arbitrary-binary")["policy_allowed"])
            self.assertFalse(store.decide("history")["policy_allowed"])
            self.assertFalse(store.decide("rm -rf workspace")["policy_allowed"])

    def test_shell_operators_and_multi_command_lines_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            for command in ("pwd; id", "pwd && cat file", "python3 -c 'import os'", "cat 'a|b'"):
                self.assertFalse(store.decide(command)["policy_allowed"], command)

    def test_default_policy_return_is_deep_copied(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            policy = store.read()
            policy["allowlist"].append("python3")
            self.assertNotIn("python3", store.read()["allowlist"])

    def test_malformed_mode_type_is_rejected_as_policy_error(self):
        from src.foundations.execution.virtual_linux import VirtualLinuxPolicyError

        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            policy = dict(DEFAULT_POLICY)
            policy["mode"] = []
            with self.assertRaises(VirtualLinuxPolicyError):
                store.write(policy)

    def test_policy_mode_persists_and_rejects_invalid_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            store = VirtualLinuxPolicyStore(Path(temp) / "policy.json")
            store.set_mode("denylist")
            self.assertEqual(store.read()["mode"], "denylist")
            with self.assertRaises(ValueError):
                store.set_mode("permissive")


if __name__ == "__main__":
    unittest.main()
