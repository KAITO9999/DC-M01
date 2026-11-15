from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.virtual_linux import (
    VirtualLinuxPolicyStore,
)
from src.foundations.execution.virtual_linux_runner import VirtualLinuxCommandExecutor
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class VirtualLinuxRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "workspace"
        self.root.mkdir()
        self.policy = VirtualLinuxPolicyStore(Path(self.temp.name) / "policy.json")
        self.freeze = FeatureFreezeController(Path(self.temp.name) / "freeze.json")
        self.executor = VirtualLinuxCommandExecutor(
            self.policy, self.root, freeze_policy=self.freeze,
        )

    def tearDown(self):
        self.temp.cleanup()

    def _enable(self, feature):
        self.freeze.set_frozen(feature, False, reason="isolated unit test")

    def _policy_with(self, **updates):
        policy = self.policy.read()
        policy.update(updates)
        return self.policy.write(policy)

    def test_read_only_command_runs_inside_workspace(self):
        self._enable("tools.files.read")
        result = self.executor.execute("pwd")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(Path(result["stdout"].strip()), self.root.resolve())
        self.assertFalse(result["shell"])
        self.assertTrue(result["workspace_scoped"])

    def test_write_command_requires_write_capability_and_host_gate(self):
        self._enable("tools.files.read")
        denied = self.executor.execute("touch note.txt")
        self.assertEqual(denied["reason_code"], "HOST_FEATURE_FROZEN")
        self.assertFalse((self.root / "note.txt").exists())
        self._enable("tools.files.write")
        allowed = self.executor.execute("touch note.txt")
        self.assertEqual(allowed["status"], "completed")
        self.assertTrue((self.root / "note.txt").is_file())

    def test_process_execution_requires_explicit_permission_and_gate(self):
        (self.root / "hello.py").write_text("print('hello')\n", encoding="utf-8")
        self._enable("tools.files.read")
        policy = self.policy.read()
        policy["allowlist"].append("python3")
        self.policy.write(policy)
        denied = self.executor.execute("python3 hello.py")
        self.assertEqual(denied["reason_code"], "PERMISSION_DENIED")
        policy = self.policy.read()
        policy["permissions"]["process.execute"] = True
        self.policy.write(policy)
        denied_by_freeze = self.executor.execute("python3 hello.py")
        self.assertEqual(denied_by_freeze["reason_code"], "HOST_FEATURE_FROZEN")
        self._enable("tools.command.execute")
        result = self.executor.execute("python3 hello.py")
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["stdout"].strip(), "hello")

        (self.root / "thread_env.py").write_text(
            "import os\n"
            "print('|'.join(os.environ[key] for key in ("
            "'DCM_CPU_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')))\n",
            encoding="utf-8",
        )
        thread_result = self.executor.execute("python3 thread_env.py")
        self.assertEqual(thread_result["status"], "completed")
        self.assertEqual(thread_result["stdout"].strip(), "2|2|2")

    def test_allowlist_and_denylist_both_keep_hard_deny_and_permission_gates(self):
        self._enable("tools.files.read")
        self.assertEqual(self.executor.execute("pwd")["status"], "completed")
        self.assertEqual(self.executor.execute("python3 hello.py")["reason_code"], "COMMAND_NOT_ALLOWLISTED")
        self.policy.set_mode("denylist")
        self.assertEqual(self.executor.execute("bash -c id")["reason_code"], "COMMAND_BLOCKED")
        self.assertEqual(self.executor.execute("arbitrary-binary")["reason_code"], "COMMAND_NOT_AVAILABLE")

    def test_shell_syntax_eval_and_escape_paths_are_rejected(self):
        for command in (
            "pwd; id", "pwd && ls", "python3 -c 'print(1)'",
            "cat ../outside", "cat /etc/passwd", "find . -exec id ;",
        ):
            result = self.executor.execute(command)
            self.assertNotEqual(result["status"], "completed", command)

    def test_symlink_escape_is_rejected(self):
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        (self.root / "link.txt").symlink_to(outside)
        self._enable("tools.files.read")
        result = self.executor.execute("cat link.txt")
        self.assertEqual(result["reason_code"], "PATH_OUTSIDE_WORKSPACE")

    def test_timeout_and_output_caps_are_enforced(self):
        (self.root / "loop.py").write_text("while True: pass\n", encoding="utf-8")
        policy = self.policy.read()
        policy["mode"] = "denylist"
        policy["permissions"]["process.execute"] = True
        policy["resource_limits"]["max_runtime_seconds"] = 1
        policy["resource_limits"]["max_output_bytes"] = 1024
        self.policy.write(policy)
        self._enable("tools.command.execute")
        timed = self.executor.execute("python3 loop.py", timeout_seconds=0.25)
        self.assertEqual(timed["status"], "timeout")
        self.assertTrue(timed["enforcement"]["timeout_kill"])

        (self.root / "spam.py").write_text("print('x' * 100000)\n", encoding="utf-8")
        output = self.executor.execute("python3 spam.py")
        self.assertIn(output["status"], {"output_limit", "completed"})
        if output["status"] == "output_limit":
            self.assertTrue(output["enforcement"]["output_cap"])

    def test_resource_limit_report_does_not_claim_gpu_or_total_storage_quota(self):
        self._enable("tools.files.read")
        result = self.executor.execute("pwd")
        enforcement = result["enforcement"]
        self.assertIn("memory_rlimit", enforcement)
        self.assertIn("cpu_affinity", enforcement)
        self.assertFalse(enforcement["gpu_compute_limit"])
        self.assertFalse(enforcement["gpu_memory_limit"])
        self.assertFalse(enforcement["aggregate_storage_quota"])
        if hasattr(sys, "getandroidapilevel"):
            self.assertFalse(enforcement["memory_rlimit"])

    def test_default_policy_is_copy_and_execution_is_permission_gated(self):
        policy = self.policy.read()
        self.assertEqual(policy["mode"], "allowlist")
        self.assertTrue(policy["execution_enabled"])
        self.assertFalse(policy["permissions"]["process.execute"])
        policy["allowlist"].append("python3")
        self.assertNotIn("python3", self.policy.read()["allowlist"])


if __name__ == "__main__":
    unittest.main()
