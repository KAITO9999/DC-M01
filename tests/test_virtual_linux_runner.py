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

    def _enable_python_execution(self):
        policy = self.policy.read()
        if "python3" not in policy["allowlist"]:
            policy["allowlist"].append("python3")
        policy["permissions"]["process.execute"] = True
        self.policy.write(policy)
        self._enable("tools.command.execute")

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

    def test_default_read_commands_run_inside_the_kernel_boundary(self):
        (self.root / "a.txt").write_text("alpha\nbeta\nalpha\n", encoding="utf-8")
        (self.root / ".hidden").write_text("hidden\n", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "b.txt").write_text("gamma\n", encoding="utf-8")
        self._enable("tools.files.read")

        grep = self.executor.execute("grep -n alpha a.txt")
        self.assertEqual(grep["status"], "completed")
        self.assertEqual(grep["stdout"].splitlines(), ["1:alpha", "3:alpha"])

        head = self.executor.execute("head -n 1 a.txt")
        self.assertEqual(head["status"], "completed")
        self.assertEqual(head["stdout"].strip(), "alpha")

        tail = self.executor.execute("tail -n 1 a.txt")
        self.assertEqual(tail["status"], "completed")
        self.assertEqual(tail["stdout"].strip(), "alpha")

        count = self.executor.execute("wc -l a.txt")
        self.assertEqual(count["status"], "completed")
        self.assertIn("3", count["stdout"])

        found = self.executor.execute("find . -maxdepth 2 -type f")
        self.assertEqual(found["status"], "completed")
        self.assertEqual(set(found["stdout"].splitlines()), {"./a.txt", "./sub/b.txt", "./.hidden"})

        listing = self.executor.execute("ls -la .")
        self.assertEqual(listing["status"], "completed")
        self.assertIn(".hidden", listing["stdout"])
        self.assertIn("-rw", listing["stdout"])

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

    def test_kernel_boundary_restricts_host_access_network_and_process_spawn(self):
        outside = Path(self.temp.name) / "outside-secret.txt"
        outside.write_text("must-not-be-readable", encoding="utf-8")
        script = self.root / "sandbox_probe.py"
        script.write_text(
            "import os, signal, socket, sys, threading\n"
            f"outside = {str(outside)!r}\n"
            "try:\n"
            "    open(outside, encoding='utf-8').read(); fs='ALLOWED'\n"
            "except OSError:\n"
            "    fs='DENIED'\n"
            "try:\n"
            "    socket.socket(); net='ALLOWED'\n"
            "except OSError:\n"
            "    net='DENIED'\n"
            "try:\n"
            "    os.fork(); fork='ALLOWED'\n"
            "except OSError:\n"
            "    fork='DENIED'\n"
            "try:\n"
            "    os.execve(sys.executable, [sys.executable, '-c', 'print(\\\"REEXEC\\\")'], os.environ.copy())\n"
            "    execve='ALLOWED'\n"
            "except OSError:\n"
            "    execve='DENIED'\n"
            "try:\n"
            "    os.kill(os.getppid(), signal.SIGCONT); signal_result='ALLOWED'\n"
            "except OSError:\n"
            "    signal_result='DENIED'\n"
            "thread_result=[]\n"
            "thread=threading.Thread(target=lambda: thread_result.append('THREAD_OK'))\n"
            "thread.start(); thread.join(2)\n"
            "with open('sandbox-write.txt', 'w', encoding='utf-8') as handle:\n"
            "    handle.write('workspace-only')\n"
            "print('|'.join([fs, net, fork, execve, signal_result, *thread_result]))\n",
            encoding="utf-8",
        )
        self._enable_python_execution()
        result = self.executor.execute("python3 sandbox_probe.py")
        self.assertEqual(result["status"], "completed", result)
        self.assertEqual(
            result["stdout"].strip(),
            "DENIED|DENIED|DENIED|DENIED|DENIED|THREAD_OK",
        )
        self.assertTrue((self.root / "sandbox-write.txt").is_file())
        enforcement = result["enforcement"]
        for key in (
            "no_new_privs", "landlock_filesystem", "landlock_network",
            "seccomp_filter", "process_creation_guard", "process_isolation",
            "network_isolation",
        ):
            self.assertTrue(enforcement[key], key)
        self.assertEqual(result["security_posture"], "kernel_enforced_landlock_seccomp")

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

    def test_resource_limit_report_distinguishes_kernel_and_host_monitors(self):
        (self.root / "memory_probe.py").write_text(
            "import time\ntime.sleep(0.2)\nprint('ok')\n",
            encoding="utf-8",
        )
        self._enable_python_execution()
        result = self.executor.execute("python3 memory_probe.py")
        self.assertEqual(result["status"], "completed", result)
        enforcement = result["enforcement"]
        self.assertIn("memory_rlimit", enforcement)
        self.assertIn("cpu_affinity", enforcement)
        self.assertTrue(enforcement["landlock_filesystem"])
        self.assertTrue(enforcement["landlock_network"])
        self.assertTrue(enforcement["seccomp_filter"])
        self.assertTrue(enforcement["process_creation_guard"])
        self.assertTrue(enforcement["process_isolation"])
        self.assertTrue(enforcement["network_isolation"])
        self.assertTrue(enforcement["aggregate_storage_quota"])
        self.assertTrue(enforcement["memory_monitor"])
        self.assertTrue(enforcement["memory_limit"])
        self.assertFalse(enforcement["gpu_compute_limit"])
        self.assertFalse(enforcement["gpu_memory_limit"])
        self.assertEqual(result["security_posture"], "kernel_enforced_landlock_seccomp")
        self.assertIsNotNone(result["resource_usage"]["memory_peak_mb"])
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
