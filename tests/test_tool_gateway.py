from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from src.foundations.runtime.feature_freeze import FeatureFreezeController
from src.foundations.execution.tool_gateway import (
    CommandToolRunner, FileToolSandbox, RemoteToolAdapter,
    ToolAuthorizationError,
)


class _AllowPolicy:
    def require_enabled(self, feature):
        return None

    def is_frozen(self, feature):
        return False


class FileToolSandboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "work"
        self.root.mkdir()
        self.policy = FeatureFreezeController(Path(self.temp.name) / "freeze.json")
        self.policy.set_frozen("tools.files.write", False, reason="isolated unit test")
        self.policy.set_frozen("tools.files.delete", False, reason="isolated unit test")
        self.tools = FileToolSandbox(self.root, freeze_policy=self.policy)

    def tearDown(self):
        self.temp.cleanup()

    def test_create_read_edit_and_delete_file(self):
        created = self.tools.create_file("notes/task.txt", "alpha")
        self.assertEqual(created["status"], "created")
        read = self.tools.read_file("notes/task.txt")
        digest = hashlib.sha256(b"alpha").hexdigest()
        self.assertEqual(read["content"], "alpha")
        self.assertEqual(read["sha256"], digest)
        edited = self.tools.edit_file("notes/task.txt", expected_sha256=digest,
                                      old_text="alpha", new_text="beta")
        self.assertEqual(edited["content"], "beta")
        deleted = self.tools.delete_file("notes/task.txt", confirmed=True)
        self.assertEqual(deleted["status"], "deleted")

    def test_file_writes_are_frozen_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "work"
            tools = FileToolSandbox(root, freeze_policy=FeatureFreezeController(Path(directory) / "policy.json"))
            with self.assertRaises(ToolAuthorizationError):
                tools.create_file("blocked.txt", "no write")
            self.assertFalse((root / "blocked.txt").exists())

    def test_create_never_overwrites_existing_file(self):
        self.tools.create_file("important.txt", "original")
        with self.assertRaises(FileExistsError):
            self.tools.create_file("important.txt", "replacement")
        self.assertEqual(self.tools.read_file("important.txt")["content"], "original")

    def test_rejects_traversal_absolute_paths_and_symlink_escape(self):
        with self.assertRaises(PermissionError):
            self.tools.read_file("../outside.txt")
        with self.assertRaises(PermissionError):
            self.tools.read_file(str(self.root / "notes.txt"))
        outside = Path(self.temp.name) / "outside.txt"
        outside.write_text("secret", encoding="utf-8")
        (self.root / "link.txt").symlink_to(outside)
        with self.assertRaises(PermissionError):
            self.tools.read_file("link.txt")

    def test_edit_requires_matching_digest_and_delete_requires_confirmation(self):
        self.tools.create_file("state.json", "{}")
        with self.assertRaises(RuntimeError):
            self.tools.edit_file("state.json", expected_sha256="0" * 64,
                                 old_text="{}", new_text="{}")
        with self.assertRaises(PermissionError):
            self.tools.delete_file("state.json")
        self.assertTrue((self.root / "state.json").exists())

    def test_listing_is_relative_and_bounded(self):
        self.tools.create_file("a.txt", "a")
        self.tools.create_file("folder/b.txt", "b")
        result = self.tools.list_files()
        self.assertEqual(result["files"], ["a.txt", "folder/b.txt"])


class CommandToolRunnerTests(unittest.TestCase):
    def test_allowlisted_command_is_still_blocked_by_default_freeze(self):
        with tempfile.TemporaryDirectory() as temp:
            runner = CommandToolRunner(allowed_commands={"echo": ("echo",)},
                                       freeze_policy=FeatureFreezeController(Path(temp) / "freeze.json"))
            with self.assertRaises(ToolAuthorizationError):
                runner.run("echo", ["should-not-run"], cwd=temp, timeout_seconds=2)

    def test_commands_are_disabled_without_host_allowlist(self):
        runner = CommandToolRunner(freeze_policy=_AllowPolicy())
        with self.assertRaises(ToolAuthorizationError):
            runner.run("python", ["-m", "compileall", "-q", "src"])

    def test_shell_interpreters_and_shell_mode_are_rejected(self):
        runner = CommandToolRunner(
            allowed_commands={"python": ("python", "-m", "compileall")},
            freeze_policy=_AllowPolicy(),
        )
        with self.assertRaises(ToolAuthorizationError):
            runner.run("sh", ["-c", "echo unsafe"])
        with self.assertRaises(ToolAuthorizationError):
            runner.run("python", ["-c", "open('/tmp/x','w').write('bad')"])

    def test_allowlisted_command_uses_argv_and_bounded_output(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "freeze.json")
            policy.set_frozen("tools.command.execute", False, reason="isolated unit test")
            runner = CommandToolRunner(allowed_commands={"echo": ("echo",)}, freeze_policy=policy)
            result = runner.run("echo", ["safe"], cwd=temp, timeout_seconds=2)
        self.assertEqual(result["stdout"].strip(), "safe")
        self.assertEqual(result["shell"], False)


class RemoteToolAdapterTests(unittest.TestCase):
    def test_remote_transport_is_frozen_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            sent = []
            adapter = RemoteToolAdapter(
                peer_id="hyai-local", authenticated=True,
                granted_capabilities={"files.read"},
                transport=lambda request: sent.append(request),
                freeze_policy=FeatureFreezeController(Path(directory) / "freeze.json"),
            )
            with self.assertRaises(ToolAuthorizationError):
                adapter.call("files.read", {"path": "notes.txt"}, request_id="blocked")
            self.assertEqual(sent, [])

    def test_remote_requires_verified_identity_and_granted_capability(self):
        adapter = RemoteToolAdapter(
            peer_id="hyai-local", authenticated=False,
            granted_capabilities={"files.read"}, transport=lambda request: {"ok": True},
        )
        with self.assertRaises(ToolAuthorizationError):
            adapter.call("files.read", {"path": "x"}, request_id="r1")

    def test_remote_rejects_ungranted_capability_and_replay(self):
        sent = []
        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            policy.set_frozen("tools.remote.mcp", False, reason="isolated unit test")
            adapter = RemoteToolAdapter(
                peer_id="hyai-local", authenticated=True,
                granted_capabilities={"files.read"},
                transport=lambda request: sent.append(request) or {"ok": True},
                freeze_policy=policy,
            )
            with self.assertRaises(ToolAuthorizationError):
                adapter.call("shell.execute", {}, request_id="r1")
            result = adapter.call("files.read", {"path": "notes.txt"}, request_id="r2")
            self.assertEqual(result["ok"], True)
            with self.assertRaises(ToolAuthorizationError):
                adapter.call("files.read", {"path": "notes.txt"}, request_id="r2")
            self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main()
