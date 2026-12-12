from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.ai.external.provider import ExternalProviderSession
from src.foundations.execution.tool_gateway import (
    CommandToolRunner,
    FileToolSandbox,
    RemoteToolAdapter,
    ToolAuthorizationError,
)
from src.foundations.runtime.feature_freeze import FeatureFreezeController


class _AllowPolicy:
    """Test double for adapters whose independent allowlist is under test."""

    def require_enabled(self, feature):
        return None

    def is_frozen(self, feature):
        return False


class _Runner:
    pass


class _Runtime:
    pass


class ExternalProviderToolsTests(unittest.TestCase):
    def test_provider_file_tool_api_create_read_edit_and_delete(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "feature-freeze.json")
            policy.set_frozen("agent.autonomous_tools", False, reason="explicit unit-test capability grant")
            policy.set_frozen("tools.files.read", False, reason="explicit unit-test capability grant")
            policy.set_frozen("tools.files.write", False, reason="explicit unit-test capability grant")
            policy.set_frozen("tools.files.delete", False, reason="explicit unit-test capability grant")
            session = ExternalProviderSession(
                _Runner(), _Runtime(), "test",
                file_tools=FileToolSandbox(Path(temp) / "workspace", freeze_policy=policy),
                freeze_policy=policy,
            )
            created = session.handle_host({"action": "file_create", "path": "notes.txt", "content": "alpha"})
            read = session.handle_host({"action": "file_read", "path": "notes.txt"})
            edited = session.handle_host({"action": "file_edit", "path": "notes.txt",
                                     "expected_sha256": read["sha256"],
                                     "old_text": "alpha", "new_text": "beta"})
            listing = session.handle_host({"action": "file_list"})
            self.assertEqual(created["status"], "created")
            self.assertEqual(read["content"], "alpha")
            self.assertEqual(edited["content"], "beta")
            self.assertEqual(listing["files"], ["notes.txt"])
            with self.assertRaises(ToolAuthorizationError):
                session.handle_host({"action": "file_delete", "path": "notes.txt"})
            session.handle_host({"action": "file_delete", "path": "notes.txt", "confirmed": True})

    def test_tool_status_distinguishes_in_process_allowlist_from_external_dispatch(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "feature-freeze.json")
            runtime = _Runtime()
            runtime.tool_calls_enabled = True
            runtime.max_tool_calls = 3
            session = ExternalProviderSession(_Runner(), runtime, "test", freeze_policy=policy)
            status = session.handle({"action": "tool_status"})
            self.assertFalse(status["external_autonomous_tool_dispatch_enabled"])
            self.assertFalse(status["autonomous_model_invocation"])
            self.assertTrue(status["in_process_tool_loop_configured"])
            self.assertTrue(status["in_process_tool_loop_enabled"])
            self.assertEqual(status["in_process_tool_call_limit"], 3)
            self.assertEqual(status["in_process_tool_loop_scope"], "DCM01MemoryRuntime allowlist only")
            runtime.max_tool_calls = 0
            status = session.handle({"action": "tool_status"})
            self.assertTrue(status["in_process_tool_loop_configured"])
            self.assertFalse(status["in_process_tool_loop_enabled"])

    def test_autonomous_dispatch_freeze_blocks_even_read_only_provider_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "feature-freeze.json")
            policy.set_frozen("tools.files.read", False, reason="read-only remains individually enabled")
            session = ExternalProviderSession(
                _Runner(), _Runtime(), "test",
                file_tools=FileToolSandbox(Path(temp) / "workspace", freeze_policy=policy),
                freeze_policy=policy,
            )
            with self.assertRaisesRegex(ToolAuthorizationError, "agent.autonomous_tools"):
                session.handle({"action": "file_read", "path": "missing.txt"})

    def test_provider_file_tools_are_exposed_but_mutation_remains_frozen_by_default(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "feature-freeze.json")
            session = ExternalProviderSession(
                _Runner(), _Runtime(), "test",
                file_tools=FileToolSandbox(Path(temp) / "workspace", freeze_policy=policy),
                freeze_policy=policy,
            )
            with self.assertRaises(ToolAuthorizationError):
                session.handle_host({"action": "file_create", "path": "blocked.txt", "content": "x"})
            self.assertFalse((Path(temp) / "workspace" / "blocked.txt").exists())

    def test_host_file_access_does_not_enable_model_autonomous_tools(self):
        with tempfile.TemporaryDirectory() as temp:
            policy = _AllowPolicy()
            sandbox = FileToolSandbox(Path(temp) / "workspace", freeze_policy=policy)
            sandbox.create_file("readme.txt", "host only")
            session = ExternalProviderSession(_Runner(), _Runtime(), "test", file_tools=sandbox)
            with self.assertRaises(ToolAuthorizationError):
                session.handle({"action": "file_read", "path": "readme.txt"})
            self.assertEqual(
                session.handle_host({"action": "file_read", "path": "readme.txt"})["content"],
                "host only",
            )
            state = session.handle({"action": "tool_status"})
            self.assertFalse(state["autonomous_model_invocation"])
            self.assertTrue(state["host_file_read_available"])
            self.assertFalse(state["model_file_read_available"])

    def test_commands_are_off_by_default_even_when_provider_exposes_generic_route(self):
        session = ExternalProviderSession(
            _Runner(), _Runtime(), "test",
            command_tools=CommandToolRunner(freeze_policy=_AllowPolicy()),
        )
        with self.assertRaises(ToolAuthorizationError):
            session.handle_host({"action": "command_run", "name": "python", "argv": ["--version"]})
        state = session.handle({"action": "tool_status"})
        self.assertFalse(state["command_tools"])
        self.assertFalse(state["command_tools_enabled"])
        self.assertFalse(state["file_write_enabled"])
        self.assertFalse(state["remote_tools_enabled"])
        self.assertFalse(state["autonomous_model_invocation"])

    def test_model_cannot_manage_opaque_session_state_and_host_requires_explicit_grant(self):
        class StatefulRunner:
            def __init__(self):
                self.calls = []

            def save_state(self, name, slot_id=0, context_fingerprint=None, session_id=None):
                self.calls.append(("save", name, slot_id))
                return {"name": name, "slot_id": slot_id}

            def find_state(self, *, context_fingerprint, slot_id=0, session_id=None):
                self.calls.append(("find", context_fingerprint, slot_id, session_id))
                return {"snapshot_uuid": "snapshot-id"}

        with tempfile.TemporaryDirectory() as directory:
            policy = FeatureFreezeController(Path(directory) / "freeze.json")
            runner = StatefulRunner()
            session = ExternalProviderSession(_Runner(), _Runtime(), "test", freeze_policy=policy)
            session.runner = runner
            with self.assertRaises(ToolAuthorizationError):
                session.handle({"action": "state_save", "name": "model-state"})
            with self.assertRaises(ToolAuthorizationError):
                session.handle_host({"action": "state_save", "name": "model-state"})
            self.assertEqual(runner.calls, [])
            policy.set_frozen("model.session_state.manage", False, reason="host-approved state checkpoint")
            result = session.handle_host({"action": "state_save", "name": "model-state", "slot_id": 2})
            self.assertEqual(result["snapshot"]["slot_id"], 2)
            self.assertEqual(runner.calls, [("save", "model-state", 2)])
            found = session.handle_host({
                "action": "state_find", "context_fingerprint": "a" * 64,
                "slot_id": 2, "session_id": "session-a",
            })
            self.assertEqual(found["snapshot"]["snapshot_uuid"], "snapshot-id")
            self.assertEqual(runner.calls[-1], ("find", "a" * 64, 2, "session-a"))
            with self.assertRaises(ToolAuthorizationError):
                session.handle({"action": "state_save", "name": "model-state"})

    def test_remote_tool_api_requires_connected_adapter_and_proof_is_injected(self):
        session = ExternalProviderSession(_Runner(), _Runtime(), "test")
        with self.assertRaises(ToolAuthorizationError):
            session.handle({"action": "remote_call", "capability": "files.read",
                            "arguments": {"path": "x"}, "request_id": "r1"})
        calls = []
        with tempfile.TemporaryDirectory() as temp:
            policy = FeatureFreezeController(Path(temp) / "feature-freeze.json")
            policy.set_frozen("agent.autonomous_tools", False, reason="explicit unit-test capability grant")
            policy.set_frozen("tools.remote.mcp", False, reason="explicit unit-test capability grant")
            adapter = RemoteToolAdapter(
                peer_id="hyai", authenticated=True, granted_capabilities={"files.read"},
                transport=lambda request: calls.append(request) or {"status": "ok"},
                freeze_policy=policy,
            )
            session.freeze_policy = policy
            session.remote_tools = adapter
            result = session.handle_host({"action": "remote_call", "capability": "files.read",
                                          "arguments": {"path": "x"}, "request_id": "r2"})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(calls[0]["peer_id"], "hyai")


if __name__ == "__main__":
    unittest.main()
