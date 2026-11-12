import unittest
from pathlib import Path

from src.ai.native.provider import NativeProviderSession


class FakeRuntime:
    def __init__(self):
        self.turn_count = 0
        self.last_input_coverage = {}
        self.last_curiosity = {}

    def respond(self, prompt):
        return "unused"

    def close(self):
        return None


class FakeDecoder:
    protocol_supported = True

    def __init__(self):
        self.received = None

    def propose(self, request, *, max_new_tokens):
        self.received = (request, max_new_tokens)
        return {"status": "pending_approval", "execution_performed": False}


class NativeActionProviderTests(unittest.TestCase):
    def _session(self, *, decoder=None):
        return NativeProviderSession(
            FakeRuntime(), backend="CPU", route="DC_MEMORY", model_id="test",
            checkpoint_path=Path("checkpoint.pt"), action_decoder=decoder,
        )

    def test_propose_action_is_explicit_host_path_and_never_executes(self):
        decoder = FakeDecoder()
        session = self._session(decoder=decoder)
        result = session.handle({
            "action": "propose_action",
            "request": "Inspect current state",
            "max_new_tokens": 128,
        })
        self.assertEqual(result["status"], "pending_approval")
        self.assertFalse(result["execution_performed"])
        self.assertEqual(decoder.received, ("Inspect current state", 128))

    def test_proposal_route_rejects_extra_fields(self):
        session = self._session(decoder=FakeDecoder())
        with self.assertRaisesRegex(PermissionError, "unexpected fields"):
            session.handle({
                "action": "propose_action", "request": "Inspect",
                "shell": "not allowed",
            })

    def test_status_keeps_automatic_model_tool_selection_disconnected(self):
        status = self._session(decoder=FakeDecoder()).handle({"action": "status"})
        capabilities = status["host_tool_capabilities"]
        self.assertTrue(capabilities["action_proposal_decoder_available"])
        self.assertFalse(capabilities["action_execution_enabled"])
        self.assertFalse(capabilities["model_tool_selection_connected"])

    def test_unconfigured_decoder_fails_closed(self):
        result = self._session().handle({
            "action": "propose_action", "request": "Inspect current state",
        })
        self.assertEqual(result["status"], "decoder_unavailable")
        self.assertFalse(result["execution_performed"])


if __name__ == "__main__":
    unittest.main()
