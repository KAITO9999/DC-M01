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

    def __init__(self, diagnostic=None):
        self.received = None
        self.diagnostic = diagnostic or {"status": "ready", "execution_performed": False}

    def diagnose(self):
        self.received = "diagnose"
        return self.diagnostic

    def propose(self, request, *, max_new_tokens):
        self.received = (request, max_new_tokens)
        return {"status": "pending_approval", "execution_performed": False}


class NativeActionProviderTests(unittest.TestCase):
    def _session(self, *, decoder=None):
        return NativeProviderSession(
            FakeRuntime(), backend="CPU", route="DC_MEMORY", model_id="test",
            checkpoint_path=Path("checkpoint.pt"), action_decoder=decoder,
        )

    def test_action_protocol_status_is_read_only_and_reports_decoder_readiness(self):
        decoder = FakeDecoder()
        result = self._session(decoder=decoder).handle({"action": "action_protocol_status"})
        self.assertEqual(result["status"], "ready")
        self.assertFalse(result["execution_performed"])
        self.assertEqual(decoder.received, "diagnose")

    def test_action_protocol_status_rejects_unexpected_fields(self):
        session = self._session(decoder=FakeDecoder())
        with self.assertRaisesRegex(PermissionError, "unexpected fields"):
            session.handle({"action": "action_protocol_status", "request": "mutate"})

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
        self.assertEqual(status["action_protocol_status"]["status"], "ready")
        self.assertFalse(status["action_protocol_status"]["execution_performed"])
        self.assertFalse(capabilities["action_execution_enabled"])
        self.assertFalse(capabilities["model_tool_selection_connected"])

    def test_status_does_not_call_decoder_available_when_full_prompt_is_unsupported(self):
        decoder = FakeDecoder({
            "status": "decoder_unavailable",
            "reason_code": "TOKENIZER_PROMPT_UNSUPPORTED",
            "protocol_supported": True,
            "prompt_supported": False,
            "execution_performed": False,
        })
        status = self._session(decoder=decoder).handle({"action": "status"})
        self.assertFalse(status["host_tool_capabilities"]["action_proposal_decoder_available"])
        self.assertEqual(
            status["action_protocol_status"]["reason_code"],
            "TOKENIZER_PROMPT_UNSUPPORTED",
        )

    def test_unconfigured_decoder_fails_closed(self):
        result = self._session().handle({
            "action": "propose_action", "request": "Inspect current state",
        })
        self.assertEqual(result["status"], "decoder_unavailable")
        self.assertFalse(result["execution_performed"])


if __name__ == "__main__":
    unittest.main()
