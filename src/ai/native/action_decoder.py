"""Strict model-to-host action proposal decoding (proposal only; no execution)."""
from __future__ import annotations

import json
from typing import Any

from src.ai.native.model import UNK_ID
from src.foundations.execution.actions import SafeAgentActionGateway
from src.foundations.execution.trace_store import VerifiedToolTraceStore

PROTOCOL_SAMPLE = (
    '{"schema_version":1,"proposal_id":"x","action":"state.inspect",'
    '"arguments":{},"justification":"x","evidence":["x"]}'
)


class NativeActionDecoder:
    """Decode a model proposal only when the active tokenizer can represent JSON."""

    MAX_REQUEST_CHARS = 4096
    MAX_NEW_TOKENS = 1024

    def __init__(self, model: Any, tokenizer: Any, trace_store: VerifiedToolTraceStore) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.trace_store = trace_store
        self.missing_protocol_characters = self._unsupported_characters(PROTOCOL_SAMPLE)

    @property
    def protocol_supported(self) -> bool:
        return not self.missing_protocol_characters

    def _unsupported_characters(self, text: str) -> list[str]:
        encode = getattr(self.tokenizer, "encode", None)
        if not callable(encode):
            return sorted(set(text))
        unsupported = []
        for character in set(text):
            try:
                encoded = encode(character)
            except (TypeError, ValueError, KeyError):
                unsupported.append(character)
                continue
            if not isinstance(encoded, (list, tuple)) or UNK_ID in encoded:
                unsupported.append(character)
        return sorted(unsupported)

    def _build_prompt(self, request: str) -> str:
        return (
            "Return exactly one JSON object matching this schema. Do not use markdown. "
            "This is a proposal only; the host must separately approve it.\n"
            + json.dumps(SafeAgentActionGateway.proposal_schema(), ensure_ascii=False, separators=(",", ":"))
            + "\nAllowed actions:\n"
            + json.dumps(SafeAgentActionGateway.action_catalog(), ensure_ascii=False, separators=(",", ":"))
            + "\nUser request:\n"
            + request
        )

    def diagnose(self, request: str = "Inspect current state") -> dict[str, Any]:
        """Check protocol and full prompt token coverage without model inference or writes."""
        if not isinstance(request, str) or not request.strip() or len(request) > self.MAX_REQUEST_CHARS:
            raise ValueError("request must be non-empty text up to 4096 characters")
        if not self.protocol_supported:
            return {
                "status": "decoder_unavailable",
                "reason_code": "TOKENIZER_PROTOCOL_UNSUPPORTED",
                "protocol_supported": False,
                "prompt_supported": False,
                "missing_protocol_characters": self.missing_protocol_characters,
                "execution_performed": False,
            }
        missing_prompt_characters = self._unsupported_characters(self._build_prompt(request))
        if missing_prompt_characters:
            return {
                "status": "decoder_unavailable",
                "reason_code": "TOKENIZER_PROMPT_UNSUPPORTED",
                "protocol_supported": True,
                "prompt_supported": False,
                "missing_prompt_characters": missing_prompt_characters,
                "execution_performed": False,
            }
        return {
            "status": "ready",
            "protocol_supported": True,
            "prompt_supported": True,
            "missing_protocol_characters": [],
            "missing_prompt_characters": [],
            "execution_performed": False,
        }

    def propose(self, request: str, *, max_new_tokens: int = 256) -> dict[str, Any]:
        if not isinstance(request, str) or not request.strip() or len(request) > self.MAX_REQUEST_CHARS:
            raise ValueError("request must be non-empty text up to 4096 characters")
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or not 1 <= max_new_tokens <= self.MAX_NEW_TOKENS
        ):
            raise ValueError("max_new_tokens is outside the permitted range")
        diagnostic = self.diagnose(request)
        if diagnostic["status"] != "ready":
            return diagnostic

        raw = self.model.generate(self._build_prompt(request), self.tokenizer, max_new_tokens=max_new_tokens)
        if not isinstance(raw, str) or len(raw) > 16 * 1024:
            return {"status": "rejected", "reason_code": "MODEL_OUTPUT_INVALID", "execution_performed": False}
        try:
            proposal = SafeAgentActionGateway.validate_proposal(json.loads(raw))
        except (json.JSONDecodeError, TypeError, ValueError, KeyError):
            return {"status": "rejected", "reason_code": "PROPOSAL_SCHEMA_REJECTED", "execution_performed": False}

        trace = self.trace_store.record(
            request=request,
            proposal=proposal,
            host_decision={
                "status": "pending",
                "executed": False,
                "result": {"status": "awaiting_host_approval"},
            },
            verification={
                "status": "UNVERIFIED",
                "verifier": "host_approval_not_run",
                "evidence": [],
            },
        )
        return {
            "status": "pending_approval",
            "proposal": proposal,
            "trace_id": trace["trace_id"],
            "execution_performed": False,
        }


__all__ = ["NativeActionDecoder"]
