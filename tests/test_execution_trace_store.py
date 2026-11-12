from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.foundations.execution.trace_store import (
    TraceCorruptionError,
    VerifiedToolTraceStore,
)


def proposal(proposal_id: str = "trace-0001") -> dict:
    return {
        "schema_version": 1,
        "proposal_id": proposal_id,
        "action": "state.inspect",
        "arguments": {},
        "justification": "Inspect state before deciding",
        "evidence": ["request:inspect"],
    }


class VerifiedToolTraceStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "traces.jsonl"
        self.store = VerifiedToolTraceStore(self.path)

    def test_only_host_executed_verified_traces_become_training_samples(self):
        verified = self.store.record(
            request="Inspect the current runtime state",
            proposal=proposal(),
            host_decision={"status": "accepted", "executed": True, "result": {"status": "ok", "count": 24}},
            verification={"status": "PASS", "verifier": "unit-test", "evidence": ["result matched expected state"]},
            resource={"wall_ms": 1.25, "cpu_ms": 0.8, "memory_bytes": 1024},
        )
        self.store.record(
            request="Maybe inspect state",
            proposal=proposal("trace-0002"),
            host_decision={"status": "accepted", "executed": True, "result": {"status": "ok"}},
            verification={"status": "UNVERIFIED", "verifier": "none", "evidence": []},
        )
        self.store.record(
            request="Rejected request",
            proposal=proposal("trace-0003"),
            host_decision={"status": "rejected", "executed": False, "result": {"reason": "frozen"}},
            verification={"status": "UNVERIFIED", "verifier": "none", "evidence": []},
        )
        samples = list(self.store.iter_training_samples())
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["trace_id"], verified["trace_id"])
        self.assertEqual(samples[0]["prompt"], "Inspect the current runtime state")
        self.assertEqual(json.loads(samples[0]["completion"])["action"], "state.inspect")

    def test_pass_requires_an_accepted_executed_action_and_evidence(self):
        with self.assertRaisesRegex(ValueError, "executed"):
            self.store.record(
                request="Not run", proposal=proposal(),
                host_decision={"status": "rejected", "executed": False, "result": {"reason": "denied"}},
                verification={"status": "PASS", "verifier": "test", "evidence": ["not executed"]},
            )
        with self.assertRaisesRegex(ValueError, "evidence"):
            self.store.record(
                request="No evidence", proposal=proposal(),
                host_decision={"status": "accepted", "executed": True, "result": {"status": "ok"}},
                verification={"status": "PASS", "verifier": "test", "evidence": []},
            )

    def test_invalid_proposal_and_unbounded_resource_values_are_rejected(self):
        invalid = proposal()
        invalid["action"] = "shell.exec"
        with self.assertRaisesRegex(ValueError, "allow-list"):
            self.store.record(
                request="bad", proposal=invalid,
                host_decision={"status": "rejected", "executed": False, "result": {}},
                verification={"status": "UNVERIFIED", "verifier": "none", "evidence": []},
            )
        with self.assertRaisesRegex(ValueError, "resource"):
            self.store.record(
                request="bad resource", proposal=proposal(),
                host_decision={"status": "accepted", "executed": True, "result": {"status": "ok"}},
                verification={"status": "UNVERIFIED", "verifier": "none", "evidence": []},
                resource={"wall_ms": float("nan")},
            )

    def test_training_export_is_atomic_and_has_content_fingerprint(self):
        self.store.record(
            request="Inspect state", proposal=proposal(),
            host_decision={"status": "accepted", "executed": True, "result": {"status": "ok"}},
            verification={"status": "PASS", "verifier": "test", "evidence": ["verified"]},
        )
        output = Path(self.tmp.name) / "training.jsonl"
        summary = self.store.export_training_jsonl(output)
        rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(summary["sample_count"], 1)
        self.assertEqual(rows[0]["source"], "verified_tool_trace")
        self.assertEqual(summary["sha256"], hashlib.sha256("\n".join(output.read_text(encoding="utf-8").splitlines()).encode("utf-8")).hexdigest())
        self.assertEqual(list(Path(self.tmp.name).glob(".training.jsonl.*.tmp")), [])

    def test_resource_must_be_a_mapping(self):
        with self.assertRaisesRegex(TypeError, "resource"):
            self.store.record(
                request="invalid resource container", proposal=proposal(),
                host_decision={"status": "accepted", "executed": True, "result": {"status": "ok"}},
                verification={"status": "UNVERIFIED", "verifier": "none", "evidence": []},
                resource=[],
            )

    def test_corrupt_jsonl_is_reported_with_line_number(self):
        self.path.write_text("{bad json}\n", encoding="utf-8")
        with self.assertRaisesRegex(TraceCorruptionError, "line 1"):
            list(self.store.iter_records())


if __name__ == "__main__":
    unittest.main()
