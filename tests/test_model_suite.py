import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.ai.testing.model_suite import ModelTestSuite


class FakeRunner:
    def __init__(self, *args, **kwargs):
        self.model_sha256 = "a" * 64
        self.runtime_version = "llama.cpp test"
        self.closed = False

    def infer(self, prompt, max_new_tokens=8):
        return {"text": "19"}

    def save_state(self, name, slot_id=0, context_fingerprint=None, session_id=None):
        return {"raw_byte_count": 1024, "stored_byte_count": 512, "token_count": 4}

    def erase_slot(self, slot_id=0):
        return {"n_erased": 4}

    def restore_state(self, name, slot_id=0, context_fingerprint=None):
        return {"restore": {"n_restored": 4}, "context_verified": True}

    def delete_state(self, name):
        return {"deleted": ["roundtrip.bin", "roundtrip.bin.json"]}

    def close(self):
        self.closed = True


class ModelTestSuiteTests(unittest.TestCase):
    def test_state_roundtrip_is_separate_and_marks_scope_as_external_opaque_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch(
                "src.ai.external.llama_inference.model_inspect",
                return_value={"model_found": True, "runtime_found": True, "model_path": "/model.gguf"},
            ):
                suite = ModelTestSuite(tmp, runner_factory=FakeRunner)
                report = suite.opaque_slot_state()
            self.assertTrue(report["passed"])
            self.assertTrue(report["generation_smoke_passed"])
            self.assertTrue(report["state_roundtrip_passed"])
            self.assertFalse(report["output_content_verified"])
            self.assertEqual(report["suite"], "opaque-slot-state")
            self.assertIn("not hidden-layer capture", report["interpretation"])
            self.assertEqual(len(list((Path(tmp) / "logs" / "model_tests").glob("*.json"))), 1)

    def test_suite_registry_keeps_backend_and_state_tests_separate(self):
        ids = {row["id"] for row in ModelTestSuite.list_suites()}
        self.assertIn("backend-cpu", ids)
        self.assertIn("opaque-slot-state", ids)


if __name__ == "__main__":
    unittest.main()
