import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from http.server import ThreadingHTTPServer

from src import benchmark_dashboard
from src.ai.native.teacher_data import TeacherDataset


class LearningDashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.previous_root = benchmark_dashboard.ROOT
        benchmark_dashboard.ROOT = self.root
        (self.root / "data").mkdir()
        self.dataset = TeacherDataset(self.root / "data" / "teacher_candidates.jsonl")
        self.row = self.dataset.ingest(
            prompt="private prompt text",
            answer="private answer text",
            teacher_id="teacher-a",
            model_version="v1",
            source="test-source",
            task_id="task-1",
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), benchmark_dashboard.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        benchmark_dashboard.ROOT = self.previous_root
        self.temp.cleanup()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))

    def test_preview_hides_full_prompt_and_answer_until_raw_is_enabled(self):
        preview = self._get("/api/teacher-candidates?raw=0")
        self.assertFalse(preview["raw"])
        item = preview["items"][0]
        self.assertNotIn("prompt", item)
        self.assertNotIn("answer", item)
        self.assertEqual(item["prompt_preview"], "private prompt text")
        raw = self._get("/api/teacher-candidates?raw=1")
        self.assertTrue(raw["raw"])
        self.assertEqual(raw["items"][0]["prompt"], "private prompt text")
        self.assertEqual(raw["items"][0]["answer"], "private answer text")

    def test_local_control_deletes_teacher_record(self):
        request = urllib.request.Request(
            self.base + "/api/control",
            data=json.dumps({"action": "teacher_candidate_delete", "artifact_id": self.row["id"]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.loads(response.read().decode("utf-8"))
        self.assertTrue(result["ok"])
        self.assertEqual(self.dataset.list(), [])
        audit = (self.root / "logs" / "teacher_deletions.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("private prompt text", audit)
        self.assertNotIn("private answer text", audit)


if __name__ == "__main__":
    unittest.main()
