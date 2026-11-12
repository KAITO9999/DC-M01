import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen

from src.benchmark_dashboard import Handler


class TrialStreamApiTests(unittest.TestCase):
    def test_trial_stream_merges_legacy_and_inference_events(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "legacy.jsonl"
            model = root / "model.jsonl"
            legacy.write_text(
                json.dumps({"timestamp": "2026-11-04T08:00:00Z", "event": "case_result", "inference_ms": 12.5}) + "\n",
                encoding="utf-8",
            )
            model.write_text(
                json.dumps({"timestamp": "2026-11-04T08:01:00Z", "event": "model_inference", "latency_ms": 80.0}) + "\n",
                encoding="utf-8",
            )
            with patch("src.benchmark_dashboard.EVENTS", legacy), patch(
                "src.benchmark_dashboard.MODEL_EVENTS", model
            ):
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/api/trial-stream?limit=10"
                    with urlopen(url, timeout=5) as response:
                        result = json.loads(response.read().decode("utf-8"))
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=5)
            self.assertEqual(result["total"], 2)
            self.assertEqual({row["stream_source"] for row in result["events"]}, {"legacy_trial", "model_inference"})
            self.assertEqual([row["latency_ms"] if "latency_ms" in row else row["inference_ms"] for row in result["events"]], [12.5, 80.0])


if __name__ == "__main__":
    unittest.main()
