import base64
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from src import benchmark_dashboard


class TeacherHtmlImportHttpTests(unittest.TestCase):
    def test_local_dashboard_endpoint_imports_html_as_unapproved_candidates(self):
        html = """<meta name='dc-m-teacher-id' content='teacher-http'>
        <meta name='dc-m-model-version' content='model-http'>
        <meta name='dc-m-source' content='licensed:http-fixture'>
        <article data-dc-m-task-id='http-1' data-dc-m-prompt='2+2?' data-dc-m-answer='4'></article>"""
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(benchmark_dashboard, "ROOT", Path(directory)):
                server = ThreadingHTTPServer(("127.0.0.1", 0), benchmark_dashboard.Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    payload = json.dumps({
                        "filename": "source.html",
                        "content_base64": base64.b64encode(html.encode()).decode("ascii"),
                    }).encode()
                    request = Request(
                        f"http://127.0.0.1:{server.server_port}/api/teacher-import-html",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(request, timeout=5) as response:
                        result = json.loads(response.read())
                    self.assertTrue(result["ok"])
                    self.assertFalse(result["result"]["approved"])
                    self.assertEqual(result["result"]["imported"], 1)
                    self.assertEqual(result["result"]["training_enabled"], False)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
                    server.server_close()

    def test_endpoint_rejects_non_html_filename_and_oversized_encoded_body(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(benchmark_dashboard, "ROOT", Path(directory)):
                server = ThreadingHTTPServer(("127.0.0.1", 0), benchmark_dashboard.Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    cases = [
                        {"filename": "payload.txt", "content_base64": "eA=="},
                        {"filename": "payload.html", "content_base64": base64.b64encode(b"x" * (1024 * 1024 + 1)).decode()},
                    ]
                    for payload in cases:
                        request = Request(
                            f"http://127.0.0.1:{server.server_port}/api/teacher-import-html",
                            data=json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with self.assertRaises(HTTPError) as failure:
                            urlopen(request, timeout=5)
                        failure.exception.close()
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
                    server.server_close()


if __name__ == "__main__":
    unittest.main()
