import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request, urlopen

from src.benchmark_dashboard import Handler


class DashboardHttpRouteTests(unittest.TestCase):
    def test_root_and_admin_serve_separate_pages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            main_page = root / "chat.html"
            admin_page = root / "admin.html"
            main_page.write_text("CHAT-PAGE", encoding="utf-8")
            admin_page.write_text("ADMIN-PAGE", encoding="utf-8")
            with patch("src.benchmark_dashboard.DASHBOARD", main_page), patch(
                "src.benchmark_dashboard.ADMIN_DASHBOARD", admin_page
            ):
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"
                    with urlopen(base + "/") as response:
                        self.assertEqual(response.read().decode(), "CHAT-PAGE")
                    with urlopen(base + "/admin") as response:
                        self.assertEqual(response.read().decode(), "ADMIN-PAGE")
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

    def test_sandbox_profile_get_and_post_are_loopback_api_routes(self):
        with TemporaryDirectory() as directory:
            with patch("src.benchmark_dashboard.ROOT", Path(directory)):
                server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    base = f"http://127.0.0.1:{server.server_port}"
                    with urlopen(base + "/api/sandbox-profile") as response:
                        initial = json.loads(response.read())
                    self.assertEqual(initial["profile"]["memory_mb"], 1024)
                    self.assertFalse(initial["enforcement"]["process_isolation"])
                    profile = dict(initial["profile"], cpu_cores=1, storage_mb=128)
                    request = Request(
                        base + "/api/sandbox-profile",
                        data=json.dumps({"profile": profile}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(request) as response:
                        saved = json.loads(response.read())
                    self.assertTrue(saved["ok"])
                    self.assertEqual(saved["result"]["profile"]["cpu_cores"], 1)
                    self.assertTrue((Path(directory) / "configs" / "sandbox_profile.json").is_file())
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join(timeout=2)

    def test_chat_endpoint_routes_json_to_chat_request(self):
        with patch("src.benchmark_dashboard.chat_request", return_value={"answer": "ok"}) as chat:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                body = json.dumps({"prompt": "hello", "attachments": []}).encode()
                request = Request(
                    f"http://127.0.0.1:{server.server_port}/api/chat",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request) as response:
                    data = json.loads(response.read())
                    self.assertEqual(data["answer"], "ok")
                chat.assert_called_once_with({"prompt": "hello", "attachments": []})
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
