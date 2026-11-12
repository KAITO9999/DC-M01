import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from src.core_runtime.providers import ProviderManifest
from src.core_runtime.supervisor import ProviderSupervisor


class FakeSession:
    def __init__(self):
        self.closed = False
        self.chat_count = 0

    def handle(self, request):
        if request["action"] == "status":
            return {"worker": {"running": False}, "provider_id": "fake", "chat_count": self.chat_count}
        if request["action"] == "chat":
            self.chat_count += 1
            return {"answer": request["prompt"].upper()}
        raise ValueError("unsupported")

    def close(self):
        self.closed = True


class ProviderSupervisorTests(unittest.TestCase):
    def test_supervisor_owns_socket_lifecycle_and_delegates_provider_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = FakeSession()
            manifest = ProviderManifest(
                id="fake",
                title="Fake provider",
                family="external",
                capabilities=("chat",),
                entrypoint="unused:factory",
            )
            supervisor = ProviderSupervisor(manifest, {}, root=root, factory=lambda **_: session)
            thread = threading.Thread(target=supervisor.run, daemon=True)
            thread.start()
            socket_path = root / "runtime" / "agent.sock"
            deadline = time.monotonic() + 5
            while not socket_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(socket_path.exists())

            def request(value):
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.connect(str(socket_path))
                    client.sendall((json.dumps(value) + "\n").encode())
                    return json.loads(client.makefile("r", encoding="utf-8").readline())

            status = request({"action": "status"})
            self.assertEqual(status["provider_id"], "fake")
            self.assertFalse(status["worker"]["running"])
            self.assertEqual(request({"action": "chat", "prompt": "hello"})["answer"], "HELLO")
            self.assertTrue(request({"action": "stop"})["stopping"])
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())
            self.assertTrue(session.closed)
            self.assertFalse(socket_path.exists())
            self.assertFalse((root / "runtime" / "agent.lock").exists())

    def test_runtime_entrypoint_no_longer_owns_provider_branches_or_reflection_worker(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "src" / "agent_runtime.py").read_text(encoding="utf-8")
        self.assertIn("ProviderSupervisor", source)
        self.assertNotIn("serve_external_provider", source)
        self.assertNotIn("SelfReflectionWorker", source)
        self.assertNotIn('provider_id == "smollm2-memory"', source)
        self.assertNotIn('provider_id != "tinychargru"', source)


if __name__ == "__main__":
    unittest.main()
