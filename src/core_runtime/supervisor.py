"""Provider-neutral local service lifecycle and socket protocol."""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any

from src.core_runtime.providers import ProviderManifest, load_provider_factory


class ProviderSupervisor:
    """Own the service process; provider sessions only implement request handling."""

    MAX_REQUEST_BYTES = 1024 * 1024

    def __init__(
        self,
        provider: ProviderManifest,
        settings: dict[str, Any],
        *,
        root: str | Path,
        factory=None,
    ) -> None:
        self.provider = provider
        self.settings = dict(settings)
        self.root = Path(root).resolve()
        self.factory = factory
        self.state_dir = self.root / "runtime"
        self.socket_path = self.state_dir / "agent.sock"
        self.lock_path = self.state_dir / "agent.lock"
        self.service_path = self.state_dir / "service.json"
        self.status_path = self.state_dir / "status.json"
        self.stop_event = threading.Event()

    def _claim_process_lock(self) -> None:
        if self.lock_path.exists():
            try:
                pid = int(self.lock_path.read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                pid = None
            if pid is not None:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass
                except PermissionError as exc:
                    raise RuntimeError("existing runtime PID cannot be verified") from exc
                else:
                    raise RuntimeError(f"DC-M service is already active (pid={pid})")
            self.lock_path.unlink(missing_ok=True)
        self.lock_path.write_text(str(os.getpid()), encoding="ascii")

    @staticmethod
    def _json_response(connection: socket.socket, response: dict[str, Any]) -> None:
        payload = json.dumps(response, ensure_ascii=False, allow_nan=False) + "\n"
        connection.sendall(payload.encode("utf-8"))

    def _dispatch(self, session, request: dict[str, Any], ready: dict[str, Any]) -> dict[str, Any]:
        action = request.get("action")
        if action == "status":
            state = session.handle({"action": "status"}) if hasattr(session, "handle") else {}
            if not isinstance(state, dict):
                raise TypeError("provider status must return a JSON object")
            return {**ready, **state}
        if action == "stop":
            self.stop_event.set()
            return {"stopping": True, "provider_id": self.provider.id}
        if not isinstance(action, str):
            raise TypeError("request action must be a string")
        if not hasattr(session, "handle"):
            raise TypeError("provider session must implement handle(request)")
        response = session.handle(request)
        if not isinstance(response, dict):
            raise TypeError("provider response must be a JSON object")
        return response

    def run(self) -> None:
        if not self.provider.entrypoint:
            raise RuntimeError(f"provider has no entrypoint: {self.provider.id}")
        factory = self.factory or load_provider_factory(self.provider, self.root)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._claim_process_lock()
        server = None
        session = None
        try:
            self.socket_path.unlink(missing_ok=True)
            session = factory(settings=self.settings, root=self.root)
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(self.socket_path))
            self.socket_path.chmod(0o600)
            server.listen(8)
            server.settimeout(0.5)
            ready = {
                "state": "running",
                "pid": os.getpid(),
                "socket": str(self.socket_path),
                "provider_id": self.provider.id,
                "provider_title": self.provider.title,
                "started_at": time.time(),
            }
            self.service_path.write_text(
                json.dumps(ready, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            self._write_status(ready, session)
            print(f"DC-M service ready / provider={self.provider.id}", flush=True)
            while not self.stop_event.is_set():
                try:
                    connection, _ = server.accept()
                except TimeoutError:
                    continue
                with connection:
                    try:
                        stream = connection.makefile("rb")
                        line = stream.readline(self.MAX_REQUEST_BYTES + 1)
                        if not line or len(line) > self.MAX_REQUEST_BYTES or not line.endswith(b"\n"):
                            raise ValueError("request must be a newline-terminated JSON object within 1 MiB")
                        request = json.loads(line.decode("utf-8"))
                        if not isinstance(request, dict):
                            raise TypeError("request must be a JSON object")
                        response = self._dispatch(session, request, ready)
                        self._write_status(ready, session)
                        self._json_response(connection, response)
                    except Exception as exc:  # noqa: BLE001 - serialize bounded provider failures.
                        self._json_response(connection, {"error": f"{type(exc).__name__}: {str(exc)[:1800]}"})
        finally:
            self.stop_event.set()
            if server is not None:
                server.close()
            if session is not None and callable(getattr(session, "close", None)):
                session.close()
            for path in (self.socket_path, self.lock_path, self.service_path):
                path.unlink(missing_ok=True)

    def _write_status(self, ready: dict[str, Any], session) -> None:
        state = session.handle({"action": "status"}) if hasattr(session, "handle") else {}
        if not isinstance(state, dict):
            state = {"status_error": "provider status was not an object"}
        self.status_path.write_text(
            json.dumps({**ready, **state}, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
