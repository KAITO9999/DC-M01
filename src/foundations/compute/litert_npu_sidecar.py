"""Bounded Termux client for the Android LiteRT NPU and thermal sidecar."""
from __future__ import annotations

import json
import math
import socket
import struct
from collections.abc import Sequence
from pathlib import Path

MAGIC = 0x44434E31
VERSION = 1
OP_PROBE = 1
OP_RUN = 2
OP_THERMAL = 3
SOCKET_NAME = "\x00dcm01-litert-npu-v1"
MAX_MODEL_BYTES = 8 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 1_048_576
MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8
_REQUEST_HEADER = struct.Struct(">IHHI")
_RESPONSE_HEADER = struct.Struct(">IhhI")


class LiteRTNpuSidecarError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _recv_exact(stream: socket.socket, size: int) -> bytes:
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_FRAME_BYTES:
        raise ValueError("NPU frame size is outside the supported bound")
    chunks = bytearray()
    while len(chunks) < size:
        block = stream.recv(size - len(chunks))
        if not block:
            raise ConnectionError("LiteRT NPU sidecar closed the connection mid-frame")
        chunks.extend(block)
    return bytes(chunks)


class LiteRTNpuSidecarClient:
    """Submit bounded TFLite models and read Android thermal headroom via local IPC."""

    def __init__(self, *, timeout: float = 30.0, socket_factory=socket.socket):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0.1 <= timeout <= 120:
            raise ValueError("timeout must be between 0.1 and 120 seconds")
        if not callable(socket_factory):
            raise TypeError("socket_factory must be callable")
        self.timeout = float(timeout)
        self._socket_factory = socket_factory

    def _request(self, operation: int, payload: bytes = b"") -> bytes:
        if operation not in {OP_PROBE, OP_RUN, OP_THERMAL}:
            raise ValueError("unsupported LiteRT NPU sidecar operation")
        if not isinstance(payload, bytes) or len(payload) > MAX_FRAME_BYTES:
            raise ValueError("NPU request payload exceeds the frame limit")
        with self._socket_factory(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.timeout)
            stream.connect(SOCKET_NAME)
            stream.sendall(_REQUEST_HEADER.pack(MAGIC, VERSION, operation, len(payload)))
            if payload:
                stream.sendall(payload)
            header = _recv_exact(stream, _RESPONSE_HEADER.size)
            magic, version, status, response_size = _RESPONSE_HEADER.unpack(header)
            if magic != MAGIC or version != VERSION:
                raise ConnectionError("LiteRT NPU response header is invalid")
            if response_size > MAX_FRAME_BYTES:
                raise ConnectionError("LiteRT NPU response exceeds the frame limit")
            response = _recv_exact(stream, response_size)
            if status != 0:
                message = response.decode("utf-8", errors="replace")[:512]
                raise LiteRTNpuSidecarError(status, message or "LiteRT NPU request failed")
            return response

    def _json_request(self, operation: int, label: str) -> dict[str, object]:
        payload = self._request(operation)
        try:
            result = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConnectionError(f"LiteRT {label} response is not valid JSON") from exc
        if not isinstance(result, dict):
            raise ConnectionError(f"LiteRT {label} response has an invalid schema")
        return result

    def probe(self) -> dict[str, object]:
        result = self._json_request(OP_PROBE, "NPU probe")
        if result.get("backend") != "LiteRT":
            raise ConnectionError("LiteRT NPU probe response has an invalid backend")
        return result

    def thermal_snapshot(self) -> dict[str, object]:
        result = self._json_request(OP_THERMAL, "thermal snapshot")
        if result.get("source") != "Android PowerManager Thermal API":
            raise ConnectionError("Android thermal response has an invalid source")
        return result

    def infer(
        self,
        model: str | Path | bytes,
        input_values: Sequence[float],
    ) -> list[float]:
        if isinstance(model, bytes):
            model_bytes = model
        else:
            model_bytes = Path(model).expanduser().read_bytes()
        if not 1 <= len(model_bytes) <= MAX_MODEL_BYTES:
            raise ValueError("TFLite model must be within the 8 MiB sidecar limit")
        if not isinstance(input_values, Sequence) or isinstance(input_values, (str, bytes)):
            raise TypeError("NPU input must be a finite float32 sequence")
        if not 1 <= len(input_values) <= MAX_TENSOR_ELEMENTS:
            raise ValueError("NPU input tensor is outside the supported bound")
        values = [float(value) for value in input_values]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("NPU input tensor must contain only finite values")
        payload = struct.pack(">II", len(model_bytes), len(values))
        payload += model_bytes + struct.pack(f">{len(values)}f", *values)
        response = self._request(OP_RUN, payload)
        if not response or len(response) % 4:
            raise ConnectionError("LiteRT NPU output tensor has an invalid byte length")
        result = list(struct.unpack(f">{len(response) // 4}f", response))
        if any(not math.isfinite(value) for value in result):
            raise ConnectionError("LiteRT NPU output contains non-finite values")
        return result


__all__ = [
    "MAX_FRAME_BYTES",
    "MAX_MODEL_BYTES",
    "MAX_TENSOR_ELEMENTS",
    "LiteRTNpuSidecarClient",
    "LiteRTNpuSidecarError",
]
