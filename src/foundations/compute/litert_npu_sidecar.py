"""Bounded Termux client for Android LiteRT NPU, GPU, CPU, and thermal sidecar."""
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
OP_RUN_GPU = 4
OP_RUN_CPU = 5
OP_RUN_NPU_PROFILE = 6
SOCKET_NAME = "\x00dcm01-litert-npu-v1"
MAX_MODEL_BYTES = 8 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 1_048_576
MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8
_REQUEST_HEADER = struct.Struct(">IHHI")
_RESPONSE_HEADER = struct.Struct(">IhhI")
_ACCELERATOR_OPERATIONS = {
    "NPU": OP_RUN,
    "GPU": OP_RUN_GPU,
    "CPU": OP_RUN_CPU,
}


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
            raise ConnectionError("LiteRT sidecar closed the connection mid-frame")
        chunks.extend(block)
    return bytes(chunks)


class LiteRTNpuSidecarClient:
    """Submit bounded TFLite models and read accelerator/thermal status via local IPC.

    Accelerator selection is explicit. A failed NPU request is never silently
    retried on the GPU or CPU. Optional Qualcomm OPTRACE profiling is NPU-only.
    """

    def __init__(self, *, timeout: float = 30.0, socket_factory=socket.socket):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0.1 <= timeout <= 120:
            raise ValueError("timeout must be between 0.1 and 120 seconds")
        if not callable(socket_factory):
            raise TypeError("socket_factory must be callable")
        self.timeout = float(timeout)
        self._socket_factory = socket_factory

    def _request(self, operation: int, payload: bytes = b"") -> bytes:
        if operation not in {
            OP_PROBE, OP_RUN, OP_THERMAL, OP_RUN_GPU, OP_RUN_CPU, OP_RUN_NPU_PROFILE
        }:
            raise ValueError("unsupported LiteRT sidecar operation")
        if not isinstance(payload, bytes) or len(payload) > MAX_FRAME_BYTES:
            raise ValueError("accelerator request payload exceeds the frame limit")
        with self._socket_factory(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.timeout)
            stream.connect(SOCKET_NAME)
            stream.sendall(_REQUEST_HEADER.pack(MAGIC, VERSION, operation, len(payload)))
            if payload:
                stream.sendall(payload)
            header = _recv_exact(stream, _RESPONSE_HEADER.size)
            magic, version, status, response_size = _RESPONSE_HEADER.unpack(header)
            if magic != MAGIC or version != VERSION:
                raise ConnectionError("LiteRT sidecar response header is invalid")
            if response_size > MAX_FRAME_BYTES:
                raise ConnectionError("LiteRT sidecar response exceeds the frame limit")
            response = _recv_exact(stream, response_size)
            if status != 0:
                message = response.decode("utf-8", errors="replace")[:512]
                raise LiteRTNpuSidecarError(status, message or "LiteRT sidecar request failed")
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
        result = self._json_request(OP_PROBE, "accelerator probe")
        if result.get("backend") != "LiteRT":
            raise ConnectionError("LiteRT accelerator probe response has an invalid backend")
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
        *,
        accelerator: str = "NPU",
        profile: bool = False,
    ) -> list[float]:
        selected = accelerator.strip().upper() if isinstance(accelerator, str) else ""
        operation = _ACCELERATOR_OPERATIONS.get(selected)
        if operation is None:
            raise ValueError("accelerator must be NPU, GPU, or CPU")
        if not isinstance(profile, bool):
            raise TypeError("profile must be a boolean")
        if profile and selected != "NPU":
            raise ValueError("OPTRACE profiling is supported only for NPU requests")
        if profile:
            operation = OP_RUN_NPU_PROFILE

        if isinstance(model, bytes):
            model_bytes = model
        else:
            model_bytes = Path(model).expanduser().read_bytes()
        if not 1 <= len(model_bytes) <= MAX_MODEL_BYTES:
            raise ValueError("TFLite model must be within the 8 MiB sidecar limit")
        if not isinstance(input_values, Sequence) or isinstance(input_values, (str, bytes)):
            raise TypeError("accelerator input must be a finite float32 sequence")
        if not 1 <= len(input_values) <= MAX_TENSOR_ELEMENTS:
            raise ValueError("accelerator input tensor is outside the supported bound")
        values = [float(value) for value in input_values]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("accelerator input tensor must contain only finite values")
        payload = struct.pack(">II", len(model_bytes), len(values))
        payload += model_bytes + struct.pack(f">{len(values)}f", *values)
        response = self._request(operation, payload)
        if not response or len(response) % 4:
            raise ConnectionError("LiteRT output tensor has an invalid byte length")
        result = list(struct.unpack(f">{len(response) // 4}f", response))
        if any(not math.isfinite(value) for value in result):
            raise ConnectionError("LiteRT output contains non-finite values")
        return result


__all__ = [
    "MAX_FRAME_BYTES",
    "MAX_MODEL_BYTES",
    "MAX_TENSOR_ELEMENTS",
    "OP_PROBE",
    "OP_RUN",
    "OP_RUN_CPU",
    "OP_RUN_GPU",
    "OP_RUN_NPU_PROFILE",
    "OP_THERMAL",
    "LiteRTNpuSidecarClient",
    "LiteRTNpuSidecarError",
]
