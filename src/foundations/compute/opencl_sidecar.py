"""Bounded client for the Android OpenCL sidecar's UID-gated local socket."""
from __future__ import annotations

import math
import socket
import struct
from collections.abc import Sequence

MAGIC = 0x314D4344
VERSION = 1
OP_PROBE = 1
OP_VECTOR_ADD = 2
OP_MATMUL = 3
SOCKET_NAME = "\x00dcm01-opencl-sidecar-v1"
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_VECTOR_ELEMENTS = 65536
MAX_MATRIX_DIMENSION = 256
_REQUEST_HEADER = struct.Struct("<IHHI")
_RESPONSE_HEADER = struct.Struct("<IhhI")
_PROBE_RESPONSE = struct.Struct("<IIQ128s128s128s")


class OpenCLSidecarError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _recv_exact(stream: socket.socket, size: int) -> bytes:
    if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_FRAME_BYTES:
        raise ValueError("frame size is outside the supported bound")
    chunks = bytearray()
    while len(chunks) < size:
        block = stream.recv(size - len(chunks))
        if not block:
            raise ConnectionError("OpenCL sidecar closed the connection mid-frame")
        chunks.extend(block)
    return bytes(chunks)


class OpenCLSidecarClient:
    """Talk only to the local, Termux-UID-checked Android sidecar."""

    def __init__(self, *, timeout: float = 10.0, socket_factory=socket.socket):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0.1 <= timeout <= 120:
            raise ValueError("timeout must be between 0.1 and 120 seconds")
        if not callable(socket_factory):
            raise TypeError("socket_factory must be callable")
        self.timeout = float(timeout)
        self._socket_factory = socket_factory

    def _request(self, operation: int, payload: bytes = b"") -> bytes:
        if operation not in {OP_PROBE, OP_VECTOR_ADD, OP_MATMUL}:
            raise ValueError("unsupported OpenCL sidecar operation")
        if not isinstance(payload, bytes) or len(payload) > MAX_FRAME_BYTES:
            raise ValueError("request payload exceeds the frame limit")
        with self._socket_factory(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(self.timeout)
            stream.connect(SOCKET_NAME)
            stream.sendall(_REQUEST_HEADER.pack(MAGIC, VERSION, operation, len(payload)))
            if payload:
                stream.sendall(payload)
            header = _recv_exact(stream, _RESPONSE_HEADER.size)
            magic, version, status, response_size = _RESPONSE_HEADER.unpack(header)
            if magic != MAGIC or version != VERSION:
                raise ConnectionError("OpenCL sidecar response header is invalid")
            if response_size > MAX_FRAME_BYTES:
                raise ConnectionError("OpenCL sidecar response exceeds the frame limit")
            response = _recv_exact(stream, response_size)
            if status != 0:
                message = response.decode("utf-8", errors="replace")[:512]
                raise OpenCLSidecarError(status, message or "OpenCL sidecar request failed")
            return response

    def probe(self) -> dict[str, object]:
        payload = self._request(OP_PROBE)
        if len(payload) != _PROBE_RESPONSE.size:
            raise ConnectionError("OpenCL probe response has an invalid size")
        compute_units, max_work_group_size, global_mem_bytes, name, vendor, version = (
            _PROBE_RESPONSE.unpack(payload)
        )
        def decode(value: bytes) -> str:
            return value.split(b"\x00", 1)[0].decode("utf-8", errors="replace")

        return {
            "backend": "OpenCL",
            "device_name": decode(name),
            "vendor": decode(vendor),
            "device_version": decode(version),
            "compute_units": compute_units,
            "max_work_group_size": max_work_group_size,
            "global_mem_bytes": global_mem_bytes,
            "hardware_gpu_required": True,
        }

    def vector_add(self, left: Sequence[float], right: Sequence[float]) -> list[float]:
        if not isinstance(left, Sequence) or not isinstance(right, Sequence):
            raise TypeError("vector inputs must be finite sequences")
        if len(left) != len(right) or not 1 <= len(left) <= MAX_VECTOR_ELEMENTS:
            raise ValueError("vector inputs must have equal lengths within the supported bound")
        values = [float(value) for value in (*left, *right)]
        if any(not math.isfinite(value) for value in values):
            raise ValueError("vector inputs must be finite")
        payload = struct.pack("<I", len(left)) + struct.pack(f"<{len(values)}f", *values)
        response = self._request(OP_VECTOR_ADD, payload)
        expected_size = len(left) * 4
        if len(response) != expected_size:
            raise ConnectionError("OpenCL vector response has an invalid size")
        return list(struct.unpack(f"<{len(left)}f", response))

    def matmul(
        self,
        left: Sequence[Sequence[float]],
        right: Sequence[Sequence[float]],
    ) -> list[list[float]]:
        if not left or not right or not isinstance(left[0], Sequence) or not isinstance(right[0], Sequence):
            raise ValueError("matrix inputs must be non-empty rectangular sequences")
        rows = len(left)
        inner = len(left[0])
        columns = len(right[0])
        if not 1 <= rows <= MAX_MATRIX_DIMENSION or not 1 <= inner <= MAX_MATRIX_DIMENSION or not 1 <= columns <= MAX_MATRIX_DIMENSION:
            raise ValueError("matrix dimensions exceed the supported bound")
        if any(len(row) != inner for row in left) or len(right) != inner or any(
            len(row) != columns for row in right
        ):
            raise ValueError("matrix dimensions are incompatible or non-rectangular")
        values = [float(value) for row in left for value in row]
        values.extend(float(value) for row in right for value in row)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("matrix inputs must be finite")
        payload = struct.pack("<III", rows, inner, columns)
        payload += struct.pack(f"<{len(values)}f", *values)
        response = self._request(OP_MATMUL, payload)
        expected_count = rows * columns
        if len(response) != expected_count * 4:
            raise ConnectionError("OpenCL matrix response has an invalid size")
        flat = struct.unpack(f"<{expected_count}f", response)
        return [
            list(flat[row * columns:(row + 1) * columns])
            for row in range(rows)
        ]


__all__ = [
    "MAX_FRAME_BYTES",
    "MAX_MATRIX_DIMENSION",
    "MAX_VECTOR_ELEMENTS",
    "OpenCLSidecarClient",
    "OpenCLSidecarError",
]
