import json
import socket
import struct
import threading
import unittest

from src.foundations.compute.litert_npu_sidecar import (
    MAGIC,
    OP_PROBE,
    OP_RUN,
    OP_RUN_CPU,
    OP_RUN_GPU,
    OP_RUN_NPU_PROFILE,
    OP_THERMAL,
    VERSION,
    LiteRTNpuSidecarClient,
    LiteRTNpuSidecarError,
)


class LiteRTNpuSidecarClientTests(unittest.TestCase):
    def _client_request(self, operation, response_payload, status=0):
        client_socket, server_socket = socket.socketpair()

        class ConnectedSocket:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.stream.close()

            def settimeout(self, timeout):
                self.stream.settimeout(timeout)

            def connect(self, _address):
                return None

            def sendall(self, payload):
                self.stream.sendall(payload)

            def recv(self, size):
                return self.stream.recv(size)

        def recv_exact(stream, size):
            data = bytearray()
            while len(data) < size:
                block = stream.recv(size - len(data))
                if not block:
                    raise ConnectionError("test peer closed early")
                data.extend(block)
            return bytes(data)

        def server():
            with server_socket:
                header = recv_exact(server_socket, 12)
                magic, version, actual_operation, payload_size = struct.unpack(">IHHI", header)
                self.assertEqual((magic, version, actual_operation), (MAGIC, VERSION, operation))
                request = bytearray()
                while len(request) < payload_size:
                    request.extend(server_socket.recv(payload_size - len(request)))
                self.request_payload = bytes(request)
                response_header = struct.pack(">IhhI", MAGIC, VERSION, status, len(response_payload))
                server_socket.sendall(response_header + response_payload)

        worker = threading.Thread(target=server)
        worker.start()
        client = LiteRTNpuSidecarClient(
            socket_factory=lambda *_args: ConnectedSocket(client_socket),
        )
        return client, worker

    def test_probe_reports_npu_capability_without_claiming_execution(self):
        payload = json.dumps({
            "backend": "LiteRT",
            "requested_accelerator": "NPU",
            "npu_device_supported": True,
            "npu_library_ready": True,
            "npu_available": True,
            "available_accelerators": ["CPU", "NPU"],
            "hardware_execution_fully_confirmed": False,
        }).encode()
        client, worker = self._client_request(OP_PROBE, payload)
        result = client.probe()
        worker.join(timeout=2)
        self.assertTrue(result["npu_device_supported"])
        self.assertTrue(result["npu_library_ready"])
        self.assertTrue(result["npu_available"])
        self.assertFalse(result["hardware_execution_fully_confirmed"])

    def test_thermal_snapshot_decodes_android_status_and_headroom(self):
        payload = json.dumps({
            "source": "Android PowerManager Thermal API",
            "thermal_status": 2,
            "thermal_status_name": "moderate",
            "thermal_headroom_30s": 0.72,
            "headroom_supported": True,
            "forecast_seconds": 30,
        }).encode()
        client, worker = self._client_request(OP_THERMAL, payload)
        result = client.thermal_snapshot()
        worker.join(timeout=2)
        self.assertEqual(result["thermal_status_name"], "moderate")
        self.assertEqual(result["thermal_headroom_30s"], 0.72)

    def test_infer_sends_model_bytes_and_float32_tensor(self):
        client, worker = self._client_request(OP_RUN, struct.pack(">2f", 1.5, 2.5))
        result = client.infer(b"test-model", [3.0, 4.0])
        worker.join(timeout=2)
        model_size, input_count = struct.unpack(">II", self.request_payload[:8])
        self.assertEqual((model_size, input_count), (10, 2))
        self.assertEqual(self.request_payload[8:18], b"test-model")
        self.assertEqual(struct.unpack(">2f", self.request_payload[18:]), (3.0, 4.0))
        self.assertEqual(result, [1.5, 2.5])

    def test_infer_can_request_gpu_without_silent_npu_fallback(self):
        client, worker = self._client_request(OP_RUN_GPU, struct.pack(">2f", 1.5, 2.5))
        result = client.infer(b"test-model", [3.0, 4.0], accelerator="GPU")
        worker.join(timeout=2)
        self.assertEqual(result, [1.5, 2.5])

    def test_infer_can_request_cpu_without_silent_npu_fallback(self):
        client, worker = self._client_request(OP_RUN_CPU, struct.pack(">2f", 1.5, 2.5))
        result = client.infer(b"test-model", [3.0, 4.0], accelerator="CPU")
        worker.join(timeout=2)
        self.assertEqual(result, [1.5, 2.5])

    def test_npu_profile_request_uses_optrace_operation(self):
        client, worker = self._client_request(OP_RUN_NPU_PROFILE, struct.pack(">1f", 1.5))
        result = client.infer(b"test-model", [3.0], profile=True)
        worker.join(timeout=2)
        self.assertEqual(result, [1.5])

    def test_rejects_profile_mode_for_gpu_or_cpu(self):
        client = LiteRTNpuSidecarClient(socket_factory=lambda *_args: None)
        with self.assertRaisesRegex(ValueError, "only for NPU"):
            client.infer(b"model", [1.0], accelerator="GPU", profile=True)

    def test_rejects_unknown_accelerator(self):
        client = LiteRTNpuSidecarClient(socket_factory=lambda *_args: None)
        with self.assertRaisesRegex(ValueError, "NPU, GPU, or CPU"):
            client.infer(b"model", [1.0], accelerator="AUTO")

    def test_server_errors_are_not_silently_fallbacked(self):
        client, worker = self._client_request(OP_RUN, b"NPU unavailable", status=-2)
        with self.assertRaisesRegex(LiteRTNpuSidecarError, "NPU unavailable") as caught:
            client.infer(b"model", [1.0])
        worker.join(timeout=2)
        self.assertEqual(caught.exception.status, -2)

    def test_rejects_invalid_model_and_tensor(self):
        client = LiteRTNpuSidecarClient(socket_factory=lambda *_args: None)
        with self.assertRaisesRegex(ValueError, "8 MiB"):
            client.infer(b"", [1.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            client.infer(b"model", [float("nan")])
        with self.assertRaisesRegex(TypeError, "sequence"):
            client.infer(b"model", "not a tensor")


if __name__ == "__main__":
    unittest.main()
