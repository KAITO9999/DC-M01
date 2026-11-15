import socket
import struct
import threading
import unittest

from src.foundations.compute.opencl_sidecar import (
    MAGIC,
    OP_MATMUL,
    OP_PROBE,
    OP_VECTOR_ADD,
    VERSION,
    OpenCLSidecarClient,
    OpenCLSidecarError,
)


class OpenCLSidecarClientTests(unittest.TestCase):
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
                magic, version, actual_operation, payload_size = struct.unpack("<IHHI", header)
                self.assertEqual((magic, version, actual_operation), (MAGIC, VERSION, operation))
                request = bytearray()
                while len(request) < payload_size:
                    request.extend(server_socket.recv(payload_size - len(request)))
                self.request_payload = bytes(request)
                response_header = struct.pack(
                    "<IhhI", MAGIC, VERSION, status, len(response_payload)
                )
                server_socket.sendall(response_header + response_payload)

        worker = threading.Thread(target=server)
        worker.start()
        client = OpenCLSidecarClient(socket_factory=lambda *_args: ConnectedSocket(client_socket))
        return client, worker

    def test_probe_decodes_hardware_identity_and_limits(self):
        payload = struct.pack(
            "<IIQ128s128s128s",
            8,
            256,
            4 * 1024 * 1024 * 1024,
            b"Adreno GPU",
            b"Qualcomm",
            b"OpenCL 3.0",
        )
        client, worker = self._client_request(OP_PROBE, payload)
        result = client.probe()
        worker.join(timeout=2)
        self.assertEqual(result["backend"], "OpenCL")
        self.assertEqual(result["device_name"], "Adreno GPU")
        self.assertEqual(result["compute_units"], 8)
        self.assertTrue(result["hardware_gpu_required"])

    def test_vector_add_uses_bounded_binary_request(self):
        client, worker = self._client_request(OP_VECTOR_ADD, struct.pack("<3f", 11, 22, 33))
        result = client.vector_add([1, 2, 3], [10, 20, 30])
        worker.join(timeout=2)
        self.assertEqual(result, [11.0, 22.0, 33.0])
        count = struct.unpack("<I", self.request_payload[:4])[0]
        self.assertEqual(count, 3)

    def test_matmul_decodes_matrix_shape(self):
        client, worker = self._client_request(OP_MATMUL, struct.pack("<4f", 19, 22, 43, 50))
        result = client.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        worker.join(timeout=2)
        self.assertEqual(result, [[19.0, 22.0], [43.0, 50.0]])
        self.assertEqual(struct.unpack("<III", self.request_payload[:12]), (2, 2, 2))

    def test_server_errors_are_not_silently_fallbacked(self):
        client, worker = self._client_request(OP_PROBE, b"no gpu", status=-2)
        with self.assertRaisesRegex(OpenCLSidecarError, "no gpu") as caught:
            client.probe()
        worker.join(timeout=2)
        self.assertEqual(caught.exception.status, -2)

    def test_rejects_invalid_shapes_and_non_finite_inputs(self):
        client = OpenCLSidecarClient(socket_factory=lambda *_args: None)
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            client.vector_add([1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            client.vector_add([float("nan")], [1.0])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            client.matmul([[1.0, 2.0]], [[1.0]])
        with self.assertRaisesRegex(ValueError, "finite"):
            client.matmul([[float("inf")]], [[1.0]])


if __name__ == "__main__":
    unittest.main()
