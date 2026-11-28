import json
import hashlib
import math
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
    OP_RUN_TENSORS,
    OP_RUN_TENSORS_REF,
    TensorInput,
    TensorOutput,
    OP_THERMAL,
    VERSION,
    LiteRTNpuSidecarClient,
    LiteRTNpuSidecarError,
    LiteRTTensorGraphExecutor,
    build_tensor_graph_executor_map,
    tensor_outputs_equivalent,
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


    @staticmethod
    def _encode_tensor(name, dtype_code, shape, payload):
        encoded_name = name.encode("ascii")
        return (
            struct.pack(">H", len(encoded_name))
            + encoded_name
            + struct.pack(">BB", dtype_code, len(shape))
            + (struct.pack(f">{len(shape)}I", *shape) if shape else b"")
            + struct.pack(">I", math.prod(shape) if shape else 1)
            + payload
        )

    def test_named_tensor_inference_supports_multiple_typed_inputs_and_outputs(self):
        output_payload = (
            struct.pack(">H", 2)
            + self._encode_tensor("logits", 1, (1, 2), struct.pack(">2f", 1.5, -2.0))
            + self._encode_tensor("next_state", 2, (1, 2), struct.pack(">2i", 7, 9))
        )
        client, worker = self._client_request(OP_RUN_TENSORS, output_payload)
        result = client.infer_tensors(
            b"tflite-model",
            [
                TensorInput("token_ids", "int32", (1, 2), [3, 5]),
                TensorInput("hidden", "float32", (1, 2), [0.25, -0.5]),
            ],
            ["logits", "next_state"],
        )
        worker.join(timeout=2)

        model_size, input_count, output_count, signature_size = struct.unpack(">IHHH", self.request_payload[:10])
        self.assertEqual((model_size, input_count, output_count, signature_size), (12, 2, 2, 0))
        self.assertEqual(self.request_payload[10:22], b"tflite-model")
        self.assertEqual(
            result,
            [
                TensorOutput("logits", "float32", (1, 2), (1.5, -2.0)),
                TensorOutput("next_state", "int32", (1, 2), (7, 9)),
            ],
        )

    def test_named_tensor_inference_rejects_duplicate_names_and_bad_shapes(self):
        client = LiteRTNpuSidecarClient(socket_factory=lambda *_args: None)
        duplicate_inputs = [
            TensorInput("state", "float32", (2,), [1.0, 2.0]),
            TensorInput("state", "float32", (2,), [3.0, 4.0]),
        ]
        with self.assertRaisesRegex(ValueError, "unique"):
            client.infer_tensors(b"model", duplicate_inputs, ["result"])
        with self.assertRaisesRegex(ValueError, "shape"):
            client.infer_tensors(
                b"model",
                [TensorInput("state", "float32", (2, 2), [1.0, 2.0])],
                ["result"],
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            client.infer_tensors(
                b"model",
                [TensorInput("state", "float32", (1,), [1.0])],
                ["result", "result"],
            )

    def test_named_tensor_inference_never_silently_falls_back_from_npu(self):
        client, worker = self._client_request(OP_RUN_TENSORS, b"NPU compilation failed", status=-2)
        with self.assertRaisesRegex(LiteRTNpuSidecarError, "NPU compilation failed"):
            client.infer_tensors(
                b"model",
                [TensorInput("input", "float32", (1,), [1.0])],
                ["output"],
                accelerator="NPU",
            )
        worker.join(timeout=2)

    def test_named_tensor_inference_rejects_non_finite_and_unsupported_types(self):
        client = LiteRTNpuSidecarClient(socket_factory=lambda *_args: None)
        with self.assertRaisesRegex(ValueError, "finite"):
            client.infer_tensors(
                b"model",
                [TensorInput("input", "float32", (1,), [float("nan")])],
                ["output"],
            )
        with self.assertRaisesRegex(ValueError, "dtype"):
            client.infer_tensors(
                b"model",
                [TensorInput("input", "float16", (1,), [1.0])],
                ["output"],
            )


    def test_tensor_graph_executor_exposes_npu_only_after_runtime_enumeration(self):
        class FakeClient:
            def probe(self):
                return {
                    "backend": "LiteRT",
                    "npu_available": True,
                    "cpu_available": True,
                    "gpu_plugin_packaged": True,
                    "available_accelerators": ["CPU", "NPU"],
                    "gpu_execution_fully_confirmed": False,
                }

        npu = LiteRTTensorGraphExecutor("NPU", client=FakeClient()).probe()
        gpu = LiteRTTensorGraphExecutor("GPU", client=FakeClient()).probe()
        cpu = LiteRTTensorGraphExecutor("CPU", client=FakeClient()).probe()
        self.assertTrue(npu["ready"])
        self.assertFalse(gpu["ready"])
        self.assertTrue(cpu["ready"])

    def test_tensor_graph_executor_produces_scheduler_compatible_callable(self):
        expected = [TensorOutput("state", "float32", (1,), (3.5,))]

        class FakeClient:
            def __init__(self):
                self.calls = []

            def infer_tensors(self, model, inputs, outputs, *, accelerator, profile, signature=""):
                self.calls.append((model, inputs, outputs, accelerator, profile, signature))
                return expected

        client = FakeClient()
        executor = LiteRTTensorGraphExecutor("NPU", client=client)
        inputs = [TensorInput("hidden", "float32", (1,), [0.5])]
        run = executor.as_callable(b"model", inputs, ["state"])
        self.assertEqual(run(), expected)
        self.assertEqual(client.calls[0][0], b"model")
        self.assertEqual(client.calls[0][2], ("state",))
        self.assertEqual(client.calls[0][3], "NPU")
        self.assertFalse(client.calls[0][4])
        self.assertEqual(client.calls[0][5], "")

    def test_tensor_graph_executor_propagates_npu_failure_without_fallback(self):
        class FakeClient:
            def infer_tensors(self, *_args, **_kwargs):
                raise LiteRTNpuSidecarError(-2, "NPU compile failed")

        executor = LiteRTTensorGraphExecutor("NPU", client=FakeClient())
        with self.assertRaisesRegex(LiteRTNpuSidecarError, "NPU compile failed"):
            executor.execute(
                b"model",
                [TensorInput("input", "float32", (1,), [1.0])],
                ["output"],
            )


    def test_named_tensor_inference_serializes_selected_tflite_signature(self):
        payload = (
            struct.pack(">H", 1)
            + self._encode_tensor("state", 1, (1,), struct.pack(">1f", 0.5))
        )
        client, worker = self._client_request(OP_RUN_TENSORS, payload)
        client.infer_tensors(
            b"model",
            [TensorInput("hidden", "float32", (1,), [0.5])],
            ["state"],
            signature="decode_step",
        )
        worker.join(timeout=2)
        model_size, input_count, output_count, signature_size = struct.unpack(
            ">IHHH", self.request_payload[:10]
        )
        self.assertEqual((model_size, input_count, output_count, signature_size), (5, 1, 1, 11))
        self.assertEqual(self.request_payload[10:21], b"decode_step")
        self.assertEqual(self.request_payload[21:26], b"model")


    def test_named_tensor_model_is_sent_once_then_referenced_by_sha256(self):
        output_payload = (
            struct.pack(">H", 1)
            + self._encode_tensor("state", 1, (1,), struct.pack(">1f", 2.0))
        )
        client = LiteRTNpuSidecarClient()
        requests = []

        def fake_request(operation, payload):
            requests.append((operation, payload))
            return output_payload

        client._request = fake_request
        model = b"model-payload"
        inputs = [TensorInput("hidden", "float32", (1,), [0.5])]
        first = client.infer_tensors(model, inputs, ["state"])
        second = client.infer_tensors(model, inputs, ["state"])

        self.assertEqual(first, second)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][0], OP_RUN_TENSORS)
        inline_size = struct.unpack(">I", requests[0][1][:4])[0]
        self.assertEqual(inline_size, len(model))
        self.assertIn(model, requests[0][1])
        self.assertEqual(requests[1][0], OP_RUN_TENSORS_REF)
        digest = hashlib.sha256(model).digest()
        self.assertEqual(requests[1][1][:32], digest)
        reference_size = struct.unpack(">I", requests[1][1][32:36])[0]
        self.assertEqual(reference_size, 0)
        self.assertNotIn(model, requests[1][1])

    def test_named_tensor_cache_miss_reuploads_model_once(self):
        output_payload = (
            struct.pack(">H", 1)
            + self._encode_tensor("state", 1, (1,), struct.pack(">1f", 2.0))
        )
        client = LiteRTNpuSidecarClient()
        requests = []
        outcomes = [output_payload, LiteRTNpuSidecarError(-4, "model cache miss"), output_payload]

        def fake_request(operation, payload):
            requests.append((operation, payload))
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        client._request = fake_request
        model = b"model-payload"
        inputs = [TensorInput("hidden", "float32", (1,), [0.5])]
        client.infer_tensors(model, inputs, ["state"])
        client.infer_tensors(model, inputs, ["state"])

        self.assertEqual(
            [operation for operation, _payload in requests],
            [OP_RUN_TENSORS, OP_RUN_TENSORS_REF, OP_RUN_TENSORS],
        )
        self.assertEqual(struct.unpack(">I", requests[2][1][:4])[0], len(model))
        self.assertIn(model, requests[2][1])

    def test_legacy_sidecar_without_reference_opcode_keeps_inline_compatibility(self):
        output_payload = (
            struct.pack(">H", 1)
            + self._encode_tensor("state", 1, (1,), struct.pack(">1f", 2.0))
        )
        client = LiteRTNpuSidecarClient()
        requests = []

        def fake_request(operation, payload):
            requests.append((operation, payload))
            if operation == OP_RUN_TENSORS_REF:
                raise LiteRTNpuSidecarError(-1, "operation is not allowlisted")
            return output_payload

        client._request = fake_request
        model = b"model-payload"
        inputs = [TensorInput("hidden", "float32", (1,), [0.5])]
        client.infer_tensors(model, inputs, ["state"])
        client.infer_tensors(model, inputs, ["state"])
        client.infer_tensors(model, inputs, ["state"])

        self.assertEqual(
            [operation for operation, _payload in requests],
            [OP_RUN_TENSORS, OP_RUN_TENSORS_REF, OP_RUN_TENSORS, OP_RUN_TENSORS],
        )
        self.assertFalse(client._tensor_model_reference_supported)


    def test_scheduler_executor_map_uses_only_live_explicit_capabilities(self):
        class FakeClient:
            def probe(self):
                return {
                    "backend": "LiteRT",
                    "cpu_available": True,
                    "npu_available": True,
                    "gpu_execution_fully_confirmed": False,
                    "available_accelerators": ["CPU", "NPU"],
                }

        client = FakeClient()
        executors = build_tensor_graph_executor_map(
            b"model",
            [TensorInput("hidden", "float32", (1,), [0.5])],
            ["state"],
            accelerator_candidates=("CPU", "GPU", "NPU"),
            client=client,
        )
        self.assertEqual(set(executors), {"CPU", "NPU"})
        self.assertTrue(all(callable(executor) for executor in executors.values()))

    def test_scheduler_executor_map_rejects_mixed_profile_candidates(self):
        class FakeClient:
            def probe(self):
                return {
                    "backend": "LiteRT",
                    "cpu_available": True,
                    "npu_available": True,
                    "available_accelerators": ["CPU", "NPU"],
                }

        with self.assertRaisesRegex(ValueError, "only be used with the NPU"):
            build_tensor_graph_executor_map(
                b"model",
                [TensorInput("hidden", "float32", (1,), [0.5])],
                ["state"],
                accelerator_candidates=("CPU", "NPU"),
                client=FakeClient(),
                profile=True,
            )

    def test_tensor_output_parity_checks_metadata_and_numeric_tolerance(self):
        reference = [
            TensorOutput("state", "float32", (1, 2), (1.0, -2.0)),
            TensorOutput("ids", "int32", (1,), (7,)),
        ]
        close = [
            TensorOutput("state", "float32", (1, 2), (1.00001, -2.00001)),
            TensorOutput("ids", "int32", (1,), (7,)),
        ]
        wrong_integer = [
            TensorOutput("state", "float32", (1, 2), (1.0, -2.0)),
            TensorOutput("ids", "int32", (1,), (8,)),
        ]
        wrong_shape = [
            TensorOutput("state", "float32", (2,), (1.0, -2.0)),
            TensorOutput("ids", "int32", (1,), (7,)),
        ]
        self.assertTrue(tensor_outputs_equivalent(close, reference))
        self.assertFalse(tensor_outputs_equivalent(wrong_integer, reference))
        self.assertFalse(tensor_outputs_equivalent(wrong_shape, reference))
        self.assertFalse(tensor_outputs_equivalent(close, reference, atol=0.0, rtol=0.0))


    def test_probe_reenables_model_reference_after_sidecar_upgrade(self):
        client = LiteRTNpuSidecarClient()
        client._tensor_model_reference_supported = False
        client._json_request = lambda *_args: {
            "backend": "LiteRT",
            "tensor_graph_cache_reference_supported": True,
        }
        client.probe()
        self.assertTrue(client._tensor_model_reference_supported)


    def test_scheduler_executor_map_respects_compute_feature_freeze(self):
        class FakeClient:
            def probe(self):
                return {
                    "backend": "LiteRT",
                    "cpu_available": True,
                    "npu_available": True,
                    "available_accelerators": ["CPU", "NPU"],
                    "gpu_execution_fully_confirmed": False,
                }

        class FrozenNpuPolicy:
            @staticmethod
            def is_frozen(feature):
                return feature == "compute.npu.execute"

        executors = build_tensor_graph_executor_map(
            b"model",
            [TensorInput("hidden", "float32", (1,), [0.5])],
            ["state"],
            accelerator_candidates=("CPU", "NPU"),
            client=FakeClient(),
            freeze_policy=FrozenNpuPolicy(),
        )
        self.assertEqual(set(executors), {"CPU"})


if __name__ == "__main__":
    unittest.main()
