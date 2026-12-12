"""Bounded Termux client for Android LiteRT NPU, GPU, CPU, and thermal sidecar."""
from __future__ import annotations

import hashlib
import json
import math
import socket
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

MAGIC = 0x44434E31
VERSION = 1
OP_PROBE = 1
OP_RUN = 2
OP_THERMAL = 3
OP_RUN_GPU = 4
OP_RUN_CPU = 5
OP_RUN_NPU_PROFILE = 6
OP_RUN_TENSORS = 7
OP_RUN_TENSORS_GPU = 8
OP_RUN_TENSORS_CPU = 9
OP_RUN_TENSORS_NPU_PROFILE = 10
OP_RUN_TENSORS_REF = 11
OP_RUN_TENSORS_GPU_REF = 12
OP_RUN_TENSORS_CPU_REF = 13
OP_RUN_TENSORS_NPU_PROFILE_REF = 14
SOCKET_NAME = "\x00dcm01-litert-npu-v1"
MAX_MODEL_BYTES = 8 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 1_048_576
MAX_TENSORS = 64
MAX_TENSOR_NAME_BYTES = 128
MAX_SIGNATURE_BYTES = 128
MAX_FRAME_BYTES = 12 * 1024 * 1024 + 8
_REQUEST_HEADER = struct.Struct(">IHHI")
_RESPONSE_HEADER = struct.Struct(">IhhI")
_ACCELERATOR_OPERATIONS = {
    "NPU": OP_RUN,
    "GPU": OP_RUN_GPU,
    "CPU": OP_RUN_CPU,
}


_TENSOR_ACCELERATOR_OPERATIONS = {
    "NPU": OP_RUN_TENSORS,
    "GPU": OP_RUN_TENSORS_GPU,
    "CPU": OP_RUN_TENSORS_CPU,
}
_TENSOR_REFERENCE_OPERATIONS = {
    "NPU": OP_RUN_TENSORS_REF,
    "GPU": OP_RUN_TENSORS_GPU_REF,
    "CPU": OP_RUN_TENSORS_CPU_REF,
}
_TENSOR_DTYPE_CODES = {
    "float32": 1,
    "int32": 2,
    "int8": 3,
    "bool": 4,
    "int64": 5,
}
_TENSOR_CODE_DTYPES = {value: key for key, value in _TENSOR_DTYPE_CODES.items()}
_TENSOR_STRUCT_FORMATS = {
    "float32": "f",
    "int32": "i",
    "int8": "b",
    "int64": "q",
}
_TENSOR_ELEMENT_BYTES = {
    "float32": 4,
    "int32": 4,
    "int8": 1,
    "bool": 1,
    "int64": 8,
}


@dataclass(frozen=True)
class TensorInput:
    """One named, shaped input tensor for a compiled LiteRT graph."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    values: Sequence[float | int | bool]

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "values", tuple(self.values))


@dataclass(frozen=True)
class TensorOutput:
    """One named, shaped output tensor returned by a compiled LiteRT graph."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    values: tuple[float | int | bool, ...]


def _validate_tensor_name(name: str) -> bytes:
    if not isinstance(name, str) or not name:
        raise ValueError("tensor name must be a non-empty string")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in name):
        raise ValueError("tensor name must not contain control characters")
    encoded = name.encode("utf-8")
    if len(encoded) > MAX_TENSOR_NAME_BYTES:
        raise ValueError("tensor name exceeds the 128-byte limit")
    return encoded



def _validate_signature(signature: str) -> bytes:
    if not isinstance(signature, str):
        raise TypeError("signature must be a string")
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in signature):
        raise ValueError("signature must not contain control characters")
    encoded = signature.encode("utf-8")
    if len(encoded) > MAX_SIGNATURE_BYTES:
        raise ValueError("signature exceeds the 128-byte limit")
    return encoded


def _validate_tensor_shape(shape: Sequence[int]) -> tuple[tuple[int, ...], int]:
    if not isinstance(shape, Sequence) or isinstance(shape, (str, bytes, bytearray)):
        raise TypeError("tensor shape must be a sequence of positive dimensions")
    dimensions = tuple(shape)
    if len(dimensions) > 8:
        raise ValueError("tensor rank must not exceed eight dimensions")
    for dimension in dimensions:
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("tensor shape dimensions must be positive integers")
    count = math.prod(dimensions) if dimensions else 1
    if count > MAX_TENSOR_ELEMENTS:
        raise ValueError("tensor shape exceeds the supported element limit")
    return dimensions, count


def _encode_tensor_values(dtype: str, values: Sequence[float | int | bool], count: int) -> bytes:
    if dtype not in _TENSOR_DTYPE_CODES:
        raise ValueError(f"unsupported tensor dtype: {dtype}")
    if len(values) != count:
        raise ValueError("tensor value count does not match its shape")
    if dtype == "bool":
        if any(type(value) is not bool for value in values):
            raise ValueError("bool tensors require boolean values")
        return bytes(1 if value else 0 for value in values)
    if dtype == "float32":
        converted = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("float32 tensors require numeric values")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("float32 tensors must contain only finite values")
            converted.append(number)
        try:
            return struct.pack(f">{count}f", *converted)
        except (OverflowError, struct.error) as exc:
            raise ValueError("float32 tensor value is outside the supported range") from exc

    low_high = {
        "int8": (-128, 127),
        "int32": (-(1 << 31), (1 << 31) - 1),
        "int64": (-(1 << 63), (1 << 63) - 1),
    }
    low, high = low_high[dtype]
    integer_values = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"{dtype} tensors require in-range integer values")
        integer_values.append(value)
    try:
        return struct.pack(f">{count}{_TENSOR_STRUCT_FORMATS[dtype]}", *integer_values)
    except struct.error as exc:
        raise ValueError(f"{dtype} tensor encoding failed") from exc


def _decode_tensor_values(dtype: str, payload: bytes, count: int) -> tuple[float | int | bool, ...]:
    expected_bytes = count * _TENSOR_ELEMENT_BYTES[dtype]
    if len(payload) != expected_bytes:
        raise ConnectionError("LiteRT tensor payload length does not match its dtype and shape")
    if dtype == "bool":
        if any(value not in (0, 1) for value in payload):
            raise ConnectionError("LiteRT bool tensor contains an invalid value")
        return tuple(value == 1 for value in payload)
    values = struct.unpack(f">{count}{_TENSOR_STRUCT_FORMATS[dtype]}", payload)
    if dtype == "float32" and any(not math.isfinite(value) for value in values):
        raise ConnectionError("LiteRT output tensor contains non-finite values")
    return tuple(values)


def _encode_named_tensor_input(tensor: TensorInput) -> tuple[bytes, int]:
    if not isinstance(tensor, TensorInput):
        raise TypeError("inputs must contain TensorInput objects")
    encoded_name = _validate_tensor_name(tensor.name)
    dimensions, count = _validate_tensor_shape(tensor.shape)
    data = _encode_tensor_values(tensor.dtype, tensor.values, count)
    header = struct.pack(">H", len(encoded_name)) + encoded_name
    header += struct.pack(">BB", _TENSOR_DTYPE_CODES[tensor.dtype], len(dimensions))
    if dimensions:
        header += struct.pack(f">{len(dimensions)}I", *dimensions)
    header += struct.pack(">I", count)
    return header + data, count


def _read_tensor_response(payload: bytes, expected_names: Sequence[str]) -> list[TensorOutput]:
    if len(payload) < 2:
        raise ConnectionError("LiteRT multi-tensor response is truncated")
    output_count = struct.unpack_from(">H", payload, 0)[0]
    if output_count != len(expected_names) or output_count > MAX_TENSORS:
        raise ConnectionError("LiteRT output tensor count does not match the request")
    offset = 2
    total_elements = 0
    outputs = []
    seen_names = set()
    for expected_name in expected_names:
        if offset + 2 > len(payload):
            raise ConnectionError("LiteRT output tensor name is truncated")
        name_size = struct.unpack_from(">H", payload, offset)[0]
        offset += 2
        if not 1 <= name_size <= MAX_TENSOR_NAME_BYTES or offset + name_size + 2 > len(payload):
            raise ConnectionError("LiteRT output tensor name length is invalid")
        try:
            name = payload[offset:offset + name_size].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ConnectionError("LiteRT output tensor name is not valid UTF-8") from exc
        offset += name_size
        if name != expected_name or name in seen_names:
            raise ConnectionError("LiteRT output tensor names do not match the request")
        seen_names.add(name)
        dtype_code, rank = struct.unpack_from(">BB", payload, offset)
        offset += 2
        dtype = _TENSOR_CODE_DTYPES.get(dtype_code)
        if dtype is None or rank > 8:
            raise ConnectionError("LiteRT output tensor dtype or rank is unsupported")
        shape_bytes = rank * 4
        if offset + shape_bytes + 4 > len(payload):
            raise ConnectionError("LiteRT output tensor shape is truncated")
        dimensions = struct.unpack_from(f">{rank}I", payload, offset) if rank else ()
        offset += shape_bytes
        try:
            normalized_shape, count_from_shape = _validate_tensor_shape(dimensions)
        except (TypeError, ValueError) as exc:
            raise ConnectionError("LiteRT output tensor shape is invalid") from exc
        count = struct.unpack_from(">I", payload, offset)[0]
        offset += 4
        if count != count_from_shape:
            raise ConnectionError("LiteRT output tensor element count does not match its shape")
        total_elements += count
        if total_elements > MAX_TENSOR_ELEMENTS:
            raise ConnectionError("LiteRT response exceeds the total tensor element limit")
        byte_count = count * _TENSOR_ELEMENT_BYTES[dtype]
        if offset + byte_count > len(payload):
            raise ConnectionError("LiteRT output tensor data is truncated")
        values = _decode_tensor_values(dtype, payload[offset:offset + byte_count], count)
        offset += byte_count
        outputs.append(TensorOutput(name, dtype, normalized_shape, values))
    if offset != len(payload):
        raise ConnectionError("LiteRT multi-tensor response contains trailing bytes")
    return outputs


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
        self._tensor_models_registered: set[str] = set()
        self._tensor_model_reference_supported: bool | None = None

    def _request(self, operation: int, payload: bytes = b"") -> bytes:
        if operation not in {
            OP_PROBE, OP_RUN, OP_THERMAL, OP_RUN_GPU, OP_RUN_CPU, OP_RUN_NPU_PROFILE,
            OP_RUN_TENSORS, OP_RUN_TENSORS_GPU, OP_RUN_TENSORS_CPU,
            OP_RUN_TENSORS_NPU_PROFILE, OP_RUN_TENSORS_REF, OP_RUN_TENSORS_GPU_REF,
            OP_RUN_TENSORS_CPU_REF, OP_RUN_TENSORS_NPU_PROFILE_REF,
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
        if result.get("tensor_graph_cache_reference_supported") is True:
            self._tensor_model_reference_supported = True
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

    def infer_tensors(
        self,
        model: str | Path | bytes,
        input_tensors: Sequence[TensorInput],
        output_names: Sequence[str],
        *,
        accelerator: str = "NPU",
        profile: bool = False,
        signature: str = "",
    ) -> list[TensorOutput]:
        """Execute a named graph, uploading each model only once per APK cache."""
        selected = accelerator.strip().upper() if isinstance(accelerator, str) else ""
        operation = _TENSOR_ACCELERATOR_OPERATIONS.get(selected)
        if operation is None:
            raise ValueError("accelerator must be NPU, GPU, or CPU")
        if not isinstance(profile, bool):
            raise TypeError("profile must be a boolean")
        if profile and selected != "NPU":
            raise ValueError("OPTRACE profiling is supported only for NPU requests")
        if profile:
            operation = OP_RUN_TENSORS_NPU_PROFILE

        model_bytes = model if isinstance(model, bytes) else Path(model).expanduser().read_bytes()
        if not 1 <= len(model_bytes) <= MAX_MODEL_BYTES:
            raise ValueError("TFLite model must be within the 8 MiB sidecar limit")
        model_digest = hashlib.sha256(model_bytes).hexdigest()
        model_digest_bytes = bytes.fromhex(model_digest)

        if not isinstance(input_tensors, Sequence) or isinstance(input_tensors, (str, bytes)):
            raise TypeError("input_tensors must be a sequence of TensorInput objects")
        if not 1 <= len(input_tensors) <= MAX_TENSORS:
            raise ValueError("input tensor count must be between 1 and 64")
        if not isinstance(output_names, Sequence) or isinstance(output_names, (str, bytes)):
            raise TypeError("output_names must be a sequence of tensor names")
        if not 1 <= len(output_names) <= MAX_TENSORS:
            raise ValueError("output tensor count must be between 1 and 64")

        encoded_inputs = []
        input_names = set()
        total_elements = 0
        for tensor in input_tensors:
            encoded, count = _encode_named_tensor_input(tensor)
            if tensor.name in input_names:
                raise ValueError("input tensor names must be unique")
            input_names.add(tensor.name)
            total_elements += count
            if total_elements > MAX_TENSOR_ELEMENTS:
                raise ValueError("total input elements exceed the supported limit")
            encoded_inputs.append(encoded)

        encoded_outputs = []
        output_name_set = set()
        for name in output_names:
            encoded = _validate_tensor_name(name)
            if name in output_name_set:
                raise ValueError("output tensor names must be unique")
            output_name_set.add(name)
            encoded_outputs.append(struct.pack(">H", len(encoded)) + encoded)

        signature_bytes = _validate_signature(signature)

        def make_payload(*, include_model: bool) -> bytes:
            model_payload = model_bytes if include_model else b""
            payload = bytearray(struct.pack(
                ">IHHH", len(model_payload), len(encoded_inputs),
                len(encoded_outputs), len(signature_bytes),
            ))
            payload.extend(signature_bytes)
            if include_model:
                payload.extend(model_payload)
            for encoded in encoded_inputs:
                payload.extend(encoded)
            for encoded in encoded_outputs:
                payload.extend(encoded)
            if len(payload) + (0 if include_model else 32) > MAX_FRAME_BYTES:
                raise ValueError("multi-tensor accelerator request exceeds the frame limit")
            return bytes(payload)

        if (self._tensor_model_reference_supported is not False
                and model_digest in self._tensor_models_registered):
            reference_operation = (
                OP_RUN_TENSORS_NPU_PROFILE_REF if profile
                else _TENSOR_REFERENCE_OPERATIONS[selected]
            )
            reference_payload = model_digest_bytes + make_payload(include_model=False)
            try:
                response = self._request(reference_operation, reference_payload)
            except LiteRTNpuSidecarError as exc:
                if exc.status == -1:
                    # Old APK: unknown opcode. Revert to the established inline path.
                    self._tensor_model_reference_supported = False
                    self._tensor_models_registered.discard(model_digest)
                elif exc.status == -4:
                    # APK cache miss/restart: upload the model once again.
                    self._tensor_models_registered.discard(model_digest)
                    self._tensor_model_reference_supported = True
                else:
                    raise
            else:
                self._tensor_model_reference_supported = True
                return _read_tensor_response(response, list(output_names))

        response = self._request(operation, make_payload(include_model=True))
        self._tensor_models_registered.add(model_digest)
        return _read_tensor_response(response, list(output_names))




class LiteRTTensorGraphExecutor:
    """Workload-local adapter for named LiteRT tensor graphs.

    It is intentionally callable by DC-M's WorkloadAwareScheduler. The caller
    supplies one fixed graph/model and its tensor contract; each dispatch gets
    its own input values. Accelerator selection is explicit and this adapter
    never retries a failed NPU graph on CPU or GPU.
    """

    def __init__(
        self,
        accelerator: str = "NPU",
        *,
        client: LiteRTNpuSidecarClient | None = None,
    ) -> None:
        selected = accelerator.upper() if isinstance(accelerator, str) else ""
        if selected not in _TENSOR_ACCELERATOR_OPERATIONS:
            raise ValueError("accelerator must be NPU, GPU, or CPU")
        self.accelerator = selected
        self.client = client if client is not None else LiteRTNpuSidecarClient()

    def probe(self) -> dict[str, object]:
        result = self.client.probe()
        available = result.get("available_accelerators")
        if not isinstance(available, list) or any(not isinstance(item, str) for item in available):
            raise ConnectionError("LiteRT accelerator probe has an invalid available_accelerators field")
        if self.accelerator == "NPU":
            ready = result.get("npu_available") is True and "NPU" in available
        elif self.accelerator == "CPU":
            ready = result.get("cpu_available") is True and "CPU" in available
        else:
            # Plugin packaging is not physical-device enumeration. GPU becomes
            # eligible only after a successful explicit GPU execution is reported.
            last = result.get("last_execution")
            ready = (
                result.get("gpu_execution_fully_confirmed") is True
                and isinstance(last, dict)
                and last.get("requested_accelerator") == "GPU"
                and last.get("state") == "completed"
            )
        return {
            "backend": self.accelerator,
            "ready": ready,
            "runtime": result,
            "placement_evidence": (
                "runtime_enumerated_only; operator placement requires Qualcomm profiling"
                if self.accelerator == "NPU"
                else "runtime probe does not establish a workload-specific performance advantage"
            ),
        }

    def execute(
        self,
        model: str | Path | bytes,
        input_tensors: Sequence[TensorInput],
        output_names: Sequence[str],
        *,
        profile: bool = False,
        signature: str = "",
    ) -> list[TensorOutput]:
        return self.client.infer_tensors(
            model,
            input_tensors,
            output_names,
            accelerator=self.accelerator,
            profile=profile,
            signature=signature,
        )

    def as_callable(
        self,
        model: str | Path | bytes,
        input_tensors: Sequence[TensorInput],
        output_names: Sequence[str],
        *,
        profile: bool = False,
        signature: str = "",
    ) -> Callable[[], list[TensorOutput]]:
        """Return a zero-argument executor accepted by WorkloadAwareScheduler."""
        # Freeze request values at plan construction; the caller can still create
        # a new callable for each task/subgraph with new input state.
        model_value = model if isinstance(model, bytes) else Path(model).expanduser()
        tensors = tuple(input_tensors)
        names = tuple(output_names)

        def run() -> list[TensorOutput]:
            return self.execute(model_value, tensors, names, profile=profile, signature=signature)

        return run



def tensor_outputs_equivalent(
    actual: Sequence[TensorOutput],
    expected: Sequence[TensorOutput],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> bool:
    """Compare named graph outputs with exact integer and tolerance-based float parity."""
    for name, value in (("atol", atol), ("rtol", rtol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a finite non-negative number")
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    if not isinstance(actual, Sequence) or not isinstance(expected, Sequence):
        return False
    if len(actual) != len(expected):
        return False
    for candidate, reference in zip(actual, expected):
        if not isinstance(candidate, TensorOutput) or not isinstance(reference, TensorOutput):
            return False
        if (
            candidate.name != reference.name
            or candidate.dtype != reference.dtype
            or candidate.shape != reference.shape
            or len(candidate.values) != len(reference.values)
        ):
            return False
        if candidate.dtype == "float32":
            for candidate_value, reference_value in zip(candidate.values, reference.values):
                if (
                    isinstance(candidate_value, bool)
                    or isinstance(reference_value, bool)
                    or not isinstance(candidate_value, (int, float))
                    or not isinstance(reference_value, (int, float))
                ):
                    return False
                left, right = float(candidate_value), float(reference_value)
                if not math.isfinite(left) or not math.isfinite(right):
                    return False
                if abs(left - right) > float(atol) + float(rtol) * abs(right):
                    return False
        elif candidate.values != reference.values:
            return False
    return True


def build_tensor_graph_executor_map(
    model: str | Path | bytes,
    input_tensors: Sequence[TensorInput],
    output_names: Sequence[str],
    *,
    accelerator_candidates: Sequence[str] = ("CPU", "NPU"),
    client: LiteRTNpuSidecarClient | None = None,
    signature: str = "",
    profile: bool = False,
    freeze_policy=None,
) -> dict[str, Callable[[], list[TensorOutput]]]:
    """Build only the explicit scheduler executors confirmed by the live sidecar.

    One shared client is used so the model SHA-256 upload cache is shared across
    CPU/GPU/NPU candidates. The returned zero-argument callables describe one
    concrete workload invocation; create a new map when its tensor inputs change.
    """
    if not isinstance(accelerator_candidates, Sequence) or isinstance(
        accelerator_candidates, (str, bytes),
    ):
        raise TypeError("accelerator_candidates must be a sequence")
    normalized = []
    for candidate in accelerator_candidates:
        if not isinstance(candidate, str) or candidate.upper() not in _TENSOR_ACCELERATOR_OPERATIONS:
            raise ValueError("accelerator candidates must be CPU, GPU, or NPU")
        value = candidate.upper()
        if value not in normalized:
            normalized.append(value)
    if not normalized:
        raise ValueError("at least one accelerator candidate is required")
    if profile and any(candidate != "NPU" for candidate in normalized):
        raise ValueError("OPTRACE profiling can only be used with the NPU candidate")

    shared_client = client if client is not None else LiteRTNpuSidecarClient()
    if freeze_policy is None:
        from src.foundations.runtime.feature_freeze import FeatureFreezeController
        freeze_policy = FeatureFreezeController()
    if not callable(getattr(freeze_policy, "is_frozen", None)):
        raise TypeError("freeze_policy must expose is_frozen(feature)")
    executors: dict[str, Callable[[], list[TensorOutput]]] = {}
    for backend in normalized:
        feature = {"GPU": "compute.gpu.execute", "NPU": "compute.npu.execute"}.get(backend)
        if feature is not None and freeze_policy.is_frozen(feature):
            continue
        adapter = LiteRTTensorGraphExecutor(backend, client=shared_client)
        if adapter.probe()["ready"]:
            executors[backend] = adapter.as_callable(
                model,
                input_tensors,
                output_names,
                profile=profile,
                signature=signature,
            )
    return executors



__all__ = [
    "MAX_FRAME_BYTES",
    "MAX_MODEL_BYTES",
    "MAX_TENSOR_ELEMENTS",
    "OP_PROBE",
    "OP_RUN",
    "OP_RUN_CPU",
    "OP_RUN_GPU",
    "OP_RUN_NPU_PROFILE",
    "OP_RUN_TENSORS",
    "OP_RUN_TENSORS_GPU",
    "OP_RUN_TENSORS_CPU",
    "OP_RUN_TENSORS_NPU_PROFILE",
    "OP_RUN_TENSORS_REF",
    "OP_RUN_TENSORS_GPU_REF",
    "OP_RUN_TENSORS_CPU_REF",
    "OP_RUN_TENSORS_NPU_PROFILE_REF",
    "MAX_TENSORS",
    "TensorInput",
    "TensorOutput",
    "OP_THERMAL",
    "LiteRTNpuSidecarClient",
    "LiteRTTensorGraphExecutor",
    "tensor_outputs_equivalent",
    "build_tensor_graph_executor_map",
    "LiteRTNpuSidecarError",
]
