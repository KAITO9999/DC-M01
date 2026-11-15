"""Exact-device Android NNAPI vector executor implemented through the public C API.

The default target is a dedicated accelerator. CPU/reference devices are available
only when requested explicitly, so a missing NPU never silently becomes CPU fallback.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any, Self


class NNAPIUnavailable(RuntimeError):
    """The requested NNAPI device/runtime is not available."""


class NNAPIExecutionError(RuntimeError):
    """An NNAPI model, compilation, or execution operation failed."""


@dataclass
class _CompiledGraph:
    model: ctypes.c_void_p
    compilation: ctypes.c_void_p
    output_operand: int


class _OperandType(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int32),
        ("dimensionCount", ctypes.c_uint32),
        ("dimensions", ctypes.POINTER(ctypes.c_uint32)),
        ("scale", ctypes.c_float),
        ("zeroPoint", ctypes.c_int32),
    ]


_DEVICE_TYPES = {"unknown": 0, "other": 1, "cpu": 2, "gpu": 3, "accelerator": 4}
_OPERATION_CODES = {"add": 0, "mul": 18, "div": 30, "sub": 36, "max": 65, "min": 66}
_ACTIVATION_NONE = 0
_TENSOR_FLOAT32 = 3
_INT32 = 1
_PREFER_FAST_SINGLE_ANSWER = 1


class NNAPIExecutor:
    """Legacy NNAPI compatibility adapter; not the recommended Android ML path.

    NNAPI was deprecated in Android 15 after ODML advanced rapidly and Google
    shifted production guidance to updatable LiteRT/Play Services and AICore.
    Keep this adapter explicit for compatibility tests; never auto-promote it.
    """

    name = "NNAPI"
    deprecated_since_android = 15
    recommended_for_new_projects = False

    def __init__(self, *, device_type: str = "accelerator", library_name: str = "libneuralnetworks.so") -> None:
        if device_type not in _DEVICE_TYPES:
            raise ValueError(f"unsupported NNAPI device type: {device_type}")
        try:
            self._library = ctypes.CDLL(library_name)
        except OSError as exc:
            raise NNAPIUnavailable(f"NNAPI runtime is not loadable: {exc}") from exc
        self._bind_api()
        self.device_type = device_type
        self._device, self.device_info = self._select_device(device_type)
        self.name = f"NNAPI_{device_type.upper()}"
        self._graphs: dict[tuple[str, int], _CompiledGraph] = {}
        self._transfer_metrics = {"host_upload_count": 0, "host_upload_bytes": 0,
                                  "readback_count": 0, "readback_bytes": 0}
        self.execution_verified = False
        self.last_device_compute_duration_ns: int | None = None
        self.last_driver_duration_ns: int | None = None
        self._duration_api_available = hasattr(self._library, "ANeuralNetworksExecution_getDuration")
        if self._duration_api_available:
            duration_api = self._library.ANeuralNetworksExecution_getDuration
            duration_api.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64)]
            duration_api.restype = ctypes.c_int32
        self._closed = False

    @staticmethod
    def _check(status: int, operation: str) -> None:
        if status != 0:
            raise NNAPIExecutionError(f"{operation} failed with NNAPI status {status}")

    def _bind_api(self) -> None:
        lib = self._library
        signatures = {
            "ANeuralNetworks_getDeviceCount": ([ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int32),
            "ANeuralNetworks_getDevice": ([ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "ANeuralNetworksDevice_getName": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int32),
            "ANeuralNetworksDevice_getType": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)], ctypes.c_int32),
            "ANeuralNetworksDevice_getVersion": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int32),
            "ANeuralNetworksDevice_getFeatureLevel": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)], ctypes.c_int32),
            "ANeuralNetworksModel_create": ([ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "ANeuralNetworksModel_free": ([ctypes.c_void_p], None),
            "ANeuralNetworksModel_addOperand": ([ctypes.c_void_p, ctypes.POINTER(_OperandType)], ctypes.c_int32),
            "ANeuralNetworksModel_setOperandValue": ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int32),
            "ANeuralNetworksModel_addOperation": ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32,
                                                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                                                    ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int32),
            "ANeuralNetworksModel_identifyInputsAndOutputs": ([ctypes.c_void_p, ctypes.c_uint32,
                                                                 ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                                                                 ctypes.POINTER(ctypes.c_uint32)], ctypes.c_int32),
            "ANeuralNetworksModel_finish": ([ctypes.c_void_p], ctypes.c_int32),
            "ANeuralNetworksCompilation_createForDevices": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                                               ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "ANeuralNetworksCompilation_setPreference": ([ctypes.c_void_p, ctypes.c_int32], ctypes.c_int32),
            "ANeuralNetworksCompilation_finish": ([ctypes.c_void_p], ctypes.c_int32),
            "ANeuralNetworksCompilation_free": ([ctypes.c_void_p], None),
            "ANeuralNetworksExecution_create": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int32),
            "ANeuralNetworksExecution_setInput": ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                                     ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int32),
            "ANeuralNetworksExecution_setOutput": ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                                      ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int32),
            "ANeuralNetworksExecution_compute": ([ctypes.c_void_p], ctypes.c_int32),
            "ANeuralNetworksExecution_free": ([ctypes.c_void_p], None),
        }
        for name, (argtypes, restype) in signatures.items():
            try:
                function = getattr(lib, name)
            except AttributeError as exc:
                raise NNAPIUnavailable(f"NNAPI runtime lacks {name}") from exc
            function.argtypes = argtypes
            function.restype = restype

    def _select_device(self, device_type: str) -> tuple[ctypes.c_void_p, dict[str, Any]]:
        count = ctypes.c_uint32()
        self._check(self._library.ANeuralNetworks_getDeviceCount(ctypes.byref(count)), "getDeviceCount")
        for index in range(min(count.value, 256)):
            device = ctypes.c_void_p()
            self._check(self._library.ANeuralNetworks_getDevice(index, ctypes.byref(device)), "getDevice")
            type_code = ctypes.c_int32()
            name = ctypes.c_char_p()
            self._check(self._library.ANeuralNetworksDevice_getType(device, ctypes.byref(type_code)), "getDeviceType")
            self._check(self._library.ANeuralNetworksDevice_getName(device, ctypes.byref(name)), "getDeviceName")
            if _DEVICE_TYPES.get(device_type) != type_code.value:
                continue
            row: dict[str, Any] = {
                "index": index,
                "name": name.value.decode("utf-8", errors="replace") if name.value else None,
                "type": device_type,
                "type_code": type_code.value,
            }
            version = ctypes.c_char_p()
            if self._library.ANeuralNetworksDevice_getVersion(device, ctypes.byref(version)) == 0:
                row["driver_version"] = version.value.decode("utf-8", errors="replace") if version.value else None
            feature_level = ctypes.c_int64()
            if self._library.ANeuralNetworksDevice_getFeatureLevel(device, ctypes.byref(feature_level)) == 0:
                row["feature_level"] = feature_level.value
            return device, row
        raise NNAPIUnavailable(f"no NNAPI device of type {device_type!r} is exposed")

    @staticmethod
    def _operand(kind: int, dimensions: tuple[int, ...] = ()) -> _OperandType:
        dims = (ctypes.c_uint32 * len(dimensions))(*dimensions) if dimensions else None
        return _OperandType(kind, len(dimensions), dims, 0.0, 0)

    def _compile(self, operation: str, size: int) -> _CompiledGraph:
        key = (operation, size)
        cached = self._graphs.get(key)
        if cached is not None:
            return cached
        model = ctypes.c_void_p()
        compilation = ctypes.c_void_p()
        try:
            self._check(self._library.ANeuralNetworksModel_create(ctypes.byref(model)), "Model_create")
            self._check(self._library.ANeuralNetworksModel_addOperand(model, ctypes.byref(self._operand(_TENSOR_FLOAT32, (size,)))), "addOperand(input0)")
            self._check(self._library.ANeuralNetworksModel_addOperand(model, ctypes.byref(self._operand(_TENSOR_FLOAT32, (size,)))), "addOperand(input1)")
            if operation in {"add", "sub", "mul", "div"}:
                self._check(self._library.ANeuralNetworksModel_addOperand(model, ctypes.byref(self._operand(_INT32))), "addOperand(activation)")
                activation = ctypes.c_int32(_ACTIVATION_NONE)
                self._check(self._library.ANeuralNetworksModel_setOperandValue(
                    model, 2, ctypes.byref(activation), ctypes.sizeof(activation)), "setOperandValue(activation)")
                output_operand = 3
                operation_inputs = (ctypes.c_uint32 * 3)(0, 1, 2)
            else:
                output_operand = 2
                operation_inputs = (ctypes.c_uint32 * 2)(0, 1)
            self._check(self._library.ANeuralNetworksModel_addOperand(
                model, ctypes.byref(self._operand(_TENSOR_FLOAT32, (size,)))), "addOperand(output)")
            operation_outputs = (ctypes.c_uint32 * 1)(output_operand)
            self._check(self._library.ANeuralNetworksModel_addOperation(
                model, _OPERATION_CODES[operation], len(operation_inputs), operation_inputs,
                1, operation_outputs), "Model_addOperation")
            input_indices = (ctypes.c_uint32 * 2)(0, 1)
            self._check(self._library.ANeuralNetworksModel_identifyInputsAndOutputs(
                model, 2, input_indices, 1, operation_outputs), "identifyInputsAndOutputs")
            self._check(self._library.ANeuralNetworksModel_finish(model), "Model_finish")
            device_array = (ctypes.c_void_p * 1)(self._device.value)
            self._check(self._library.ANeuralNetworksCompilation_createForDevices(
                model, device_array, 1, ctypes.byref(compilation)), "Compilation_createForDevices")
            self._check(self._library.ANeuralNetworksCompilation_setPreference(
                compilation, _PREFER_FAST_SINGLE_ANSWER), "Compilation_setPreference")
            self._check(self._library.ANeuralNetworksCompilation_finish(compilation), "Compilation_finish")
            graph = _CompiledGraph(model, compilation, output_operand)
            self._graphs[key] = graph
            return graph
        except BaseException:
            if compilation.value:
                self._library.ANeuralNetworksCompilation_free(compilation)
            if model.value:
                self._library.ANeuralNetworksModel_free(model)
            raise

    def probe(self) -> dict[str, Any]:
        return {
            "available": True,
            "backend": self.name,
            "device": dict(self.device_info),
            "selected_device_only": True,
            "execution_verified": self.execution_verified,
            "supported_operations": sorted(_OPERATION_CODES),
            "deprecated": True,
            "deprecated_since_android": self.deprecated_since_android,
            "recommended_for_new_projects": self.recommended_for_new_projects,
            "role": "explicit_legacy_compatibility_only",
        }

    def vector_binary(self, operation: str, left: list[float], right: list[float]) -> list[float]:
        if self._closed:
            raise RuntimeError("NNAPI executor is closed")
        if operation not in _OPERATION_CODES:
            raise ValueError(f"unsupported NNAPI binary operation: {operation}")
        if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
            raise ValueError("NNAPI vector operands must be equal-length lists")
        size = len(left)
        if not 1 <= size <= 1_048_576:
            raise ValueError("NNAPI vector size must be in 1..1048576")
        if any(not math.isfinite(value) for value in (*left, *right)):
            raise ValueError("NNAPI operands must be finite")
        if operation == "div" and any(value == 0.0 for value in right):
            raise ZeroDivisionError("NNAPI vector division by zero")
        graph = self._compile(operation, size)
        left_buffer = (ctypes.c_float * size)(*left)
        right_buffer = (ctypes.c_float * size)(*right)
        output_buffer = (ctypes.c_float * size)()
        execution = ctypes.c_void_p()
        self._check(self._library.ANeuralNetworksExecution_create(graph.compilation, ctypes.byref(execution)), "Execution_create")
        try:
            self._check(self._library.ANeuralNetworksExecution_setInput(
                execution, 0, None, ctypes.cast(left_buffer, ctypes.c_void_p), ctypes.sizeof(left_buffer)), "Execution_setInput(0)")
            self._check(self._library.ANeuralNetworksExecution_setInput(
                execution, 1, None, ctypes.cast(right_buffer, ctypes.c_void_p), ctypes.sizeof(right_buffer)), "Execution_setInput(1)")
            self._check(self._library.ANeuralNetworksExecution_setOutput(
                execution, 0, None, ctypes.cast(output_buffer, ctypes.c_void_p), ctypes.sizeof(output_buffer)), "Execution_setOutput")
            self._check(self._library.ANeuralNetworksExecution_compute(execution), "Execution_compute")
            if self._duration_api_available:
                hardware_duration = ctypes.c_uint64()
                driver_duration = ctypes.c_uint64()
                hardware_status = int(self._library.ANeuralNetworksExecution_getDuration(
                    execution, 0, ctypes.byref(hardware_duration),
                ))
                driver_status = int(self._library.ANeuralNetworksExecution_getDuration(
                    execution, 1, ctypes.byref(driver_duration),
                ))
                self.last_device_compute_duration_ns = (
                    int(hardware_duration.value) if hardware_status == 0 else None
                )
                self.last_driver_duration_ns = int(driver_duration.value) if driver_status == 0 else None
            else:
                self.last_device_compute_duration_ns = None
                self.last_driver_duration_ns = None
        finally:
            self._library.ANeuralNetworksExecution_free(execution)
        result = list(output_buffer)
        if any(not math.isfinite(value) for value in result):
            raise ArithmeticError("NNAPI produced a non-finite result")
        self._transfer_metrics["host_upload_count"] += 2
        self._transfer_metrics["host_upload_bytes"] += size * 2 * ctypes.sizeof(ctypes.c_float)
        self._transfer_metrics["readback_count"] += 1
        self._transfer_metrics["readback_bytes"] += size * ctypes.sizeof(ctypes.c_float)
        self.execution_verified = True
        return result

    def binary_op(self, operation: str, left: float, right: float) -> float:
        return self.vector_binary(operation, [left], [right])[0]

    def device_execution_metrics(self) -> dict[str, int | bool | str | None]:
        return {
            "device_compute_duration_supported": self._duration_api_available,
            "device_compute_duration_ns": self.last_device_compute_duration_ns,
            "driver_duration_ns": self.last_driver_duration_ns,
            "duration_source": "ANeuralNetworksExecution_getDuration",
            "scope": "NNAPI reported hardware duration; driver duration is separate; no host/device clock inference",
        }

    def reset_transfer_metrics(self) -> None:
        for key in self._transfer_metrics:
            self._transfer_metrics[key] = 0

    def transfer_metrics(self) -> dict[str, int | str]:
        return {
            **self._transfer_metrics,
            "scope": "host buffers bound to NNAPI execution; driver-internal copies are excluded",
        }

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "device": dict(self.device_info),
                "execution_verified": self.execution_verified,
                "cached_graph_count": len(self._graphs), "closed": self._closed}

    def close(self) -> None:
        if self._closed:
            return
        for graph in self._graphs.values():
            self._library.ANeuralNetworksCompilation_free(graph.compilation)
            self._library.ANeuralNetworksModel_free(graph.model)
        self._graphs.clear()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
