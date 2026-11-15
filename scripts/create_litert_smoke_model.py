"""Create a minimal one-input float32 TFLite ADD model for accelerator smoke tests."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path


def _int32_vector(builder, values):
    builder.StartVector(4, len(values), 4)
    for value in reversed(values):
        builder.PrependInt32(int(value))
    return builder.EndVector()


def _offset_vector(builder, values):
    builder.StartVector(4, len(values), 4)
    for value in reversed(values):
        builder.PrependUOffsetTRelative(value)
    return builder.EndVector()


def build_smoke_model() -> bytes:
    try:
        import flatbuffers
        importlib.import_module("tflite")
    except ImportError as exc:
        raise RuntimeError(
            "Smoke-model generation requires flatbuffers and tflite; "
            "install the pinned CI dependencies from the project workflow."
        ) from exc

    modules = {
        name: importlib.import_module(f"tflite.{name}")
        for name in (
            "Model", "OperatorCode", "SubGraph", "Tensor", "Operator",
            "Buffer", "AddOptions", "BuiltinOptions", "BuiltinOperator",
            "TensorType", "ActivationFunctionType",
        )
    }
    builder = flatbuffers.Builder(1024)
    tflite_model = modules["Model"]
    operator_code = modules["OperatorCode"]
    subgraph = modules["SubGraph"]
    tensor = modules["Tensor"]
    operator = modules["Operator"]
    buffer = modules["Buffer"]
    add_options = modules["AddOptions"]

    # Both operator inputs point to the same [1, 2] tensor; output = input + input.
    tensors = []
    for name in ("input", "output"):
        name_offset = builder.CreateString(name)
        shape = _int32_vector(builder, [1, 2])
        tensor.TensorStart(builder)
        tensor.TensorAddShape(builder, shape)
        tensor.TensorAddType(builder, modules["TensorType"].TensorType.FLOAT32)
        tensor.TensorAddBuffer(builder, 0)
        tensor.TensorAddName(builder, name_offset)
        tensors.append(tensor.TensorEnd(builder))

    options = add_options.AddOptionsStart(builder)
    add_options.AddOptionsAddFusedActivationFunction(
        builder, modules["ActivationFunctionType"].ActivationFunctionType.NONE
    )
    add_options.AddOptionsAddPotScaleInt16(builder, True)
    options = add_options.AddOptionsEnd(builder)

    operator_inputs = _int32_vector(builder, [0, 0])
    operator_outputs = _int32_vector(builder, [1])
    operator.OperatorStart(builder)
    operator.OperatorAddOpcodeIndex(builder, 0)
    operator.OperatorAddInputs(builder, operator_inputs)
    operator.OperatorAddOutputs(builder, operator_outputs)
    operator.OperatorAddBuiltinOptionsType(
        builder, modules["BuiltinOptions"].BuiltinOptions.AddOptions
    )
    operator.OperatorAddBuiltinOptions(builder, options)
    operator_offset = operator.OperatorEnd(builder)

    tensors_vector = _offset_vector(builder, tensors)
    inputs_vector = _int32_vector(builder, [0])
    outputs_vector = _int32_vector(builder, [1])
    operators_vector = _offset_vector(builder, [operator_offset])
    graph_name = builder.CreateString("dcm01_accelerator_smoke_add")
    subgraph.SubGraphStart(builder)
    subgraph.SubGraphAddTensors(builder, tensors_vector)
    subgraph.SubGraphAddInputs(builder, inputs_vector)
    subgraph.SubGraphAddOutputs(builder, outputs_vector)
    subgraph.SubGraphAddOperators(builder, operators_vector)
    subgraph.SubGraphAddName(builder, graph_name)
    subgraph_offset = subgraph.SubGraphEnd(builder)

    operator_code.OperatorCodeStart(builder)
    operator_code.OperatorCodeAddDeprecatedBuiltinCode(
        builder, modules["BuiltinOperator"].BuiltinOperator.ADD
    )
    operator_code.OperatorCodeAddVersion(builder, 1)
    operator_code.OperatorCodeAddBuiltinCode(
        builder, modules["BuiltinOperator"].BuiltinOperator.ADD
    )
    operator_code_offset = operator_code.OperatorCodeEnd(builder)

    buffer.BufferStart(builder)
    buffer_offset = buffer.BufferEnd(builder)
    operator_codes_vector = _offset_vector(builder, [operator_code_offset])
    subgraphs_vector = _offset_vector(builder, [subgraph_offset])
    buffers_vector = _offset_vector(builder, [buffer_offset])
    description = builder.CreateString(
        "DC-M01 accelerator path smoke test: one float32 ADD operator"
    )
    tflite_model.ModelStart(builder)
    tflite_model.ModelAddVersion(builder, 3)
    tflite_model.ModelAddOperatorCodes(builder, operator_codes_vector)
    tflite_model.ModelAddSubgraphs(builder, subgraphs_vector)
    tflite_model.ModelAddDescription(builder, description)
    tflite_model.ModelAddBuffers(builder, buffers_vector)
    model_offset = tflite_model.ModelEnd(builder)
    builder.Finish(model_offset, file_identifier=b"TFL3")
    return bytes(builder.Output())


def modules_add_options_tag() -> int:
    module = importlib.import_module("tflite.BuiltinOptions")
    return module.BuiltinOptions.AddOptions


def validate_smoke_model(model_bytes: bytes) -> dict[str, object]:
    if len(model_bytes) < 8 or model_bytes[4:8] != b"TFL3":
        raise ValueError("smoke model is missing the TFLite FlatBuffer identifier")
    model_module = importlib.import_module("tflite.Model")
    model = model_module.Model.GetRootAs(model_bytes, 0)
    if model.Version() != 3 or model.SubgraphsLength() != 1:
        raise ValueError("generated smoke model has an invalid TFLite root")
    graph = model.Subgraphs(0)
    if graph.TensorsLength() != 2 or graph.InputsLength() != 1 or graph.OutputsLength() != 1:
        raise ValueError("smoke model must have one input and one output tensor")
    input_tensor = graph.Tensors(graph.Inputs(0))
    output_tensor = graph.Tensors(graph.Outputs(0))
    if input_tensor.Type() != 0 or output_tensor.Type() != 0:
        raise ValueError("smoke model tensors must be float32")
    shape = [input_tensor.Shape(i) for i in range(input_tensor.ShapeLength())]
    output_shape = [output_tensor.Shape(i) for i in range(output_tensor.ShapeLength())]
    if shape != [1, 2] or output_shape != [1, 2]:
        raise ValueError("smoke model tensor shape mismatch")
    if graph.OperatorsLength() != 1:
        raise ValueError("smoke model must contain exactly one operator")
    op = graph.Operators(0)
    if op.InputsLength() != 2 or op.Inputs(0) != 0 or op.Inputs(1) != 0:
        raise ValueError("smoke ADD operator inputs are invalid")
    if op.OutputsLength() != 1 or op.Outputs(0) != 1:
        raise ValueError("smoke ADD operator output is invalid")
    if op.BuiltinOptionsType() != modules_add_options_tag():
        raise ValueError("smoke model does not carry AddOptions")
    if model.OperatorCodesLength() != 1 or model.OperatorCodes(0).BuiltinCode() != 0:
        raise ValueError("smoke model operator code is not TFLite ADD")
    return {
        "format": "TFLite",
        "model_version": model.Version(),
        "operator": "ADD",
        "input_shape": shape,
        "output_shape": output_shape,
        "input_dtype": "float32",
        "output_dtype": "float32",
        "input_elements": 2,
        "semantics": "output = input + input",
        "sha256": hashlib.sha256(model_bytes).hexdigest(),
        "size_bytes": len(model_bytes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_bytes = build_smoke_model()
    metadata = validate_smoke_model(model_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(model_bytes)
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
