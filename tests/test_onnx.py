from pathlib import Path

import pytest

onnx = pytest.importorskip("onnx")
helper = onnx.helper
TensorProto = onnx.TensorProto

from cookstate.export import inspect_onnx_shape  # noqa: E402


def test_onnx_shape_check(tmp_path: Path):
    input_info = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 224, 224])
    output_info = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 11])
    node = helper.make_node("Flatten", ["images"], ["logits"], axis=1)
    graph = helper.make_graph([node], "shape-test", [input_info], [output_info])
    model = helper.make_model(graph)
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    name, shape = inspect_onnx_shape(path)
    assert name == "images"
    assert shape == ["batch", 3, 224, 224]

