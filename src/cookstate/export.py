from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from torch import nn

from .models import create_timm_model
from .utils import write_json


class ArrayCalibrationReader(CalibrationDataReader):
    """Feed a fixed training-only image tensor to ONNX Runtime calibration."""

    def __init__(self, input_name: str, batches: list[np.ndarray]) -> None:
        self.input_name = input_name
        self.iterator = iter([{input_name: batch} for batch in batches])

    def get_next(self):
        return next(self.iterator, None)


def inspect_onnx_shape(path: str | Path) -> tuple[str, list[int | str]]:
    """Validate an ONNX graph and return its first input name and shape."""
    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    tensor = model.graph.input[0]
    dimensions: list[int | str] = []
    for dimension in tensor.type.tensor_type.shape.dim:
        dimensions.append(dimension.dim_param or int(dimension.dim_value))
    return tensor.name, dimensions


def export_checkpoint(
    checkpoint_path: str | Path,
    output_path: str | Path,
    image_size: int = 224,
    opset: int = 17,
) -> Path:
    """Export a fine-tuned checkpoint with a dynamic batch axis and validate it."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = create_timm_model(checkpoint["model_name"], len(checkpoint["labels"]), False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        sample,
        destination,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    inspect_onnx_shape(destination)
    return destination


def export_model(
    model: nn.Module,
    output_path: str | Path,
    image_size: int = 224,
    opset: int = 17,
) -> Path:
    """Export an arbitrary selected classifier with a dynamic batch axis."""
    model.eval().cpu()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.randn(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        sample,
        destination,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    inspect_onnx_shape(destination)
    return destination


class ProbeClassifier(nn.Module):
    """Compose a frozen visual encoder with a fitted sklearn linear head."""

    def __init__(self, encoder: nn.Module, coefficients: np.ndarray, intercept: np.ndarray) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(coefficients.shape[1], coefficients.shape[0])
        self.head.weight.data.copy_(torch.from_numpy(coefficients).float())
        self.head.bias.data.copy_(torch.from_numpy(intercept).float())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(inputs))


def compare_model_onnx(model: nn.Module, onnx_path: str | Path, samples: np.ndarray) -> float:
    """Return maximum absolute logits difference for a provided PyTorch model."""
    model.eval().cpu()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(torch.from_numpy(samples)).numpy()
    actual = session.run(None, {session.get_inputs()[0].name: samples})[0]
    return float(np.max(np.abs(expected - actual)))


def onnx_predictions(path: str | Path, samples: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Run deterministic ONNX predictions in bounded batches."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    predictions = []
    for start in range(0, len(samples), batch_size):
        logits = session.run(None, {name: samples[start : start + batch_size]})[0]
        predictions.extend(logits.argmax(axis=1).tolist())
    return np.asarray(predictions)


def compare_torch_onnx(
    checkpoint_path: str | Path, onnx_path: str | Path, samples: np.ndarray
) -> float:
    """Return the maximum absolute logit difference on a fixed sample."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = create_timm_model(checkpoint["model_name"], len(checkpoint["labels"]), False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    with torch.inference_mode():
        expected = model(torch.from_numpy(samples)).numpy()
    actual = session.run(None, {input_name: samples})[0]
    return float(np.max(np.abs(expected - actual)))


def quantize_int8(
    fp32_path: str | Path, int8_path: str | Path, calibration_batches: list[np.ndarray]
) -> Path:
    """Perform static INT8 quantization using training-only calibration inputs."""
    input_name, _ = inspect_onnx_shape(fp32_path)
    destination = Path(int8_path)
    quantize_static(
        str(fp32_path),
        str(destination),
        ArrayCalibrationReader(input_name, calibration_batches),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    inspect_onnx_shape(destination)
    return destination


def quantize_dynamic_int8(fp32_path: str | Path, int8_path: str | Path) -> Path:
    """Apply weight-only dynamic INT8 quantization as the documented fallback."""
    destination = Path(int8_path)
    quantize_dynamic(str(fp32_path), str(destination), weight_type=QuantType.QInt8)
    inspect_onnx_shape(destination)
    return destination


def save_export_report(
    destination: str | Path,
    fp32_path: str | Path,
    int8_path: str | Path,
    max_logit_difference: float,
    threshold: float,
) -> None:
    """Persist graph sizes and the measured PyTorch-to-ONNX equivalence result."""
    write_json(
        destination,
        {
            "fp32_size_mb": Path(fp32_path).stat().st_size / 1_000_000,
            "int8_size_mb": Path(int8_path).stat().st_size / 1_000_000,
            "pytorch_onnx_max_absolute_logit_difference": max_logit_difference,
            "equivalence_threshold": threshold,
            "equivalence_passed": max_logit_difference <= threshold,
        },
    )

