"""ONNX FP32 export and strict numerical parity verification for Phase 2 ConvNeXtV2 models."""

from __future__ import annotations

import importlib
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from dermatofusion.data.webdataset_shards import _atomic_write_text
from dermatofusion.embeddings.store import sha256_file


class OnnxExportReport(BaseModel):
    """Parity and integrity report for an exported Phase 2 ONNX model."""

    onnx_path: str
    onnx_sha256: str
    size_bytes: int
    img_size: int
    opset_version: int
    max_abs_diff: float
    mean_abs_diff: float
    parity_passed: bool


def _import_torch_and_ort() -> tuple[Any, Any]:
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for ONNX export. Install `pip install -e '.[train]'`."
        ) from exc
    try:
        ort_mod = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for ONNX parity verification. "
            "Install `pip install -e '.[train]'`."
        ) from exc
    return torch_mod, ort_mod


def _to_logits_numpy(out: Any, torch_mod: Any) -> np.ndarray:
    if isinstance(out, torch_mod.Tensor):
        arr = out.detach().cpu().float().numpy()
    else:
        arr = np.asarray(out, dtype=np.float32)
    return arr.reshape(-1)


def export_convnext_to_onnx(
    model: Any,
    output_path: Path,
    *,
    img_size: int = 384,
    opset_version: int = 17,
    tolerance: float = 1e-4,
    n_parity_samples: int = 4,
    seed: int = 42,
    strict: bool = True,
) -> OnnxExportReport:
    """Export an eval PyTorch binary classifier to ONNX and verify CPU parity <= tolerance."""
    torch_mod, ort_mod = _import_torch_and_ort()
    if n_parity_samples <= 0:
        raise ValueError("n_parity_samples must be > 0")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be > 0.0")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = output_path.with_name(f"{output_path.name}.tmp")
    tmp_onnx.unlink(missing_ok=True)

    cpu_model = model.to("cpu").float()
    cpu_model.eval()

    rng = np.random.default_rng(seed)
    x_np = rng.normal(0.0, 1.0, size=(n_parity_samples, 3, img_size, img_size)).astype(np.float32)
    x_torch = torch_mod.from_numpy(x_np)

    with torch_mod.inference_mode():
        pt_logits = _to_logits_numpy(cpu_model(x_torch), torch_mod)
        pt_probs = 1.0 / (1.0 + np.exp(-np.clip(pt_logits, -40.0, 40.0)))

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["image"],
        "output_names": ["logits"],
        "dynamic_axes": {"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    }
    try:
        if "dynamo" in inspect.signature(torch_mod.onnx.export).parameters:
            export_kwargs["dynamo"] = False
    except (TypeError, ValueError):
        pass

    torch_mod.onnx.export(cpu_model, (x_torch,), str(tmp_onnx), **export_kwargs)
    os.replace(tmp_onnx, output_path)

    sess = ort_mod.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"image": x_np})[0]
    ort_logits = np.asarray(ort_out, dtype=np.float32).reshape(-1)
    ort_probs = 1.0 / (1.0 + np.exp(-np.clip(ort_logits, -40.0, 40.0)))

    abs_diff = np.abs(pt_probs - ort_probs)
    max_abs = float(np.max(abs_diff))
    mean_abs = float(np.mean(abs_diff))
    passed = max_abs <= tolerance

    report = OnnxExportReport(
        onnx_path=str(output_path),
        onnx_sha256=sha256_file(output_path),
        size_bytes=int(output_path.stat().st_size),
        img_size=img_size,
        opset_version=opset_version,
        max_abs_diff=round(max_abs, 8),
        mean_abs_diff=round(mean_abs, 8),
        parity_passed=passed,
    )
    report_path = output_path.with_name(f"{output_path.stem}_onnx_export_report.json")
    _atomic_write_text(report_path, report.model_dump_json(indent=2))

    if strict and not passed:
        raise ValueError(
            f"ONNX parity check failed: max_abs_diff={max_abs:.6e} > tolerance={tolerance:.6e}"
        )
    return report


def export_checkpoint_to_onnx(
    checkpoint_path: Path,
    output_path: Path,
    *,
    model_name: str = "convnextv2_base.fcmae_ft_in22k_in1k_384",
    img_size: int = 384,
    opset_version: int = 17,
    tolerance: float = 1e-4,
    strict: bool = True,
) -> OnnxExportReport:
    """Load a saved PyTorch checkpoint into timm ConvNeXtV2 and export to ONNX."""
    torch_mod, _ = _import_torch_and_ort()
    try:
        timm = importlib.import_module("timm")
    except ImportError as exc:
        raise ImportError(
            "timm is required for ConvNeXtV2 export. Install `pip install -e '.[train]'`."
        ) from exc

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch_mod.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    state_dict = (
        ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    )
    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(state_dict)
    model.eval()
    return export_convnext_to_onnx(
        model,
        output_path,
        img_size=img_size,
        opset_version=opset_version,
        tolerance=tolerance,
        strict=strict,
    )
