"""Lazy-loaded Phase 1 vision & VLM backbone encoders (DINOv2/v3, MedSigLIP, PanDerm, DermLIP)."""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from dermatofusion.embeddings.registry import BackboneCatalogEntry, get_backbone_entry


@runtime_checkable
class ImageEmbeddingEncoder(Protocol):
    """Protocol implemented by all Phase 1 image embedding encoders."""

    spec: BackboneCatalogEntry
    model_id: str
    img_size: int

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Encode a batch of RGB PIL images into a 2D float32 array `(B, D)`."""
        ...


def _import_torch() -> Any:
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for Phase 1 embedding extraction. "
            "Install training dependencies with `pip install -e '.[train]'`."
        ) from exc


def _resolve_device(torch_mod: Any, device: str) -> str:
    if device == "auto":
        if torch_mod.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    return device


def _resolve_autocast_dtype(torch_mod: Any, device: str, precision: str) -> Any | None:
    if precision == "fp32" or device == "cpu":
        return None
    if precision == "fp16":
        return torch_mod.float16
    if precision == "bf16":
        return torch_mod.bfloat16
    if device.startswith("cuda"):
        is_bf16 = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(is_bf16) and is_bf16():
            return torch_mod.bfloat16
        return torch_mod.float16
    return None


def _autocast_ctx(torch_mod: Any, device: str, amp_dtype: Any | None) -> Any:
    if amp_dtype is None:
        return contextlib.nullcontext()
    device_type = "cuda" if device.startswith("cuda") else device
    return torch_mod.amp.autocast(device_type=device_type, dtype=amp_dtype)


def _wrap_hub_error(exc: Exception, spec: BackboneCatalogEntry, model_id: str) -> RuntimeError:
    msg = str(exc)
    lower = msg.lower()
    if any(tok in lower for tok in ("401", "403", "gated", "unauthorized", "token", "access")):
        return RuntimeError(
            f"Failed to load gated model '{model_id}' ({spec.key}, license={spec.weight_license}). "
            f"Accept the license terms on Hugging Face and set HF_TOKEN / `huggingface-cli login`. "
            f"Original error: {msg}"
        )
    return RuntimeError(f"Failed to load model '{model_id}' ({spec.key}): {msg}")


def _ensure_2d_float32(output: Any, batch_size: int) -> np.ndarray:
    if hasattr(output, "detach"):
        arr = output.detach().float().cpu().numpy()
    else:
        arr = np.asarray(output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, 0, :]
    if arr.ndim != 2 or arr.shape[0] != batch_size:
        raise ValueError(
            f"Expected 2D embedding array with batch_size={batch_size}, got shape {arr.shape}."
        )
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError("Encoder produced non-finite (NaN/Inf) embedding values.")
    return arr_f32


class TimmEncoder:
    """timm-backed vision encoder (e.g. DINOv2-Large with 4 registers)."""

    def __init__(
        self,
        spec: BackboneCatalogEntry,
        *,
        model_id: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        img_size: int | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_model_id
        self.img_size = img_size or spec.default_img_size
        self._torch = _import_torch()
        self.device = _resolve_device(self._torch, device)
        self._amp_dtype = _resolve_autocast_dtype(self._torch, self.device, precision)

        try:
            timm = importlib.import_module("timm")
            timm_data = importlib.import_module("timm.data")
        except ImportError as exc:
            raise ImportError(
                "timm is required for this backbone. Install `pip install -e '.[train]'`."
            ) from exc

        try:
            try:
                model = timm.create_model(
                    self.model_id,
                    pretrained=True,
                    num_classes=0,
                    dynamic_img_size=True,
                )
            except TypeError:
                model = timm.create_model(self.model_id, pretrained=True, num_classes=0)
            model.eval()
            model.to(self.device)
            data_cfg = dict(timm_data.resolve_model_data_config(model))
            data_cfg["input_size"] = (3, self.img_size, self.img_size)
            self._transform = timm_data.create_transform(**data_cfg, is_training=False)
            self._model = model
        except Exception as exc:
            raise _wrap_hub_error(exc, spec, self.model_id) from exc

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        tensors = [self._transform(img.convert("RGB")) for img in images]
        batch = self._torch.stack(tensors, dim=0).to(self.device)
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._model(batch)
        return _ensure_2d_float32(feats, len(images))


class TransformersViTEncoder:
    """Hugging Face transformers AutoModel vision encoder (e.g. DINOv3-Large)."""

    def __init__(
        self,
        spec: BackboneCatalogEntry,
        *,
        model_id: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        img_size: int | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_model_id
        self.img_size = img_size or spec.default_img_size
        self._torch = _import_torch()
        self.device = _resolve_device(self._torch, device)
        self._amp_dtype = _resolve_autocast_dtype(self._torch, self.device, precision)

        try:
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise ImportError(
                "transformers is required for this backbone. Install `pip install -e '.[train]'`."
            ) from exc

        try:
            self._processor = transformers.AutoImageProcessor.from_pretrained(self.model_id)
            model = transformers.AutoModel.from_pretrained(self.model_id)
            model.eval()
            model.to(self.device)
            self._model = model
        except Exception as exc:
            raise _wrap_hub_error(exc, spec, self.model_id) from exc

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        rgb_images = [img.convert("RGB") for img in images]
        proc_kwargs: dict[str, Any] = {"images": rgb_images, "return_tensors": "pt"}
        if self.img_size != self.spec.default_img_size:
            proc_kwargs["size"] = {"height": self.img_size, "width": self.img_size}
        inputs = self._processor(**proc_kwargs)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            outputs = self._model(**inputs)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return _ensure_2d_float32(pooled, len(images))


class MedSigLIPEncoder:
    """Google MedSigLIP-448 dual image/text encoder via transformers AutoModel."""

    def __init__(
        self,
        spec: BackboneCatalogEntry,
        *,
        model_id: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        img_size: int | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_model_id
        self.img_size = img_size or spec.default_img_size
        self._torch = _import_torch()
        self.device = _resolve_device(self._torch, device)
        self._amp_dtype = _resolve_autocast_dtype(self._torch, self.device, precision)

        try:
            transformers = importlib.import_module("transformers")
        except ImportError as exc:
            raise ImportError(
                "transformers is required for MedSigLIP. Install `pip install -e '.[train]'`."
            ) from exc

        try:
            self._processor = transformers.AutoProcessor.from_pretrained(self.model_id)
            model = transformers.AutoModel.from_pretrained(self.model_id)
            model.eval()
            model.to(self.device)
            self._model = model
        except Exception as exc:
            raise _wrap_hub_error(exc, spec, self.model_id) from exc

    @staticmethod
    def _unwrap_features(out: Any) -> Any:
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        return out

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        rgb_images = [img.convert("RGB") for img in images]
        inputs = self._processor(images=rgb_images, return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._unwrap_features(self._model.get_image_features(**inputs))
        return _ensure_2d_float32(feats, len(images))

    def encode_text_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Encode dermatology concept prompts into the shared MedSigLIP embedding space."""
        if not texts:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        inputs = self._processor(text=list(texts), padding="max_length", return_tensors="pt")
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._unwrap_features(self._model.get_text_features(**inputs))
        return _ensure_2d_float32(feats, len(texts))


class OpenClipEncoder:
    """OpenCLIP-backed dermatology VLM encoder (e.g. DermLIP PanDerm-base / ViT-B/16)."""

    def __init__(
        self,
        spec: BackboneCatalogEntry,
        *,
        model_id: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        img_size: int | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_model_id
        self.img_size = img_size or spec.default_img_size
        self._torch = _import_torch()
        self.device = _resolve_device(self._torch, device)
        self._amp_dtype = _resolve_autocast_dtype(self._torch, self.device, precision)

        try:
            open_clip = importlib.import_module("open_clip")
        except ImportError as exc:
            raise ImportError(
                "open-clip-torch is required for DermLIP. Install `pip install -e '.[train]'`."
            ) from exc

        try:
            model, _, preprocess = open_clip.create_model_and_transforms(self.model_id)
            model.eval()
            model.to(self.device)
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = open_clip.get_tokenizer(self.model_id)
        except Exception as exc:
            raise _wrap_hub_error(exc, spec, self.model_id) from exc

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        tensors = [self._preprocess(img.convert("RGB")) for img in images]
        batch = self._torch.stack(tensors, dim=0).to(self.device)
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._model.encode_image(batch)
        return _ensure_2d_float32(feats, len(images))

    def encode_text_batch(self, texts: Sequence[str]) -> np.ndarray:
        """Encode dermatology ontology prompts into the shared DermLIP embedding space."""
        if not texts:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        tokens = self._tokenizer(list(texts)).to(self.device)
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._model.encode_text(tokens)
        return _ensure_2d_float32(feats, len(texts))


class PanDermEncoder:
    """PanDerm-Large encoder using official SiyuanYan1/PanDerm repo + .pth checkpoint."""

    def __init__(
        self,
        spec: BackboneCatalogEntry,
        *,
        model_id: str | None = None,
        device: str = "auto",
        precision: str = "auto",
        img_size: int | None = None,
        checkpoint_path: Path | None = None,
        panderm_repo: Path | None = None,
    ) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_model_id
        self.img_size = img_size or spec.default_img_size
        self._delegate: OpenClipEncoder | None = None

        if self.model_id.startswith("hf-hub:"):
            self._delegate = OpenClipEncoder(
                spec,
                model_id=self.model_id,
                device=device,
                precision=precision,
                img_size=self.img_size,
            )
            return

        if checkpoint_path is None or not checkpoint_path.is_file():
            raise ValueError(
                f"PanDerm native checkpoint '{checkpoint_path}' is missing. "
                "Provide --checkpoint <panderm_ll_data6_checkpoint-499.pth> and "
                "--panderm-repo <path/to/SiyuanYan1/PanDerm>, or use `--backbone dermlip` "
                "for HF-native PanDerm-base DermLIP weights."
            )
        if panderm_repo is None or not (panderm_repo / "classification").is_dir():
            raise ValueError(
                f"PanDerm repository path '{panderm_repo}' must point to a clone of "
                "SiyuanYan1/PanDerm containing `classification/`."
            )

        self._torch = _import_torch()
        self.device = _resolve_device(self._torch, device)
        self._amp_dtype = _resolve_autocast_dtype(self._torch, self.device, precision)

        cls_dir = str((panderm_repo / "classification").resolve())
        added = cls_dir not in sys.path
        if added:
            sys.path.insert(0, cls_dir)
        try:
            models_mod = importlib.import_module("models")

            class _PanDermArgs:
                pretrained_checkpoint = str(checkpoint_path)

            model, eval_transform = models_mod.get_encoder(
                _PanDermArgs(), model_name=self.model_id
            )
            model.eval()
            model.to(self.device)
            self._model = model
            self._transform = eval_transform
        finally:
            if added and cls_dir in sys.path:
                sys.path.remove(cls_dir)

    def encode_pil_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if self._delegate is not None:
            return self._delegate.encode_pil_batch(images)
        if not images:
            return np.empty((0, self.spec.expected_dim), dtype=np.float32)
        tensors = [self._transform(img.convert("RGB")) for img in images]
        batch = self._torch.stack(tensors, dim=0).to(self.device)
        with self._torch.inference_mode(), _autocast_ctx(self._torch, self.device, self._amp_dtype):
            feats = self._model.forward_features(batch, is_train=False)
        return _ensure_2d_float32(feats, len(images))


def build_encoder(
    backbone_key: str,
    *,
    model_id: str | None = None,
    device: str = "auto",
    precision: str = "auto",
    img_size: int | None = None,
    checkpoint_path: Path | None = None,
    panderm_repo: Path | None = None,
) -> ImageEmbeddingEncoder:
    """Instantiate a Phase 1 image embedding encoder from BACKBONE_CATALOG."""
    spec = get_backbone_entry(backbone_key)
    resolved_model_id = model_id or spec.default_model_id

    if spec.backend == "timm" or (
        spec.key == "dinov3_large" and resolved_model_id.startswith("hf-hub:timm/")
    ):
        return TimmEncoder(
            spec,
            model_id=resolved_model_id,
            device=device,
            precision=precision,
            img_size=img_size,
        )
    if spec.backend == "transformers_vit":
        return TransformersViTEncoder(
            spec,
            model_id=resolved_model_id,
            device=device,
            precision=precision,
            img_size=img_size,
        )
    if spec.backend == "transformers_siglip":
        return MedSigLIPEncoder(
            spec,
            model_id=resolved_model_id,
            device=device,
            precision=precision,
            img_size=img_size,
        )
    if spec.backend == "open_clip":
        return OpenClipEncoder(
            spec,
            model_id=resolved_model_id,
            device=device,
            precision=precision,
            img_size=img_size,
        )
    if spec.backend == "panderm":
        return PanDermEncoder(
            spec,
            model_id=resolved_model_id,
            device=device,
            precision=precision,
            img_size=img_size,
            checkpoint_path=checkpoint_path,
            panderm_repo=panderm_repo,
        )
    raise ValueError(f"Unsupported backend: {spec.backend}")
