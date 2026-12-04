"""Phase 2 ConvNeXtV2-Base fine-tuning on 512px WebDataset .tar shards with resume & ONNX export."""

from __future__ import annotations

import importlib
import io
import math
import os
import shutil
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from dermatofusion.data.dedup import DedupAuditResult, SplitManifest
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.webdataset_shards import _atomic_copy_file, _atomic_write_text
from dermatofusion.embeddings.encoders import (
    _autocast_ctx,
    _resolve_autocast_dtype,
    _resolve_device,
)
from dermatofusion.embeddings.store import sha256_file
from dermatofusion.eval.metrics import safe_auroc
from dermatofusion.phase1.calibration import (
    apply_temperature_scaling_array,
    fit_temperature_scaling,
)
from dermatofusion.phase2.onnx_export import export_convnext_to_onnx
from dermatofusion.provenance import ProvenanceGuard, TrackConfig, WeightLicense


class ConvNeXtTrainConfig(BaseModel):
    """Hyperparameters and runtime configuration for Phase 2 ConvNeXtV2-Base fine-tuning."""

    model_name: str = "convnextv2_base.fcmae_ft_in22k_in1k_384"
    img_size: int = 384
    epochs: int = 6
    batch_size: int = 16
    grad_accum_steps: int = 2
    backbone_lr: float = 3e-5
    head_lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_checkpointing: bool = True
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    seed: int = 42
    num_workers: int = 2
    val_fraction: float = 0.15
    exclude_train_sites: list[str] = Field(default_factory=list)
    hard_mimic_weight: float = 1.0
    val_mode: Literal["patient_group", "cross_site"] = "patient_group"
    val_min_site_positives: int = 20
    val_num_sites: int = 2
    calibrate_prior_bias: bool = False
    use_scale_jitter: bool = False
    max_train_samples: int | None = None
    max_test_samples: int | None = None


class FoldConvNeXtResult(BaseModel):
    """Per-fold Phase 2 ConvNeXtV2-Base training, calibration, and ONNX export summary."""

    fold_name: str
    holdout_site: str
    n_train: int
    n_val: int
    n_test: int
    epochs_completed: int
    best_val_auroc: float
    test_auroc: float | None = None
    test_auprc: float | None = None
    test_hard_biopsy_auroc: float | None = None
    calibration_temperature: float = 1.0
    calibration_bias: float = 0.0
    val_sites: list[str] = Field(default_factory=list)
    checkpoint_path: str
    checkpoint_sha256: str
    onnx_path: str | None = None
    onnx_max_abs_diff: float | None = None
    predictions_path: str | None = None
    val_predictions_path: str | None = None


class Phase2ConvNeXtReport(BaseModel):
    """Aggregate Phase 2 ConvNeXtV2-Base report across all trained folds."""

    track_id: str
    eval_protocol: str
    model_name: str
    weight_license: WeightLicense = WeightLicense.MIT
    img_size: int
    redistributable_weights: bool
    folds: list[FoldConvNeXtResult] = Field(default_factory=list)
    macro_test_auroc: float | None = None


def index_shard_images(shards_dir: Path) -> dict[str, tuple[Path, int, int]]:
    """Scan WebDataset .tar headers once and map `isic_id -> (tar_path, offset_data, size)`."""
    tar_paths = sorted(shards_dir.glob("shard-*.tar"))
    if not tar_paths:
        raise FileNotFoundError(f"No shard-*.tar files found in {shards_dir}")
    index: dict[str, tuple[Path, int, int]] = {}
    for tp in tar_paths:
        with tarfile.open(tp, "r") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".jpg"):
                    isic_id = Path(member.name[:-4]).name
                    index[isic_id] = (tp, int(member.offset_data), int(member.size))
    return index


def _split_train_val_indices(
    records: Sequence[ISICRecord],
    y: np.ndarray,
    *,
    group_id_by_isic: dict[str, str] | None,
    val_fraction: float,
    val_mode: Literal["patient_group", "cross_site"] = "patient_group",
    val_min_site_positives: int = 20,
    val_num_sites: int = 2,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if val_mode == "cross_site":
        by_site: dict[str, list[int]] = {}
        for idx, rec in enumerate(records):
            by_site.setdefault(rec.hospital_cluster, []).append(idx)
        qualifying: list[tuple[int, int, str, list[int]]] = []
        for s_name, idxs in by_site.items():
            ys = y[idxs]
            n_mal = int(np.sum(ys == 1))
            if n_mal >= val_min_site_positives and np.any(ys == 0):
                qualifying.append((n_mal, len(idxs), s_name, idxs))
        if len(qualifying) >= val_num_sites + 1:
            qualifying.sort(key=lambda item: (item[0], item[1], item[2]))
            va_sites = {item[2] for item in qualifying[:val_num_sites]}
            tr_list = [
                idx for idx, rec in enumerate(records) if rec.hospital_cluster not in va_sites
            ]
            va_list = [
                idx for idx, rec in enumerate(records) if rec.hospital_cluster in va_sites
            ]
            tr_arr = np.asarray(tr_list, dtype=np.int64)
            va_arr = np.asarray(va_list, dtype=np.int64)
            if (
                len(tr_arr) > 0
                and len(va_arr) > 0
                and len(np.unique(y[tr_arr])) >= 2
                and len(np.unique(y[va_arr])) >= 2
                and int(np.sum(y[tr_arr] == 1)) >= int(0.5 * int(np.sum(y == 1)))
            ):
                return tr_arr, va_arr

    n_splits = max(2, round(1.0 / max(0.05, min(0.5, val_fraction))))
    if group_id_by_isic:
        groups = np.array([group_id_by_isic.get(r.isic_id, f"isic:{r.isic_id}") for r in records])
        n_pos_g = len(set(groups[y == 1].tolist()))
        n_neg_g = len(set(groups[y == 0].tolist()))
        eff = min(n_splits, n_pos_g, n_neg_g)
        if eff >= 2:
            sgkf = StratifiedGroupKFold(n_splits=eff, shuffle=True, random_state=seed)
            tr_idx, va_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
            if len(np.unique(y[tr_idx])) >= 2 and len(np.unique(y[va_idx])) >= 2:
                return np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64)
    eff_skf = min(n_splits, int(np.sum(y == 1)), int(np.sum(y == 0)))
    if eff_skf < 2:
        raise ValueError("Insufficient positive/negative samples for train/val split.")
    skf = StratifiedKFold(n_splits=eff_skf, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(skf.split(np.zeros(len(y)), y))
    return np.asarray(tr_idx, dtype=np.int64), np.asarray(va_idx, dtype=np.int64)


def _save_cnn_predictions_parquet(
    path: Path,
    isic_ids: Sequence[str],
    y_true: np.ndarray,
    cnn_raw_prob: np.ndarray,
    cnn_cal_prob: np.ndarray,
    *,
    is_melanoma: Sequence[bool] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    data: dict[str, Any] = {
        "isic_id": list(isic_ids),
        "y_malignant": [int(v) for v in y_true.tolist()],
        "cnn_raw_prob": [float(v) for v in cnn_raw_prob.tolist()],
        "cnn_cal_prob": [float(v) for v in cnn_cal_prob.tolist()],
    }
    if is_melanoma is not None:
        data["is_melanoma"] = [bool(v) for v in is_melanoma]
    table = pa.table(data)
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def _atomic_torch_save(torch_mod: Any, obj: Any, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    torch_mod.save(obj, str(tmp))
    os.replace(tmp, dst)


def _make_tar_dataset_class(torch_mod: Any) -> type[Any]:
    class _TarImageDataset(torch_mod.utils.data.Dataset):
        def __init__(
            self,
            items: Sequence[tuple[str, int] | tuple[str, int, float]],
            image_index: dict[str, tuple[Path, int, int]],
            transform: Any,
        ) -> None:
            self._items = list(items)
            self._image_index = image_index
            self._transform = transform
            self._file_handles: dict[Path, Any] = {}

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> tuple[Any, Any, Any]:
            item = self._items[idx]
            if len(item) == 3:
                isic_id, label, weight = item
            else:
                isic_id, label = item
                weight = 1.0
            tar_path, offset, size = self._image_index[isic_id]
            fh = self._file_handles.get(tar_path)
            if fh is None:
                fh = open(tar_path, "rb")  # noqa: SIM115
                self._file_handles[tar_path] = fh
            fh.seek(offset)
            raw = fh.read(size)
            with Image.open(io.BytesIO(raw)) as img:
                rgb = img.convert("RGB")
                tensor = self._transform(rgb)
            return tensor, np.float32(label), np.float32(weight)

        def __del__(self) -> None:
            for fh in getattr(self, "_file_handles", {}).values():
                try:
                    fh.close()
                except Exception:
                    pass

    return _TarImageDataset


def _build_optimizer_param_groups(
    model: Any,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Separate head vs backbone and decay vs no-decay parameter groups safely."""
    body_decay: list[Any] = []
    body_no_decay: list[Any] = []
    head_decay: list[Any] = []
    head_no_decay: list[Any] = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = pname.startswith("head.") or pname in {"fc.weight", "fc.bias"}
        no_decay = (
            getattr(param, "ndim", 2) <= 1
            or pname.endswith(".bias")
            or "norm" in pname
            or "grn" in pname
        )
        if is_head:
            (head_no_decay if no_decay else head_decay).append(param)
        else:
            (body_no_decay if no_decay else body_decay).append(param)
    groups: list[dict[str, Any]] = []
    for params, lr, wd in (
        (body_decay, backbone_lr, weight_decay),
        (body_no_decay, backbone_lr, 0.0),
        (head_decay, head_lr, weight_decay),
        (head_no_decay, head_lr, 0.0),
    ):
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd})
    return groups


def _predict_loader(
    model: Any,
    loader: Any,
    torch_mod: Any,
    device: str,
    amp_dtype: Any | None,
) -> np.ndarray:
    model.eval()
    probs: list[np.ndarray] = []
    with torch_mod.inference_mode():
        for batch in loader:
            x = batch[0]
            x_dev = x.to(device, non_blocking=True)
            with _autocast_ctx(torch_mod, device, amp_dtype):
                logits = model(x_dev).reshape(-1)
            batch_p = torch_mod.sigmoid(logits.float()).cpu().numpy()
            probs.append(batch_p)
    return np.concatenate(probs) if probs else np.empty((0,), dtype=np.float64)


def train_convnext_folds(
    records: Sequence[ISICRecord],
    split_manifest: SplitManifest,
    shards_dir: Path,
    track: TrackConfig,
    output_dir: Path,
    *,
    config: ConvNeXtTrainConfig | None = None,
    dedup_audit: DedupAuditResult | None = None,
    fold_filter: Sequence[str] | None = None,
    sync_dir: Path | None = None,
    resume: bool = True,
    export_onnx: bool = True,
    device: str = "auto",
) -> Phase2ConvNeXtReport:
    """Fine-tune ConvNeXtV2-Base per fold with ProvenanceGuard, resume & ONNX parity export."""
    cfg = config or ConvNeXtTrainConfig()
    allowed_tiers = set(track.allowed_data_tiers)
    eligible_tiers = {r.license_tier for r in records if r.license_tier in allowed_tiers}
    prov = ProvenanceGuard.validate(
        track,
        data_tiers=eligible_tiers,
        cbr_tiers=eligible_tiers,
        ood_tiers=eligible_tiers,
        calibration_tiers=eligible_tiers,
        weight_licenses=[WeightLicense.MIT],
        strict=True,
    )

    torch_mod = importlib.import_module("torch")
    timm = importlib.import_module("timm")
    transforms = importlib.import_module("torchvision.transforms")

    eff_device = _resolve_device(torch_mod, device)
    amp_dtype = _resolve_autocast_dtype(torch_mod, eff_device, cfg.precision)
    torch_mod.manual_seed(cfg.seed)

    image_index = index_shard_images(shards_dir)
    records_by_id = {r.isic_id: r for r in records}
    group_map = dedup_audit.group_id_by_isic if dedup_audit is not None else None
    filter_set = set(fold_filter) if fold_filter else None

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if cfg.use_scale_jitter and hasattr(transforms, "RandomResizedCrop"):
        resize_tf = transforms.RandomResizedCrop(
            (cfg.img_size, cfg.img_size), scale=(0.75, 1.0), ratio=(0.9, 1.1)
        )
        jitter_tf = transforms.ColorJitter(0.2, 0.2, 0.2, 0.03)
    else:
        resize_tf = transforms.Resize((cfg.img_size, cfg.img_size))
        jitter_tf = transforms.ColorJitter(0.1, 0.1, 0.1, 0.02)
    train_tf = transforms.Compose(
        [
            resize_tf,
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90),
            jitter_tf,
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((cfg.img_size, cfg.img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    ds_cls = _make_tar_dataset_class(torch_mod)
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_results: list[FoldConvNeXtResult] = []

    for fold in split_manifest.folds:
        if filter_set is not None and fold.holdout_site not in filter_set:
            continue

        fold_dir = output_dir / fold.holdout_site
        fold_dir.mkdir(parents=True, exist_ok=True)
        remote_fold_dir = (sync_dir / fold.holdout_site) if sync_dir is not None else None

        res_file = fold_dir / "fold_result.json"
        best_ckpt = fold_dir / "best_model.pt"
        pred_file = fold_dir / f"fold_{fold.holdout_site}_predictions.parquet"
        val_pred_file = fold_dir / f"fold_{fold.holdout_site}_val_predictions.parquet"
        onnx_report_name = f"convnextv2_base_{fold.holdout_site}_onnx_export_report.json"

        if (
            resume
            and remote_fold_dir is not None
            and not res_file.is_file()
            and (remote_fold_dir / "fold_result.json").is_file()
        ):
            for fname in (
                "fold_result.json",
                "best_model.pt",
                pred_file.name,
                val_pred_file.name,
                onnx_report_name,
            ):
                if (remote_fold_dir / fname).is_file():
                    shutil.copy2(remote_fold_dir / fname, fold_dir / fname)

        if resume and res_file.is_file() and best_ckpt.is_file() and pred_file.is_file():
            cached = FoldConvNeXtResult.model_validate_json(res_file.read_text(encoding="utf-8"))
            if sha256_file(best_ckpt) == cached.checkpoint_sha256:
                fold_results.append(cached)
                continue

        excluded_sites = set(cfg.exclude_train_sites)
        tr_all = [
            records_by_id[i]
            for i in fold.train_isic_ids
            if i in records_by_id
            and i in image_index
            and records_by_id[i].binary_malignant is not None
            and records_by_id[i].license_tier in allowed_tiers
            and records_by_id[i].hospital_cluster not in excluded_sites
        ]
        te_all = [
            records_by_id[i]
            for i in fold.test_isic_ids
            if i in records_by_id
            and i in image_index
            and records_by_id[i].binary_malignant is not None
            and records_by_id[i].license_tier in allowed_tiers
        ]
        if cfg.max_train_samples is not None:
            tr_all = tr_all[: cfg.max_train_samples]
        if cfg.max_test_samples is not None:
            te_all = te_all[: cfg.max_test_samples]

        y_all = np.array([1 if r.binary_malignant else 0 for r in tr_all], dtype=np.int64)
        tr_idx, va_idx = _split_train_val_indices(
            tr_all,
            y_all,
            group_id_by_isic=group_map,
            val_fraction=cfg.val_fraction,
            val_mode=cfg.val_mode,
            val_min_site_positives=cfg.val_min_site_positives,
            val_num_sites=cfg.val_num_sites,
            seed=cfg.seed,
        )
        va_sites_arr = [tr_all[i].hospital_cluster for i in va_idx]
        val_sites_unique = sorted(set(va_sites_arr))
        tr_items = [
            (
                tr_all[i].isic_id,
                int(y_all[i]),
                float(cfg.hard_mimic_weight)
                if (cfg.hard_mimic_weight != 1.0 and tr_all[i].is_hard_benign_mimic)
                else 1.0,
            )
            for i in tr_idx
        ]
        va_items = [(tr_all[i].isic_id, int(y_all[i]), 1.0) for i in va_idx]
        te_items = [(r.isic_id, 1 if r.binary_malignant else 0, 1.0) for r in te_all]

        tr_loader = torch_mod.utils.data.DataLoader(
            ds_cls(tr_items, image_index, train_tf),
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=cfg.num_workers,
            pin_memory=eff_device.startswith("cuda"),
            persistent_workers=cfg.num_workers > 0,
        )
        va_loader = torch_mod.utils.data.DataLoader(
            ds_cls(va_items, image_index, eval_tf),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=eff_device.startswith("cuda"),
            persistent_workers=cfg.num_workers > 0,
        )
        te_loader = torch_mod.utils.data.DataLoader(
            ds_cls(te_items, image_index, eval_tf),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=eff_device.startswith("cuda"),
            persistent_workers=cfg.num_workers > 0,
        )

        model = timm.create_model(cfg.model_name, pretrained=True, num_classes=1)
        if cfg.grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
            model.set_grad_checkpointing(True)
        model.to(eff_device)

        n_pos = max(1, sum(item[1] for item in tr_items))
        n_neg = max(1, len(tr_items) - n_pos)
        pos_w_val = min(5.0, math.sqrt(n_neg / n_pos))
        pos_w = torch_mod.tensor([pos_w_val], device=eff_device)
        criterion = torch_mod.nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")

        head_fc = getattr(getattr(model, "head", None), "fc", None)
        if head_fc is not None and getattr(head_fc, "bias", None) is not None:
            prior_logit = math.log(max(1e-4, (pos_w_val * n_pos) / max(1, n_neg)))
            torch_mod.nn.init.constant_(head_fc.bias, prior_logit)

        optimizer = torch_mod.optim.AdamW(
            _build_optimizer_param_groups(
                model,
                backbone_lr=cfg.backbone_lr,
                head_lr=cfg.head_lr,
                weight_decay=cfg.weight_decay,
            )
        )
        opt_steps_per_epoch = math.ceil(len(tr_loader) / max(1, cfg.grad_accum_steps))
        total_opt_steps = max(1, cfg.epochs * opt_steps_per_epoch)
        warmup_steps = max(1, int(0.05 * total_opt_steps))

        def _lr_lambda(opt_step: int) -> float:
            if opt_step < warmup_steps:
                return 0.05 + 0.95 * (opt_step / warmup_steps)
            progress = (opt_step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
            progress = min(1.0, max(0.0, progress))
            return 0.05 + 0.475 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch_mod.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

        start_epoch = 0
        best_val_auc = -1.0
        last_ckpt = fold_dir / "last_checkpoint.pt"
        if resume and last_ckpt.is_file():
            st = torch_mod.load(str(last_ckpt), map_location="cpu", weights_only=False)
            model.load_state_dict(st["model_state_dict"])
            optimizer.load_state_dict(st["optimizer_state_dict"])
            scheduler.load_state_dict(st["scheduler_state_dict"])
            start_epoch = int(st["epoch"]) + 1
            best_val_auc = float(st["best_val_auroc"])

        y_va = np.array([item[1] for item in va_items], dtype=np.int64)
        for epoch in range(start_epoch, cfg.epochs):
            t0 = time.monotonic()
            running_loss = 0.0
            n_steps = 0
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step, (xb, yb, wb) in enumerate(tr_loader, start=1):
                xb = xb.to(eff_device, non_blocking=True)
                yb = yb.to(eff_device, dtype=torch_mod.float32, non_blocking=True)
                wb = wb.to(eff_device, dtype=torch_mod.float32, non_blocking=True)
                with _autocast_ctx(torch_mod, eff_device, amp_dtype):
                    logits = model(xb).reshape(-1)
                per_sample = criterion(logits.float(), yb)
                raw_loss = (per_sample * wb).sum() / torch_mod.clamp(wb.sum(), min=1e-6)
                loss = raw_loss / max(1, cfg.grad_accum_steps)
                loss.backward()
                running_loss += float(raw_loss.detach().cpu().item())
                n_steps += 1
                if step % max(1, cfg.grad_accum_steps) == 0 or step == len(tr_loader):
                    torch_mod.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if step % 250 == 0 or step == len(tr_loader):
                    print(
                        f"[{fold.holdout_site}] epoch {epoch + 1}/{cfg.epochs} "
                        f"step {step}/{len(tr_loader)} loss={running_loss / max(1, n_steps):.4f} "
                        f"({time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

            val_probs = _predict_loader(model, va_loader, torch_mod, eff_device, amp_dtype)
            site_auc_str = ""
            if cfg.val_mode == "cross_site" and len(val_sites_unique) >= 2:
                site_aucs: list[float] = []
                parts: list[str] = []
                for vs in val_sites_unique:
                    mask_vs = np.array([s == vs for s in va_sites_arr], dtype=bool)
                    if np.any(mask_vs) and len(np.unique(y_va[mask_vs])) >= 2:
                        s_auc = safe_auroc(y_va[mask_vs], val_probs[mask_vs])
                        site_aucs.append(s_auc)
                        parts.append(f"{vs}={s_auc:.4f}")
                val_auc = float(np.mean(site_aucs)) if site_aucs else safe_auroc(y_va, val_probs)
                if parts:
                    site_auc_str = f" [{' | '.join(parts)}]"
            else:
                val_auc = safe_auroc(y_va, val_probs)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                _atomic_torch_save(
                    torch_mod,
                    {
                        "model_state_dict": model.state_dict(),
                        "val_auroc": best_val_auc,
                        "epoch": epoch,
                    },
                    best_ckpt,
                )
                if remote_fold_dir is not None:
                    remote_fold_dir.mkdir(parents=True, exist_ok=True)
                    _atomic_copy_file(best_ckpt, remote_fold_dir / "best_model.pt")
            print(
                f"[{fold.holdout_site}] epoch {epoch + 1}/{cfg.epochs} DONE: "
                f"train_loss={running_loss / max(1, n_steps):.4f} "
                f"val_auroc={val_auc:.4f}{site_auc_str} best={best_val_auc:.4f} "
                f"({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
            _atomic_torch_save(
                torch_mod,
                {
                    "epoch": epoch,
                    "best_val_auroc": best_val_auc,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                },
                last_ckpt,
            )

        best_state = torch_mod.load(str(best_ckpt), map_location=eff_device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])
        val_probs = _predict_loader(model, va_loader, torch_mod, eff_device, amp_dtype)
        cal_summary = fit_temperature_scaling(
            val_probs, y_va, fit_bias=cfg.calibrate_prior_bias
        )
        val_cal = apply_temperature_scaling_array(
            val_probs, cal_summary.temperature, bias=cal_summary.bias
        )
        _save_cnn_predictions_parquet(
            val_pred_file,
            [tr_all[i].isic_id for i in va_idx],
            y_va,
            val_probs,
            val_cal,
            is_melanoma=[bool(tr_all[i].is_melanoma) for i in va_idx],
        )

        y_te = np.array([item[1] for item in te_items], dtype=np.int64)
        te_raw = _predict_loader(model, te_loader, torch_mod, eff_device, amp_dtype)
        te_cal = apply_temperature_scaling_array(
            te_raw, cal_summary.temperature, bias=cal_summary.bias
        )
        _save_cnn_predictions_parquet(
            pred_file,
            [r.isic_id for r in te_all],
            y_te,
            te_raw,
            te_cal,
            is_melanoma=[bool(r.is_melanoma) for r in te_all],
        )

        te_auc = round(safe_auroc(y_te, te_cal), 6) if len(np.unique(y_te)) >= 2 else None
        te_auprc = (
            round(float(average_precision_score(y_te, te_cal)), 6)
            if len(np.unique(y_te)) >= 2
            else None
        )
        mimic_mask = np.array(
            [bool(r.binary_malignant) or r.is_hard_benign_mimic for r in te_all], dtype=bool
        )
        te_hard = (
            round(safe_auroc(y_te[mimic_mask], te_cal[mimic_mask]), 6)
            if np.any(mimic_mask) and len(np.unique(y_te[mimic_mask])) >= 2
            else None
        )

        onnx_path_str: str | None = None
        onnx_diff: float | None = None
        if export_onnx:
            onnx_out = fold_dir / f"convnextv2_base_{fold.holdout_site}.onnx"
            onnx_rep = export_convnext_to_onnx(model, onnx_out, img_size=cfg.img_size)
            onnx_path_str = str(onnx_out)
            onnx_diff = onnx_rep.max_abs_diff

        f_res = FoldConvNeXtResult(
            fold_name=fold.fold_name,
            holdout_site=fold.holdout_site,
            n_train=len(tr_items),
            n_val=len(va_items),
            n_test=len(te_items),
            epochs_completed=cfg.epochs,
            best_val_auroc=round(best_val_auc, 6),
            test_auroc=te_auc,
            test_auprc=te_auprc,
            test_hard_biopsy_auroc=te_hard,
            calibration_temperature=cal_summary.temperature,
            calibration_bias=cal_summary.bias,
            val_sites=val_sites_unique,
            checkpoint_path=str(best_ckpt),
            checkpoint_sha256=sha256_file(best_ckpt),
            onnx_path=onnx_path_str,
            onnx_max_abs_diff=onnx_diff,
            predictions_path=str(pred_file),
            val_predictions_path=str(val_pred_file),
        )
        _atomic_write_text(res_file, f_res.model_dump_json(indent=2))
        if remote_fold_dir is not None:
            remote_fold_dir.mkdir(parents=True, exist_ok=True)
            for fname in ("fold_result.json", "best_model.pt", pred_file.name, val_pred_file.name):
                _atomic_copy_file(fold_dir / fname, remote_fold_dir / fname)
            if onnx_path_str is not None:
                onnx_p = Path(onnx_path_str)
                _atomic_copy_file(onnx_p, remote_fold_dir / onnx_p.name)
                onnx_rep_p = onnx_p.with_name(f"{onnx_p.stem}_onnx_export_report.json")
                if onnx_rep_p.is_file():
                    _atomic_copy_file(onnx_rep_p, remote_fold_dir / onnx_rep_p.name)
        last_ckpt.unlink(missing_ok=True)
        if eff_device.startswith("cuda"):
            torch_mod.cuda.empty_cache()
        fold_results.append(f_res)

    aucs = [f.test_auroc for f in fold_results if f.test_auroc is not None]
    report = Phase2ConvNeXtReport(
        track_id=track.track_id.value,
        eval_protocol=track.eval_protocol,
        model_name=cfg.model_name,
        img_size=cfg.img_size,
        redistributable_weights=prov.redistributable_weights,
        folds=fold_results,
        macro_test_auroc=round(float(np.mean(aucs)), 6) if aucs else None,
    )
    _atomic_write_text(output_dir / "phase2_convnext_report.json", report.model_dump_json(indent=2))
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy_file(
            output_dir / "phase2_convnext_report.json",
            sync_dir / "phase2_convnext_report.json",
        )
    return report
