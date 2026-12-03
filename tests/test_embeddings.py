"""Tests for Phase 1 multi-backbone embedding extraction, store, provenance, and adapters."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from dermatofusion.cli import build_parser
from dermatofusion.data.dedup import FoldSplit
from dermatofusion.data.isic_client import ISICRecord
from dermatofusion.data.taxonomy import DiagnosisClass
from dermatofusion.data.webdataset_shards import build_webdataset_shards
from dermatofusion.embeddings.encoders import build_encoder
from dermatofusion.embeddings.extractor import extract_embeddings_from_shards
from dermatofusion.embeddings.registry import (
    BACKBONE_CATALOG,
    get_backbone_entry,
    list_backbones_for_track,
)
from dermatofusion.embeddings.store import (
    load_aligned_embeddings,
    load_embedding_store,
    load_multi_backbone_embeddings,
    slice_fold_embeddings,
    verify_embedding_store,
)
from dermatofusion.provenance import DataLicenseTier, ProvenanceViolationError, load_track_config


class _DeterministicFakeEncoder:
    def __init__(self, backbone_key: str, dim: int = 8, scale: float = 3.5) -> None:
        self.spec = get_backbone_entry(backbone_key)
        self.model_id = self.spec.default_model_id
        self.img_size = self.spec.default_img_size
        self.dim = dim
        self.scale = scale
        self.calls = 0

    def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
        self.calls += 1
        rows: list[np.ndarray] = []
        for img in images:
            px = np.asarray(img, dtype=np.float32)[0, 0]  # RGB tuple
            vec = np.zeros(self.dim, dtype=np.float32)
            vec[0] = (px[0] + 1.0) * self.scale
            vec[1] = (px[1] + 1.0) * self.scale
            vec[2] = (px[2] + 1.0) * self.scale
            rows.append(vec)
        return np.vstack(rows)


def _build_mixed_shards(tmp_path: Path) -> Path:
    records = [
        ISICRecord(
            isic_id=f"ISIC_EMB_{i:02d}",
            license_tier=(
                DataLicenseTier.NC_RESEARCH if i % 3 == 0 else DataLicenseTier.OSI_PERMISSIVE
            ),
            hospital_cluster="barcelona" if i % 3 == 0 else ("mskcc" if i < 4 else "hiba"),
            fine_class=DiagnosisClass.MELANOMA if i % 2 == 0 else DiagnosisClass.NEVUS,
            binary_malignant=(i % 2 == 0),
            is_melanoma=(i % 2 == 0),
        )
        for i in range(6)
    ]

    def _loader(rec: ISICRecord) -> Image.Image:
        idx = int(rec.isic_id.split("_")[-1])
        return Image.new("RGB", (64, 64), (20 + idx * 15, 50 + idx * 10, 80 + idx * 5))

    shards_dir = tmp_path / "shards"
    build_webdataset_shards(records, _loader, shards_dir, max_samples_per_shard=2, num_workers=1)
    return shards_dir


def test_backbone_catalog_and_track_filtering() -> None:
    osi = load_track_config(Path("configs/tracks/commercial_osi.yaml"))
    plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    res = load_track_config(Path("configs/tracks/research_sota.yaml"))

    assert {b.key for b in list_backbones_for_track(osi)} == {"dinov2_large_reg4", "eva02_large"}
    assert {b.key for b in list_backbones_for_track(plus)} == {
        "dinov2_large_reg4",
        "eva02_large",
        "dinov3_large",
        "medsiglip_448",
    }
    assert set(BACKBONE_CATALOG) == {b.key for b in list_backbones_for_track(res)}


def test_extract_resume_sync_unnormalize_and_provenance(tmp_path: Path) -> None:
    shards_dir = _build_mixed_shards(tmp_path)
    nvme_emb = tmp_path / "nvme_emb"
    drive_emb = tmp_path / "drive_emb"

    enc = _DeterministicFakeEncoder("dinov2_large_reg4", dim=8, scale=4.0)
    manifest = extract_embeddings_from_shards(
        shards_dir,
        enc,
        nvme_emb,
        batch_size=2,
        dtype="float16",
        resume=True,
        sync_dir=drive_emb,
    )
    assert manifest.num_samples == 6
    assert manifest.embedding_dim == 8
    assert enc.calls == 3  # 3 shards x 2 samples/shard
    assert verify_embedding_store(nvme_emb) is True
    assert verify_embedding_store(drive_emb) is True

    # Resume from Drive cache into a brand-new local output_dir -> 0 encoder calls!
    enc_resume = _DeterministicFakeEncoder("dinov2_large_reg4", dim=8, scale=4.0)
    fresh_nvme = tmp_path / "fresh_nvme_emb"
    manifest2 = extract_embeddings_from_shards(
        shards_dir,
        enc_resume,
        fresh_nvme,
        batch_size=2,
        dtype="float16",
        resume=True,
        sync_dir=drive_emb,
    )
    assert enc_resume.calls == 0
    assert manifest2.num_samples == 6
    assert verify_embedding_store(fresh_nvme) is True

    # Unnormalization recovers original pre-normalized vector norms
    store_norm = load_embedding_store(drive_emb, unnormalize=False)
    norms = np.linalg.norm(store_norm.embeddings.astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)

    store_unnorm = load_embedding_store(drive_emb, unnormalize=True)
    recovered_norms = np.linalg.norm(store_unnorm.embeddings, axis=1)
    assert np.allclose(recovered_norms, store_unnorm.pre_norm_l2, rtol=1e-2)

    # Commercial Plus track filters NC_RESEARCH samples when loading full 153k store
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))
    comm_store = load_embedding_store(drive_emb, track=comm_plus)
    assert all(r.license_tier == DataLicenseTier.OSI_PERMISSIVE for r in comm_store.records)
    assert len(comm_store.records) == 4

    # Extracting with NC-ND backbone for Commercial track must fail immediately
    dermlip_enc = _DeterministicFakeEncoder("dermlip", dim=8)
    with pytest.raises(ProvenanceViolationError, match="weight license"):
        extract_embeddings_from_shards(
            shards_dir,
            dermlip_enc,
            tmp_path / "forbidden_emb",
            track=comm_plus,
        )

    # Extracting with Commercial backbone + track filters NC_RESEARCH at extraction time
    filtered_dir = tmp_path / "filtered_comm_emb"
    m_filt = extract_embeddings_from_shards(
        shards_dir,
        _DeterministicFakeEncoder("medsiglip_448", dim=8),
        filtered_dir,
        track=comm_plus,
    )
    assert m_filt.num_samples == 4


def test_aligned_multi_backbone_and_fold_slicing(tmp_path: Path) -> None:
    shards_dir = _build_mixed_shards(tmp_path)
    comm_plus = load_track_config(Path("configs/tracks/commercial_plus.yaml"))

    d2_dir = tmp_path / "d2"
    ms_dir = tmp_path / "ms"
    extract_embeddings_from_shards(
        shards_dir, _DeterministicFakeEncoder("dinov2_large_reg4", dim=6), d2_dir
    )
    extract_embeddings_from_shards(
        shards_dir, _DeterministicFakeEncoder("medsiglip_448", dim=10), ms_dir
    )

    # Multi-backbone alignment + NC isolation on fold slicing
    fold = FoldSplit(
        fold_name="holdout_hiba",
        holdout_site="hiba",
        train_isic_ids=["ISIC_EMB_00", "ISIC_EMB_01", "ISIC_EMB_02"],  # 00 is NC_RESEARCH
        test_isic_ids=["ISIC_EMB_04", "ISIC_EMB_05"],
    )
    sliced = slice_fold_embeddings([d2_dir, ms_dir], fold, track=comm_plus, unnormalize=True)
    assert sliced.backbone_keys == ["dinov2_large_reg4", "medsiglip_448"]
    assert sliced.train_isic_ids == ["ISIC_EMB_01", "ISIC_EMB_02"]
    assert sliced.test_isic_ids == ["ISIC_EMB_04", "ISIC_EMB_05"]
    assert sliced.X_train.shape == (2, 16)
    assert sliced.X_test.shape == (2, 16)

    # NPZ and raw NPY alignment
    npz_path = tmp_path / "custom.npz"
    np.savez(
        npz_path,
        embeddings=np.arange(6, dtype=np.float32).reshape(2, 3),
        isic_ids=np.array(["ISIC_B", "ISIC_A"]),
    )
    mat, mask = load_aligned_embeddings(npz_path, ["ISIC_A", "ISIC_MISSING", "ISIC_B"])
    assert mask.tolist() == [True, False, True]
    assert np.allclose(mat[0], [3.0, 4.0, 5.0])
    assert np.allclose(mat[2], [0.0, 1.0, 2.0])

    npy_path = tmp_path / "raw.npy"
    np.save(npy_path, np.ones((2, 4), dtype=np.float32))
    raw_mat, raw_mask = load_aligned_embeddings(npy_path, ["X", "Y"])
    assert raw_mat.shape == (2, 4)
    assert raw_mask.tolist() == [True, True]

    with pytest.raises(ValueError, match="Raw .npy embedding length"):
        load_aligned_embeddings(npy_path, ["X"])

    # Joint multi-backbone raises on empty
    with pytest.raises(ValueError, match="non-empty"):
        load_multi_backbone_embeddings([], ["X"])


def _install_fake_ml_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float32)

        def to(self, device: str) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.arr

    class _NoOpCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_: object) -> None:
            return None

    fake_torch = ModuleType("torch")
    fake_torch.float16 = "float16"  # type: ignore[attr-defined]
    fake_torch.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
    )
    fake_torch.backends = SimpleNamespace(  # type: ignore[attr-defined]
        mps=SimpleNamespace(is_available=lambda: False)
    )
    fake_torch.amp = SimpleNamespace(autocast=lambda **kw: _NoOpCtx())  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: _NoOpCtx()  # type: ignore[attr-defined]
    fake_torch.stack = lambda items, dim=0: _FakeTensor(  # type: ignore[attr-defined]
        np.stack([np.asarray(x, dtype=np.float32) for x in items], axis=dim)
    )

    class _FakeTimmModel:
        def eval(self) -> _FakeTimmModel:
            return self

        def to(self, device: str) -> _FakeTimmModel:
            return self

        def __call__(self, batch: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.ones((batch.arr.shape[0], 1024), dtype=np.float32))

    fake_timm = ModuleType("timm")

    def _create_model(model_id: str, **kwargs: Any) -> _FakeTimmModel:
        if "gated" in model_id:
            raise RuntimeError("401 Unauthorized gated repo")
        return _FakeTimmModel()

    fake_timm.create_model = _create_model  # type: ignore[attr-defined]
    fake_timm_data = ModuleType("timm.data")
    fake_timm_data.resolve_model_data_config = lambda m: {"input_size": (3, 518, 518)}  # type: ignore[attr-defined]
    fake_timm_data.create_transform = lambda **kw: (  # type: ignore[attr-defined]
        lambda img: np.zeros((3, 518, 518), dtype=np.float32)
    )

    class _FakeHFModel:
        def eval(self) -> _FakeHFModel:
            return self

        def to(self, device: str) -> _FakeHFModel:
            return self

        def __call__(self, **inputs: Any) -> SimpleNamespace:
            b = inputs["pixel_values"].arr.shape[0]
            return SimpleNamespace(
                pooler_output=_FakeTensor(np.ones((b, 1024), dtype=np.float32)),
                last_hidden_state=_FakeTensor(np.ones((b, 5, 1024), dtype=np.float32)),
            )

        def get_image_features(self, **inputs: Any) -> _FakeTensor:
            b = inputs["pixel_values"].arr.shape[0]
            return _FakeTensor(np.ones((b, 1152), dtype=np.float32))

        def get_text_features(self, **inputs: Any) -> _FakeTensor:
            b = inputs["input_ids"].arr.shape[0]
            return _FakeTensor(np.ones((b, 1152), dtype=np.float32))

    class _FakeProc:
        def __call__(self, **kwargs: Any) -> dict[str, _FakeTensor]:
            if "images" in kwargs:
                n = len(kwargs["images"])
                return {"pixel_values": _FakeTensor(np.zeros((n, 3, 224, 224), dtype=np.float32))}
            n = len(kwargs["text"])
            return {"input_ids": _FakeTensor(np.zeros((n, 16), dtype=np.float32))}

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoImageProcessor = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda mid: _FakeProc()
    )
    fake_transformers.AutoProcessor = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda mid: _FakeProc()
    )
    fake_transformers.AutoModel = SimpleNamespace(  # type: ignore[attr-defined]
        from_pretrained=lambda mid: _FakeHFModel()
    )

    class _FakeClipModel:
        def eval(self) -> _FakeClipModel:
            return self

        def to(self, device: str) -> _FakeClipModel:
            return self

        def encode_image(self, batch: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.ones((batch.arr.shape[0], 512), dtype=np.float32))

        def encode_text(self, tokens: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(np.ones((tokens.arr.shape[0], 512), dtype=np.float32))

    fake_open_clip = ModuleType("open_clip")
    fake_open_clip.create_model_and_transforms = lambda mid: (  # type: ignore[attr-defined]
        _FakeClipModel(),
        None,
        lambda img: np.zeros((3, 224, 224), dtype=np.float32),
    )
    fake_open_clip.get_tokenizer = lambda mid: (  # type: ignore[attr-defined]
        lambda texts: _FakeTensor(np.zeros((len(texts), 16), dtype=np.float32))
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "timm", fake_timm)
    monkeypatch.setitem(sys.modules, "timm.data", fake_timm_data)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "open_clip", fake_open_clip)


def test_encoder_adapters_with_mocked_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_ml_modules(monkeypatch)
    imgs = [Image.new("RGB", (64, 64), (10, 20, 30)) for _ in range(2)]

    d2 = build_encoder("dinov2_large_reg4", device="cpu", precision="fp32")
    assert d2.encode_pil_batch(imgs).shape == (2, 1024)

    d3 = build_encoder("dinov3_large", img_size=256)
    assert d3.encode_pil_batch(imgs).shape == (2, 1024)

    ms = build_encoder("medsiglip_448")
    assert ms.encode_pil_batch(imgs).shape == (2, 1152)
    assert ms.encode_text_batch(["melanoma", "nevus"]).shape == (2, 1152)  # type: ignore[attr-defined]

    dl = build_encoder("dermlip")
    assert dl.encode_pil_batch(imgs).shape == (2, 512)
    assert dl.encode_text_batch(["melanoma"]).shape == (1, 512)  # type: ignore[attr-defined]

    # Gated error wrapping
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        build_encoder("dinov2_large_reg4", model_id="gated/model")

    # PanDerm native repo + checkpoint loading
    panderm_repo = tmp_path / "PanDerm"
    (panderm_repo / "classification").mkdir(parents=True)
    (panderm_repo / "classification" / "models.py").write_text(
        "import numpy as np\n"
        "class _M:\n"
        "    def eval(self): return self\n"
        "    def to(self, d): return self\n"
        "    def forward_features(self, x, is_train=False):\n"
        "        return np.ones((x.arr.shape[0], 1024), dtype=np.float32)\n"
        "def get_encoder(args, model_name='PanDerm_Large_LP'):\n"
        "    return _M(), (lambda img: np.zeros((3, 224, 224), dtype=np.float32))\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "panderm_ll_data6_checkpoint-499.pth"
    ckpt.write_bytes(b"stub")

    pd_enc = build_encoder("panderm_large", checkpoint_path=ckpt, panderm_repo=panderm_repo)
    assert pd_enc.encode_pil_batch(imgs).shape == (2, 1024)

    with pytest.raises(ValueError, match="PanDerm native checkpoint"):
        build_encoder("panderm_large")


def test_colab_notebook_valid_and_cli_commands_parse() -> None:
    parser = build_parser()
    notebooks = [
        ("runners/colab/phase0_cpu_ingest_and_shards.ipynb", False, 2),
        ("runners/colab/phase1_gpu_embeddings_and_probes.ipynb", True, 11),
        ("runners/colab/phase0_ingest_shards_and_dedup.ipynb", True, 10),
    ]
    for nb_rel, requires_rsync, min_cmds in notebooks:
        nb = json.loads(Path(nb_rel).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4, nb_rel

        all_src = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
        assert "runtime.unassign()" in all_src, nb_rel
        if requires_rsync:
            assert "rsync -ah --ignore-existing" in all_src, nb_rel

        parsed_cmds = 0
        for cell in nb["cells"]:
            if cell.get("cell_type") != "code":
                continue
            for raw_line in cell.get("source", []):
                line = raw_line.strip()
                if line.startswith("#"):
                    continue
                for seg in line.split("&&"):
                    seg = seg.strip()
                    if seg.startswith("!"):
                        seg = seg[1:].strip()
                    if "|| (" in seg:
                        seg = seg.split("|| (", 1)[1].rstrip(")")
                    if seg.startswith("dermatofusion "):
                        tokens = shlex.split(
                            seg.replace("{DRIVE_ROOT}", "/content/drive/MyDrive/df")
                        )
                        args = parser.parse_args(tokens[1:])
                        assert args.command is not None
                        parsed_cmds += 1
        assert parsed_cmds >= min_cmds, (nb_rel, parsed_cmds)


def test_extractor_rederives_taxonomy_from_raw_sidecar_diagnosis(tmp_path: Path) -> None:
    """Extractor re-computes taxonomy from diagnosis_1..4 so stale shard sidecars don't leak."""
    shards_dir = tmp_path / "shards"
    out_dir = tmp_path / "emb"
    records = [
        ISICRecord(
            isic_id="ISIC_RAW_01",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            hospital_cluster="mskcc",
            diagnosis_1="Benign",
            diagnosis_confirm_type="serial imaging showing no change",
            fine_class="benign_adnexal_or_other",
            binary_malignant=False,
            is_melanoma=False,
            # Simulate stale pre-fix shard JSON value:
            is_hard_benign_mimic=True,
        ),
        ISICRecord(
            isic_id="ISIC_RAW_02",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            hospital_cluster="mskcc",
            diagnosis_1="Benign",
            diagnosis_2="Benign epidermal proliferations",
            diagnosis_3="Pigmented benign keratosis",
            diagnosis_confirm_type="histopathology",
            fine_class="benign_adnexal_or_other",
            binary_malignant=False,
            is_melanoma=False,
            is_hard_benign_mimic=True,
        ),
    ]

    def _loader(_: ISICRecord) -> Image.Image:
        return Image.new("RGB", (32, 32), (120, 100, 90))

    build_webdataset_shards(
        records, _loader, shards_dir, target_size=32, max_samples_per_shard=10
    )
    extract_embeddings_from_shards(
        shards_dir, _DeterministicFakeEncoder("dinov2_large_reg4", dim=4), out_dir
    )
    store = load_embedding_store(out_dir, enforce_data_tiers=False)
    by_id = {r.isic_id: r for r in store.records}
    assert by_id["ISIC_RAW_01"].is_hard_benign_mimic is False
    assert by_id["ISIC_RAW_02"].fine_class == "benign_keratosis"
    assert by_id["ISIC_RAW_02"].is_hard_benign_mimic is True
