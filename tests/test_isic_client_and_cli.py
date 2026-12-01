"""Unit tests for ISICArchiveClient, parse_isic_api_item, and DermaFusion CLI."""

import io
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from dermatofusion.cli import main as cli_main
from dermatofusion.data.isic_client import (
    ISICArchiveClient,
    ISICRecord,
    enrich_records_with_collections,
    parquet_to_records,
    parse_isic_api_item,
    records_to_parquet,
)
from dermatofusion.embeddings.registry import get_backbone_entry
from dermatofusion.provenance import DataLicenseTier, ProvenanceViolationError


def _sample_api_item(isic_id: str = "ISIC_9000001") -> dict[str, object]:
    return {
        "isic_id": isic_id,
        "copyright_license": "CC-BY",
        "attribution": "Hospital Italiano de Buenos Aires",
        "files": {"full": {"url": f"https://example.org/{isic_id}.jpg"}},
        "metadata": {
            "acquisition": {"image_type": "dermoscopic", "pixels_x": "1024", "pixels_y": "768"},
            "clinical": {
                "diagnosis_1": "Malignant",
                "diagnosis_2": "Melanocytic proliferations",
                "diagnosis_3": "Melanoma",
                "age_approx": 65,
                "sex": "male",
                "anatom_site_1": "trunk",
                "diagnosis_confirm_type": "histopathology",
                "fitzpatrick_skin_type": "III",
            },
        },
    }


def test_parse_isic_api_item_and_mock_client() -> None:
    assert parse_isic_api_item({}) is None
    rec = parse_isic_api_item(_sample_api_item(), source_collection_id=175)
    assert rec is not None
    assert rec.hospital_cluster == "hiba"
    assert rec.license_tier == DataLicenseTier.OSI_PERMISSIVE
    assert rec.is_melanoma is True
    assert rec.pixels_x == 1024
    assert rec.source_collection_ids == [175]

    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "results": [_sample_api_item("ISIC_1")],
                    "next": "https://api.isic-archive.com/api/v2/images/search/?cursor=abc",
                },
            )
        return httpx.Response(200, json={"results": [_sample_api_item("ISIC_2")], "next": None})

    with ISICArchiveClient() as client:
        client._client = httpx.Client(transport=httpx.MockTransport(_handler))
        items = list(client.iter_images(collections=[175], max_items=5))
    assert [i.isic_id for i in items] == ["ISIC_1", "ISIC_2"]


def test_cli_end_to_end(tmp_path: Path, monkeypatch: object) -> None:
    recs: list[ISICRecord] = []
    for i in range(60):
        site = "mskcc" if i < 30 else "hiba"
        is_mal = (i % 2) == 0
        recs.append(
            ISICRecord(
                isic_id=f"ISIC_CLI_{i:03d}",
                hospital_cluster=site,
                license_tier=DataLicenseTier.OSI_PERMISSIVE,
                image_url=f"https://example.org/{i}.jpg",
                age_approx=70.0 if is_mal else 35.0,
                sex="male" if is_mal else "female",
                anatom_site="trunk",
                binary_malignant=is_mal,
            )
        )
    reg_path = tmp_path / "reg.parquet"
    records_to_parquet(recs, reg_path)

    splits_dir = tmp_path / "splits"
    assert (
        cli_main(
            [
                "audit-splits",
                "--registry",
                str(reg_path),
                "--track",
                "configs/tracks/commercial_plus.yaml",
                "--output-dir",
                str(splits_dir),
            ]
        )
        == 0
    )
    assert (splits_dir / "split_manifest.json").exists()

    floor_dir = tmp_path / "floor"
    assert (
        cli_main(
            [
                "run-metadata-floor",
                "--registry",
                str(reg_path),
                "--splits",
                str(splits_dir / "split_manifest.json"),
                "--output-dir",
                str(floor_dir),
                "--n-bootstrap",
                "50",
            ]
        )
        == 0
    )
    assert (floor_dir / "metadata_floor_report.json").exists()

    assert cli_main(["verify-gates"]) == 0

    # Mock httpx.Client for build-shards CLI test
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 90, 80)).save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    class _FakeResp:
        content = jpg_bytes

        def raise_for_status(self) -> None:
            return None

    class _FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            return _FakeResp()

    monkeypatch.setattr("dermatofusion.cli.httpx.Client", _FakeClient)  # type: ignore[attr-defined]
    shard_out = tmp_path / "cli_shards"
    assert (
        cli_main(
            [
                "build-shards",
                "--registry",
                str(reg_path),
                "--output-dir",
                str(shard_out),
            ]
        )
        == 0
    )
    assert (shard_out / "shards_index.json").exists()


def test_collection_indexing_enrichment_and_cli_extract_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _api_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/collections/"):
            return httpx.Response(
                200,
                json={
                    "results": [{"id": 290, "name": "MSK-2"}, {"id": 65, "name": "C2019"}],
                    "next": None,
                },
            )
        if path.endswith("/images/search/"):
            coll = request.url.params.get("collections")
            if coll == "290":
                return httpx.Response(
                    200,
                    json={"results": [{"isic_id": "ISIC_ANON_1"}], "next": None},
                )
            if coll == "65":
                return httpx.Response(
                    200,
                    json={"results": [{"isic_id": "ISIC_ANON_1"}], "next": None},
                )
            item = _sample_api_item("ISIC_ANON_1")
            item["attribution"] = "Anonymous"
            return httpx.Response(200, json={"results": [item], "next": None})
        return httpx.Response(404)

    with ISICArchiveClient() as client:
        client._client = httpx.Client(transport=httpx.MockTransport(_api_handler))
        colls = client.list_public_collections()
        assert [c["id"] for c in colls] == [290, 65]
        idx = client.fetch_collection_index([65, 290], max_workers=2)
        assert idx == {"ISIC_ANON_1": [65, 290]}

    raw_recs = [
        ISICRecord(isic_id="ISIC_ANON_1", attribution="Anonymous", hospital_cluster="anonymous"),
        ISICRecord(isic_id="ISIC_OTHER", attribution="Anonymous", hospital_cluster="anonymous"),
    ]
    enriched, stats = enrich_records_with_collections(raw_recs, idx)
    assert stats.anonymous_promoted_total == 1
    assert stats.anonymous_promoted_by_hospital == {"mskcc": 1}
    assert enriched[0].hospital_cluster == "mskcc"
    assert enriched[0].source_collection_ids == [65, 290]
    assert enriched[1].hospital_cluster == "anonymous"

    # CLI ingest-isic with --index-collections and --collection-audit-out
    orig_client_cls = ISICArchiveClient

    class _MockedISICClient(orig_client_cls):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # type: ignore[arg-type]
            self._client = httpx.Client(transport=httpx.MockTransport(_api_handler))

    monkeypatch.setattr("dermatofusion.cli.ISICArchiveClient", _MockedISICClient)
    ing_out = tmp_path / "ingested.parquet"
    audit_out = tmp_path / "coll_audit.json"
    assert (
        cli_main(
            [
                "ingest-isic",
                "--index-collections",
                "all",
                "--workers",
                "2",
                "--collection-audit-out",
                str(audit_out),
                "--output",
                str(ing_out),
            ]
        )
        == 0
    )
    loaded = parquet_to_records(ing_out)
    assert loaded[0].hospital_cluster == "mskcc"
    assert json.loads(audit_out.read_text(encoding="utf-8"))["anonymous_promoted_total"] == 1

    # End-to-end CLI build-shards -> extract-embeddings -> audit-splits --embeddings
    recs = [
        ISICRecord(
            isic_id=f"ISIC_E2E_{i:02d}",
            hospital_cluster="mskcc" if i < 4 else "hiba",
            license_tier=DataLicenseTier.OSI_PERMISSIVE,
            image_url=f"https://example.org/{i}.jpg",
            binary_malignant=(i % 2 == 0),
        )
        for i in range(8)
    ]
    reg_path = tmp_path / "e2e.parquet"
    records_to_parquet(recs, reg_path)

    def _make_jpg(idx: int) -> bytes:
        from PIL import ImageDraw

        img = Image.new("RGB", (64, 64), (40 + idx * 20, 120, 200 - idx * 15))
        draw = ImageDraw.Draw(img)
        if idx % 2 == 0:
            draw.ellipse((8 + idx * 3, 8, 40 + idx * 3, 50), fill=(220, 30, 60))
        else:
            draw.rectangle((6, 10 + idx * 3, 58, 30 + idx * 3), fill=(20, 200, 40))
        b = io.BytesIO()
        img.save(b, format="JPEG")
        return b.getvalue()

    jpg_by_idx = {str(i): _make_jpg(i) for i in range(8)}

    class _FakeResp:
        def __init__(self, content: bytes) -> None:
            self.content = content
            self.status_code = 200

        def raise_for_status(self) -> None:
            return None

    class _FakeHttpClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "_FakeHttpClient":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def get(self, url: str) -> _FakeResp:
            key = url.rsplit("/", 1)[-1].split(".", 1)[0]
            return _FakeResp(jpg_by_idx[key])

    monkeypatch.setattr("dermatofusion.cli.httpx.Client", _FakeHttpClient)
    shards_dir = tmp_path / "e2e_shards"
    sync_shards_dir = tmp_path / "e2e_shards_sync"
    assert (
        cli_main(
            [
                "build-shards",
                "--registry",
                str(reg_path),
                "--output-dir",
                str(shards_dir),
                "--sync-dir",
                str(sync_shards_dir),
                "--workers",
                "4",
                "--max-per-shard",
                "4",
                "--resume",
            ]
        )
        == 0
    )

    class _FakeEncoder:
        spec = get_backbone_entry("dinov2_large_reg4")
        model_id = spec.default_model_id
        img_size = 518

        def encode_pil_batch(self, images: list[Image.Image]) -> np.ndarray:
            # Make first two images in each batch share an identical embedding, others orthogonal
            out = np.eye(len(images), 16, dtype=np.float32)
            if len(images) >= 2:
                out[1] = out[0]
            return out

    monkeypatch.setattr("dermatofusion.cli.build_encoder", lambda *a, **kw: _FakeEncoder())
    emb_dir = tmp_path / "e2e_emb"
    emb_sync_dir = tmp_path / "e2e_emb_sync"
    assert (
        cli_main(
            [
                "extract-embeddings",
                "--shards-dir",
                str(shards_dir),
                "--backbone",
                "dinov2_large_reg4",
                "--track",
                "configs/tracks/commercial_plus.yaml",
                "--output-dir",
                str(emb_dir),
                "--sync-dir",
                str(emb_sync_dir),
                "--batch-size",
                "4",
            ]
        )
        == 0
    )
    assert (emb_sync_dir / "embedding_manifest.json").is_file()

    splits_dir = tmp_path / "e2e_splits"
    assert (
        cli_main(
            [
                "audit-splits",
                "--registry",
                str(shards_dir / "shards_manifest.parquet"),
                "--track",
                "configs/tracks/commercial_plus.yaml",
                "--embeddings",
                str(emb_dir),
                "--output-dir",
                str(splits_dir),
            ]
        )
        == 0
    )
    audit_json = json.loads((splits_dir / "dedup_audit.json").read_text(encoding="utf-8"))
    assert audit_json["level4_embedding_links"] > 0

    # Commercial track must reject NC-ND dermlip backbone at extract-embeddings time
    with pytest.raises(ProvenanceViolationError):
        cli_main(
            [
                "extract-embeddings",
                "--shards-dir",
                str(shards_dir),
                "--backbone",
                "dermlip",
                "--track",
                "configs/tracks/commercial_plus.yaml",
                "--output-dir",
                str(tmp_path / "bad_emb"),
            ]
        )
