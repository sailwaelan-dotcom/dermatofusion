"""Unit tests for ISICArchiveClient, parse_isic_api_item, and DermaFusion CLI."""

import io
from pathlib import Path

import httpx
from PIL import Image

from dermatofusion.cli import main as cli_main
from dermatofusion.data.isic_client import (
    ISICArchiveClient,
    ISICRecord,
    parse_isic_api_item,
    records_to_parquet,
)
from dermatofusion.provenance import DataLicenseTier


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
