"""Signed Model Bundle creation and verification with Ed25519 and ProvenanceGuard."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from pydantic import BaseModel, Field

from dermatofusion.provenance import (
    BackboneSpec,
    DataLicenseTier,
    ProvenanceGuard,
    TrackConfig,
    TrackId,
)


class BundleFileEntry(BaseModel):
    """SHA-256 integrity entry for a file inside a Signed Model Bundle."""

    relative_path: str
    sha256: str
    size_bytes: int


class SignedBundleManifest(BaseModel):
    """Atomic release manifest sealing weights, calibration, thresholds, and provenance."""

    bundle_id: str
    track_id: TrackId
    created_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    redistributable_weights: bool = True
    backbones: list[BackboneSpec] = Field(default_factory=list)
    data_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    cbr_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    ood_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    calibration_license_tiers: list[DataLicenseTier] = Field(default_factory=list)
    policy_gate_verdict: str
    calibration_temperature: float
    files: list[BundleFileEntry] = Field(default_factory=list)


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a fresh Ed25519 PEM keypair (private_pem, public_pem)."""
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_manifest_bytes(manifest: SignedBundleManifest) -> bytes:
    return json.dumps(manifest.model_dump(mode="json"), sort_keys=True).encode("utf-8")


def create_signed_bundle(
    bundle_dir: Path,
    manifest: SignedBundleManifest,
    track: TrackConfig,
    private_key_pem: bytes,
) -> Path:
    """Validate provenance & gates, hash all bundle files, and sign manifest with Ed25519."""
    if manifest.track_id != track.track_id:
        raise ValueError(
            f"Bundle track_id '{manifest.track_id}' does not match track '{track.track_id}'."
        )
    if manifest.policy_gate_verdict != "PASS":
        raise ValueError("Refusing to sign bundle whose policy_gate_verdict != 'PASS'.")
    if manifest.calibration_temperature < 1.0:
        raise ValueError("Refusing to sign bundle with calibration_temperature < 1.0.")

    prov = ProvenanceGuard.validate(
        track,
        data_tiers=manifest.data_license_tiers,
        cbr_tiers=manifest.cbr_license_tiers,
        ood_tiers=manifest.ood_license_tiers,
        calibration_tiers=manifest.calibration_license_tiers,
        weight_licenses=[b.weight_license for b in manifest.backbones],
        strict=True,
    )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    entries: list[BundleFileEntry] = []
    for path in sorted(bundle_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name in {"bundle_manifest.json", "bundle_manifest.sig"}:
            continue
        rel = path.relative_to(bundle_dir).as_posix()
        entries.append(
            BundleFileEntry(
                relative_path=rel,
                sha256=_sha256_file(path),
                size_bytes=path.stat().st_size,
            )
        )

    final_manifest = manifest.model_copy(
        update={
            "files": entries,
            "redistributable_weights": prov.redistributable_weights,
        }
    )
    payload = _canonical_manifest_bytes(final_manifest)
    manifest_path = bundle_dir / "bundle_manifest.json"
    manifest_path.write_bytes(payload)

    priv_key = serialization.load_pem_private_key(private_key_pem, password=None)
    if not isinstance(priv_key, Ed25519PrivateKey):
        raise TypeError("private_key_pem must be an Ed25519 private key.")
    sig = base64.b64encode(priv_key.sign(payload))
    (bundle_dir / "bundle_manifest.sig").write_bytes(sig)
    return manifest_path


def verify_signed_bundle(
    bundle_dir: Path,
    track: TrackConfig,
    public_key_pem: bytes,
) -> SignedBundleManifest:
    """Verify Ed25519 signature, SHA-256 of every file, and Dual-Track provenance."""
    manifest_path = bundle_dir / "bundle_manifest.json"
    sig_path = bundle_dir / "bundle_manifest.sig"
    if not manifest_path.exists() or not sig_path.exists():
        raise FileNotFoundError("Missing bundle_manifest.json or bundle_manifest.sig.")

    payload = manifest_path.read_bytes()
    sig = base64.b64decode(sig_path.read_bytes())

    pub_key = serialization.load_pem_public_key(public_key_pem)
    if not isinstance(pub_key, Ed25519PublicKey):
        raise TypeError("public_key_pem must be an Ed25519 public key.")
    try:
        pub_key.verify(sig, payload)
    except InvalidSignature as exc:
        raise ValueError("Ed25519 bundle signature verification failed.") from exc

    manifest = SignedBundleManifest.model_validate_json(payload.decode("utf-8"))
    if manifest.track_id != track.track_id:
        raise ValueError("Bundle track_id mismatch.")

    ProvenanceGuard.validate(
        track,
        data_tiers=manifest.data_license_tiers,
        cbr_tiers=manifest.cbr_license_tiers,
        ood_tiers=manifest.ood_license_tiers,
        calibration_tiers=manifest.calibration_license_tiers,
        weight_licenses=[b.weight_license for b in manifest.backbones],
        strict=True,
    )

    bundle_root = bundle_dir.resolve()
    for entry in manifest.files:
        fpath = (bundle_root / entry.relative_path).resolve()
        if not fpath.is_relative_to(bundle_root):
            raise ValueError(
                f"Path traversal detected in bundle manifest: {entry.relative_path}"
            )
        if not fpath.exists():
            raise FileNotFoundError(f"Missing bundle artifact: {entry.relative_path}")
        if _sha256_file(fpath) != entry.sha256:
            raise ValueError(f"SHA-256 mismatch for bundle artifact: {entry.relative_path}")

    return manifest
