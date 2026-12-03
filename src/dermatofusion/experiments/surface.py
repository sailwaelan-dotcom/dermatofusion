"""SHA-256 sealing and verification of the immutable evaluation & safety surface."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from dermatofusion.data.webdataset_shards import _atomic_write_text

DEFAULT_REQUIRED_SURFACE_PATHS: tuple[str, ...] = (
    "configs/gates/policy_gates.yaml",
    "configs/gates/reference_snapshots.json",
    "configs/tracks/commercial_osi.yaml",
    "src/dermatofusion/eval/metrics.py",
    "src/dermatofusion/provenance.py",
    "src/dermatofusion/decision/resolver.py",
    "src/dermatofusion/data/dedup.py",
)

DEFAULT_OPTIONAL_DATA_PATHS: tuple[str, ...] = (
    "splits/splits_commercial_osi/split_manifest.json",
)


class SurfaceEntry(BaseModel):
    """Single sealed file entry in the immutable surface manifest."""

    path: str
    sha256: str
    required: bool = True


class ImmutableSurfaceManifest(BaseModel):
    """Manifest of files that autonomous experiment agents cannot modify."""

    schema_version: str = "1.0"
    entries: list[SurfaceEntry] = Field(default_factory=list)


class SurfaceVerificationResult(BaseModel):
    """Verification outcome for an immutable surface manifest."""

    passed: bool
    checked_count: int
    skipped_optional: list[str] = Field(default_factory=list)
    mismatches: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_immutable_surface_manifest(
    root: Path = Path("."),
    *,
    required_paths: Sequence[str] = DEFAULT_REQUIRED_SURFACE_PATHS,
    optional_paths: Sequence[str] = DEFAULT_OPTIONAL_DATA_PATHS,
) -> ImmutableSurfaceManifest:
    """Build an ImmutableSurfaceManifest from relative POSIX paths under root."""
    entries: list[SurfaceEntry] = []
    for rel in required_paths:
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Required immutable surface file not found: {target}")
        entries.append(
            SurfaceEntry(path=Path(rel).as_posix(), sha256=sha256_file(target), required=True)
        )

    for rel in optional_paths:
        target = root / rel
        if target.is_file():
            entries.append(
                SurfaceEntry(
                    path=Path(rel).as_posix(), sha256=sha256_file(target), required=False
                )
            )
    return ImmutableSurfaceManifest(entries=entries)


def save_immutable_surface_manifest(
    manifest: ImmutableSurfaceManifest,
    output_path: Path,
) -> Path:
    """Atomically write an ImmutableSurfaceManifest to JSON."""
    _atomic_write_text(output_path, manifest.model_dump_json(indent=2) + "\n")
    return output_path


def verify_immutable_surface(
    manifest_path: Path,
    root: Path = Path("."),
    *,
    require_optional: bool = False,
) -> SurfaceVerificationResult:
    """Verify every sealed file against its recorded SHA-256 digest."""
    manifest = ImmutableSurfaceManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    checked = 0
    skipped_optional: list[str] = []
    mismatches: list[str] = []
    missing_required: list[str] = []

    for entry in manifest.entries:
        target = root / entry.path
        if not target.is_file():
            if entry.required or require_optional:
                missing_required.append(entry.path)
            else:
                skipped_optional.append(entry.path)
            continue
        checked += 1
        actual = sha256_file(target)
        if actual != entry.sha256:
            mismatches.append(f"{entry.path} (expected={entry.sha256[:12]}, got={actual[:12]})")

    passed = not missing_required and not mismatches
    return SurfaceVerificationResult(
        passed=passed,
        checked_count=checked,
        skipped_optional=skipped_optional,
        mismatches=mismatches,
        missing_required=missing_required,
    )
