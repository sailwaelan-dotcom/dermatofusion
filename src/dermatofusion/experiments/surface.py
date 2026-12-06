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
    "configs/tracks/commercial_plus.yaml",
    "configs/tracks/research_sota.yaml",
    "src/dermatofusion/eval/metrics.py",
    "src/dermatofusion/provenance.py",
    "src/dermatofusion/decision/resolver.py",
    "src/dermatofusion/data/dedup.py",
    "src/dermatofusion/inference/preflight.py",
    "src/dermatofusion/experiments/surface.py",
    "src/dermatofusion/experiments/ledger.py",
    "src/dermatofusion/experiments/objective.py",
)

DEFAULT_OPTIONAL_DATA_PATHS: tuple[str, ...] = (
    "splits/splits_commercial_osi/split_manifest.json",
    "splits/splits_commercial_osi_v2/split_manifest.json",
    "splits/splits_commercial_plus_v2/split_manifest.json",
    "splits/splits_research_v2/split_manifest.json",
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


def _resolve_confined_path(root_resolved: Path, rel_path: str) -> Path | None:
    """Resolve a relative path strictly inside root_resolved, rejecting traversal."""
    if not rel_path or not rel_path.strip():
        return None
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    resolved = (root_resolved / candidate).resolve()
    if not resolved.is_relative_to(root_resolved):
        return None
    return resolved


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
    root_resolved = root.resolve()
    entries: list[SurfaceEntry] = []
    for rel in required_paths:
        target = _resolve_confined_path(root_resolved, rel)
        if target is None:
            raise ValueError(f"Path traversal or absolute path rejected in surface: {rel}")
        if not target.is_file():
            raise FileNotFoundError(f"Required immutable surface file not found: {target}")
        entries.append(
            SurfaceEntry(path=Path(rel).as_posix(), sha256=sha256_file(target), required=True)
        )

    for rel in optional_paths:
        target = _resolve_confined_path(root_resolved, rel)
        if target is None:
            raise ValueError(f"Path traversal or absolute path rejected in surface: {rel}")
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
    expected_required_paths: Sequence[str] | None = None,
) -> SurfaceVerificationResult:
    """Verify every sealed file against its recorded SHA-256 digest."""
    manifest = ImmutableSurfaceManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )
    root_resolved = root.resolve()
    checked = 0
    skipped_optional: list[str] = []
    mismatches: list[str] = []
    missing_required: list[str] = []

    if not manifest.entries or not any(e.required for e in manifest.entries):
        missing_required.append("<empty_manifest>")

    seen_paths: set[str] = set()
    sealed_required: set[str] = set()

    for entry in manifest.entries:
        norm_path = Path(entry.path).as_posix()
        if norm_path in seen_paths:
            mismatches.append(f"DUPLICATE:{entry.path}")
            continue
        seen_paths.add(norm_path)

        target = _resolve_confined_path(root_resolved, entry.path)
        if target is None:
            mismatches.append(f"PATH_TRAVERSAL:{entry.path}")
            continue

        if entry.required:
            sealed_required.add(norm_path)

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

    if expected_required_paths is not None:
        for req_path in expected_required_paths:
            norm_req = Path(req_path).as_posix()
            if norm_req not in sealed_required:
                missing_required.append(f"UNSEALED:{norm_req}")

    passed = not missing_required and not mismatches
    return SurfaceVerificationResult(
        passed=passed,
        checked_count=checked,
        skipped_optional=skipped_optional,
        mismatches=mismatches,
        missing_required=missing_required,
    )
