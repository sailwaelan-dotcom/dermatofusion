"""Mechanical CI gate verifying SHA-256 integrity of the immutable evaluation surface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dermatofusion.experiments.surface import (
    DEFAULT_REQUIRED_SURFACE_PATHS,
    build_immutable_surface_manifest,
    save_immutable_surface_manifest,
    verify_immutable_surface,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify or update immutable surface manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("configs/experiments/immutable_surface.json"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--require-data", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--update", action="store_true", help="Regenerate the manifest hashes.")
    args = parser.parse_args(argv)

    if args.update:
        manifest = build_immutable_surface_manifest(args.root)
        save_immutable_surface_manifest(manifest, args.manifest)
        print(
            f"Updated immutable surface manifest ({len(manifest.entries)} entries) "
            f"-> {args.manifest}"
        )
        return 0

    if not args.manifest.is_file():
        print(f"IMMUTABLE SURFACE CHECK FAILED: missing manifest {args.manifest}")
        return 1

    default_manifest = (args.root / "configs/experiments/immutable_surface.json").resolve()
    expected_req = (
        DEFAULT_REQUIRED_SURFACE_PATHS if args.manifest.resolve() == default_manifest else None
    )
    res = verify_immutable_surface(
        args.manifest,
        root=args.root,
        require_optional=args.require_data,
        expected_required_paths=expected_req,
    )
    if not res.passed:
        print("IMMUTABLE SURFACE CHECK FAILED:")
        for item in res.missing_required:
            print(f"  - MISSING: {item}")
        for item in res.mismatches:
            print(f"  - HASH MISMATCH: {item}")
        return 1

    print(
        f"ALL IMMUTABLE SURFACE GATES VERIFIED "
        f"(checked={res.checked_count}, skipped_optional={len(res.skipped_optional)})."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
