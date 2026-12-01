"""Package tracked Git files into a SHA-256 verified tarball for private Colab runs."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import tarfile
from pathlib import Path

_FORBIDDEN_PATTERNS = (".env", ".key", ".pem", ".sig")


def _check_archive_clean(tar_path: Path) -> None:
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            name_lower = Path(member.name).name.lower()
            if any(
                name_lower == pat
                or name_lower.startswith(".env.")
                or name_lower.endswith((".key", ".pem", ".sig"))
                for pat in _FORBIDDEN_PATTERNS
            ):
                raise RuntimeError(
                    f"Refusing Colab source bundle containing secret-like file: {member.name}"
                )


def package_colab_source(output_dir: Path, ref: str = "HEAD") -> tuple[Path, Path, str, str]:
    """Export tracked Git files via `git archive` and write a SHA-256 checksum sidecar."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tar_path = output_dir / "dermatofusion-src.tar.gz"
    sha_path = output_dir / "dermatofusion-src.tar.gz.sha256"

    commit_sha = subprocess.check_output(["git", "rev-parse", ref], text=True).strip()
    subprocess.run(
        ["git", "archive", "--format=tar.gz", "--output", str(tar_path), ref],
        check=True,
    )
    _check_archive_clean(tar_path)

    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return tar_path, sha_path, commit_sha, digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package tracked Git files for SHA-256 verified Colab execution."
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ref", default="HEAD")
    args = parser.parse_args(argv)

    tar_path, sha_path, commit_sha, digest = package_colab_source(args.output_dir, ref=args.ref)
    size_kb = tar_path.stat().st_size / 1024.0
    print(f"Packaged {tar_path} ({size_kb:.1f} KiB) from {commit_sha[:12]}")
    print(f"SHA-256 ({sha_path.name}): {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
