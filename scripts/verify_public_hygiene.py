"""Mechanical CI gate verifying public-repository security and privacy hygiene."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_FORBIDDEN_EXACT_NAMES = frozenset({".env", ".pypirc", ".npmrc", "id_rsa", "id_ed25519"})
_FORBIDDEN_EXTENSIONS = (
    ".pem",
    ".key",
    ".sig",
    ".p12",
    ".pfx",
    ".parquet",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".npy",
    ".npz",
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".gguf",
    ".sqlite",
    ".sqlite3",
    ".sqlite-wal",
    ".sqlite-shm",
    ".db",
)
_FORBIDDEN_CREDENTIAL_FILENAMES = ("client_secret", "service_account")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("GitHub classic token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)" + r"_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained PAT", re.compile(r"github" + r"_pat_[A-Za-z0-9_]{20,}")),
    ("Hugging Face token", re.compile(r"\bhf" + r"_[A-Za-z0-9]{20,}")),
    ("Google API key", re.compile(r"AIza" + r"[0-9A-Za-z\-_]{30,}")),
    ("OpenAI-style secret key", re.compile(r"\bsk" + r"-[A-Za-z0-9]{24,}")),
    (
        "Private key block",
        re.compile(r"-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ),
    (
        "Hardcoded Bearer/Basic token",
        re.compile(r"Authorization:\s*(?:Bearer|Basic)\s+[A-Za-z0-9+/=_-]{16,}", re.I),
    ),
    (
        "Google Drive file URL",
        re.compile(r"drive\.google\.com/file/d/[A-Za-z0-9_-]{20,}"),
    ),
    (
        "Hardcoded gdrive download ID",
        re.compile(r"gdrive\s+readonly\s+download\s+[A-Za-z0-9_-]{20,}"),
    ),
)

_LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Windows user path", re.compile(r"[A-Za-z]:\\Users\\")),
    ("Escaped Windows user path", re.compile(r"[A-Za-z]:\\\\Users\\\\")),
    ("macOS user path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
)


def _list_tracked_files(root: Path) -> list[Path]:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "ls-files"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [root / line for line in out.splitlines() if line.strip()]
    except (subprocess.CalledProcessError, FileNotFoundError):
        excluded = {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
        return [
            p
            for p in root.rglob("*")
            if p.is_file() and not any(part in excluded for part in p.relative_to(root).parts)
        ]


def verify_public_hygiene(root: Path = Path(".")) -> list[str]:
    """Return a list of public-release hygiene violations (empty if clean)."""
    errors: list[str] = []
    tracked = _list_tracked_files(root)

    # 1. Forbidden tracked files / extensions
    for path in tracked:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        name_lower = path.name.lower()
        if name_lower in _FORBIDDEN_EXACT_NAMES or (
            name_lower.startswith(".env.") and name_lower != ".env.example"
        ):
            errors.append(f"Forbidden secret/env file tracked in Git: {rel}")
            continue
        if any(name_lower.endswith(ext) for ext in _FORBIDDEN_EXTENSIONS):
            errors.append(f"Forbidden binary/data/key extension tracked in Git: {rel}")
            continue
        if name_lower.endswith(".json") and any(
            tok in name_lower for tok in _FORBIDDEN_CREDENTIAL_FILENAMES
        ):
            errors.append(f"Forbidden credential JSON tracked in Git: {rel}")

    # 2. Secret & local-path patterns across tracked text files
    for path in tracked:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        text = raw.decode("utf-8", errors="replace")
        for label, rx in _SECRET_PATTERNS:
            if rx.search(text):
                errors.append(f"Potential {label} detected in {rel}")
        for label, rx in _LOCAL_PATH_PATTERNS:
            if rx.search(text):
                errors.append(f"Personal {label} detected in {rel}")

    # 3. Empty notebook outputs & execution counts
    for path in tracked:
        if not path.is_file() or path.suffix.lower() != ".ipynb":
            continue
        rel = path.relative_to(root).as_posix()
        try:
            nb = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid notebook JSON in {rel}: {exc}")
            continue
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("outputs"):
                errors.append(
                    f"Non-empty outputs in {rel} cell {idx} (clear outputs before commit)"
                )
            if cell.get("execution_count") is not None:
                errors.append(
                    f"Non-null execution_count in {rel} cell {idx} (clear outputs before commit)"
                )

    # 4. Mandatory public legal / RUO safety files
    for req in ("LICENSE", "SECURITY.md", "README.md"):
        if not (root / req).is_file():
            errors.append(f"Missing required public-repo file: {req}")
    for ruo_file in ("README.md", "README.fr.md", "README.clinical.md", "SECURITY.md"):
        fp = root / ruo_file
        if fp.is_file() and "Research Use Only" not in fp.read_text(encoding="utf-8"):
            errors.append(f"Missing 'Research Use Only' notice in {ruo_file}")

    return errors


def main() -> int:
    errors = verify_public_hygiene()
    if errors:
        print("PUBLIC SECURITY HYGIENE CHECK FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("ALL PUBLIC SECURITY HYGIENE GATES VERIFIED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
