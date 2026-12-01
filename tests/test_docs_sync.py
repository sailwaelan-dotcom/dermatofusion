"""Tests enforcing mechanical synchronization between code/configs and documentation."""

from scripts.verify_docs_sync import verify_docs_sync
from scripts.verify_public_hygiene import verify_public_hygiene


def test_documentation_sync_gate() -> None:
    errors = verify_docs_sync()
    assert errors == [], f"Documentation sync errors: {errors}"


def test_public_security_hygiene_gate() -> None:
    errors = verify_public_hygiene()
    assert errors == [], f"Public security hygiene errors: {errors}"
