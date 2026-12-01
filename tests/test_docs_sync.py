"""Tests enforcing mechanical synchronization between code/configs and documentation."""

from scripts.verify_docs_sync import verify_docs_sync


def test_documentation_sync_gate() -> None:
    errors = verify_docs_sync()
    assert errors == [], f"Documentation sync errors: {errors}"
