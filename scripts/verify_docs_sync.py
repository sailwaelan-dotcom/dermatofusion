"""Mechanical CI gate verifying documentation stays synchronized with code, configs & Colab."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

from dermatofusion.cli import build_parser
from dermatofusion.embeddings.registry import BACKBONE_CATALOG

_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _collect_cli_options() -> dict[str, set[str]]:
    parser = build_parser()
    sub_opts: dict[str, set[str]] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for cmd_name, subparser in action.choices.items():
                flags: set[str] = set()
                for sub_act in subparser._actions:
                    for opt in sub_act.option_strings:
                        if opt.startswith("--") and opt != "--help":
                            flags.add(opt)
                sub_opts[str(cmd_name)] = flags
    return sub_opts


def verify_docs_sync(root: Path = Path(".")) -> list[str]:
    """Return a list of documentation synchronization errors (empty if all pass)."""
    errors: list[str] = []

    arch_path = root / "docs" / "ARCHITECTURE.md"
    cli_path = root / "docs" / "CLI_REFERENCE.md"
    colab_path = root / "docs" / "COLAB_RUNBOOK.md"
    readme_path = root / "README.md"
    security_path = root / "SECURITY.md"
    agents_path = root / "AGENTS.md"

    for req in (arch_path, cli_path, colab_path, readme_path, security_path, agents_path):
        if not req.is_file():
            errors.append(f"Missing required documentation file: {req.as_posix()}")

    if errors:
        return errors

    arch_text = arch_path.read_text(encoding="utf-8")
    cli_text = cli_path.read_text(encoding="utf-8")
    colab_text = colab_path.read_text(encoding="utf-8")

    # 1. Every CLI subcommand and --flag must be documented in docs/CLI_REFERENCE.md
    for cmd_name, flags in sorted(_collect_cli_options().items()):
        if cmd_name not in cli_text:
            errors.append(f"CLI subcommand '{cmd_name}' missing from docs/CLI_REFERENCE.md")
        for flag in sorted(flags):
            if flag not in cli_text:
                errors.append(
                    f"CLI flag '{flag}' (command '{cmd_name}') missing from docs/CLI_REFERENCE.md"
                )

    # 2. Every backbone in BACKBONE_CATALOG must be documented in docs/ARCHITECTURE.md
    for key in sorted(BACKBONE_CATALOG):
        if key not in arch_text:
            errors.append(f"Backbone '{key}' missing from docs/ARCHITECTURE.md")

    # 3. Every track config must be documented in docs/ARCHITECTURE.md
    for track_yaml in sorted((root / "configs" / "tracks").glob("*.yaml")):
        if track_yaml.stem not in arch_text:
            errors.append(f"Track '{track_yaml.stem}' missing from docs/ARCHITECTURE.md")

    # 4. Every policy gate key must be documented in docs/ARCHITECTURE.md
    gates_file = root / "configs" / "gates" / "policy_gates.yaml"
    gates_raw = yaml.safe_load(gates_file.read_text("utf-8"))
    if isinstance(gates_raw, dict):
        for gate_key in sorted(gates_raw):
            if gate_key not in arch_text:
                errors.append(f"Policy gate '{gate_key}' missing from docs/ARCHITECTURE.md")

    # 5. Every Colab notebook must be referenced in docs/COLAB_RUNBOOK.md
    for nb in sorted((root / "runners" / "colab").glob("*.ipynb")):
        if nb.name not in colab_text:
            errors.append(f"Colab notebook '{nb.name}' missing from docs/COLAB_RUNBOOK.md")

    # 6. Every relative Markdown link in core docs must resolve to an existing file
    extra_readmes = [
        p for p in (root / "README.fr.md", root / "README.clinical.md") if p.is_file()
    ]
    md_files = [
        readme_path,
        *extra_readmes,
        security_path,
        agents_path,
        *sorted((root / "docs").glob("*.md")),
    ]
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for m in _LINK_RE.finditer(text):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            resolved = (md.parent / rel).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in {md.as_posix()}: '{target}'")

    return errors


def main() -> int:
    errors = verify_docs_sync()
    if errors:
        print("DOCUMENTATION SYNC CHECK FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("ALL DOCUMENTATION SYNC GATES VERIFIED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
