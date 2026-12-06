"""Ports & Adapters ComputeBackend abstraction (ColabBackend & DryRunBackend)."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, field_validator

from dermatofusion.experiments.ledger import validate_hitl_approver

_VALID_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")
_ALLOWED_GPU_TYPES: frozenset[str] = frozenset({"T4", "L4", "A100", "V100", "H100"})


class ComputeJobSpec(BaseModel):
    """Specification for a remote cloud compute job."""

    job_id: str
    tier: Literal["tier1_cpu", "tier2_gpu"]
    script_path: Path
    upload_files: dict[str, Path] = Field(default_factory=dict)
    download_files: dict[str, Path] = Field(default_factory=dict)
    gpu_type: str | None = None
    hitl_approved_by: str | None = None
    timeout_seconds: int = Field(default=1800, ge=10, le=14400)

    @field_validator("job_id")
    @classmethod
    def _validate_job_id(cls, value: str) -> str:
        if not _VALID_JOB_ID_RE.match(value):
            raise ValueError(
                f"Invalid job_id '{value}': must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,47}}$."
            )
        return value

    @field_validator("gpu_type")
    @classmethod
    def _validate_gpu_type(cls, value: str | None) -> str | None:
        if value is not None and value not in _ALLOWED_GPU_TYPES:
            raise ValueError(
                f"Unsupported gpu_type '{value}': must be one of {sorted(_ALLOWED_GPU_TYPES)}."
            )
        return value

    @field_validator("upload_files", "download_files")
    @classmethod
    def _validate_remote_paths(cls, mapping: dict[str, Path]) -> dict[str, Path]:
        for remote in mapping:
            if not remote.startswith("/content/") or ".." in Path(remote).parts:
                raise ValueError(
                    f"Remote Colab path '{remote}' must stay confined under /content/."
                )
        return mapping


class ComputeJobResult(BaseModel):
    """Execution outcome returned by a ComputeBackend."""

    job_id: str
    backend_name: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    downloaded_files: list[str] = Field(default_factory=list)


@runtime_checkable
class ComputeBackend(Protocol):
    """Abstract port separating experiment orchestration from cloud providers."""

    name: str

    def run_job(self, spec: ComputeJobSpec) -> ComputeJobResult:
        """Execute a ComputeJobSpec remotely and retrieve requested outputs."""
        ...


CommandRunner = Callable[[Sequence[str], int], subprocess.CompletedProcess[str]]


def _default_command_runner(cmd: Sequence[str], timeout: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - explicit argument list, shell=False
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class ColabBackend:
    """Headless Google Colab adapter via serialized google-colab-cli calls."""

    name: str = "colab"

    def __init__(
        self,
        *,
        auth_mode: Literal["adc", "oauth2"] = "adc",
        config_path: Path | None = None,
        runner: CommandRunner | None = None,
    ) -> None:
        self.auth_mode = auth_mode
        self.config_path = config_path
        self._runner = runner or _default_command_runner

    def _base_cmd(self) -> list[str]:
        cmd = ["uvx", "--from", "google-colab-cli", "colab", "--auth", self.auth_mode]
        if self.config_path is not None:
            cmd.extend(["--config", str(self.config_path)])
        return cmd

    def _validate_hitl(self, spec: ComputeJobSpec) -> None:
        if spec.tier == "tier2_gpu":
            validate_hitl_approver(spec.hitl_approved_by)

    def run_job(self, spec: ComputeJobSpec) -> ComputeJobResult:
        """Provision a Colab session, upload inputs, run script, download outputs, and stop."""
        self._validate_hitl(spec)
        if not spec.script_path.is_file():
            raise FileNotFoundError(f"Missing job script: {spec.script_path}")

        session_name = f"df-{spec.job_id}"[:28]
        new_cmd = [*self._base_cmd(), "new", "-s", session_name]
        if spec.tier == "tier2_gpu":
            new_cmd.extend(["--gpu", spec.gpu_type or "L4"])

        res_new = self._runner(new_cmd, 120)
        if res_new.returncode != 0:
            return ComputeJobResult(
                job_id=spec.job_id,
                backend_name=self.name,
                exit_code=res_new.returncode,
                stdout=res_new.stdout,
                stderr=res_new.stderr,
            )

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        downloaded: list[str] = []
        exit_code = 0

        try:
            for remote_path, local_path in spec.upload_files.items():
                up_res = self._runner(
                    [*self._base_cmd(), "upload", "-s", session_name, str(local_path), remote_path],
                    120,
                )
                stdout_parts.append(up_res.stdout)
                stderr_parts.append(up_res.stderr)
                if up_res.returncode != 0:
                    exit_code = up_res.returncode
                    break

            if exit_code == 0:
                exec_res = self._runner(
                    [
                        *self._base_cmd(),
                        "exec",
                        "-s",
                        session_name,
                        "--timeout",
                        "0",
                        "-f",
                        str(spec.script_path),
                    ],
                    spec.timeout_seconds,
                )
                stdout_parts.append(exec_res.stdout)
                stderr_parts.append(exec_res.stderr)
                exit_code = exec_res.returncode

            if exit_code == 0:
                for remote_path, local_path in spec.download_files.items():
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    dl_res = self._runner(
                        [
                            *self._base_cmd(),
                            "download",
                            "-s",
                            session_name,
                            remote_path,
                            str(local_path),
                        ],
                        120,
                    )
                    stdout_parts.append(dl_res.stdout)
                    stderr_parts.append(dl_res.stderr)
                    if dl_res.returncode != 0:
                        exit_code = dl_res.returncode
                        break
                    downloaded.append(str(local_path))
        finally:
            self._runner([*self._base_cmd(), "stop", "-s", session_name], 60)

        return ComputeJobResult(
            job_id=spec.job_id,
            backend_name=self.name,
            exit_code=exit_code,
            stdout="\n".join(p for p in stdout_parts if p),
            stderr="\n".join(p for p in stderr_parts if p),
            downloaded_files=downloaded,
        )


class DryRunBackend:
    """No-op ComputeBackend validating HITL & spec contracts in local tests."""

    name: str = "dry_run"

    def run_job(self, spec: ComputeJobSpec) -> ComputeJobResult:
        """Validate job spec and HITL gate without allocating cloud compute."""
        if spec.tier == "tier2_gpu":
            validate_hitl_approver(spec.hitl_approved_by)
        return ComputeJobResult(
            job_id=spec.job_id,
            backend_name=self.name,
            exit_code=0,
            stdout=f"DRY_RUN:{spec.job_id}:{spec.tier}",
            stderr="",
        )
