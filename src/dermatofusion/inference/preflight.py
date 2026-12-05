"""Image quality preflight checks for local dermatology inference.

Triggers ``PREFLIGHT_FAILED`` in System 1 when an image is unreadable,
too low-resolution, blurry (low Laplacian variance), under/over-exposed,
or has near-zero contrast.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class PreflightConfig:
    """Thresholds for deterministic image quality preflight."""

    min_width: int = 128
    min_height: int = 128
    min_laplacian_var: float = 15.0
    min_mean_luma: float = 20.0
    max_mean_luma: float = 240.0
    min_contrast_std: float = 8.0


@dataclass(frozen=True)
class PreflightResult:
    """Structured result of image quality preflight."""

    passed: bool
    width: int
    height: int
    laplacian_var: float
    mean_luma: float
    contrast_std: float
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize preflight metrics and failure reasons."""
        return {
            "passed": self.passed,
            "width": self.width,
            "height": self.height,
            "laplacian_var": round(self.laplacian_var, 4),
            "mean_luma": round(self.mean_luma, 4),
            "contrast_std": round(self.contrast_std, 4),
            "reasons": list(self.reasons),
        }


def _discrete_laplacian_variance(gray: np.ndarray) -> float:
    """Compute 4-neighbor discrete Laplacian variance without OpenCV dependency."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(lap))


def run_image_preflight(
    image: Path | Image.Image,
    config: PreflightConfig | None = None,
) -> PreflightResult:
    """Run deterministic resolution, blur, exposure, and contrast checks."""
    cfg = config or PreflightConfig()
    if isinstance(image, Path):
        with Image.open(image) as opened:
            pil_img = ImageOps.exif_transpose(opened).convert("RGB")
    else:
        pil_img = ImageOps.exif_transpose(image).convert("RGB")

    width, height = pil_img.size
    reasons: list[str] = []

    if width < cfg.min_width or height < cfg.min_height:
        reasons.append(
            f"LOW_RESOLUTION ({width}x{height} < {cfg.min_width}x{cfg.min_height})"
        )

    gray_img = pil_img.convert("L")
    # Downsample very large images only for consistent Laplacian scale
    max_dim = max(width, height)
    if max_dim > 512:
        scale = 512.0 / float(max_dim)
        new_size = (max(3, int(round(width * scale))), max(3, int(round(height * scale))))
        resized_gray = gray_img.resize(new_size, Image.Resampling.BILINEAR)
        gray_eval = np.asarray(resized_gray, dtype=np.float32)
    else:
        gray_eval = np.asarray(gray_img, dtype=np.float32)

    mean_luma = float(np.mean(gray_eval))
    contrast_std = float(np.std(gray_eval))
    laplacian_var = _discrete_laplacian_variance(gray_eval)

    if mean_luma < cfg.min_mean_luma:
        reasons.append(f"UNDEREXPOSED (mean_luma={mean_luma:.1f} < {cfg.min_mean_luma:.1f})")
    if mean_luma > cfg.max_mean_luma:
        reasons.append(f"OVEREXPOSED (mean_luma={mean_luma:.1f} > {cfg.max_mean_luma:.1f})")
    if contrast_std < cfg.min_contrast_std:
        reasons.append(f"LOW_CONTRAST (std={contrast_std:.1f} < {cfg.min_contrast_std:.1f})")
    if laplacian_var < cfg.min_laplacian_var:
        reasons.append(
            f"BLURRY_IMAGE (laplacian_var={laplacian_var:.1f} < {cfg.min_laplacian_var:.1f})"
        )

    return PreflightResult(
        passed=len(reasons) == 0,
        width=width,
        height=height,
        laplacian_var=laplacian_var,
        mean_luma=mean_luma,
        contrast_std=contrast_std,
        reasons=reasons,
    )
