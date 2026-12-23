"""Image quality diagnostics for medical documents (Laplacian Variance & exposure)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image


def compute_quality_metrics(
    img: Image.Image,
    *,
    laplacian_blur_threshold: float = 85.0,
    overexposed_pixel_threshold: int = 245,
    overexposed_ratio_threshold: float = 0.35,
) -> dict[str, Any]:
    """Compute objective optical quality indicators for a document image.

    Returns Laplacian variance (sharpness), luminance mean, contrast std,
    overexposed pixel ratio, and heuristic flags. Low-quality images are
    NEVER auto-deleted; they are retained as rejection/robustness samples.
    """
    rgb = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_brightness = float(gray.mean())
    contrast_std = float(gray.std())
    overexposed_ratio = float((gray >= overexposed_pixel_threshold).mean())

    is_blurry = laplacian_var < laplacian_blur_threshold
    is_overexposed = overexposed_ratio >= overexposed_ratio_threshold and contrast_std < 35.0
    is_dark_low_contrast = mean_brightness < 75.0 and contrast_std < 32.0

    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "laplacian_var": round(laplacian_var, 2),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "overexposed_ratio": round(overexposed_ratio, 4),
        "is_blurry_heuristic": bool(is_blurry),
        "is_overexposed_heuristic": bool(is_overexposed),
        "is_dark_low_contrast_heuristic": bool(is_dark_low_contrast),
        "is_low_quality_heuristic": bool(is_blurry or is_overexposed or is_dark_low_contrast),
    }
