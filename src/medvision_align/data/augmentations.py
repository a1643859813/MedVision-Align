"""OpenCV & Pillow physical imaging augmentations and controlled degradations.

Design rule:
- Mild camera augmentations (slight tilt, JPEG compression, subtle lighting)
  preserve readability (``quality="clear"``) and simulate smartphone capture.
- Hard degradations (heavy Gaussian/motion blur, finger/shadow occlusion,
  glare washout, severe rotation+blur) are NEVER discarded; they serve as
  labeled ``low_quality_reject`` and ``robustness`` samples.
"""

from __future__ import annotations

import io
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance

MILD_AUGMENTATIONS: tuple[str, ...] = (
    "none",
    "mild_tilt",
    "mild_jpeg",
    "mild_lighting",
    "mild_perspective",
)

HARD_DEGRADATIONS: tuple[str, ...] = (
    "gaussian_blur",
    "motion_blur",
    "finger_occlusion",
    "glare_washout",
    "heavy_rotate_blur",
    "low_contrast_shadow",
)


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _bgr_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def apply_augmentation(
    img: Image.Image,
    aug_name: str,
    *,
    seed: int = 42,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply a deterministic OpenCV/Pillow augmentation and return ``(image, params)``."""
    rng = random.Random(seed)
    if not aug_name or aug_name == "none":
        return img.copy(), {"name": "none", "severity": "none"}

    # ---- Mild smartphone capture augmentations (readable) ----
    if aug_name == "mild_tilt":
        angle = round(rng.uniform(-3.0, 3.0), 2)
        out = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(244, 246, 245))
        return out, {"name": aug_name, "severity": "mild", "angle": angle}

    if aug_name == "mild_jpeg":
        q = rng.randint(68, 86)
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB"), {"name": aug_name, "severity": "mild", "jpeg_quality": q}

    if aug_name == "mild_lighting":
        factor = round(rng.uniform(0.88, 1.12), 2)
        out = ImageEnhance.Brightness(img).enhance(factor)
        return out, {"name": aug_name, "severity": "mild", "brightness": factor}

    if aug_name == "mild_perspective":
        bgr = _pil_to_bgr(img)
        h, w = bgr.shape[:2]
        dx = int(w * rng.uniform(0.015, 0.035))
        dy = int(h * rng.uniform(0.015, 0.035))
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32([[dx, dy], [w - 1 - dx, 0], [w - 1, h - 1 - dy], [0, h - 1]])
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(bgr, mat, (w, h), borderValue=(242, 244, 243))
        return _bgr_to_pil(warped), {"name": aug_name, "severity": "mild", "dx": dx, "dy": dy}

    # ---- Hard degradations (unreadable / low-quality reject / robustness) ----
    if aug_name == "gaussian_blur":
        bgr = _pil_to_bgr(img)
        ksize = rng.choice([19, 23, 27])
        blurred = cv2.GaussianBlur(bgr, (ksize, ksize), sigmaX=7.5)
        return _bgr_to_pil(blurred), {"name": aug_name, "severity": "hard", "kernel": ksize}

    if aug_name == "motion_blur":
        bgr = _pil_to_bgr(img)
        size = rng.choice([21, 25, 29])
        kernel = np.zeros((size, size), dtype=np.float32)
        kernel[size // 2, :] = 1.0 / size
        blurred = cv2.filter2D(bgr, -1, kernel)
        return _bgr_to_pil(blurred), {"name": aug_name, "severity": "hard", "kernel": size}

    if aug_name == "finger_occlusion":
        bgr = _pil_to_bgr(img)
        h, w = bgr.shape[:2]
        x1 = int(w * rng.uniform(0.08, 0.20))
        y1 = int(h * rng.uniform(0.22, 0.34))
        x2 = int(w * rng.uniform(0.78, 0.92))
        y2 = int(h * rng.uniform(0.68, 0.84))
        shade = (rng.randint(18, 38), rng.randint(20, 42), rng.randint(22, 46))
        cv2.rectangle(bgr, (x1, y1), (x2, y2), shade, thickness=-1)
        bgr = cv2.GaussianBlur(bgr, (7, 7), sigmaX=2.2)
        return _bgr_to_pil(bgr), {"name": aug_name, "severity": "hard", "box": [x1, y1, x2, y2]}

    if aug_name == "glare_washout":
        bgr = _pil_to_bgr(img).astype(np.float32)
        h, w = bgr.shape[:2]
        cx = int(w * rng.uniform(0.35, 0.65))
        cy = int(h * rng.uniform(0.35, 0.65))
        yy, xx = np.ogrid[:h, :w]
        dist2 = ((xx - cx) / max(1.0, w * 0.42)) ** 2 + ((yy - cy) / max(1.0, h * 0.42)) ** 2
        glare = np.exp(-dist2 * 1.4).astype(np.float32)[:, :, None]
        washed = np.clip(bgr * 0.72 + glare * 235.0, 0, 255).astype(np.uint8)
        washed = cv2.GaussianBlur(washed, (15, 15), sigmaX=5.0)
        return _bgr_to_pil(washed), {"name": aug_name, "severity": "hard", "glare_center": [cx, cy]}

    if aug_name == "heavy_rotate_blur":
        angle = rng.choice([-26, -22, 22, 26])
        rot = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(228, 230, 228))
        bgr = cv2.GaussianBlur(_pil_to_bgr(rot), (19, 19), sigmaX=6.5)
        return _bgr_to_pil(bgr), {"name": aug_name, "severity": "hard", "angle": angle}

    if aug_name == "low_contrast_shadow":
        bgr = _pil_to_bgr(img).astype(np.float32)
        h, w = bgr.shape[:2]
        grad = np.linspace(0.25, 0.55, w, dtype=np.float32)[None, :, None]
        darkened = np.clip(bgr * grad, 0, 255).astype(np.uint8)
        darkened = cv2.GaussianBlur(darkened, (15, 15), sigmaX=5.0)
        return _bgr_to_pil(darkened), {"name": aug_name, "severity": "hard", "shadow_min": 0.25}

    raise ValueError(f"Unknown augmentation: {aug_name}")
