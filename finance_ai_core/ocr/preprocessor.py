"""
Image preprocessing pipeline for receipt/invoice photos.

Design notes
------------
- Pure functions + a thin `ReceiptPreprocessor` orchestrator so each step
  (grayscale, denoise, threshold, deskew) is independently unit-testable.
- OpenCV is imported lazily inside functions where practical is NOT done here
  because cv2 is a hard dependency of this module by design (it's the OCR
  preprocessing module) - callers who don't need OCR shouldn't import this
  module at all. NLP/advisory modules never import this one.
- All functions accept and return numpy arrays (BGR or single-channel),
  never file paths internally, so they compose cleanly and are easy to test
  with synthetic arrays instead of real images.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    """Tunable knobs for the pipeline. Defaults chosen for typical phone-
    camera receipt photos (uneven lighting, mild skew, JPEG noise)."""

    denoise_h: float = 10.0            # fastNlMeansDenoising strength
    adaptive_block_size: int = 35      # must be odd
    adaptive_c: int = 11               # constant subtracted from mean
    max_dimension: int = 2000          # downscale very large images for speed
    deskew: bool = True
    deskew_angle_limit: float = 15.0   # ignore skew estimates beyond this (likely noise)


class ReceiptPreprocessor:
    """Orchestrates the OpenCV preprocessing pipeline.

    Usage:
        pre = ReceiptPreprocessor()
        clean_img = pre.process(image_path="receipt.jpg")
        # or
        clean_img = pre.process(image_array=raw_bgr_array)
    """

    def __init__(self, config: Optional[PreprocessConfig] = None) -> None:
        self.config = config or PreprocessConfig()

    def process(
        self,
        image_path: Optional[str | Path] = None,
        image_array: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run the full pipeline and return a clean, binarized image ready
        for OCR. Exactly one of image_path / image_array must be given."""
        if (image_path is None) == (image_array is None):
            raise ValueError("Provide exactly one of image_path or image_array")

        img = self._load(image_path) if image_path is not None else image_array
        img = self._resize_if_needed(img)
        gray = self._to_grayscale(img)
        denoised = self._denoise(gray)
        if self.config.deskew:
            denoised = self._deskew(denoised)
        binary = self._adaptive_threshold(denoised)
        return binary

    # ---- individual steps (kept public + pure for unit testing) ----------

    def _load(self, path: str | Path) -> np.ndarray:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"OpenCV could not decode image: {path}")
        return img

    def _resize_if_needed(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest <= self.config.max_dimension:
            return img
        scale = self.config.max_dimension / longest
        new_size = (int(w * scale), int(h * scale))
        return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)

    def _to_grayscale(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def _denoise(self, gray: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoising(gray, h=self.config.denoise_h)

    def _estimate_skew_angle(self, gray: np.ndarray) -> float:
        """Estimate the rotation (degrees, cv2 convention) that straightens the text.

        Projection-profile method: rotate the foreground mask through candidate
        angles and keep the one whose row-sum profile has the highest variance
        (text lines aligned with the rows give sharp peaks and deep valleys).
        Unlike `cv2.minAreaRect`, this does not depend on OpenCV's angle
        convention, which differs between OpenCV versions.

        Limitation: skew far beyond `deskew_angle_limit` cannot be detected
        reliably; set the limit above the largest tilt you expect.
        """
        h, w = gray.shape[:2]
        scale = min(1.0, 800.0 / max(h, w))  # a small copy is enough and much faster
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
        foreground = cv2.threshold(
            cv2.bitwise_not(small), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        if cv2.countNonZero(foreground) < 50:
            return 0.0

        sh, sw = foreground.shape[:2]
        center = (sw / 2.0, sh / 2.0)

        def score(angle: float) -> float:
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(foreground, matrix, (sw, sh), flags=cv2.INTER_LINEAR)
            return float(np.var(rotated.sum(axis=1, dtype=np.float64)))

        limit = self.config.deskew_angle_limit
        coarse = np.arange(-limit, limit + 1e-9, 1.0)
        best = float(max(coarse, key=score))
        if abs(best) >= limit:
            # The best candidate sits on the edge of the search range: the true
            # skew is probably larger than the limit, and an in-range angle
            # would be a misleading partial (or spurious) correction.
            return 0.0
        fine = np.arange(best - 1.0, best + 1.0 + 1e-9, 0.25)
        angle = float(max(fine, key=score))
        # Skew beyond the limit is more likely noise (or a rotated page) than a
        # slightly tilted receipt: do not trust a partial correction.
        return angle if abs(angle) <= limit else 0.0

    def _deskew(self, gray: np.ndarray) -> np.ndarray:
        """Rotate the image to correct its skew. Returns the input unchanged if
        the estimated skew is negligible or the image has too little content."""
        angle = self._estimate_skew_angle(gray)
        if abs(angle) < 0.25:
            return gray

        (h, w) = gray.shape[:2]
        rot_matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(
            gray, rot_matrix, (w, h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )

    def _adaptive_threshold(self, gray: np.ndarray) -> np.ndarray:
        block_size = self.config.adaptive_block_size
        if block_size % 2 == 0:
            block_size += 1  # cv2 requires odd block size
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, self.config.adaptive_c,
        )
