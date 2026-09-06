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

    def _deskew(self, gray: np.ndarray) -> np.ndarray:
        """Estimate skew angle via minAreaRect over thresholded foreground
        pixels and rotate to correct it. Falls back to the input image if
        the estimated angle looks unreliable (e.g. near-blank image)."""
        inverted = cv2.bitwise_not(gray)
        thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        coords = np.column_stack(np.where(thresh > 0))
        if coords.shape[0] < 50:
            logger.debug("Too few foreground pixels to estimate skew; skipping deskew")
            return gray

        angle = cv2.minAreaRect(coords)[-1]
        # cv2.minAreaRect returns angle in [-90, 0); normalize to [-45, 45]
        angle = -(90 + angle) if angle < -45 else -angle

        if abs(angle) > self.config.deskew_angle_limit or abs(angle) < 0.1:
            return gray  # ignore implausible or negligible skew

        (h, w) = gray.shape[:2]
        center = (w // 2, h // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray, rot_matrix, (w, h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    def _adaptive_threshold(self, gray: np.ndarray) -> np.ndarray:
        block_size = self.config.adaptive_block_size
        if block_size % 2 == 0:
            block_size += 1  # cv2 requires odd block size
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            block_size, self.config.adaptive_c,
        )
