import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from finance_ai_core.ocr.preprocessor import PreprocessConfig, ReceiptPreprocessor  # noqa: E402


def text_image() -> np.ndarray:
    image = np.full((400, 600), 255, np.uint8)
    for i in range(6):
        cv2.putText(image, "TOTAL 12.50 ITEM", (30, 50 + i * 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    return image


def rotate(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)


def alignment_score(gray: np.ndarray) -> float:
    """Variance of the row-sum profile: higher means straighter text lines."""
    foreground = cv2.threshold(cv2.bitwise_not(gray), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    return float(np.var(foreground.sum(axis=1, dtype=np.float64)))


def test_estimated_correction_matches_known_rotation():
    pre = ReceiptPreprocessor()
    for angle in (-6.0, -2.5, 3.0, 8.0):
        estimate = pre._estimate_skew_angle(rotate(text_image(), angle))
        assert abs(estimate + angle) <= 0.75, (angle, estimate)


def test_deskew_restores_alignment():
    pre = ReceiptPreprocessor()
    skewed = rotate(text_image(), 5.0)
    assert alignment_score(pre._deskew(skewed)) > 1.5 * alignment_score(skewed)


def test_straight_image_is_left_alone():
    straight = text_image()
    assert np.array_equal(ReceiptPreprocessor()._deskew(straight), straight)


def test_blank_image_does_not_crash_and_is_not_rotated():
    blank = np.full((300, 300), 255, np.uint8)
    assert ReceiptPreprocessor()._estimate_skew_angle(blank) == 0.0


def test_skew_beyond_the_limit_is_ignored():
    pre = ReceiptPreprocessor(PreprocessConfig(deskew_angle_limit=10.0))
    assert pre._estimate_skew_angle(rotate(text_image(), 25.0)) == 0.0


def test_process_returns_a_binary_image_of_the_same_size():
    result = ReceiptPreprocessor().process(image_array=cv2.cvtColor(text_image(), cv2.COLOR_GRAY2BGR))
    assert result.shape == (400, 600) and set(np.unique(result)) <= {0, 255}


def test_large_images_are_downscaled():
    big = np.full((3000, 1500), 255, np.uint8)
    out = ReceiptPreprocessor(PreprocessConfig(max_dimension=1000, deskew=False)).process(image_array=big)
    assert max(out.shape) == 1000


def test_input_validation(tmp_path):
    pre = ReceiptPreprocessor()
    with pytest.raises(ValueError):
        pre.process()
    with pytest.raises(ValueError):
        pre.process(image_path="a.png", image_array=text_image())
    with pytest.raises(FileNotFoundError):
        pre.process(image_path=tmp_path / "missing.png")
