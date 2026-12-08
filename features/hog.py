"""Trích xuất đặc trưng HOG trên ảnh lá cà chua đã che nền."""

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog


def extract_hog(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trả về vector HOG 1D float32 (1764 chiều với ảnh 128x128)."""
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=bool)

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.size == 0:
        raise ValueError(f"Kỳ vọng rgb shape (H, W, 3) khác rỗng, nhận được {rgb_arr.shape}")

    if mask_arr.shape != rgb_arr.shape[:2]:
        raise ValueError(
            f"mask shape {mask_arr.shape} không khớp rgb {rgb_arr.shape[:2]}"
        )

    gray = rgb2gray(rgb_arr).astype(np.float32)

    # Dùng np.where thay vì gray * mask để nền lỗi NaN (nếu có) vẫn thành 0.0 sạch.
    gray_masked = np.where(mask_arr, gray, 0.0)
    if not np.isfinite(gray_masked).all():
        raise ValueError("Ảnh vùng lá chứa NaN hoặc Inf.")

    feat = hog(
        gray_masked,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32, copy=False)

    if not np.isfinite(feat).all():
        raise ValueError("Vector HOG chứa NaN hoặc Inf.")
    return feat