"""Ghép đặc trưng [HSV | LBP | HOG] kèm Block-wise L2 Normalization."""

import numpy as np


def _l2_normalize(vec: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Đặc trưng '{name}' phải là vector 1D khác rỗng, nhận shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Đặc trưng '{name}' chứa NaN hoặc Inf.")
    # Tính norm bằng float64 để tránh tràn số với giá trị lớn, giữ vector 0 khi norm == 0.
    norm = float(np.linalg.norm(arr.astype(np.float64)))
    if norm == 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def fuse_features(hsv: np.ndarray, lbp: np.ndarray, hog: np.ndarray) -> np.ndarray:
    """Ghép [HSV | LBP | HOG] sau khi chuẩn hóa L2 từng khối (trả về vector 1D float32)."""
    return np.concatenate(
        [
            _l2_normalize(hsv, "hsv"),
            _l2_normalize(lbp, "lbp"),
            _l2_normalize(hog, "hog"),
        ]
    ).astype(np.float32)
