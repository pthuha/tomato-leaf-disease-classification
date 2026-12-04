"""Trích xuất đặc trưng Uniform LBP đa tỉ lệ trên vùng lá."""

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern

LBP_SCALES = ((8, 1), (16, 2))  # (P=8,R=1)->10 bin + (P=16,R=2)->18 bin = 28 chiều


def extract_lbp(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trả về vector Uniform LBP đa tỉ lệ (28 chiều, float32) trên vùng lá."""
    # Đổi sang uint8 để tránh cảnh báo sai số float của skimage local_binary_pattern.
    gray = np.clip(rgb2gray(rgb) * 255.0, 0, 255).astype(np.uint8)
    leaf_mask = np.asarray(mask, dtype=bool)
    if leaf_mask.shape != gray.shape:
        raise ValueError(
            f"mask shape {leaf_mask.shape} không khớp kích thước ảnh {gray.shape}."
        )
    use_mask = bool(np.any(leaf_mask))

    hists: list[np.ndarray] = []
    for n_points, radius in LBP_SCALES:
        lbp = local_binary_pattern(gray, P=n_points, R=radius, method="uniform")
        vals = lbp[leaf_mask] if use_mask else lbp.ravel()
        n_bins = n_points + 2
        hist, _ = np.histogram(vals, bins=n_bins, range=(0, n_bins))
        hist = hist.astype(np.float32)
        hist /= hist.sum() + 1e-8  # Chuẩn hóa tỉ lệ % để bất biến với diện tích lá
        hists.append(hist)

    return np.concatenate(hists).astype(np.float32)
