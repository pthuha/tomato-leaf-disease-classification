import numpy as np
from skimage.color import rgb2hsv

HSV_BINS = (16, 16, 16)

def extract_hsv(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trích vector đặc trưng HSV 1D float32 (57 chiều) trên các pixel thuộc mask."""
    rgb_arr = np.asarray(rgb, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=bool)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3 or rgb_arr.size == 0:
        raise ValueError(f"Kỳ vọng rgb shape (H, W, 3) khác rỗng, nhận {rgb_arr.shape}")
    if mask_arr.shape != rgb_arr.shape[:2]:
        raise ValueError(f"mask shape {mask_arr.shape} không khớp rgb {rgb_arr.shape[:2]}")
    if not np.isfinite(rgb_arr).all():
        raise ValueError("Ảnh rgb chứa NaN hoặc Inf.")

    rgb_pixels = rgb_arr[mask_arr] if np.any(mask_arr) else rgb_arr.reshape(-1, 3)
    pixels = rgb2hsv(np.clip(rgb_pixels, 0.0, 1.0))

    hists = []
    moments = []
    for ch_idx, n_bins in enumerate(HSV_BINS):
        ch = pixels[:, ch_idx]
        hist, _ = np.histogram(ch, bins=n_bins, range=(0.0, 1.0))
        hists.append(hist.astype(np.float32) / float(len(ch)))

        mean = float(ch.mean())
        std = float(ch.std())
        skew = float(np.cbrt(np.mean((ch - mean) ** 3)))
        moments.extend((mean, std, skew))

    return np.concatenate([*hists, np.asarray(moments, dtype=np.float32)]).astype(np.float32)
