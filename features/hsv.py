import numpy as np
from skimage.color import rgb2hsv

HSV_BINS = (16, 16, 16)

def extract_hsv(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trích vector đặc trưng HSV 1D float32 (57 chiều) trên các pixel thuộc mask."""
    hsv = rgb2hsv(np.clip(rgb, 0.0, 1.0))
    pixels = hsv[mask] if np.any(mask) else hsv.reshape(-1, 3)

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
