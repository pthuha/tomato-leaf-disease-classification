import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from scipy.ndimage import binary_fill_holes, label
from skimage.color import lab2rgb, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.filters import threshold_otsu
from skimage.morphology import closing, disk, opening

IMG_SIZE = (128, 128)

def _segment_leaf(lab: np.ndarray) -> np.ndarray:
    """Tách vùng lá dựa trên sai khác màu (a*, b*) so với mẫu nền ít sắc nhất ở 4 góc."""
    h, w = lab.shape[:2]
    c = 8
    corners = np.concatenate([
        lab[:c, :c, 1:].reshape(-1, 2),
        lab[:c, -c:, 1:].reshape(-1, 2),
        lab[-c:, :c, 1:].reshape(-1, 2),
        lab[-c:, -c:, 1:].reshape(-1, 2),
    ])
    # Lấy 25% pixel ít sắc nhất ở 4 góc để chắc chắn là nền (kể cả khi lá chạm 2 góc như Early_blight).
    corner_chroma = np.hypot(corners[:, 0], corners[:, 1])
    bg_samples = corners[np.argsort(corner_chroma)[: max(1, len(corners) // 4)]]
    bg_ab = np.median(bg_samples, axis=0)
    # Nếu cả 4 góc đều là màu lá xanh đậm (ảnh cận cảnh), giữ nguyên toàn ảnh.
    if bg_ab[0] < -10.0 and float(np.hypot(bg_ab[0], bg_ab[1])) > 20.0:
        return np.ones((h, w), dtype=bool)

    dist = np.hypot(lab[..., 1] - bg_ab[0], lab[..., 2] - bg_ab[1])
    if float(dist.max() - dist.min()) < 1e-6:
        return np.ones((h, w), dtype=bool)

    bg_dist = np.hypot(bg_samples[:, 0] - bg_ab[0], bg_samples[:, 1] - bg_ab[1])
    bg_thresh = float(np.percentile(bg_dist, 95)) + 4.5
    otsu_thresh = float(threshold_otsu(dist))
    thresh = min(0.6 * otsu_thresh, max(7.0, bg_thresh))

    mask = dist > thresh
    mask = opening(mask, disk(2))
    mask = closing(mask, disk(2))
    mask = binary_fill_holes(mask)

    # Xóa các chấm nhiễu rời rạc nhỏ (< 10% diện tích lá chính), vẫn giữ lá phụ nếu có.
    labeled, n_comp = label(mask)
    if n_comp > 1:
        sizes = np.bincount(labeled.ravel())[1:]
        keep = sizes >= max(50, 0.1 * sizes.max())
        mask = np.isin(labeled, np.flatnonzero(keep) + 1)
        
    if mask.mean() < 0.05:
        return np.ones((h, w), dtype=bool)
    return mask.astype(bool)

def preprocess_image(
    path: str | Path,
    use_clahe: bool = True,
    use_segment: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Đọc ảnh và trả về (rgb float32 [0, 1] shape (128,128,3), mask bool (128,128))."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
        rgb = np.asarray(img, dtype=np.float32) / 255.0
    lab = rgb2lab(rgb) if (use_clahe or use_segment) else None
    if use_clahe:
        lab_clahe = lab.copy()
        l_norm = np.clip(lab_clahe[..., 0] / 100.0, 0.0, 1.0)
        lab_clahe[..., 0] = equalize_adapthist(l_norm, clip_limit=0.01) * 100.0
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Conversion from CIE-LAB", category=UserWarning
            )
            rgb = np.clip(lab2rgb(lab_clahe), 0.0, 1.0).astype(np.float32)
    if use_segment:
        mask = _segment_leaf(lab)
    else:
        mask = np.ones(IMG_SIZE, dtype=bool)
    return rgb, mask
