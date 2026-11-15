"""
Trích xuất đặc trưng HOG (Histogram of Oriented Gradients).
"""

import numpy as np
from skimage.feature import hog
from skimage import color, transform
from skimage.io import imread
from tqdm import tqdm


def extract_hog_from_image(
    image_path: str,
    resize_shape: tuple = (128, 128),
    orientations: int = 9,
    pixels_per_cell: tuple = (8, 8),
    cells_per_block: tuple = (2, 2)
) -> np.ndarray:
    """
    Đọc ảnh → chuyển grayscale → resize → tính HOG.
    """
    img = imread(image_path)
    if img.ndim == 3:
        img = color.rgb2gray(img)

    img = transform.resize(img, resize_shape, anti_aliasing=True)

    features = hog(
        img,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )
    return features


def extract_hog_batch(
    image_paths: list,
    labels: list = None,
    **hog_params
) -> tuple:
    """
    Trích xuất HOG cho danh sách ảnh.
    Trả về (X, y) nếu có labels, ngược lại chỉ X.
    """
    features = []
    for path in tqdm(image_paths, desc="Extracting HOG"):
        feat = extract_hog_from_image(path, **hog_params)
        features.append(feat)

    X = np.array(features)
    if labels is not None:
        y = np.array(labels)
        return X, y
    return X
