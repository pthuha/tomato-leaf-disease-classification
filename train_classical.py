"""Model 1: Trích xuất đặc trưng HSV Color Histogram + HOG và phân loại bằng KNN."""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from skimage import color
from skimage.feature import hog
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import evaluate

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def extract_hsv_hog(image_path: str | Path, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Trích xuất vector đặc trưng [HSV histogram 512d + HOG 1764d] = 2276 chiều."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0

    hsv = color.rgb2hsv(arr)
    hsv_hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=(8, 8, 8),
        range=((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
    )
    hsv_hist = hsv_hist.ravel().astype(np.float32)
    hsv_hist /= hsv_hist.sum() + 1e-8

    gray = color.rgb2gray(arr)
    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    return np.concatenate([hsv_hist, hog_feat])


def load_split_paths(
    data_dir: str | Path,
) -> tuple[list[str], dict[str, tuple[list[Path], np.ndarray]]]:
    """Đọc danh sách đường dẫn ảnh và nhãn từ train/val/test, kiểm tra khớp lớp."""
    root = Path(data_dir)
    splits: dict[str, tuple[list[Path], np.ndarray]] = {}
    ref_classes: list[str] | None = None

    for split_name in ("train", "val", "test"):
        split_dir = root / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục split: {split_dir}")

        classes = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
        if not classes:
            raise ValueError(f"Không có thư mục lớp nào trong {split_dir}")
        if ref_classes is None:
            ref_classes = classes
        elif classes != ref_classes:
            raise ValueError(
                f"Danh sách lớp ở '{split_name}' không khớp với 'train'."
            )

        paths: list[Path] = []
        labels: list[int] = []
        for idx, cls in enumerate(classes):
            cls_files = sorted(
                p
                for p in (split_dir / cls).iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            paths.extend(cls_files)
            labels.extend([idx] * len(cls_files))

        if not paths:
            raise ValueError(f"Tập '{split_name}' không có ảnh nào.")
        splits[split_name] = (paths, np.asarray(labels, dtype=np.int64))

    assert ref_classes is not None
    return ref_classes, splits


def extract_dataset(paths: list[Path], desc: str) -> np.ndarray:
    """Trích xuất đặc trưng HSV+HOG cho danh sách ảnh."""
    feats = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(extract_hsv_hog)(p) for p in tqdm(paths, desc=desc)
    )
    return np.vstack(feats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện model HSV+HOG + KNN.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--k-values", nargs="+", type=int, default=[3, 5, 7, 9])
    args = parser.parse_args()

    classes, splits = load_split_paths(args.data_dir)
    train_paths, y_train = splits["train"]
    val_paths, y_val = splits["val"]
    test_paths, y_test = splits["test"]

    t0 = time.perf_counter()
    X_train = extract_dataset(train_paths, desc="Train HSV+HOG")
    X_val = extract_dataset(val_paths, desc="Val HSV+HOG")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    best_k = args.k_values[0]
    best_val_f1 = -1.0
    best_knn = None

    # shortcut: no PCA before KNN to keep the classical pipeline easy to explain; add PCA(0.95) if inference becomes too slow on larger datasets
    for k in args.k_values:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        knn.fit(X_train_scaled, y_train)
        val_pred = knn.predict(X_val_scaled)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        print(f"k={k}: val F1-macro={val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_k = k
            best_knn = knn

    train_seconds = time.perf_counter() - t0
    assert best_knn is not None
    best_pipe = Pipeline([("scaler", scaler), ("knn", best_knn)])

    t1 = time.perf_counter()
    X_test = extract_dataset(test_paths, desc="Test HSV+HOG")
    y_pred = best_pipe.predict(X_test)
    infer_ms = ((time.perf_counter() - t1) / len(test_paths)) * 1000.0

    args.models_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.models_dir / "hsv_hog_knn.joblib"
    joblib.dump({"pipeline": best_pipe, "classes": classes, "best_k": best_k}, model_path)
    print(f"Đã lưu model -> {model_path} (best_k={best_k})")

    evaluate.save_eval_outputs(
        model_name="hsv_hog_knn",
        y_true=y_test,
        y_pred=y_pred,
        class_names=classes,
        results_dir=args.results_dir,
        extra={
            "best_k": best_k,
            "val_f1_macro": round(float(best_val_f1), 4),
            "train_seconds": round(train_seconds, 2),
            "infer_ms_per_image": round(infer_ms, 3),
        },
    )


if __name__ == "__main__":
    main()
