"""Đọc dataset train/val/test và trích xuất song song các bộ đặc trưng."""

from collections.abc import Iterable
import os
from pathlib import Path
import zipfile

import joblib
import numpy as np
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
VALID_FEATURES = ("hsv", "lbp", "hog", "fusion")
BASE_FEATURES = ("hsv", "lbp", "hog")
SPLITS = ("train", "val", "test")


def cache_file_path(
    cache_dir: str | Path, use_clahe: bool = True, use_segment: bool = True
) -> Path:
    """Tên file cache .npz gắn cờ clahe/segment để ablation không ghi đè baseline."""
    return Path(cache_dir) / f"features_clahe{int(use_clahe)}_seg{int(use_segment)}.npz"


def load_split_paths(
    data_dir: str | Path,
) -> tuple[list[str], dict[str, tuple[list[Path], np.ndarray]]]:
    """Đọc đường dẫn ảnh và nhãn từ train/val/test, kiểm tra khớp danh sách lớp."""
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
            raise ValueError(f"Danh sách lớp ở '{split_name}' không khớp với 'train'.")

        paths: list[Path] = []
        labels: list[int] = []
        for idx, cls in enumerate(classes):
            cls_files = sorted(
                p
                for p in (split_dir / cls).iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
            if not cls_files:
                raise ValueError(f"Lớp '{cls}' trong '{split_name}' không có ảnh nào.")
            paths.extend(cls_files)
            labels.extend([idx] * len(cls_files))

        splits[split_name] = (paths, np.asarray(labels, dtype=np.int64))

    assert ref_classes is not None
    return ref_classes, splits


def _resolve_funcs(needed_base: tuple[str, ...], need_fusion: bool):
    """Lazy-import module của TV1/TV2/TV3 đúng lúc cần để tách biệt phát triển."""
    from features.preprocess import preprocess_image

    extractors = {}
    if "hsv" in needed_base:
        from features.hsv import extract_hsv
        extractors["hsv"] = extract_hsv
    if "lbp" in needed_base:
        from features.lbp import extract_lbp
        extractors["lbp"] = extract_lbp
    if "hog" in needed_base:
        from features.hog import extract_hog
        extractors["hog"] = extract_hog

    fuse_fn = None
    if need_fusion:
        from features.fusion import fuse_features
        fuse_fn = fuse_features

    return preprocess_image, extractors, fuse_fn


def _extract_one(
    path: Path,
    requested: tuple[str, ...],
    needed_base: tuple[str, ...],
    need_fusion: bool,
    use_clahe: bool,
    use_segment: bool,
) -> dict[str, np.ndarray]:
    # Hàm top-level nhận tham số thuần để joblib (loky) pickle an toàn trên Windows.
    preprocess_image, extractors, fuse_fn = _resolve_funcs(needed_base, need_fusion)
    rgb, mask = preprocess_image(path, use_clahe=use_clahe, use_segment=use_segment)

    vecs = {name: extractors[name](rgb, mask) for name in needed_base}
    if need_fusion:
        assert fuse_fn is not None
        vecs["fusion"] = fuse_fn(vecs["hsv"], vecs["lbp"], vecs["hog"])

    return {name: vecs[name] for name in requested}


def extract_split_features(
    paths: Iterable[str | Path],
    feature_names: str | tuple[str, ...] | list[str] = VALID_FEATURES,
    use_clahe: bool = True,
    use_segment: bool = True,
    n_jobs: int = -1,
    desc: str = "Extracting",
) -> dict[str, np.ndarray]:
    """Tiền xử lý mỗi ảnh 1 lần và trích xuất song song các đặc trưng được yêu cầu."""
    if isinstance(paths, (str, Path)):
        raise TypeError("paths phải là danh sách đường dẫn ảnh, không phải 1 đường dẫn đơn.")
    paths = list(paths)
    if not paths:
        raise ValueError("Danh sách đường dẫn ảnh rỗng.")

    requested = (
        (feature_names,)
        if isinstance(feature_names, str)
        else tuple(dict.fromkeys(feature_names))
    )
    if not requested or any(name not in VALID_FEATURES for name in requested):
        raise ValueError(f"feature_names phải thuộc {VALID_FEATURES}, nhận: {requested}")

    need_fusion = "fusion" in requested
    needed_base = BASE_FEATURES if need_fusion else tuple(n for n in BASE_FEATURES if n in requested)

    # Kiểm tra import ngay ở process chính để báo lỗi gọn trước khi spawn worker.
    _resolve_funcs(needed_base, need_fusion)

    rows = list(
        tqdm(
            joblib.Parallel(n_jobs=n_jobs, return_as="generator")(
                joblib.delayed(_extract_one)(
                    p, requested, needed_base, need_fusion, use_clahe, use_segment
                )
                for p in paths
            ),
            total=len(paths),
            desc=desc,
        )
    )
    return {
        name: np.vstack([row[name] for row in rows]).astype(np.float32, copy=False)
        for name in requested
    }


def load_or_extract_cached(
    classes: list[str],
    splits: dict[str, tuple[list[Path], np.ndarray]],
    feature_names: tuple[str, ...] | list[str] = VALID_FEATURES,
    *,
    cache_path: str | Path | None = None,
    use_clahe: bool = True,
    use_segment: bool = True,
    n_jobs: int = -1,
    extract_fn=None,
) -> dict[str, dict[str, np.ndarray]]:
    """Đọc đặc trưng từ cache .npz (nếu khớp lớp/nhãn/đường dẫn/cờ) hoặc trích bù và ghi atomic."""
    features = (
        (feature_names,)
        if isinstance(feature_names, str)
        else tuple(dict.fromkeys(feature_names))
    )
    if not features or any(f not in VALID_FEATURES for f in features):
        raise ValueError(f"feature_names phải thuộc {VALID_FEATURES}, nhận: {features}")

    extractor = extract_fn if extract_fn is not None else extract_split_features
    if cache_path is None:
        return {
            split: extractor(
                splits[split][0],
                feature_names=features,
                use_clahe=use_clahe,
                use_segment=use_segment,
                n_jobs=n_jobs,
                desc=f"{split} ({','.join(features)})",
            )
            for split in SPLITS
        }

    cache_file = Path(cache_path)
    split_paths = {
        s: np.asarray([f"{p.parent.name}/{p.name}" for p in splits[s][0]])
        for s in SPLITS
    }
    cached: dict[str, np.ndarray] = {}

    if cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as data:
                files = set(data.files)
                valid = (
                    "classes" in files
                    and "use_clahe" in files
                    and "use_segment" in files
                    and [str(c) for c in data["classes"].tolist()] == list(classes)
                    and bool(data["use_clahe"]) == bool(use_clahe)
                    and bool(data["use_segment"]) == bool(use_segment)
                    and all(
                        f"y_{s}" in files
                        and f"paths_{s}" in files
                        and np.array_equal(data[f"y_{s}"], splits[s][1])
                        and np.array_equal(data[f"paths_{s}"], split_paths[s])
                        for s in SPLITS
                    )
                )
                if valid:
                    missing = tuple(
                        f for f in features if not all(f"{s}_{f}" in files for s in SPLITS)
                    )
                    if not missing:
                        return {
                            split: {
                                feat: np.asarray(data[f"{split}_{feat}"], dtype=np.float32)
                                for feat in features
                            }
                            for split in SPLITS
                        }
                    cached = {k: data[k].copy() for k in data.files}
        except (OSError, zipfile.BadZipFile, EOFError, ValueError):
            cached = {}

    missing = tuple(f for f in features if not all(f"{s}_{f}" in cached for s in SPLITS))
    if missing:
        cached["classes"] = np.asarray(classes)
        cached["use_clahe"] = np.asarray(bool(use_clahe))
        cached["use_segment"] = np.asarray(bool(use_segment))
        for split in SPLITS:
            _, labels = splits[split]
            cached[f"y_{split}"] = np.asarray(labels, dtype=np.int64)
            cached[f"paths_{split}"] = split_paths[split]

        cached_bases = {b for b in BASE_FEATURES if all(f"{s}_{b}" in cached for s in SPLITS)}
        fuse_from_cache = (
            "fusion" in missing
            and bool(cached_bases)
            and set(BASE_FEATURES).issubset(cached_bases | set(missing))
        )
        to_extract = tuple(f for f in missing if f != "fusion") if fuse_from_cache else missing
        if to_extract:
            for split in SPLITS:
                paths, _ = splits[split]
                extracted = extractor(
                    paths,
                    feature_names=to_extract,
                    use_clahe=use_clahe,
                    use_segment=use_segment,
                    n_jobs=n_jobs,
                    desc=f"{split} ({','.join(to_extract)})",
                )
                for feat in to_extract:
                    cached[f"{split}_{feat}"] = extracted[feat]
        if fuse_from_cache:
            from features.fusion import fuse_features

            for split in SPLITS:
                cached[f"{split}_fusion"] = np.vstack(
                    [
                        fuse_features(h, l, g)
                        for h, l, g in zip(
                            cached[f"{split}_hsv"],
                            cached[f"{split}_lbp"],
                            cached[f"{split}_hog"],
                        )
                    ]
                ).astype(np.float32, copy=False)

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
        try:
            # Mở file handle trực tiếp để np.savez không tự nối thêm đuôi .npz.
            with open(tmp_path, "wb") as f:
                np.savez(f, **cached)
            os.replace(tmp_path, cache_file)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    return {
        split: {
            feat: np.asarray(cached[f"{split}_{feat}"], dtype=np.float32)
            for feat in features
        }
        for split in SPLITS
    }