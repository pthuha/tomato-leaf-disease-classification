"""Huấn luyện và đánh giá Random Forest trên 4 bộ đặc trưng (HSV, LBP, HOG, Fusion)."""

import argparse
import os
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import evaluate
from features.loader import VALID_FEATURES, extract_split_features, load_split_paths


def _check_int(
    name: str, val: object, *, min_val: int | None = None, nonzero: bool = False
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} phải là số nguyên, nhận: {val!r}")
    ival = int(val)
    if (min_val is not None and ival < min_val) or (nonzero and ival == 0):
        raise ValueError(f"{name} không hợp lệ: {val!r}")
    return ival


def load_or_extract_split(
    split_name: str,
    paths: list[Path],
    labels: np.ndarray,
    features: tuple[str, ...],
    cache_dir: str | Path | None,
    n_jobs: int,
) -> dict[str, np.ndarray]:
    """Đọc đặc trưng từ cache .npz nếu khớp nhãn/đường dẫn; trích bù phần thiếu và ghi atomic."""
    if cache_dir is None:
        return extract_split_features(
            paths,
            feature_names=features,
            use_clahe=True,
            use_segment=True,
            n_jobs=n_jobs,
            desc=f"{split_name} ({','.join(features)})",
        )

    cache_path = Path(cache_dir) / f"{split_name}.npz"
    rel_paths = np.asarray([f"{p.parent.name}/{p.name}" for p in paths])
    cached: dict[str, np.ndarray] = {}
    missing = features

    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                files = set(data.files)
                if (
                    "y" in files
                    and "paths" in files
                    and np.array_equal(data["y"], labels)
                    and np.array_equal(data["paths"], rel_paths)
                ):
                    missing = tuple(f for f in features if f not in files)
                    if not missing:
                        print(f"[{split_name}] Nạp cache: {cache_path}")
                        return {f: np.asarray(data[f], dtype=np.float32) for f in features}
                    cached = {k: data[k].copy() for k in data.files}
        except (OSError, zipfile.BadZipFile, EOFError, ValueError):
            cached = {}
            missing = features

    extracted = extract_split_features(
        paths,
        feature_names=missing,
        use_clahe=True,
        use_segment=True,
        n_jobs=n_jobs,
        desc=f"{split_name} ({','.join(missing)})",
    )
    cached["y"] = np.asarray(labels, dtype=np.int64)
    cached["paths"] = rel_paths
    cached.update(extracted)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.tmp")
    try:
        # Mở file handle trực tiếp để np.savez không tự nối thêm đuôi .npz.
        with open(tmp_path, "wb") as f:
            np.savez(f, **cached)
        os.replace(tmp_path, cache_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {f: np.asarray(cached[f], dtype=np.float32) for f in features}


def train_one_feature(
    feat: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    models_dir: Path,
    results_dir: Path,
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    class_weight: str | None = None,
    n_jobs: int = -1,
    seed: int = 42,
) -> dict:
    """Train 1 mô hình Random Forest, log điểm val, đánh giá test và lưu checkpoint + results."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=n_jobs,
    )

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    val_metrics, _, _ = evaluate.compute_metrics(
        y_val, clf.predict(X_val), class_names=class_names
    )
    print(
        f"[rf_{feat}] Val Acc={val_metrics['accuracy']:.4f}, "
        f"Val F1-macro={val_metrics['f1_macro']:.4f} (train={train_seconds:.2f}s)"
    )

    if len(X_test) == 0:
        raise ValueError("Tập test rỗng.")

    t0 = time.perf_counter()
    y_pred_test = clf.predict(X_test)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test)

    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": class_weight,
        "seed": seed,
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "class_names": class_names,
            "feature": feat,
            "params": params,
        },
        models_dir / f"rf_{feat}.joblib",
        compress=3,
    )

    return evaluate.save_eval_outputs(
        model_name=f"rf_{feat}",
        y_true=y_test,
        y_pred=y_pred_test,
        class_names=class_names,
        results_dir=results_dir,
        extra={
            "classifier": "rf",
            "feature": feat,
            "n_features": int(X_train.shape[1]),
            "segment": True,
            "clahe": True,
            "pca": None,
            "train_seconds": round(train_seconds, 3),
            "infer_ms_per_image": round(infer_ms, 4),
            "params": params,
            "val_f1_macro": round(val_metrics["f1_macro"], 4),
        },
    )


def run_training(
    data_dir: str | Path,
    features: str | Iterable[str] = VALID_FEATURES,
    cache_dir: str | Path | None = None,
    models_dir: str | Path = "models",
    results_dir: str | Path = "results",
    n_estimators: int = 200,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    class_weight: str | None = None,
    n_jobs: int = -1,
    seed: int = 42,
) -> list[dict]:
    """Chạy toàn bộ pipeline trích đặc trưng + train Random Forest cho danh sách đặc trưng."""
    feat_list = (features,) if isinstance(features, str) else tuple(dict.fromkeys(features))
    if not feat_list or any(f not in VALID_FEATURES for f in feat_list):
        raise ValueError(f"features phải thuộc {VALID_FEATURES}, nhận: {feat_list}")
    n_estimators = _check_int("n_estimators", n_estimators, min_val=1)
    if max_depth is not None:
        max_depth = _check_int("max_depth", max_depth, min_val=1)
    min_samples_leaf = _check_int("min_samples_leaf", min_samples_leaf, min_val=1)
    seed = _check_int("seed", seed, min_val=0)
    n_jobs = _check_int("n_jobs", n_jobs, nonzero=True)
    if class_weight not in (None, "balanced", "balanced_subsample"):
        raise ValueError(f"class_weight không hợp lệ: {class_weight!r}")

    class_names, splits = load_split_paths(data_dir)
    cache_path = Path(cache_dir) if cache_dir is not None else None

    feat_by_split = {
        sp: load_or_extract_split(
            sp, splits[sp][0], splits[sp][1], feat_list, cache_path, n_jobs
        )
        for sp in ("train", "val", "test")
    }

    records = []
    for feat in feat_list:
        rec = train_one_feature(
            feat=feat,
            X_train=feat_by_split["train"][feat],
            y_train=splits["train"][1],
            X_val=feat_by_split["val"][feat],
            y_val=splits["val"][1],
            X_test=feat_by_split["test"][feat],
            y_test=splits["test"][1],
            class_names=class_names,
            models_dir=Path(models_dir),
            results_dir=Path(results_dir),
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight=class_weight,
            n_jobs=n_jobs,
            seed=seed,
        )
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện Random Forest (TV3).")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--features", nargs="+", choices=VALID_FEATURES, default=list(VALID_FEATURES)
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    parser.add_argument(
        "--class-weight", choices=("balanced", "balanced_subsample"), default=None
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_training(
        data_dir=args.data_dir,
        features=args.features,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight=args.class_weight,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()