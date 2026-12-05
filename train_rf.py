"""Huấn luyện và đánh giá Random Forest trên 4 bộ đặc trưng (HSV, LBP, HOG, Fusion)."""

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import evaluate
from features.loader import VALID_FEATURES, extract_split_features, load_split_paths


def load_or_extract_split(
    split_name: str,
    paths: list[Path],
    labels: np.ndarray,
    features: tuple[str, ...],
    cache_dir: Path | None,
    n_jobs: int,
) -> dict[str, np.ndarray]:
    """Đọc đặc trưng từ cache .npz nếu khớp nhãn và đủ đặc trưng; ngược lại trích mới 1 lần."""
    cache_path = cache_dir / f"{split_name}.npz" if cache_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        with np.load(cache_path) as data:
            if (
                "y" in data.files
                and np.array_equal(data["y"], labels)
                and all(f in data.files for f in features)
            ):
                print(f"[{split_name}] Nạp cache: {cache_path}")
                return {f: data[f] for f in features}

    extracted = extract_split_features(
        paths,
        feature_names=features,
        use_clahe=True,
        use_segment=True,
        n_jobs=n_jobs,
        desc=f"{split_name} ({','.join(features)})",
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, y=labels, **extracted)
    return extracted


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

    t0 = time.perf_counter()
    y_pred_test = clf.predict(X_test)
    infer_ms = (time.perf_counter() - t0) * 1000.0 / len(X_test)

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "class_names": class_names,
            "feature": feat,
            "params": {
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_leaf": min_samples_leaf,
                "class_weight": class_weight,
                "seed": seed,
            },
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
        },
    )


def run_training(
    data_dir: str | Path,
    features: tuple[str, ...] = VALID_FEATURES,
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
    class_names, splits = load_split_paths(data_dir)
    cache_path = Path(cache_dir) if cache_dir is not None else None

    feat_by_split = {
        sp: load_or_extract_split(
            sp, splits[sp][0], splits[sp][1], features, cache_path, n_jobs
        )
        for sp in ("train", "val", "test")
    }

    records = []
    for feat in features:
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
        features=tuple(dict.fromkeys(args.features)),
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