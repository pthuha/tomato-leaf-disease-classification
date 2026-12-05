import argparse
import os
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluate
from features.loader import VALID_FEATURES, extract_split_features, load_split_paths

DEFAULT_KS = (3, 5, 7, 9)
DEFAULT_WEIGHTS = ("uniform", "distance")
DEFAULT_METRICS = ("euclidean", "manhattan", "cosine")
SPLITS = ("train", "val", "test")


def _normalize_pca(pca: float | int | None) -> float | int | None:
    """Chuẩn hóa tham số PCA: (0, 1) giữ float, số nguyên >= 1 ép int, còn lại báo lỗi."""
    if pca is None:
        return None
    if isinstance(pca, bool):
        raise ValueError(f"pca không hợp lệ: {pca!r}")
    val = float(pca)
    if not np.isfinite(val) or val <= 0:
        raise ValueError(f"pca phải dương hữu hạn, nhận: {pca!r}")
    if val < 1.0:
        return val
    if not val.is_integer():
        raise ValueError(f"pca >= 1 phải là số nguyên (số chiều), nhận: {pca!r}")
    return int(val)


def _parse_pca_arg(value: str) -> float | int:
    try:
        parsed = _normalize_pca(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    assert parsed is not None
    return parsed


def _pca_tag(pca: float | int) -> str:
    if isinstance(pca, int):
        return f"pca{pca}d"
    pct = pca * 100.0
    if abs(pct - round(pct)) < 1e-6 and round(pct) < 100:
        return f"pca{int(round(pct))}"
    return f"pca{f'{pct:.4g}'.replace('.', 'p')}"


def load_or_extract_features(
    data_dir: str | Path,
    cache_path: str | Path | None = None,
    feature_names: tuple[str, ...] | list[str] = VALID_FEATURES,
    use_clahe: bool = True,
    use_segment: bool = True,
    n_jobs: int = -1,
) -> tuple[list[str], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Đọc đặc trưng từ cache .npz nếu khớp dataset/cấu hình, hoặc trích bù qua loader."""
    features = tuple(dict.fromkeys(feature_names))
    if not features or any(f not in VALID_FEATURES for f in features):
        raise ValueError(f"feature_names phải thuộc {VALID_FEATURES}, nhận: {features}")

    class_names, splits = load_split_paths(data_dir)
    labels_by_split = {s: splits[s][1] for s in SPLITS}
    split_paths = {
        s: np.asarray([f"{p.parent.name}/{p.name}" for p in splits[s][0]])
        for s in SPLITS
    }

    cache_file = Path(cache_path) if cache_path is not None else None
    cached_payload: dict[str, np.ndarray] = {}

    if cache_file is not None and cache_file.is_file():
        try:
            with np.load(cache_file, allow_pickle=False) as npz:
                files = set(npz.files)
                valid = (
                    "class_names" in files
                    and "use_clahe" in files
                    and "use_segment" in files
                    and [str(c) for c in npz["class_names"].tolist()] == list(class_names)
                    and bool(npz["use_clahe"]) == bool(use_clahe)
                    and bool(npz["use_segment"]) == bool(use_segment)
                    and all(
                        f"y_{s}" in files
                        and f"paths_{s}" in files
                        and np.array_equal(npz[f"y_{s}"], labels_by_split[s])
                        and np.array_equal(npz[f"paths_{s}"], split_paths[s])
                        for s in SPLITS
                    )
                )
                if valid:
                    missing = tuple(
                        f for f in features if not all(f"{s}_{f}" in files for s in SPLITS)
                    )
                    if not missing:
                        feats_by_split = {
                            s: {f: np.asarray(npz[f"{s}_{f}"], dtype=np.float32) for f in features}
                            for s in SPLITS
                        }
                        return class_names, feats_by_split, labels_by_split
                    cached_payload = {k: npz[k].copy() for k in npz.files}
        except (OSError, zipfile.BadZipFile, EOFError, ValueError):
            cached_payload = {}

    missing = tuple(
        f for f in features if not all(f"{s}_{f}" in cached_payload for s in SPLITS)
    )
    if missing:
        cached_payload["class_names"] = np.asarray(class_names)
        cached_payload["use_clahe"] = np.asarray(bool(use_clahe))
        cached_payload["use_segment"] = np.asarray(bool(use_segment))
        for split_name in SPLITS:
            paths, labels = splits[split_name]
            cached_payload[f"y_{split_name}"] = labels
            cached_payload[f"paths_{split_name}"] = split_paths[split_name]
            extracted = extract_split_features(
                paths,
                feature_names=missing,
                use_clahe=use_clahe,
                use_segment=use_segment,
                n_jobs=n_jobs,
                desc=f"{split_name.capitalize()} ({','.join(missing)})",
            )
            for feat_name in missing:
                cached_payload[f"{split_name}_{feat_name}"] = extracted[feat_name]

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
            try:
                # Mở file handle trực tiếp để np.savez không tự nối thêm đuôi .npz.
                with open(tmp_path, "wb") as f:
                    np.savez(f, **cached_payload)
                os.replace(tmp_path, cache_file)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise

    feats_by_split = {
        s: {f: np.asarray(cached_payload[f"{s}_{f}"], dtype=np.float32) for f in features}
        for s in SPLITS
    }
    return class_names, feats_by_split, labels_by_split


def _predict_from_neighbors(
    dists: np.ndarray,
    neighbor_labels: np.ndarray,
    n_classes: int,
    weights: str,
) -> np.ndarray:
    """Dự đoán nhãn từ k láng giềng đã tìm sẵn, khớp quy tắc KNeighborsClassifier."""
    n_samples, k = neighbor_labels.shape
    if weights == "uniform":
        w = np.ones((n_samples, k), dtype=np.float64)
    elif weights == "distance":
        zero_mask = dists == 0.0
        has_zero = zero_mask.any(axis=1, keepdims=True)
        safe_dists = np.where(zero_mask, 1.0, dists)
        w = np.where(has_zero, zero_mask.astype(np.float64), 1.0 / safe_dists)
    else:
        raise ValueError(f"weights không hợp lệ: {weights}")

    scores = np.zeros((n_samples, n_classes), dtype=np.float64)
    rows = np.repeat(np.arange(n_samples), k)
    np.add.at(scores, (rows, neighbor_labels.ravel()), w.ravel())
    return np.argmax(scores, axis=1).astype(np.int64)


def build_knn_pipeline(
    k: int = 5,
    weights: str = "distance",
    metric: str = "cosine",
    use_scaler: bool = True,
    pca: float | int | None = None,
    n_jobs: int = -1,
) -> Pipeline:
    """Tạo sklearn Pipeline gồm Scaler (tùy chọn) -> PCA (tùy chọn) -> KNN."""
    pca_norm = _normalize_pca(pca)
    steps: list[tuple[str, object]] = []
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    if pca_norm is not None:
        steps.append(("pca", PCA(n_components=pca_norm, svd_solver="full")))
    steps.append(
        (
            "knn",
            KNeighborsClassifier(
                n_neighbors=int(k),
                weights=weights,
                metric=metric,
                n_jobs=n_jobs,
            ),
        )
    )
    return Pipeline(steps)


def tune_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
    ks: tuple[int, ...] = DEFAULT_KS,
    weights_list: tuple[str, ...] = DEFAULT_WEIGHTS,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
    scaler_options: tuple[bool, ...] = (True,),
    pca: float | int | None = None,
    n_jobs: int = -1,
) -> tuple[dict, list[dict]]:
    """Tìm bộ siêu tham số KNN tối ưu F1-macro trên tập val (không rò rỉ dữ liệu)."""
    valid_ks = tuple(sorted(k for k in ks if 1 <= k <= len(X_train)))
    if not valid_ks:
        raise ValueError(f"Không có giá trị k nào hợp lệ trong {ks} với {len(X_train)} mẫu train.")

    pca_norm = _normalize_pca(pca)
    trials: list[dict] = []
    max_k = max(valid_ks)

    for use_scaler in scaler_options:
        X_tr = X_train
        X_va = X_val
        if use_scaler:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_va = scaler.transform(X_va)
        if pca_norm is not None:
            pca_model = PCA(n_components=pca_norm, svd_solver="full")
            X_tr = pca_model.fit_transform(X_tr)
            X_va = pca_model.transform(X_va)

        for metric in metrics:
            nn = NearestNeighbors(n_neighbors=max_k, metric=metric, n_jobs=n_jobs)
            nn.fit(X_tr)
            dists_all, idx_all = nn.kneighbors(X_va)
            labels_all = y_train[idx_all]

            for k in valid_ks:
                for weights in weights_list:
                    y_pred = _predict_from_neighbors(
                        dists_all[:, :k], labels_all[:, :k], n_classes, weights
                    )
                    val_f1 = float(
                        f1_score(y_val, y_pred, average="macro", zero_division=0)
                    )
                    trials.append(
                        {
                            "k": int(k),
                            "weights": weights,
                            "metric": metric,
                            "use_scaler": bool(use_scaler),
                            "val_f1_macro": val_f1,
                        }
                    )

    best_params = max(trials, key=lambda r: r["val_f1_macro"])
    return best_params, trials


def train_and_evaluate_feature(
    feature_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    results_dir: str | Path = "results",
    models_dir: str | Path = "models",
    pca: float | int | None = None,
    use_clahe: bool = True,
    use_segment: bool = True,
    n_jobs: int = -1,
    tune: bool = True,
    ks: tuple[int, ...] = DEFAULT_KS,
    weights_list: tuple[str, ...] = DEFAULT_WEIGHTS,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
) -> dict:
    """Tinh chỉnh trên val, fit lại trên train, lưu model .joblib và đánh giá trên test."""
    if len(X_test) == 0:
        raise ValueError("Tập test rỗng.")

    pca_norm = _normalize_pca(pca)
    scaler_options = (False, True) if feature_name == "fusion" else (True,)

    if tune:
        best_params, _ = tune_knn(
            X_train,
            y_train,
            X_val,
            y_val,
            n_classes=len(class_names),
            ks=ks,
            weights_list=weights_list,
            metrics=metrics,
            scaler_options=scaler_options,
            pca=pca_norm,
            n_jobs=n_jobs,
        )
    else:
        best_params = {
            "k": min(5, len(X_train)),
            "weights": "distance",
            "metric": "cosine",
            "use_scaler": feature_name != "fusion",
            "val_f1_macro": None,
        }

    pipe = build_knn_pipeline(
        k=best_params["k"],
        weights=best_params["weights"],
        metric=best_params["metric"],
        use_scaler=best_params["use_scaler"],
        pca=pca_norm,
        n_jobs=n_jobs,
    )

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipe.predict(X_test)
    infer_ms_per_image = (time.perf_counter() - t1) * 1000.0 / len(X_test)

    ablation_suffix = ("" if use_clahe else "_noclahe") + ("" if use_segment else "_noseg")
    pca_suffix = f"_{_pca_tag(pca_norm)}" if pca_norm is not None else ""
    run_name = f"knn_{feature_name}{ablation_suffix}{pca_suffix}"

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, models_path / f"{run_name}.joblib")

    n_raw = int(X_train.shape[1])
    n_after = int(pipe.named_steps["pca"].n_components_) if pca_norm is not None else n_raw
    extra: dict = {
        "classifier": "knn",
        "feature": feature_name,
        "n_features": n_after,
        "segment": bool(use_segment),
        "clahe": bool(use_clahe),
        "pca": pca_norm,
        "train_seconds": round(train_seconds, 3),
        "infer_ms_per_image": round(infer_ms_per_image, 3),
        "best_params": {
            "k": int(best_params["k"]),
            "weights": best_params["weights"],
            "metric": best_params["metric"],
            "use_scaler": bool(best_params["use_scaler"]),
        },
    }
    if best_params["val_f1_macro"] is not None:
        extra["val_f1_macro"] = round(float(best_params["val_f1_macro"]), 4)
    if pca_norm is not None:
        extra["n_features_raw"] = n_raw
        extra["n_features_after_pca"] = n_after

    return evaluate.save_eval_outputs(
        model_name=run_name,
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        results_dir=results_dir,
        extra=extra,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Huấn luyện và đánh giá KNN trên 4 bộ đặc trưng HSV, LBP, HOG, Fusion."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/tomato_split"))
    parser.add_argument("--cache", type=Path, default=Path("data/features_cache.npz"))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--features",
        nargs="+",
        default=list(VALID_FEATURES),
        choices=VALID_FEATURES,
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--pca", type=_parse_pca_arg, default=None)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--no-segment", action="store_true")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    use_clahe = not args.no_clahe
    use_segment = not args.no_segment
    cache_path = None if args.no_cache else args.cache

    class_names, feats_by_split, labels_by_split = load_or_extract_features(
        data_dir=args.data_dir,
        cache_path=cache_path,
        feature_names=args.features,
        use_clahe=use_clahe,
        use_segment=use_segment,
        n_jobs=args.n_jobs,
    )

    records = []
    for feat_name in dict.fromkeys(args.features):
        rec = train_and_evaluate_feature(
            feature_name=feat_name,
            X_train=feats_by_split["train"][feat_name],
            y_train=labels_by_split["train"],
            X_val=feats_by_split["val"][feat_name],
            y_val=labels_by_split["val"],
            X_test=feats_by_split["test"][feat_name],
            y_test=labels_by_split["test"],
            class_names=class_names,
            results_dir=args.results_dir,
            models_dir=args.models_dir,
            pca=args.pca,
            use_clahe=use_clahe,
            use_segment=use_segment,
            n_jobs=args.n_jobs,
            tune=not args.no_tune,
        )
        records.append(rec)

    print("\n=== Tóm tắt kết quả KNN (test) ===")
    for r in records:
        print(
            f"{r['model']:18} | Acc={r['accuracy']:.4f} | F1-macro={r['f1_macro']:.4f} "
            f"| Infer={r['infer_ms_per_image']} ms/img | Params={r['best_params']}"
        )


if __name__ == "__main__":
    main()
