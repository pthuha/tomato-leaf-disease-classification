"""Huấn luyện và đánh giá mô hình SVM (RBF) trên các bộ đặc trưng HSV, LBP, HOG, Fusion."""

import argparse
import os
import time
import zipfile
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import evaluate
from features.fusion import fuse_features
from features.loader import BASE_FEATURES, VALID_FEATURES, extract_split_features, load_split_paths

SPLITS = ("train", "val", "test")


def _positive_float(value: str) -> float:
    try:
        val = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Giá trị số không hợp lệ: {value!r}") from exc
    if not np.isfinite(val) or val <= 0:
        raise argparse.ArgumentTypeError(f"Giá trị phải là số dương hữu hạn, nhận: {value!r}")
    return val


def _parse_gamma(value: str) -> str | float:
    if value in ("scale", "auto"):
        return value
    return _positive_float(value)


def _parse_class_weight(value: str) -> str | None:
    lowered = value.strip().lower()
    if lowered == "none":
        return None
    if lowered == "balanced":
        return "balanced"
    raise argparse.ArgumentTypeError(f"class_weight chỉ nhận 'none' hoặc 'balanced', nhận: {value!r}")


def load_or_extract_splits(
    classes: list[str],
    splits: dict[str, tuple[list[Path], np.ndarray]],
    feature_names: tuple[str, ...],
    use_clahe: bool = True,
    use_segment: bool = True,
    n_jobs: int = -1,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Đọc từ cache .npz (nếu khớp nhãn/lớp) hoặc trích đặc trưng 1 lần mỗi split."""
    if cache_dir is None:
        return {
            split: extract_split_features(
                splits[split][0],
                feature_names=feature_names,
                use_clahe=use_clahe,
                use_segment=use_segment,
                n_jobs=n_jobs,
                desc=f"{split} ({','.join(feature_names)})",
            )
            for split in SPLITS
        }

    cache_path = Path(cache_dir) / f"features_clahe{int(use_clahe)}_seg{int(use_segment)}.npz"
    split_paths = {
        s: np.asarray([f"{p.parent.name}/{p.name}" for p in splits[s][0]])
        for s in SPLITS
    }
    cached: dict[str, np.ndarray] = {}
    if cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                files = set(data.files)
                valid = (
                    "classes" in files
                    and data["classes"].tolist() == list(classes)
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
                        f for f in feature_names if not all(f"{s}_{f}" in files for s in SPLITS)
                    )
                    if not missing:
                        return {
                            split: {
                                feat: np.asarray(data[f"{split}_{feat}"], dtype=np.float32)
                                for feat in feature_names
                            }
                            for split in SPLITS
                        }
                    cached = {k: data[k].copy() for k in data.files}
        except (OSError, zipfile.BadZipFile, EOFError, ValueError):
            cached = {}

    missing = tuple(f for f in feature_names if not all(f"{s}_{f}" in cached for s in SPLITS))
    if missing:
        cached["classes"] = np.asarray(classes)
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
                extracted = extract_split_features(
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
            for split in SPLITS:
                cached[f"{split}_fusion"] = np.vstack(
                    [
                        fuse_features(h, l, g)
                        for h, l, g in zip(
                            cached[f"{split}_hsv"], cached[f"{split}_lbp"], cached[f"{split}_hog"]
                        )
                    ]
                ).astype(np.float32, copy=False)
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

    return {
        split: {feat: np.asarray(cached[f"{split}_{feat}"], dtype=np.float32) for feat in feature_names}
        for split in SPLITS
    }


def _fit_eval_svc(
    X_tr: np.ndarray,
    y_train: np.ndarray,
    X_va: np.ndarray,
    y_val: np.ndarray,
    c: float,
    gamma: str | float,
    cw: str | None,
    cache_size: float,
) -> tuple[float, str | float, str | None, float]:
    svc = SVC(kernel="rbf", C=c, gamma=gamma, class_weight=cw, cache_size=cache_size)
    svc.fit(X_tr, y_train)
    val_f1 = float(f1_score(y_val, svc.predict(X_va), average="macro", zero_division=0))
    return c, gamma, cw, val_f1


def _validate_grid(
    c_values: Iterable[float],
    gamma_values: Iterable[str | float],
    class_weights: Iterable[str | None],
) -> tuple[list[float], list[str | float], list[str | None]]:
    c_list = list(c_values)
    g_list = list(gamma_values)
    cw_list = list(class_weights)
    if not c_list or not g_list or not cw_list:
        raise ValueError("c_values, gamma_values và class_weights phải khác rỗng.")
    valid_c: list[float] = []
    for c in c_list:
        if (
            isinstance(c, (bool, np.bool_))
            or not isinstance(c, (int, float, np.integer, np.floating))
            or not np.isfinite(c)
            or c <= 0
        ):
            raise ValueError(f"c_values phải chứa số dương hữu hạn, nhận: {c_list}")
        valid_c.append(float(c))
    valid_g: list[str | float] = []
    for g in g_list:
        if isinstance(g, str):
            if g not in ("scale", "auto"):
                raise ValueError(f"gamma chuỗi chỉ nhận 'scale' hoặc 'auto', nhận: {g!r}")
            valid_g.append(g)
        elif (
            isinstance(g, (bool, np.bool_))
            or not isinstance(g, (int, float, np.integer, np.floating))
            or not np.isfinite(g)
            or g <= 0
        ):
            raise ValueError(f"gamma số phải dương hữu hạn, nhận: {g!r}")
        else:
            valid_g.append(float(g))
    if any(cw is not None and cw != "balanced" for cw in cw_list):
        raise ValueError(f"class_weights chỉ nhận None hoặc 'balanced', nhận: {cw_list}")
    return list(dict.fromkeys(valid_c)), list(dict.fromkeys(valid_g)), list(dict.fromkeys(cw_list))


def tune_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    c_values: Iterable[float],
    gamma_values: Iterable[str | float],
    class_weights: Iterable[str | None],
    use_scaler: bool = True,
    n_jobs: int = -1,
    cache_size: float = 1000.0,
    run_name: str = "svm",
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Duyệt lưới (C, gamma, class_weight) trên tập val theo F1-macro, trả về (best_params, trials)."""
    c_list, g_list, cw_list = _validate_grid(c_values, gamma_values, class_weights)
    if use_scaler:
        tune_scaler = StandardScaler()
        X_tr = tune_scaler.fit_transform(X_train)
        X_va = tune_scaler.transform(X_val)
    else:
        X_tr, X_va = X_train, X_val

    grid = [(c, gamma, cw) for c in c_list for gamma in g_list for cw in cw_list]
    n_workers = min(len(grid), joblib.effective_n_jobs(n_jobs))
    if n_workers == 1:
        evals = (_fit_eval_svc(X_tr, y_train, X_va, y_val, c, g, cw, cache_size) for c, g, cw in grid)
    else:
        # Chia đều cache_size cho các worker để tránh ngốn RAM khi chạy song song.
        worker_cache = min(cache_size, max(50.0, cache_size / n_workers))
        evals = joblib.Parallel(n_jobs=n_workers, return_as="generator")(
            joblib.delayed(_fit_eval_svc)(X_tr, y_train, X_va, y_val, c, g, cw, worker_cache)
            for c, g, cw in grid
        )

    trials: list[dict[str, object]] = []
    for c, gamma, cw, val_f1 in evals:
        print(f"[{run_name}] C={c}, gamma={gamma}, class_weight={cw} -> val F1-macro={val_f1:.4f}")
        trials.append({"C": c, "gamma": gamma, "class_weight": cw, "val_f1_macro": val_f1})

    best_trial = max(trials, key=lambda r: float(r["val_f1_macro"]))
    best_params: dict[str, object] = {
        "C": best_trial["C"],
        "gamma": best_trial["gamma"],
        "class_weight": best_trial["class_weight"],
    }
    return best_params, trials


def tune_and_evaluate_svm(
    feature: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classes: list[str],
    *,
    c_values: Iterable[float],
    gamma_values: Iterable[str | float],
    class_weights: Iterable[str | None],
    use_clahe: bool,
    use_segment: bool,
    models_dir: str | Path,
    results_dir: str | Path,
    n_jobs: int = -1,
    cache_size: float = 1000.0,
) -> dict:
    """Tune SVM (RBF) trên val theo F1-macro rồi fit lại bản tốt nhất để đo thời gian sạch."""
    c_list, g_list, cw_list = _validate_grid(c_values, gamma_values, class_weights)
    if len(y_test) == 0:
        raise ValueError("Tập test rỗng.")

    suffix = ("" if use_clahe else "_noclahe") + ("" if use_segment else "_noseg")
    run_name = f"svm_{feature}{suffix}"
    # fusion đã Block-wise L2 norm; StandardScaler sẽ làm HOG 1764d đè HSV/LBP.
    use_scaler = feature != "fusion"
    single_combo = len(c_list) == 1 and len(g_list) == 1 and len(cw_list) == 1

    if single_combo:
        best_params = {"C": c_list[0], "gamma": g_list[0], "class_weight": cw_list[0]}
    else:
        best_params, trials = tune_svm(
            X_train,
            y_train,
            X_val,
            y_val,
            c_values=c_list,
            gamma_values=g_list,
            class_weights=cw_list,
            use_scaler=use_scaler,
            n_jobs=n_jobs,
            cache_size=cache_size,
            run_name=run_name,
        )

    # Fit lại duy nhất 1 lần model tốt nhất (gồm cả scaler nếu có) với full cache_size để đo train_seconds công bằng.
    final_svc = SVC(
        kernel="rbf",
        C=best_params["C"],
        gamma=best_params["gamma"],
        class_weight=best_params["class_weight"],
        cache_size=cache_size,
    )
    best_model = (
        Pipeline([("scaler", StandardScaler()), ("svm", final_svc)]) if use_scaler else final_svc
    )

    t0 = time.perf_counter()
    best_model.fit(X_train, y_train)
    best_train_seconds = time.perf_counter() - t0

    if single_combo:
        best_val_f1 = float(f1_score(y_val, best_model.predict(X_val), average="macro", zero_division=0))
        print(
            f"[{run_name}] C={best_params['C']}, gamma={best_params['gamma']}, "
            f"class_weight={best_params['class_weight']} -> val F1-macro={best_val_f1:.4f}"
        )
        trials = [{**best_params, "val_f1_macro": best_val_f1}]
    else:
        best_val_f1 = max(float(t["val_f1_macro"]) for t in trials)

    t_inf = time.perf_counter()
    y_pred = best_model.predict(X_test)
    infer_ms = ((time.perf_counter() - t_inf) / len(y_test)) * 1000.0

    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "classes": classes,
            "feature": feature,
            "use_clahe": use_clahe,
            "use_segment": use_segment,
            "params": best_params,
            "val_f1_macro": round(float(best_val_f1), 4),
        },
        models_path / f"{run_name}.joblib",
    )

    return evaluate.save_eval_outputs(
        model_name=run_name,
        y_true=y_test,
        y_pred=y_pred,
        class_names=classes,
        results_dir=results_dir,
        extra={
            "classifier": "svm",
            "feature": feature,
            "n_features": int(X_train.shape[1]),
            "segment": bool(use_segment),
            "clahe": bool(use_clahe),
            "pca": None,
            "train_seconds": round(float(best_train_seconds), 2),
            "infer_ms_per_image": round(float(infer_ms), 3),
            **best_params,
            "scaler": "StandardScaler" if use_scaler else None,
            "val_f1_macro": round(float(best_val_f1), 4),
            "trials": trials,
        },
    )


def run_training(
    data_dir: str | Path,
    *,
    features: Iterable[str] = VALID_FEATURES,
    models_dir: str | Path = Path("models"),
    results_dir: str | Path = Path("results"),
    cache_dir: str | Path | None = None,
    use_clahe: bool = True,
    use_segment: bool = True,
    c_values: Iterable[float] = (1.0, 10.0),
    gamma_values: Iterable[str | float] = ("scale",),
    class_weights: Iterable[str | None] = (None, "balanced"),
    n_jobs: int = -1,
    cache_size: float = 1000.0,
) -> list[dict]:
    """Chạy trọn luồng trích đặc trưng và huấn luyện SVM cho các bộ đặc trưng yêu cầu."""
    feat_list = tuple(dict.fromkeys(features))
    if not feat_list or any(f not in VALID_FEATURES for f in feat_list):
        raise ValueError(f"features phải thuộc {VALID_FEATURES}, nhận: {feat_list}")
    c_list, g_list, cw_list = _validate_grid(c_values, gamma_values, class_weights)

    classes, splits = load_split_paths(data_dir)
    feats_by_split = load_or_extract_splits(
        classes,
        splits,
        feat_list,
        use_clahe=use_clahe,
        use_segment=use_segment,
        n_jobs=n_jobs,
        cache_dir=cache_dir,
    )
    _, y_train = splits["train"]
    _, y_val = splits["val"]
    _, y_test = splits["test"]

    return [
        tune_and_evaluate_svm(
            feat,
            feats_by_split["train"][feat],
            y_train,
            feats_by_split["val"][feat],
            y_val,
            feats_by_split["test"][feat],
            y_test,
            classes,
            c_values=c_list,
            gamma_values=g_list,
            class_weights=cw_list,
            use_clahe=use_clahe,
            use_segment=use_segment,
            models_dir=models_dir,
            results_dir=results_dir,
            n_jobs=n_jobs,
            cache_size=cache_size,
        )
        for feat in feat_list
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện SVM (RBF) trên HSV, LBP, HOG, Fusion.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--features", nargs="+", choices=VALID_FEATURES, default=list(VALID_FEATURES))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--no-clahe", action="store_true")
    parser.add_argument("--no-segment", action="store_true")
    parser.add_argument("--c-values", nargs="+", type=_positive_float, default=[1.0, 10.0])
    parser.add_argument("--gamma-values", nargs="+", type=_parse_gamma, default=["scale"])
    parser.add_argument("--class-weights", nargs="+", type=_parse_class_weight, default=[None, "balanced"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--cache-size", type=_positive_float, default=1000.0)
    args = parser.parse_args()

    run_training(
        args.data_dir,
        features=args.features,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        cache_dir=args.cache_dir,
        use_clahe=not args.no_clahe,
        use_segment=not args.no_segment,
        c_values=args.c_values,
        gamma_values=args.gamma_values,
        class_weights=args.class_weights,
        n_jobs=args.n_jobs,
        cache_size=args.cache_size,
    )


if __name__ == "__main__":
    main()
