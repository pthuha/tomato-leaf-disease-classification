"""Huấn luyện và đánh giá Random Forest trên 4 bộ đặc trưng (HSV, LBP, HOG, Fusion)."""

import argparse
import time
from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

import evaluate
from features.loader import (
    VALID_FEATURES,
    cache_file_path,
    extract_split_features,
    load_or_extract_cached,
    load_split_paths,
)

DEFAULT_TUNE_ESTIMATORS = (200, 400)
DEFAULT_TUNE_DEPTHS = (None, 20, 30)
DEFAULT_TUNE_MIN_LEAVES = (1, 2, 4)
DEFAULT_TUNE_CLASS_WEIGHTS = (None, "balanced")


def _check_int(
    name: str, val: object, *, min_val: int | None = None, nonzero: bool = False
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} phải là số nguyên, nhận: {val!r}")
    ival = int(val)
    if (min_val is not None and ival < min_val) or (nonzero and ival == 0):
        raise ValueError(f"{name} không hợp lệ: {val!r}")
    return ival


def _check_max_features(val: object) -> str | int | float | None:
    if val is None or val in ("sqrt", "log2"):
        return val
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"max_features không hợp lệ: {val!r}")
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        if ival < 1:
            raise ValueError(f"max_features nguyên phải >= 1, nhận: {val!r}")
        return ival
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval) or not (0.0 < fval <= 1.0):
            raise ValueError(f"max_features thực phải thuộc (0, 1], nhận: {val!r}")
        return fval
    raise ValueError(f"max_features không hợp lệ: {val!r}")


def _parse_max_features_arg(value: str) -> str | int | float | None:
    lowered = value.strip().lower()
    if lowered == "none":
        return None
    if lowered in ("sqrt", "log2"):
        return lowered
    try:
        num = float(value)
        parsed: int | float = int(num) if num >= 1.0 and num.is_integer() else num
        return _check_max_features(parsed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def tune_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    n_estimators_list: Iterable[int] = DEFAULT_TUNE_ESTIMATORS,
    max_depth_list: Iterable[int | None] = DEFAULT_TUNE_DEPTHS,
    min_samples_leaf_list: Iterable[int] = DEFAULT_TUNE_MIN_LEAVES,
    class_weight_list: Iterable[str | None] = DEFAULT_TUNE_CLASS_WEIGHTS,
    max_features_list: Iterable[str | int | float | None] = ("sqrt",),
    n_jobs: int = -1,
    seed: int = 42,
    run_name: str = "rf",
) -> tuple[dict, list[dict]]:
    """Duyệt lưới siêu tham số Random Forest trên tập val theo F1-macro."""
    est_list = [_check_int("n_estimators", n, min_val=1) for n in dict.fromkeys(n_estimators_list)]
    depth_list = [
        None if d is None else _check_int("max_depth", d, min_val=1)
        for d in dict.fromkeys(max_depth_list)
    ]
    leaf_list = [
        _check_int("min_samples_leaf", m, min_val=1) for m in dict.fromkeys(min_samples_leaf_list)
    ]
    cw_list = list(dict.fromkeys(class_weight_list))
    mf_list = [_check_max_features(m) for m in dict.fromkeys(max_features_list)]
    if not (est_list and depth_list and leaf_list and cw_list and mf_list):
        raise ValueError("Lưới siêu tham số Random Forest không được rỗng.")
    if any(cw not in (None, "balanced", "balanced_subsample") for cw in cw_list):
        raise ValueError(f"class_weight không hợp lệ trong lưới: {cw_list}")

    trials: list[dict] = []
    best_f1 = -1.0
    best_params: dict | None = None
    for n_est in est_list:
        for depth in depth_list:
            for min_leaf in leaf_list:
                for cw in cw_list:
                    for mf in mf_list:
                        clf = RandomForestClassifier(
                            n_estimators=n_est,
                            max_depth=depth,
                            min_samples_leaf=min_leaf,
                            max_features=mf,
                            class_weight=cw,
                            random_state=seed,
                            n_jobs=n_jobs,
                        )
                        clf.fit(X_train, y_train)
                        val_f1 = float(
                            f1_score(y_val, clf.predict(X_val), average="macro", zero_division=0)
                        )
                        print(
                            f"[{run_name}] n_est={n_est}, depth={depth}, leaf={min_leaf}, "
                            f"cw={cw}, max_feat={mf} -> val F1-macro={val_f1:.4f}"
                        )
                        params = {
                            "n_estimators": n_est,
                            "max_depth": depth,
                            "min_samples_leaf": min_leaf,
                            "class_weight": cw,
                            "max_features": mf,
                        }
                        trials.append({**params, "val_f1_macro": round(val_f1, 4)})
                        if val_f1 > best_f1:
                            best_f1 = val_f1
                            best_params = params

    assert best_params is not None
    return best_params, trials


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
    max_features: str | int | float | None = "sqrt",
    tune: bool = False,
    n_jobs: int = -1,
    seed: int = 42,
) -> dict:
    """Train (hoặc tune trên val) 1 mô hình Random Forest, đánh giá test và lưu checkpoint + results."""
    if len(X_test) == 0:
        raise ValueError("Tập test rỗng.")

    trials: list[dict] | None = None
    if tune:
        # Trên fusion (1849d, 95% là HOG), thử thêm max_features=0.2 để HSV 57d không bị lấn át.
        mf_grid = ("sqrt", 0.2) if feat == "fusion" else ("sqrt",)
        best, trials = tune_rf(
            X_train,
            y_train,
            X_val,
            y_val,
            max_features_list=mf_grid,
            n_jobs=n_jobs,
            seed=seed,
            run_name=f"rf_{feat}",
        )
        n_estimators = best["n_estimators"]
        max_depth = best["max_depth"]
        min_samples_leaf = best["min_samples_leaf"]
        class_weight = best["class_weight"]
        max_features = best["max_features"]

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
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

    params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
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

    extra: dict = {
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
    }
    if trials is not None:
        extra["trials"] = trials

    return evaluate.save_eval_outputs(
        model_name=f"rf_{feat}",
        y_true=y_test,
        y_pred=y_pred_test,
        class_names=class_names,
        results_dir=results_dir,
        extra=extra,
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
    max_features: str | int | float | None = "sqrt",
    tune: bool = False,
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
    max_features = _check_max_features(max_features)
    seed = _check_int("seed", seed, min_val=0)
    n_jobs = _check_int("n_jobs", n_jobs, nonzero=True)
    if class_weight not in (None, "balanced", "balanced_subsample"):
        raise ValueError(f"class_weight không hợp lệ: {class_weight!r}")

    class_names, splits = load_split_paths(data_dir)
    cache_path = cache_file_path(cache_dir, True, True) if cache_dir is not None else None
    feat_by_split = load_or_extract_cached(
        class_names,
        splits,
        feature_names=feat_list,
        cache_path=cache_path,
        use_clahe=True,
        use_segment=True,
        n_jobs=n_jobs,
        extract_fn=extract_split_features,
    )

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
            max_features=max_features,
            tune=tune,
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
        "--max-features", type=_parse_max_features_arg, default="sqrt"
    )
    parser.add_argument(
        "--class-weight", choices=("balanced", "balanced_subsample"), default=None
    )
    parser.add_argument("--tune", action="store_true")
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
        max_features=args.max_features,
        tune=args.tune,
        n_jobs=args.n_jobs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()