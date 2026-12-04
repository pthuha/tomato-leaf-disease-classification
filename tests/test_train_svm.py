"""Smoke tests cho script huấn luyện SVM (train_svm.py)."""

import argparse
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "PIL", "scipy", "skimage", "sklearn", "matplotlib", "joblib", "tqdm")
)


def _make_split_dataset(root: Path, counts: dict[str, int] | None = None) -> Path:
    import numpy as np
    from PIL import Image

    counts = counts or {"Tomato___A": 3, "Tomato___B": 3}
    rng = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        for cls_idx, (cls_name, n_imgs) in enumerate(counts.items()):
            cls_dir = root / split / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n_imgs):
                arr = np.full((64, 64, 3), 180, dtype=np.uint8)
                if cls_idx == 0:
                    arr[12:52, 12:52] = (45, 140, 55)
                else:
                    patch_arr = rng.integers(80, 210, size=(40, 40, 3), dtype=np.uint8)
                    patch_arr[:, :, 0] = 180
                    arr[12:52, 12:52] = patch_arr
                Image.fromarray(arr, mode="RGB").save(cls_dir / f"img_{i}.png")
    return root


@unittest.skipUnless(HAS_DEPS, "Thiếu thư viện ML/ảnh để chạy smoke test train_svm")
class TestTrainSVM(unittest.TestCase):
    def test_end_to_end_all_features_and_cache_reuse(self):
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.svm import SVC

        import evaluate
        import train_svm

        expected_dims = {"hsv": 57, "lbp": 28, "hog": 1764, "fusion": 1849}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _make_split_dataset(tmp_path / "data")
            models_dir = tmp_path / "models"
            results_dir = tmp_path / "results"
            cache_dir = tmp_path / "cache"

            records = train_svm.run_training(
                data_dir,
                features=("hsv", "lbp", "hog", "fusion"),
                models_dir=models_dir,
                results_dir=results_dir,
                cache_dir=cache_dir,
                c_values=(1.0, 10.0),
                gamma_values=("scale",),
                class_weights=(None, "balanced"),
                n_jobs=1,
            )

            self.assertEqual([r["model"] for r in records], [f"svm_{f}" for f in expected_dims])
            for rec in records:
                feat = rec["feature"]
                run_name = rec["model"]
                self.assertEqual(rec["classifier"], "svm")
                self.assertEqual(rec["n_features"], expected_dims[feat])
                self.assertIs(rec["clahe"], True)
                self.assertIs(rec["segment"], True)
                self.assertIsNone(rec["pca"])
                for field in evaluate.COMPARISON_FIELDS:
                    self.assertIn(field, rec)

                self.assertTrue((results_dir / f"{run_name}_metrics.json").is_file())
                self.assertTrue((results_dir / f"{run_name}_report.txt").is_file())
                self.assertTrue((results_dir / f"{run_name}_cm.png").is_file())

                ckpt = joblib.load(models_dir / f"{run_name}.joblib")
                if feat == "fusion":
                    self.assertIsInstance(ckpt["model"], SVC)
                    self.assertIsNone(rec["scaler"])
                else:
                    self.assertIsInstance(ckpt["model"], Pipeline)
                    self.assertIn("scaler", ckpt["model"].named_steps)
                    self.assertEqual(rec["scaler"], "StandardScaler")

            rows = evaluate.compare_models(results_dir)
            self.assertEqual(len(rows), 4)
            self.assertTrue((results_dir / "comparison.csv").is_file())
            self.assertTrue((results_dir / "comparison.png").is_file())

            with patch.object(
                train_svm,
                "extract_split_features",
                side_effect=AssertionError("should use cache"),
            ):
                cached_records = train_svm.run_training(
                    data_dir,
                    features=("hsv", "lbp", "hog", "fusion"),
                    models_dir=models_dir,
                    results_dir=results_dir,
                    cache_dir=cache_dir,
                    c_values=(1.0,),
                    gamma_values=("scale",),
                    class_weights=(None,),
                    n_jobs=1,
                )
            self.assertEqual(len(cached_records), 4)

    def test_partial_cache_and_stale_cache_invalidation(self):
        import train_svm
        from features.loader import extract_split_features, load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _make_split_dataset(tmp_path / "data")
            cache_dir = tmp_path / "cache"
            classes, splits = load_split_paths(data_dir)

            train_svm.load_or_extract_splits(
                classes, splits, ("hsv",), n_jobs=1, cache_dir=cache_dir
            )

            seen_features = []
            orig_extract = extract_split_features

            def spy_extract(*args, **kwargs):
                seen_features.append(kwargs.get("feature_names"))
                return orig_extract(*args, **kwargs)

            with patch.object(train_svm, "extract_split_features", side_effect=spy_extract):
                out = train_svm.load_or_extract_splits(
                    classes, splits, ("hsv", "lbp"), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(seen_features, [("lbp",), ("lbp",), ("lbp",)])
            self.assertEqual(out["train"]["hsv"].shape, (6, 57))
            self.assertEqual(out["train"]["lbp"].shape, (6, 28))

            # Thêm 1 ảnh để đổi nhãn -> cache cũ phải bị hủy và trích lại sạch sẽ.
            data_changed = _make_split_dataset(
                tmp_path / "data_changed", counts={"Tomato___A": 4, "Tomato___B": 3}
            )
            new_classes, new_splits = load_split_paths(data_changed)
            out_new = train_svm.load_or_extract_splits(
                new_classes, new_splits, ("hsv", "lbp"), n_jobs=1, cache_dir=cache_dir
            )
            self.assertEqual(out_new["train"]["hsv"].shape, (7, 57))
            self.assertEqual(out_new["test"]["lbp"].shape, (7, 28))

    def test_cli_arg_parsers(self):
        import train_svm

        self.assertEqual(train_svm._parse_gamma("scale"), "scale")
        self.assertEqual(train_svm._parse_gamma("auto"), "auto")
        self.assertAlmostEqual(train_svm._parse_gamma("0.1"), 0.1)
        for bad in ("0", "-0.5", "nan", "bad"):
            with self.assertRaises(argparse.ArgumentTypeError):
                train_svm._parse_gamma(bad)

        self.assertAlmostEqual(train_svm._positive_float("1.5"), 1.5)
        for bad in ("0", "-1", "inf", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                train_svm._positive_float(bad)

        self.assertIsNone(train_svm._parse_class_weight("none"))
        self.assertEqual(train_svm._parse_class_weight("balanced"), "balanced")
        with self.assertRaises(argparse.ArgumentTypeError):
            train_svm._parse_class_weight("other")


if __name__ == "__main__":
    unittest.main()
