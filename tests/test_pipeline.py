"""Self-check tests cho khung chung repo CS231 Tomato Leaf Disease Classification."""

import csv
import importlib.util
import json
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate
import split_data

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class TestCorePipeline(unittest.TestCase):
    def test_all_python_files_compile(self):
        py_files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "features").glob("*.py"))
        self.assertTrue(py_files)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_split_notebook_valid_json_and_syntax(self):
        nb_path = ROOT / "notebooks" / "split_data.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)
        for i, cell in enumerate(code_cells):
            compile("".join(cell["source"]), f"{nb_path.name}#cell{i}", "exec")

    def test_split_data_deterministic_ratios_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            for cls in (
                "Tomato___healthy",
                "Tomato___Early_blight",
                "Apple___Apple_scab",
            ):
                cls_dir = src / cls
                cls_dir.mkdir(parents=True)
                n_files = 10 if cls.startswith("Apple") else 20
                for i in range(n_files):
                    (cls_dir / f"img_{i:02d}.jpg").write_bytes(b"fake")

            out1 = tmp_path / "out1"
            out2 = tmp_path / "out2"
            summary1 = split_data.split_dataset(src, out1, seed=42)
            split_data.split_dataset(src, out2, seed=42)

            self.assertEqual(
                [r["Class"] for r in summary1],
                ["Tomato___Early_blight", "Tomato___healthy"],
            )
            for row in summary1:
                self.assertEqual((row["Train"], row["Val"], row["Test"]), (14, 3, 3))

            for cls in ("Tomato___Early_blight", "Tomato___healthy"):
                f_train = {p.name for p in (out1 / "train" / cls).iterdir()}
                f_val = {p.name for p in (out1 / "val" / cls).iterdir()}
                f_test = {p.name for p in (out1 / "test" / cls).iterdir()}
                self.assertTrue(f_train.isdisjoint(f_val))
                self.assertTrue(f_train.isdisjoint(f_test))
                self.assertTrue(f_val.isdisjoint(f_test))
                self.assertEqual(len(f_train | f_val | f_test), 20)
                self.assertEqual(
                    f_train, {p.name for p in (out2 / "train" / cls).iterdir()}
                )

            self.assertTrue((out1 / "split_summary.csv").is_file())
            self.assertFalse((out1 / "train" / "Apple___Apple_scab").exists())

    def test_split_data_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "no_tomato"
            (src / "Apple___healthy").mkdir(parents=True)

            with self.assertRaises(ValueError):
                split_data.split_dataset(src, Path(tmp) / "out", train_ratio=0.8, val_ratio=0.2)
            with self.assertRaises(ValueError):
                split_data.split_dataset(src, Path(tmp) / "out")

            empty_tomato = Path(tmp) / "empty_tomato"
            (empty_tomato / "Tomato___healthy").mkdir(parents=True)
            with self.assertRaises(ValueError):
                split_data.split_dataset(empty_tomato, Path(tmp) / "out")

    def test_split_data_refuses_dirty_output_unless_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src = tmp_path / "raw"
            cls_dir = src / "Tomato___healthy"
            cls_dir.mkdir(parents=True)
            for i in range(20):
                (cls_dir / f"img_{i:02d}.jpg").write_bytes(b"fake")

            out = tmp_path / "out"
            split_data.split_dataset(src, out, seed=42)
            with self.assertRaises(FileExistsError):
                split_data.split_dataset(src, out, seed=7)

            split_data.split_dataset(src, out, seed=7, overwrite=True)
            f_train = {p.name for p in (out / "train" / "Tomato___healthy").iterdir()}
            f_val = {p.name for p in (out / "val" / "Tomato___healthy").iterdir()}
            f_test = {p.name for p in (out / "test" / "Tomato___healthy").iterdir()}
            self.assertTrue(f_train.isdisjoint(f_val))
            self.assertTrue(f_train.isdisjoint(f_test))
            self.assertTrue(f_val.isdisjoint(f_test))
            self.assertEqual(len(f_train | f_val | f_test), 20)

    def test_split_data_overwrite_preserves_existing_on_invalid_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            good_src = tmp_path / "good"
            cls_dir = good_src / "Tomato___healthy"
            cls_dir.mkdir(parents=True)
            for i in range(20):
                (cls_dir / f"img_{i:02d}.jpg").write_bytes(b"fake")

            out = tmp_path / "out"
            split_data.split_dataset(good_src, out, seed=42)
            orig_train = {p.name for p in (out / "train" / "Tomato___healthy").iterdir()}

            bad_src = tmp_path / "bad"
            (bad_src / "Tomato___Early_blight").mkdir(parents=True)
            for i in range(20):
                (bad_src / "Tomato___Early_blight" / f"ok_{i:02d}.jpg").write_bytes(b"fake")
            (bad_src / "Tomato___Late_blight").mkdir(parents=True)
            (bad_src / "Tomato___Late_blight" / "only_one.jpg").write_bytes(b"fake")

            with self.assertRaises(ValueError):
                split_data.split_dataset(bad_src, out, overwrite=True)

            self.assertEqual(
                {p.name for p in (out / "train" / "Tomato___healthy").iterdir()},
                orig_train,
            )
            self.assertFalse((out / "train" / "Tomato___Early_blight").exists())

    def test_compare_models_outputs_sorted_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp)
            samples = [
                ("knn_hsv", "knn", "hsv", 57, 0.72, 0.70),
                ("svm_fusion", "svm", "fusion", 1849, 0.91, 0.90),
                ("rf_lbp", "rf", "lbp", 28, 0.80, 0.78),
            ]
            for name, clf, feat, dim, acc, f1 in samples:
                (res_dir / f"{name}_metrics.json").write_text(
                    json.dumps(
                        {
                            "model": name,
                            "classifier": clf,
                            "feature": feat,
                            "n_features": dim,
                            "segment": True,
                            "clahe": True,
                            "pca": None,
                            "accuracy": acc,
                            "precision_macro": f1,
                            "recall_macro": f1,
                            "f1_macro": f1,
                            "f1_weighted": f1,
                            "train_seconds": 10.0,
                            "infer_ms_per_image": 1.5,
                        }
                    ),
                    encoding="utf-8",
                )

            rows = evaluate.compare_models(res_dir)
            self.assertEqual([r["model"] for r in rows], ["svm_fusion", "rf_lbp", "knn_hsv"])

            csv_path = res_dir / "comparison.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual([r["model"] for r in csv_rows], ["svm_fusion", "rf_lbp", "knn_hsv"])
            self.assertEqual(csv_rows[0]["feature"], "fusion")
            self.assertEqual(csv_rows[0]["n_features"], "1849")

            # Bản ablation/PCA bị lọc ra khi bật baseline_only=True.
            (res_dir / "knn_fusion_pca95_metrics.json").write_text(
                json.dumps(
                    {
                        "model": "knn_fusion_pca95",
                        "segment": True,
                        "clahe": True,
                        "pca": 0.95,
                        "accuracy": 0.99,
                        "f1_macro": 0.99,
                    }
                ),
                encoding="utf-8",
            )
            filtered = evaluate.compare_models(res_dir, baseline_only=True)
            self.assertEqual([r["model"] for r in filtered], ["svm_fusion", "rf_lbp", "knn_hsv"])

    @unittest.skipUnless(HAS_SKLEARN, "Thiếu scikit-learn")
    def test_compute_metrics(self):
        metrics, report, cm = evaluate.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["A", "B"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(cm.shape, (2, 2))
        self.assertIn("A", report)

        _, report_missing, cm_missing = evaluate.compute_metrics([0, 1], [0, 0], ["A", "B", "C"])
        self.assertEqual(cm_missing.shape, (3, 3))
        self.assertIn("C", report_missing)

    @unittest.skipUnless(
        HAS_SKLEARN and HAS_MATPLOTLIB and HAS_NUMPY,
        "Thiếu scikit-learn / matplotlib / numpy",
    )
    def test_save_eval_outputs_roundtrip_and_preserves_backend(self):
        import matplotlib
        import numpy as np

        backend_before = matplotlib.get_backend()
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp)
            record = evaluate.save_eval_outputs(
                model_name="rf_fusion",
                y_true=[0, 1, 1, 0],
                y_pred=[0, 1, 0, 0],
                class_names=["Tomato___A", "Tomato___B"],
                results_dir=res_dir,
                extra={
                    "classifier": "rf",
                    "feature": "fusion",
                    "n_features": np.int64(1849),
                    "segment": np.bool_(True),
                    "clahe": True,
                    "pca": None,
                    "train_seconds": np.float32(1.5),
                    "infer_ms_per_image": 0.4,
                    "accuracy": 0.99,
                    "model": "should_not_override",
                },
            )
            self.assertEqual(record["model"], "rf_fusion")
            self.assertAlmostEqual(record["accuracy"], 0.75)
            self.assertTrue((res_dir / "rf_fusion_metrics.json").is_file())
            self.assertTrue((res_dir / "rf_fusion_report.txt").is_file())
            self.assertTrue((res_dir / "rf_fusion_cm.png").is_file())

            (res_dir / "unnamed_metrics.json").write_text(
                json.dumps({"accuracy": 0.5, "f1_macro": 0.5}), encoding="utf-8"
            )
            rows = evaluate.compare_models(res_dir)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["n_features"], 1849)
            self.assertIs(rows[0]["segment"], True)
            self.assertTrue((res_dir / "comparison.csv").is_file())
            self.assertTrue((res_dir / "comparison.png").is_file())
            self.assertEqual(matplotlib.get_backend(), backend_before)

    @unittest.skipUnless(
        all(
            importlib.util.find_spec(pkg) is not None
            for pkg in ("numpy", "PIL", "scipy", "skimage", "joblib", "tqdm")
        ),
        "Thiếu thư viện trích xuất đặc trưng",
    )
    def test_full_feature_pipeline_parallel(self):
        import numpy as np
        from PIL import Image
        from features.loader import extract_split_features, load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arr = np.full((64, 64, 3), 180, dtype=np.uint8)
            arr[12:52, 12:52] = (50, 140, 55)
            for sp in ("train", "val", "test"):
                for cls in ("Tomato___A", "Tomato___B"):
                    d = root / sp / cls
                    d.mkdir(parents=True)
                    Image.fromarray(arr).save(d / "0.jpg")

            classes, splits = load_split_paths(root)
            self.assertEqual(classes, ["Tomato___A", "Tomato___B"])
            paths, _ = splits["train"]

            par = extract_split_features(paths, n_jobs=2, desc="test_par")
            seq = extract_split_features(paths, n_jobs=1, desc="test_seq")
            for name, dim in (("hsv", 57), ("lbp", 28), ("hog", 1764), ("fusion", 1849)):
                self.assertEqual(par[name].shape, (2, dim))
                self.assertTrue(np.isfinite(par[name]).all())
                self.assertTrue(np.array_equal(par[name], seq[name]))


if __name__ == "__main__":
    unittest.main()
