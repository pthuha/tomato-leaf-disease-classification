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


class TestCorePipeline(unittest.TestCase):
    def test_all_python_files_compile(self):
        for fname in ("split_data.py", "evaluate.py"):
            py_compile.compile(str(ROOT / fname), doraise=True)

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

    @unittest.skipUnless(HAS_SKLEARN, "Thiếu scikit-learn")
    def test_compute_metrics(self):
        metrics, report, cm = evaluate.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["A", "B"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(cm.shape, (2, 2))
        self.assertIn("A", report)

        _, report_missing, cm_missing = evaluate.compute_metrics([0, 1], [0, 0], ["A", "B", "C"])
        self.assertEqual(cm_missing.shape, (3, 3))
        self.assertIn("C", report_missing)


if __name__ == "__main__":
    unittest.main()
