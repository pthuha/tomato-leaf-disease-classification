"""Self-check tests cho repo CS231 Tomato Leaf Disease Classification."""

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

HAS_CLASSICAL_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "sklearn", "skimage", "PIL")
)
HAS_TF = importlib.util.find_spec("tensorflow") is not None


class TestCorePipeline(unittest.TestCase):
    def test_all_python_files_compile(self):
        for fname in (
            "split_data.py",
            "evaluate.py",
            "train_classical.py",
            "train_cnn.py",
        ):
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
                ("hsv_hog_knn", 0.72, 0.70),
                ("vgg16", 0.96, 0.95),
                ("custom_cnn", 0.89, 0.88),
            ]
            for name, acc, f1 in samples:
                (res_dir / f"{name}_metrics.json").write_text(
                    json.dumps(
                        {
                            "model": name,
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
            self.assertEqual([r["model"] for r in rows], ["vgg16", "custom_cnn", "hsv_hog_knn"])

            csv_path = res_dir / "comparison.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual([r["model"] for r in csv_rows], ["vgg16", "custom_cnn", "hsv_hog_knn"])


class TestMLSmoke(unittest.TestCase):
    @unittest.skipUnless(HAS_CLASSICAL_DEPS, "Thiếu numpy/sklearn/skimage/PIL")
    def test_compute_metrics_and_hsv_hog_shape(self):
        import numpy as np
        from PIL import Image
        import train_classical

        metrics, report, cm = evaluate.compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], ["A", "B"])
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertEqual(cm.shape, (2, 2))
        self.assertIn("A", report)

        _, report_missing, cm_missing = evaluate.compute_metrics([0, 1], [0, 0], ["A", "B", "C"])
        self.assertEqual(cm_missing.shape, (3, 3))
        self.assertIn("C", report_missing)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "leaf.jpg"
            Image.new("RGB", (64, 64), color=(30, 140, 40)).save(img_path)
            feat = train_classical.extract_hsv_hog(img_path)
            self.assertEqual(feat.shape, (2276,))
            self.assertTrue(np.isfinite(feat).all())

    @unittest.skipUnless(HAS_TF, "Thiếu TensorFlow")
    def test_keras_models_shapes_and_unfreeze(self):
        import numpy as np
        import train_cnn

        cnn = train_cnn.build_custom_cnn(10)
        out_cnn = cnn(np.zeros((2, 128, 128, 3), dtype=np.float32), training=False)
        self.assertEqual(tuple(out_cnn.shape), (2, 10))

        vgg, base = train_cnn.build_vgg16(10, weights=None)
        out_vgg = vgg(np.zeros((2, 224, 224, 3), dtype=np.float32), training=False)
        self.assertEqual(tuple(out_vgg.shape), (2, 10))
        self.assertFalse(any(layer.trainable for layer in base.layers))

        train_cnn.unfreeze_block5(base)
        trainable_names = [l.name for l in base.layers if l.trainable]
        self.assertTrue(len(trainable_names) > 0)
        self.assertTrue(all(name.startswith("block5") for name in trainable_names))

    @unittest.skipUnless(HAS_TF, "Thiếu TensorFlow")
    def test_vgg16_two_stage_and_make_datasets(self):
        from PIL import Image
        import tensorflow as tf
        import train_cnn

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "split"
            for split_name in ("train", "val", "test"):
                for idx, cls in enumerate(("Tomato___A", "Tomato___B")):
                    cls_dir = data_dir / split_name / cls
                    cls_dir.mkdir(parents=True)
                    for i in range(2):
                        Image.new("RGB", (32, 32), color=(idx * 100, 50, 50)).save(
                            cls_dir / f"{i}.jpg"
                        )

            class_names, train_ds, val_ds, _, y_test = train_cnn.make_datasets(
                data_dir=data_dir,
                img_size=(32, 32),
                batch_size=2,
                seed=42,
                preprocess_fn=lambda x: tf.cast(x, tf.float32) / 255.0,
            )
            self.assertEqual(class_names, ["Tomato___A", "Tomato___B"])
            self.assertEqual(y_test.tolist(), [0, 0, 1, 1])

            vgg, base = train_cnn.build_vgg16(2, input_shape=(32, 32, 3), weights=None)
            model_path = Path(tmp) / "vgg16.keras"
            hist = train_cnn.train_vgg16_two_stage(
                model=vgg,
                base_model=base,
                train_ds=train_ds,
                val_ds=val_ds,
                model_path=model_path,
                epochs=1,
                finetune_epochs=1,
            )
            self.assertTrue(model_path.is_file())
            self.assertEqual(len(hist["val_loss"]), 2)


if __name__ == "__main__":
    unittest.main()
