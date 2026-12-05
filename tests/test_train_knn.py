"""Unit tests cho pipeline huấn luyện & tinh chỉnh KNN (train_knn.py)."""

import csv
import importlib.util
import json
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
    for pkg in ("numpy", "sklearn", "skimage", "PIL", "scipy", "joblib", "tqdm", "matplotlib")
)


@unittest.skipUnless(
    HAS_DEPS,
    "Thiếu numpy / scikit-learn / scikit-image / Pillow / scipy / joblib / tqdm / matplotlib",
)
class TestTrainKNN(unittest.TestCase):
    def test_predict_from_neighbors_matches_sklearn(self):
        import numpy as np
        from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

        import train_knn

        rng = np.random.default_rng(7)
        X_train = rng.normal(size=(18, 6)).astype(np.float32)
        y_train = np.array([i % 3 for i in range(18)], dtype=np.int64)
        X_val = rng.normal(size=(8, 6)).astype(np.float32)
        # Chèn 2 mẫu trùng khít 100% với mẫu train để kiểm tra nhánh distance == 0.0.
        X_val[0] = X_train[4]
        X_val[1] = X_train[11]

        for metric in ("euclidean", "manhattan", "cosine"):
            nn = NearestNeighbors(n_neighbors=5, metric=metric)
            nn.fit(X_train)
            dists, idx = nn.kneighbors(X_val)
            neigh_labels = y_train[idx]

            for k in (3, 5):
                for weights in ("uniform", "distance"):
                    pred_fast = train_knn._predict_from_neighbors(
                        dists[:, :k], neigh_labels[:, :k], n_classes=3, weights=weights
                    )
                    knn = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric)
                    knn.fit(X_train, y_train)
                    pred_sk = knn.predict(X_val)
                    self.assertTrue(
                        np.array_equal(pred_fast, pred_sk),
                        f"Lệch kết quả với metric={metric}, k={k}, weights={weights}",
                    )

    def test_load_or_extract_features_cache_roundtrip_and_invalidation(self):
        import numpy as np
        from PIL import Image

        import train_knn

        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "split"
            cache_path = root / "cache" / "features_cache.npz"

            counts = {"train": 6, "val": 2, "test": 2}
            classes = ("Tomato___Early_blight", "Tomato___healthy")
            for split_name, n_img in counts.items():
                for cls_idx, cls_name in enumerate(classes):
                    cls_dir = data_dir / split_name / cls_name
                    cls_dir.mkdir(parents=True)
                    for i in range(n_img):
                        arr = np.full((32, 32, 3), 175, dtype=np.uint8)
                        color = (50 + cls_idx * 30, 145 - cls_idx * 20, 55)
                        arr[8:24, 8:24] = np.clip(
                            np.array(color) + rng.integers(-8, 9, size=(16, 16, 3)), 0, 255
                        ).astype(np.uint8)
                        Image.fromarray(arr, mode="RGB").save(cls_dir / f"img_{i}.png")

            c1, feats1, labels1 = train_knn.load_or_extract_features(
                data_dir=data_dir,
                cache_path=cache_path,
                feature_names=("hsv", "lbp"),
                use_clahe=True,
                use_segment=True,
                n_jobs=1,
            )
            self.assertTrue(cache_path.is_file())
            self.assertEqual(c1, list(classes))

            with patch.object(
                train_knn,
                "extract_split_features",
                side_effect=AssertionError("Phải đọc từ cache thay vì trích lại"),
            ):
                c2, feats2, labels2 = train_knn.load_or_extract_features(
                    data_dir=data_dir,
                    cache_path=cache_path,
                    feature_names=("hsv", "lbp"),
                    use_clahe=True,
                    use_segment=True,
                    n_jobs=1,
                )

            self.assertEqual(c2, c1)
            for sp in ("train", "val", "test"):
                self.assertTrue(np.array_equal(labels2[sp], labels1[sp]))
                for feat_name in ("hsv", "lbp"):
                    self.assertTrue(np.array_equal(feats2[sp][feat_name], feats1[sp][feat_name]))

            # Đổi cờ use_clahe=False phải tự động vô hiệu cache cũ và trích lại.
            _, feats3, _ = train_knn.load_or_extract_features(
                data_dir=data_dir,
                cache_path=cache_path,
                feature_names=("hsv", "lbp"),
                use_clahe=False,
                use_segment=True,
                n_jobs=1,
            )
            self.assertFalse(np.array_equal(feats3["train"]["hsv"], feats1["train"]["hsv"]))

    def test_train_and_evaluate_feature_end_to_end(self):
        import joblib
        import numpy as np

        import evaluate
        import train_knn

        rng = np.random.default_rng(99)
        class_names = ["Tomato___A", "Tomato___B", "Tomato___C"]

        def make_split(n_per_class: int, dim: int):
            xs = []
            ys = []
            for cls_idx in range(len(class_names)):
                center = np.zeros(dim, dtype=np.float32)
                center[cls_idx * 4 : (cls_idx + 1) * 4] = 3.0
                xs.append(center + rng.normal(scale=0.3, size=(n_per_class, dim)).astype(np.float32))
                ys.append(np.full(n_per_class, cls_idx, dtype=np.int64))
            return np.vstack(xs), np.concatenate(ys)

        X_tr_hsv, y_tr = make_split(8, 57)
        X_va_hsv, y_va = make_split(3, 57)
        X_te_hsv, y_te = make_split(3, 57)

        X_tr_fus, _ = make_split(8, 120)
        X_va_fus, _ = make_split(3, 120)
        X_te_fus, _ = make_split(3, 120)

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            mod_dir = Path(tmp) / "models"

            rec_hsv = train_knn.train_and_evaluate_feature(
                feature_name="hsv",
                X_train=X_tr_hsv,
                y_train=y_tr,
                X_val=X_va_hsv,
                y_val=y_va,
                X_test=X_te_hsv,
                y_test=y_te,
                class_names=class_names,
                results_dir=res_dir,
                models_dir=mod_dir,
                pca=None,
                n_jobs=1,
                ks=(3, 5),
                metrics=("euclidean", "cosine"),
            )

            rec_fus = train_knn.train_and_evaluate_feature(
                feature_name="fusion",
                X_train=X_tr_fus,
                y_train=y_tr,
                X_val=X_va_fus,
                y_val=y_va,
                X_test=X_te_fus,
                y_test=y_te,
                class_names=class_names,
                results_dir=res_dir,
                models_dir=mod_dir,
                pca=0.95,
                n_jobs=1,
                ks=(3, 5),
                metrics=("euclidean", "cosine"),
            )

            for run_name, expected_pca in (("knn_hsv", None), ("knn_fusion_pca95", 0.95)):
                model_file = mod_dir / f"{run_name}.joblib"
                metrics_file = res_dir / f"{run_name}_metrics.json"
                report_file = res_dir / f"{run_name}_report.txt"
                cm_file = res_dir / f"{run_name}_cm.png"

                self.assertTrue(model_file.is_file())
                self.assertTrue(metrics_file.is_file())
                self.assertTrue(report_file.is_file())
                self.assertTrue(cm_file.is_file())

                loaded_pipe = joblib.load(model_file)
                self.assertEqual(loaded_pipe.predict(X_te_hsv if expected_pca is None else X_te_fus).shape, y_te.shape)

                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                self.assertEqual(data["model"], run_name)
                self.assertEqual(data["classifier"], "knn")
                self.assertEqual(data["pca"], expected_pca)
                for field in evaluate.COMPARISON_FIELDS:
                    self.assertIn(field, data)

            self.assertIn("n_features_after_pca", rec_fus)
            self.assertEqual(rec_hsv["feature"], "hsv")

            rows = evaluate.compare_models(res_dir)
            self.assertEqual(len(rows), 2)
            csv_path = res_dir / "comparison.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)


if __name__ == "__main__":
    unittest.main()
