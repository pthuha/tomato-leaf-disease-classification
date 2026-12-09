"""Unit tests cho pipeline huấn luyện & tinh chỉnh KNN (train_knn.py)."""

import argparse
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
        from features.loader import extract_split_features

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

            # 1. Trích lẻ ("hsv",) rồi yêu cầu ("hsv", "lbp") -> chỉ trích bù ("lbp",).
            c1, feats1, labels1 = train_knn.load_or_extract_features(
                data_dir=data_dir,
                cache_path=cache_path,
                feature_names=("hsv",),
                use_clahe=True,
                use_segment=True,
                n_jobs=1,
            )
            self.assertTrue(cache_path.is_file())
            self.assertEqual(c1, list(classes))

            seen_features = []
            orig_extract = extract_split_features

            def spy_extract(*args, **kwargs):
                seen_features.append(kwargs.get("feature_names"))
                return orig_extract(*args, **kwargs)

            with patch.object(train_knn, "extract_split_features", side_effect=spy_extract):
                c_partial, feats_partial, _ = train_knn.load_or_extract_features(
                    data_dir=data_dir,
                    cache_path=cache_path,
                    feature_names=("hsv", "lbp"),
                    use_clahe=True,
                    use_segment=True,
                    n_jobs=1,
                )
            self.assertEqual(c_partial, c1)
            self.assertEqual(seen_features, [("lbp",), ("lbp",), ("lbp",)])
            self.assertTrue(np.array_equal(feats_partial["train"]["hsv"], feats1["train"]["hsv"]))
            self.assertEqual(feats_partial["train"]["lbp"].shape, (12, 28))

            # 2. Đủ key -> đọc từ cache không gọi extract_split_features.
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
                    self.assertTrue(
                        np.array_equal(feats2[sp][feat_name], feats_partial[sp][feat_name])
                    )

            # 3. Truyền cache_path không có đuôi .npz vẫn ghi đúng đường dẫn và hit cache.
            no_ext_cache = root / "cache" / "custom_cache"
            train_knn.load_or_extract_features(
                data_dir=data_dir,
                cache_path=no_ext_cache,
                feature_names=("hsv",),
                use_clahe=True,
                use_segment=True,
                n_jobs=1,
            )
            self.assertTrue(no_ext_cache.is_file())
            self.assertFalse(no_ext_cache.with_suffix(".npz").exists())
            with patch.object(
                train_knn,
                "extract_split_features",
                side_effect=AssertionError("Phải hit cache không đuôi .npz"),
            ):
                _, feats_no_ext, _ = train_knn.load_or_extract_features(
                    data_dir=data_dir,
                    cache_path=no_ext_cache,
                    feature_names=("hsv",),
                    use_clahe=True,
                    use_segment=True,
                    n_jobs=1,
                )
            self.assertTrue(np.array_equal(feats_no_ext["train"]["hsv"], feats1["train"]["hsv"]))

            # 4. Lỗi lúc ghi không làm hỏng cache cũ và không sót file .tmp.
            prev_bytes = cache_path.read_bytes()
            with patch.object(train_knn.np, "savez", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    train_knn.load_or_extract_features(
                        data_dir=data_dir,
                        cache_path=cache_path,
                        feature_names=("hsv", "hog"),
                        use_clahe=True,
                        use_segment=True,
                        n_jobs=1,
                    )
            self.assertEqual(cache_path.read_bytes(), prev_bytes)
            self.assertEqual(list(cache_path.parent.glob("*.tmp")), [])

            # 5. File cache hỏng được coi như cache miss và tự trích lại sạch sẽ.
            cache_path.write_bytes(b"corrupted-not-a-zip")
            _, feats_rec, _ = train_knn.load_or_extract_features(
                data_dir=data_dir,
                cache_path=cache_path,
                feature_names=("hsv",),
                use_clahe=True,
                use_segment=True,
                n_jobs=1,
            )
            self.assertTrue(np.array_equal(feats_rec["train"]["hsv"], feats1["train"]["hsv"]))
            self.assertEqual(list(cache_path.parent.glob("*.tmp")), [])

            # 6. Đổi tên ảnh (giữ nguyên số lượng mỗi lớp) -> phải hủy cache và trích lại.
            (data_dir / "train" / "Tomato___Early_blight" / "img_0.png").rename(
                data_dir / "train" / "Tomato___Early_blight" / "img_renamed.png"
            )
            seen_renamed = []
            with patch.object(
                train_knn,
                "extract_split_features",
                side_effect=lambda *a, **kw: (
                    seen_renamed.append(kw.get("feature_names")),
                    orig_extract(*a, **kw),
                )[1],
            ):
                train_knn.load_or_extract_features(
                    data_dir=data_dir,
                    cache_path=cache_path,
                    feature_names=("hsv",),
                    use_clahe=True,
                    use_segment=True,
                    n_jobs=1,
                )
            self.assertEqual(seen_renamed, [("hsv",), ("hsv",), ("hsv",)])

            # 7. Truyền data_dir không tồn tại dù đã có cache -> phải báo FileNotFoundError.
            with self.assertRaises(FileNotFoundError):
                train_knn.load_or_extract_features(
                    data_dir=root / "missing_dataset",
                    cache_path=cache_path,
                    feature_names=("hsv",),
                    n_jobs=1,
                )

            # 8. Đổi cờ use_clahe=False phải tự động vô hiệu cache cũ và trích lại.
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
                self.assertEqual(
                    loaded_pipe.predict(X_te_hsv if expected_pca is None else X_te_fus).shape,
                    y_te.shape,
                )

                data = json.loads(metrics_file.read_text(encoding="utf-8"))
                self.assertEqual(data["model"], run_name)
                self.assertEqual(data["classifier"], "knn")
                self.assertEqual(data["pca"], expected_pca)
                for field in evaluate.COMPARISON_FIELDS:
                    self.assertIn(field, data)

            self.assertEqual(rec_fus["n_features"], rec_fus["n_features_after_pca"])
            self.assertLess(rec_fus["n_features"], 120)
            self.assertEqual(rec_fus["n_features_raw"], 120)
            self.assertEqual(rec_hsv["feature"], "hsv")
            self.assertEqual(rec_hsv["n_features"], 57)

            rows = evaluate.compare_models(res_dir)
            self.assertEqual(len(rows), 2)
            csv_path = res_dir / "comparison.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)

    def test_ablation_naming_preserves_baseline_and_pca_validation(self):
        import numpy as np

        import train_knn

        rng = np.random.default_rng(5)
        X = rng.normal(size=(12, 8)).astype(np.float32)
        y = np.array([0, 1] * 6, dtype=np.int64)
        classes = ["Tomato___A", "Tomato___B"]

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            mod_dir = Path(tmp) / "models"

            base = train_knn.train_and_evaluate_feature(
                "hsv", X, y, X, y, X, y, classes,
                results_dir=res_dir, models_dir=mod_dir, n_jobs=1, tune=False,
            )
            self.assertEqual(base["model"], "knn_hsv")
            base_model_bytes = (mod_dir / "knn_hsv.joblib").read_bytes()
            base_json_bytes = (res_dir / "knn_hsv_metrics.json").read_bytes()

            noclahe = train_knn.train_and_evaluate_feature(
                "hsv", X, y, X, y, X, y, classes,
                results_dir=res_dir, models_dir=mod_dir,
                use_clahe=False, use_segment=True, n_jobs=1, tune=False,
            )
            noseg = train_knn.train_and_evaluate_feature(
                "hsv", X, y, X, y, X, y, classes,
                results_dir=res_dir, models_dir=mod_dir,
                use_clahe=True, use_segment=False, n_jobs=1, tune=False,
            )
            raw_pca = train_knn.train_and_evaluate_feature(
                "hsv", X, y, X, y, X, y, classes,
                results_dir=res_dir, models_dir=mod_dir,
                pca=0.95, use_clahe=False, use_segment=False, n_jobs=1, tune=False,
            )

            self.assertEqual(noclahe["model"], "knn_hsv_noclahe")
            self.assertEqual(noseg["model"], "knn_hsv_noseg")
            self.assertEqual(raw_pca["model"], "knn_hsv_noclahe_noseg_pca95")
            self.assertEqual((mod_dir / "knn_hsv.joblib").read_bytes(), base_model_bytes)
            self.assertEqual((res_dir / "knn_hsv_metrics.json").read_bytes(), base_json_bytes)

        for bad in (1.5, 0, -0.5, float("nan"), True):
            with self.assertRaises(ValueError):
                train_knn._normalize_pca(bad)
        with self.assertRaises(argparse.ArgumentTypeError):
            train_knn._parse_pca_arg("1.5")

        self.assertEqual(train_knn._pca_tag(0.95), "pca95")
        self.assertEqual(train_knn._pca_tag(95), "pca95d")
        self.assertEqual(train_knn._pca_tag(0.995), "pca99p5")

    def test_main_default_cache_separates_ablation_flags(self):
        import numpy as np
        import train_knn

        seen_caches = []
        dummy_feats = {s: {"hsv": np.zeros((2, 4), dtype=np.float32)} for s in ("train", "val", "test")}
        dummy_labels = {s: np.array([0, 1], dtype=np.int64) for s in ("train", "val", "test")}

        def fake_load(**kw):
            seen_caches.append(kw["cache_path"])
            return ["A", "B"], dummy_feats, dummy_labels

        dummy_rec = {
            "model": "knn_hsv", "accuracy": 1.0, "f1_macro": 1.0,
            "infer_ms_per_image": 0.1, "best_params": {},
        }
        with patch.object(train_knn, "load_or_extract_features", side_effect=fake_load), \
             patch.object(train_knn, "train_and_evaluate_feature", return_value=dummy_rec):
            for argv in (
                ["train_knn.py", "--features", "hsv"],
                ["train_knn.py", "--features", "hsv", "--no-clahe"],
                ["train_knn.py", "--features", "hsv", "--no-segment"],
                ["train_knn.py", "--features", "hsv", "--no-cache"],
            ):
                with patch.object(sys, "argv", argv):
                    train_knn.main()

        self.assertEqual(
            seen_caches,
            [
                Path("data/features_clahe1_seg1.npz"),
                Path("data/features_clahe0_seg1.npz"),
                Path("data/features_clahe1_seg0.npz"),
                None,
            ],
        )


class TestExpKNNNotebook(unittest.TestCase):
    def test_exp_knn_notebook_valid_json_and_syntax(self):
        nb_path = ROOT / "notebooks" / "exp_knn.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        ids = [c.get("id") for c in nb["cells"]]
        self.assertTrue(all(isinstance(cid, str) and cid for cid in ids))
        self.assertEqual(len(ids), len(set(ids)))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for i, cell in enumerate(code_cells):
            compile("".join(cell["source"]), f"{nb_path.name}#cell{i}", "exec")


if __name__ == "__main__":
    unittest.main()
