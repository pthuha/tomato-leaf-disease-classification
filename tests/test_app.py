"""Unit tests cho logic nạp model, trích đặc trưng và dự đoán trong app.py."""

import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "PIL", "scipy", "skimage", "sklearn", "joblib")
)


@unittest.skipUnless(HAS_DEPS, "Thiếu thư viện khoa học dữ liệu")
class TestDemoApp(unittest.TestCase):
    def test_vietnamese_mapping_covers_all_10_classes(self):
        import app

        self.assertEqual(len(app.DEFAULT_CLASSES), 10)
        self.assertEqual(app.DEFAULT_CLASSES, sorted(app.DEFAULT_CLASSES))
        for cls in app.DEFAULT_CLASSES:
            self.assertIn(cls, app.DISEASE_VI)
            self.assertNotEqual(app.format_label(cls), cls)
        self.assertEqual(app.format_label("Unknown___cls"), "Unknown___cls")

    def test_load_checkpoint_all_three_repo_formats_and_predict(self):
        import joblib
        import numpy as np
        from PIL import Image
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        import app
        from features.preprocess import preprocess_image

        rng = np.random.default_rng(42)
        classes_3 = app.DEFAULT_CLASSES[:3]
        X_hsv = rng.random((12, 57)).astype(np.float32)
        X_fus = rng.random((12, 1849)).astype(np.float32)
        y_3 = np.array([0, 1, 2] * 4, dtype=np.int64)

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)

            # 1. Định dạng train_svm.py (dict với key "classes", không probability=True).
            svm = SVC(kernel="rbf", C=1.0).fit(X_fus, y_3)
            svm_path = mdir / "svm_fusion.joblib"
            joblib.dump(
                {
                    "model": svm,
                    "classes": classes_3,
                    "feature": "fusion",
                    "use_clahe": True,
                    "use_segment": True,
                },
                svm_path,
            )

            # 2. Định dạng train_rf.py (dict với key "class_names", không có use_clahe/use_segment).
            rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X_hsv, y_3)
            rf_path = mdir / "rf_hsv.joblib"
            joblib.dump(
                {"model": rf, "class_names": classes_3, "feature": "hsv", "params": {}},
                rf_path,
            )

            # 3. Định dạng train_knn.py (Pipeline trần, không dict, cả bản tên chuẩn lẫn tên lạ).
            knn_pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=3))])
            knn_pipe.fit(X_hsv, y_3)
            knn_path = mdir / "knn_hsv_noclahe.joblib"
            joblib.dump(knn_pipe, knn_path)
            renamed_knn_path = mdir / "custom_model.joblib"
            joblib.dump(knn_pipe, renamed_knn_path)

            # 4. File không hợp lệ.
            bad_path = mdir / "bad.joblib"
            joblib.dump({"not_a_model": 123}, bad_path)

            self.assertEqual(len(app.discover_models(mdir)), 5)

            b_svm = app.load_checkpoint(svm_path)
            self.assertEqual(b_svm["feature"], "fusion")
            self.assertEqual(b_svm["classifier"], "SVM")
            self.assertEqual(b_svm["classes"], classes_3)

            b_rf = app.load_checkpoint(rf_path)
            self.assertEqual(b_rf["feature"], "hsv")
            self.assertEqual(b_rf["classifier"], "Random Forest")
            self.assertTrue(b_rf["use_clahe"])
            self.assertTrue(b_rf["use_segment"])

            b_knn = app.load_checkpoint(knn_path)
            self.assertEqual(b_knn["feature"], "hsv")
            self.assertEqual(b_knn["classifier"], "KNN")
            self.assertFalse(b_knn["use_clahe"])
            self.assertTrue(b_knn["use_segment"])
            self.assertEqual(b_knn["classes"], app.DEFAULT_CLASSES)

            b_renamed = app.load_checkpoint(renamed_knn_path)
            self.assertEqual(b_renamed["feature"], "hsv")

            with self.assertRaises(ValueError):
                app.load_checkpoint(bad_path)

            # Luồng đầy đủ từ ảnh bytes -> preprocess -> trích đặc trưng -> dự đoán 3 model.
            arr = np.full((64, 64, 3), 180, dtype=np.uint8)
            arr[12:52, 12:52] = (50, 140, 55)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG")
            rgb, mask = preprocess_image(io.BytesIO(buf.getvalue()))

            feat_map = app.extract_features_map(rgb, mask, {"fusion", "hsv"})
            self.assertEqual(feat_map["hsv"].shape, (1, 57))
            self.assertEqual(feat_map["fusion"].shape, (1, 1849))

            for bundle in (b_svm, b_rf, b_knn):
                pred, top3, _ = app.predict_topk(
                    bundle["model"], bundle["classes"], feat_map[bundle["feature"]], k=3
                )
                self.assertIn(pred, bundle["classes"])
                self.assertEqual(len(top3), 3)
                self.assertAlmostEqual(sum(s for _, s in top3), 1.0, places=5)

    def test_predict_topk_binary_svm(self):
        import numpy as np
        from sklearn.svm import SVC

        import app

        rng = np.random.default_rng(7)
        X = rng.random((10, 4)).astype(np.float32)
        y = np.array([0, 1] * 5, dtype=np.int64)
        clf = SVC(kernel="rbf").fit(X, y)
        pred, top2, _ = app.predict_topk(clf, ["Tomato___A", "Tomato___B"], X[:1], k=3)
        self.assertIn(pred, ("Tomato___A", "Tomato___B"))
        self.assertEqual(len(top2), 2)
        self.assertAlmostEqual(sum(s for _, s in top2), 1.0, places=5)

    def test_discover_samples_and_repo_demo_samples(self):
        from PIL import Image

        import app

        samples = app.discover_samples(ROOT / "demo_samples")
        self.assertGreaterEqual(len(samples), 1)
        for path in samples:
            self.assertIn(path.stem, app.DISEASE_VI)
            with Image.open(path) as img:
                self.assertGreater(img.width, 0)
        self.assertEqual(app.discover_samples(ROOT / "nonexistent_dir_xyz"), [])


if __name__ == "__main__":
    unittest.main()
