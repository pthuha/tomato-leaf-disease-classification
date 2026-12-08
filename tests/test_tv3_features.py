"""Unit tests cho module features/hog.py và features/loader.py (TV3)."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "skimage", "PIL", "joblib", "tqdm")
)


@unittest.skipUnless(HAS_DEPS, "Thiếu numpy / scikit-image / Pillow / joblib / tqdm")
class TestTV3Features(unittest.TestCase):
    def test_extract_hog_mask_and_validation(self):
        import numpy as np
        from features.hog import extract_hog

        rng = np.random.default_rng(42)
        rgb = rng.random((128, 128, 3), dtype=np.float32)
        mask = np.zeros((128, 128), dtype=bool)
        mask[32:96, 32:96] = True

        v_masked = extract_hog(rgb, mask)
        v_all = extract_hog(rgb, np.ones((128, 128), dtype=bool))
        v_empty = extract_hog(rgb, np.zeros((128, 128), dtype=bool))

        self.assertEqual(v_masked.shape, (1764,))
        self.assertEqual(v_masked.dtype, np.float32)
        self.assertTrue(np.isfinite(v_masked).all())
        self.assertFalse(np.allclose(v_masked, v_all))
        self.assertEqual(float(np.linalg.norm(v_empty)), 0.0)

        # Đổi nền ngoài mask (kể cả NaN) không được làm đổi HOG.
        rgb_other_bg = rgb.copy()
        rgb_other_bg[~mask] = 1.0
        self.assertTrue(np.array_equal(v_masked, extract_hog(rgb_other_bg, mask)))

        rgb_nan_bg = rgb.copy()
        rgb_nan_bg[0, 0, 0] = np.nan
        self.assertTrue(np.array_equal(v_masked, extract_hog(rgb_nan_bg, mask)))

        # NaN/Inf nằm trong vùng lá phải báo lỗi.
        for bad_val in (np.nan, np.inf):
            rgb_bad = rgb.copy()
            rgb_bad[50, 50, 0] = bad_val
            with self.assertRaises(ValueError):
                extract_hog(rgb_bad, mask)

        with self.assertRaises(ValueError):
            extract_hog(np.zeros((128, 128), dtype=np.float32), mask)
        with self.assertRaises(ValueError):
            extract_hog(np.zeros((0, 0, 3), dtype=np.float32), np.zeros((0, 0), dtype=bool))
        with self.assertRaises(ValueError):
            extract_hog(rgb, np.ones((64, 64), dtype=bool))

    def test_load_split_paths_and_validation(self):
        import numpy as np
        from PIL import Image
        from features.loader import load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sp in ("train", "val", "test"):
                for cls in ("Tomato___B", "Tomato___A"):
                    d = root / sp / cls
                    d.mkdir(parents=True)
                    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(d / "0.jpg")

            classes, splits = load_split_paths(root)
            self.assertEqual(classes, ["Tomato___A", "Tomato___B"])
            self.assertEqual(splits["train"][1].tolist(), [0, 1])

            # Thiếu 1 lớp ở val -> phải báo lỗi.
            (root / "val" / "Tomato___B" / "0.jpg").unlink()
            with self.assertRaises(ValueError):
                load_split_paths(root)

            (root / "val" / "Tomato___B").rmdir()
            with self.assertRaises(ValueError):
                load_split_paths(root)

            with self.assertRaises(FileNotFoundError):
                load_split_paths(root / "missing")

    def test_extract_split_features_single_preprocess_and_fusion(self):
        import numpy as np
        from PIL import Image
        from features.loader import extract_split_features

        calls = []
        fake_prep = types.ModuleType("features.preprocess")

        def preprocess_image(path, use_clahe=True, use_segment=True):
            calls.append((Path(path).name, use_clahe, use_segment))
            arr = np.asarray(
                Image.open(path).convert("RGB").resize((128, 128)), dtype=np.float32
            ) / 255.0
            return arr, np.ones((128, 128), dtype=bool)

        fake_prep.preprocess_image = preprocess_image

        fake_hsv = types.ModuleType("features.hsv")
        fake_hsv.extract_hsv = lambda rgb, mask: np.ones(57, dtype=np.float32)

        fake_lbp = types.ModuleType("features.lbp")
        fake_lbp.extract_lbp = lambda rgb, mask: np.full(28, 2.0, dtype=np.float32)

        fake_fusion = types.ModuleType("features.fusion")
        fake_fusion.fuse_features = lambda h, l, g: np.concatenate([h, l, g]).astype(np.float32)

        mocks = {
            "features.preprocess": fake_prep,
            "features.hsv": fake_hsv,
            "features.lbp": fake_lbp,
            "features.fusion": fake_fusion,
        }

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, mocks):
            paths = []
            for i in range(2):
                p = Path(tmp) / f"img_{i}.jpg"
                Image.fromarray(np.full((32, 32, 3), 80 + i * 20, dtype=np.uint8)).save(p)
                paths.append(p)

            out = extract_split_features(
                paths,
                feature_names=("hsv", "lbp", "hog", "fusion"),
                use_clahe=False,
                use_segment=False,
                n_jobs=1,
            )

            # Mỗi ảnh chỉ được tiền xử lý đúng 1 lần và nhận đúng cờ ablation.
            self.assertEqual(calls, [("img_0.jpg", False, False), ("img_1.jpg", False, False)])
            self.assertEqual(out["hsv"].shape, (2, 57))
            self.assertEqual(out["lbp"].shape, (2, 28))
            self.assertEqual(out["hog"].shape, (2, 1764))
            self.assertEqual(out["fusion"].shape, (2, 1849))
            self.assertEqual(out["fusion"].dtype, np.float32)

            # Yêu cầu chuỗi đơn "fusion" chỉ trả đúng key "fusion".
            out_fusion = extract_split_features(paths, feature_names="fusion", n_jobs=1)
            self.assertEqual(set(out_fusion.keys()), {"fusion"})
            self.assertTrue(np.array_equal(out_fusion["fusion"], out["fusion"]))

            # Nhận được mảng NumPy và generator; chặn đường dẫn đơn và generator rỗng.
            out_np = extract_split_features(
                np.asarray(paths, dtype=object), feature_names="fusion", n_jobs=1
            )
            out_gen = extract_split_features(
                (p for p in paths), feature_names="fusion", n_jobs=1
            )
            self.assertTrue(np.array_equal(out_np["fusion"], out["fusion"]))
            self.assertTrue(np.array_equal(out_gen["fusion"], out["fusion"]))

            with self.assertRaises(TypeError):
                extract_split_features(paths[0], feature_names="hog", n_jobs=1)
            with self.assertRaises(TypeError):
                extract_split_features(str(paths[0]), feature_names="hog", n_jobs=1)
            with self.assertRaises(ValueError):
                extract_split_features([], feature_names="hog", n_jobs=1)
            with self.assertRaises(ValueError):
                extract_split_features((p for p in []), feature_names="hog", n_jobs=1)
            with self.assertRaises(ValueError):
                extract_split_features(paths, feature_names=("unknown",), n_jobs=1)

        # Yêu cầu chuỗi đơn "hog" không được lazy-import hsv/lbp/fusion.
        hog_only_mocks = {
            "features.preprocess": fake_prep,
            "features.hsv": None,
            "features.lbp": None,
            "features.fusion": None,
        }
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, hog_only_mocks):
            p = Path(tmp) / "only.jpg"
            Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8)).save(p)
            out_hog = extract_split_features([p], feature_names="hog", n_jobs=1)
            self.assertEqual(set(out_hog.keys()), {"hog"})
            self.assertEqual(out_hog["hog"].shape, (1, 1764))


if __name__ == "__main__":
    unittest.main()