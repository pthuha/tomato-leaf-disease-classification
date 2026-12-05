"""Unit tests cho module trích xuất đặc trưng Uniform LBP."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_LBP_DEPS = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("skimage") is not None
)


@unittest.skipUnless(HAS_LBP_DEPS, "Thiếu numpy/scikit-image")
class TestLBP(unittest.TestCase):
    def test_shape_dtype_normalization_and_texture_sensitivity(self):
        import numpy as np
        from features.lbp import extract_lbp

        mask = np.zeros((128, 128), dtype=bool)
        mask[16:112, 16:112] = True

        flat = np.full((128, 128, 3), 0.5, dtype=np.float32)
        noisy = np.random.default_rng(42).random((128, 128, 3), dtype=np.float32)

        f_flat = extract_lbp(flat, mask)
        f_noisy = extract_lbp(noisy, mask)

        self.assertEqual(f_flat.shape, (28,))
        self.assertEqual(f_flat.dtype, np.float32)
        self.assertTrue(np.isfinite(f_flat).all())
        self.assertAlmostEqual(float(f_flat[:10].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(f_flat[10:].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(f_noisy[:10].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(f_noisy[10:].sum()), 1.0, places=5)
        self.assertFalse(np.allclose(f_flat, f_noisy))

    def test_mask_ignores_distant_background(self):
        import numpy as np
        from features.lbp import extract_lbp

        mask = np.zeros((128, 128), dtype=bool)
        mask[32:96, 32:96] = True

        img1 = np.random.default_rng(7).random((128, 128, 3), dtype=np.float32)
        img2 = img1.copy()
        img2[0:16, 0:16] = 0.0  # Cách biên mask > R=2 nên kết quả trên mask phải y hệt

        self.assertTrue(np.array_equal(extract_lbp(img1, mask), extract_lbp(img2, mask)))

    def test_empty_mask_fallback_is_finite(self):
        import numpy as np
        from features.lbp import extract_lbp

        img = np.full((128, 128, 3), 0.3, dtype=np.float32)
        feat = extract_lbp(img, np.zeros((128, 128), dtype=bool))

        self.assertEqual(feat.shape, (28,))
        self.assertEqual(feat.dtype, np.float32)
        self.assertTrue(np.isfinite(feat).all())
        self.assertAlmostEqual(float(feat[:10].sum()), 1.0, places=5)
        self.assertAlmostEqual(float(feat[10:].sum()), 1.0, places=5)

    def test_mismatched_mask_shape_raises(self):
        import numpy as np
        from features.lbp import extract_lbp

        img = np.zeros((128, 128, 3), dtype=np.float32)
        mask = np.ones((128, 128), dtype=bool)
        with self.assertRaises(ValueError):
            extract_lbp(img, np.ones((64, 64), dtype=bool))
        with self.assertRaises(ValueError):
            extract_lbp(np.zeros((0, 0, 3), dtype=np.float32), np.zeros((0, 0), dtype=bool))
        for bad_val in (np.nan, np.inf):
            bad_img = img.copy()
            bad_img[10, 10, 0] = bad_val
            with self.assertRaises(ValueError):
                extract_lbp(bad_img, mask)


if __name__ == "__main__":
    unittest.main()
