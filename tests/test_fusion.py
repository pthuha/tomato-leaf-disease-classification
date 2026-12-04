"""Unit tests cho module ghép đặc trưng features/fusion.py."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SKIMAGE = importlib.util.find_spec("skimage") is not None


@unittest.skipUnless(HAS_NUMPY, "Thiếu numpy")
class TestFusion(unittest.TestCase):
    def test_order_shape_dtype_and_unit_block_norms(self):
        import numpy as np
        from features.fusion import fuse_features

        rng = np.random.default_rng(42)
        hsv = rng.uniform(0.1, 1.0, size=57).astype(np.float32) * 100.0
        lbp = rng.uniform(0.1, 1.0, size=28).astype(np.float32) * 0.01
        hog = rng.uniform(0.1, 1.0, size=1764).astype(np.float32) * 10.0

        fused = fuse_features(hsv, lbp, hog)

        self.assertEqual(fused.shape, (1849,))
        self.assertEqual(fused.dtype, np.float32)
        self.assertTrue(np.isfinite(fused).all())

        b_hsv, b_lbp, b_hog = fused[:57], fused[57:85], fused[85:]
        self.assertAlmostEqual(float(np.linalg.norm(b_hsv)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(b_lbp)), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(b_hog)), 1.0, places=5)

        self.assertTrue(np.allclose(b_hsv, hsv / np.linalg.norm(hsv), atol=1e-5))
        self.assertTrue(np.allclose(b_lbp, lbp / np.linalg.norm(lbp), atol=1e-5))
        self.assertTrue(np.allclose(b_hog, hog / np.linalg.norm(hog), atol=1e-5))

    def test_zero_block_stays_zero_without_nan(self):
        import numpy as np
        from features.fusion import fuse_features

        hsv = np.ones(10, dtype=np.float32)
        lbp = np.full(28, 2.0, dtype=np.float32)
        hog = np.zeros(16, dtype=np.float32)

        fused = fuse_features(hsv, lbp, hog)

        self.assertEqual(fused.shape, (54,))
        self.assertTrue(np.isfinite(fused).all())
        self.assertAlmostEqual(float(np.linalg.norm(fused[:10])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(fused[10:38])), 1.0, places=5)
        self.assertTrue(np.all(fused[38:] == 0.0))

    def test_invalid_inputs_raise_value_error(self):
        import numpy as np
        from features.fusion import fuse_features

        valid = np.ones(8, dtype=np.float32)
        bad_cases = [
            np.ones((2, 4), dtype=np.float32),
            np.array([], dtype=np.float32),
            np.array([1.0, np.nan], dtype=np.float32),
            np.array([1.0, np.inf], dtype=np.float32),
        ]
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                fuse_features(bad, valid, valid)

    @unittest.skipUnless(HAS_SKIMAGE, "Thiếu scikit-image")
    def test_integrates_with_extract_lbp(self):
        import numpy as np
        from features.fusion import fuse_features
        from features.lbp import extract_lbp

        rgb = np.random.default_rng(123).random((128, 128, 3), dtype=np.float32)
        mask = np.zeros((128, 128), dtype=bool)
        mask[16:112, 16:112] = True

        hsv = np.ones(57, dtype=np.float32)
        lbp = extract_lbp(rgb, mask)
        hog = np.ones(1764, dtype=np.float32)

        fused = fuse_features(hsv, lbp, hog)
        self.assertEqual(fused.shape, (1849,))
        self.assertEqual(fused.dtype, np.float32)
        self.assertTrue(np.isfinite(fused).all())
        self.assertAlmostEqual(float(np.linalg.norm(fused[57:85])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
