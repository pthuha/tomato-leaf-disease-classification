"""Unit tests cho phần đặc trưng Tuần 1 của TV1 (preprocess & hsv)."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features.hsv import extract_hsv
from features.preprocess import preprocess_image


class TestTV1Features(unittest.TestCase):
    def _save_img(self, path: Path, arr: np.ndarray) -> Path:
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
        return path

    def test_preprocess_contract_and_ablation_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Ảnh giả lập: nền xám trung tính, vùng lá xanh ở giữa.
            arr = np.full((160, 200, 3), 180, dtype=np.uint8)
            arr[35:125, 50:150] = (50, 145, 55)
            img_path = self._save_img(Path(tmp) / "leaf.png", arr)

            for use_clahe in (False, True):
                for use_segment in (False, True):
                    rgb, mask = preprocess_image(
                        img_path, use_clahe=use_clahe, use_segment=use_segment
                    )
                    self.assertEqual(rgb.shape, (128, 128, 3))
                    self.assertEqual(rgb.dtype, np.float32)
                    self.assertGreaterEqual(float(rgb.min()), 0.0)
                    self.assertLessEqual(float(rgb.max()), 1.0)
                    self.assertEqual(mask.shape, (128, 128))
                    self.assertEqual(mask.dtype, np.bool_)
                    if not use_segment:
                        self.assertTrue(bool(mask.all()))
                    else:
                        self.assertTrue(bool(mask[64, 64]))
                        self.assertFalse(bool(mask[2, 2]))

    def test_extract_hsv_shape_norm_and_edge_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            arr = np.full((128, 128, 3), 170, dtype=np.uint8)
            arr[20:108, 20:108] = (60, 150, 50)
            rgb, mask = preprocess_image(self._save_img(Path(tmp) / "leaf.png", arr))

            feat = extract_hsv(rgb, mask)
            self.assertEqual(feat.shape, (57,))
            self.assertEqual(feat.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(feat).all()))
            for i in range(3):
                self.assertAlmostEqual(float(feat[i * 16 : (i + 1) * 16].sum()), 1.0, places=5)

            # Biên khó: ảnh 1 màu phẳng & mask toàn False vẫn không ra NaN/Inf.
            flat = np.full((128, 128, 3), 0.5, dtype=np.float32)
            empty_mask = np.zeros((128, 128), dtype=bool)
            feat_edge = extract_hsv(flat, empty_mask)
            self.assertEqual(feat_edge.shape, (57,))
            self.assertEqual(feat_edge.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(feat_edge).all()))


if __name__ == "__main__":
    unittest.main()