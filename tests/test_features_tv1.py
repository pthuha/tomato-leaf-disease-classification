"""Unit tests cho phần đặc trưng Tuần 1 của TV1 (preprocess & hsv)."""

import importlib.util
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HAS_DEPS = all(
    importlib.util.find_spec(pkg) is not None
    for pkg in ("numpy", "PIL", "scipy", "skimage")
)


@unittest.skipUnless(HAS_DEPS, "Thiếu numpy / Pillow / scipy / scikit-image")
class TestTV1Features(unittest.TestCase):
    def _save_img(self, path: Path, arr) -> Path:
        import numpy as np
        from PIL import Image

        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
        return path

    def test_preprocess_contract_and_ablation_flags(self):
        import numpy as np

        from features.preprocess import preprocess_image

        with tempfile.TemporaryDirectory() as tmp:
            # Ảnh giả lập: nền xám trung tính, vùng lá có vùng sáng/tối để CLAHE tạo khác biệt rõ.
            arr = np.full((160, 200, 3), 180, dtype=np.uint8)
            arr[35:125, 50:150] = (45, 130, 50)
            arr[55:105, 70:130] = (90, 200, 80)
            img_path = self._save_img(Path(tmp) / "leaf.png", arr)

            rgb_by_clahe = {}
            for use_clahe in (False, True):
                for use_segment in (False, True):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        rgb, mask = preprocess_image(
                            img_path, use_clahe=use_clahe, use_segment=use_segment
                        )
                    lab_warnings = [
                        w
                        for w in caught
                        if issubclass(w.category, UserWarning)
                        and "Conversion from CIE-LAB" in str(w.message)
                    ]
                    self.assertEqual(lab_warnings, [])
                    self.assertEqual(rgb.shape, (128, 128, 3))
                    self.assertEqual(rgb.dtype, np.float32)
                    self.assertTrue(bool(np.isfinite(rgb).all()))
                    self.assertGreaterEqual(float(rgb.min()), 0.0)
                    self.assertLessEqual(float(rgb.max()), 1.0)
                    self.assertEqual(mask.shape, (128, 128))
                    self.assertEqual(mask.dtype, np.bool_)
                    if not use_segment:
                        self.assertTrue(bool(mask.all()))
                    else:
                        self.assertTrue(bool(mask[64, 64]))
                        self.assertFalse(bool(mask[2, 2]))
                    if not use_segment:
                        rgb_by_clahe[use_clahe] = rgb

            self.assertFalse(np.allclose(rgb_by_clahe[False], rgb_by_clahe[True]))

    def test_segment_leaf_fallbacks_and_edge_cases(self):
        import numpy as np

        from features.preprocess import preprocess_image

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Ảnh phẳng 1 màu -> fallback toàn ảnh True.
            flat_arr = np.full((128, 128, 3), 120, dtype=np.uint8)
            _, flat_mask = preprocess_image(
                self._save_img(tmp_path / "flat.png", flat_arr), use_clahe=False
            )
            self.assertTrue(bool(flat_mask.all()))

            # 2. Vùng lá quá nhỏ (< 5% diện tích) -> fallback toàn ảnh True.
            tiny_arr = np.full((128, 128, 3), 180, dtype=np.uint8)
            tiny_arr[59:69, 59:69] = (45, 150, 50)
            _, tiny_mask = preprocess_image(
                self._save_img(tmp_path / "tiny.png", tiny_arr), use_clahe=False
            )
            self.assertTrue(bool(tiny_mask.all()))

            # 3. Chấm nhiễu rời rạc nhỏ (< 10% lá chính) bị loại bỏ, lá chính giữ nguyên.
            noise_arr = np.full((128, 128, 3), 180, dtype=np.uint8)
            noise_arr[36:100, 32:96] = (45, 150, 50)
            noise_arr[4:14, 59:69] = (45, 150, 50)
            _, noise_mask = preprocess_image(
                self._save_img(tmp_path / "noise.png", noise_arr), use_clahe=False
            )
            self.assertTrue(bool(noise_mask[68, 64]))
            self.assertFalse(bool(noise_mask[9, 64]))

            # 4. Lá chạm 2 góc trên, 2 góc dưới vẫn là nền xám.
            corner_arr = np.full((128, 128, 3), 180, dtype=np.uint8)
            corner_arr[:72, :] = (50, 145, 55)
            _, corner_mask = preprocess_image(
                self._save_img(tmp_path / "two_corners.png", corner_arr), use_clahe=False
            )
            self.assertTrue(bool(corner_mask[36, 64]))
            self.assertFalse(bool(corner_mask[120, 4]))
            self.assertFalse(bool(corner_mask[120, 123]))

            # 5. Lá xanh cận cảnh phủ kín cả 4 góc -> fallback toàn ảnh True thay vì đảo ngược lá/nền.
            closeup_arr = np.full((128, 128, 3), (50, 135, 50), dtype=np.uint8)
            closeup_arr[40:88, 40:88] = (120, 95, 45)
            _, closeup_mask = preprocess_image(
                self._save_img(tmp_path / "closeup.png", closeup_arr), use_clahe=False
            )
            self.assertTrue(bool(closeup_mask.all()))

    def test_extract_hsv_shape_norm_and_edge_cases(self):
        import numpy as np

        from features.hsv import extract_hsv
        from features.preprocess import preprocess_image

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

            # Đổi nền ngoài mask sang màu tím chói không được làm đổi vector HSV.
            rgb_bg_changed = rgb.copy()
            rgb_bg_changed[~mask] = (1.0, 0.0, 1.0)
            feat_bg_changed = extract_hsv(rgb_bg_changed, mask)
            self.assertTrue(np.array_equal(feat, feat_bg_changed))

            # Mask uint8 (0/1) cho kết quả khớp từng bit với mask bool.
            feat_uint8 = extract_hsv(rgb, mask.astype(np.uint8))
            self.assertTrue(np.array_equal(feat, feat_uint8))
            for i in range(3):
                self.assertAlmostEqual(
                    float(feat_uint8[i * 16 : (i + 1) * 16].sum()), 1.0, places=5
                )

            # Mask chỉ có đúng 1 pixel True.
            one_pixel_mask = np.zeros((128, 128), dtype=bool)
            one_pixel_mask[64, 64] = True
            feat_one = extract_hsv(rgb, one_pixel_mask)
            self.assertEqual(feat_one.shape, (57,))
            self.assertEqual(feat_one.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(feat_one).all()))
            for i in range(3):
                self.assertAlmostEqual(
                    float(feat_one[i * 16 : (i + 1) * 16].sum()), 1.0, places=5
                )

            # Biên khó: ảnh 1 màu phẳng & mask toàn False vẫn không ra NaN/Inf.
            flat = np.full((128, 128, 3), 0.5, dtype=np.float32)
            empty_mask = np.zeros((128, 128), dtype=bool)
            feat_edge = extract_hsv(flat, empty_mask)
            self.assertEqual(feat_edge.shape, (57,))
            self.assertEqual(feat_edge.dtype, np.float32)
            self.assertTrue(bool(np.isfinite(feat_edge).all()))

            # Đầu vào lỗi phải raise ValueError thay vì trả rác im lặng.
            with self.assertRaises(ValueError):
                extract_hsv(np.zeros((128, 128), dtype=np.float32), mask)
            with self.assertRaises(ValueError):
                extract_hsv(np.zeros((128, 128, 4), dtype=np.float32), mask)
            with self.assertRaises(ValueError):
                extract_hsv(np.zeros((0, 0, 3), dtype=np.float32), np.zeros((0, 0), dtype=bool))
            with self.assertRaises(ValueError):
                extract_hsv(rgb, np.zeros((64, 64), dtype=bool))
            bad_nan = rgb.copy()
            bad_nan[10, 10, 0] = np.nan
            with self.assertRaises(ValueError):
                extract_hsv(bad_nan, mask)
            bad_inf = rgb.copy()
            bad_inf[10, 10, 1] = np.inf
            with self.assertRaises(ValueError):
                extract_hsv(bad_inf, mask)


if __name__ == "__main__":
    unittest.main()
