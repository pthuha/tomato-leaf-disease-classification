"""Unit tests cho script huấn luyện Random Forest (train_rf.py - TV3)."""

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
    for pkg in ("numpy", "PIL", "scipy", "skimage", "sklearn", "matplotlib", "joblib", "tqdm")
)


def _make_dataset(root: Path) -> Path:
    import numpy as np
    from PIL import Image

    for split in ("train", "val", "test"):
        for cls_idx, cls in enumerate(("Tomato___A", "Tomato___B")):
            folder = root / split / cls
            folder.mkdir(parents=True)
            for i in range(2):
                rng = np.random.default_rng(i + cls_idx * 10)
                arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(folder / f"{i}.jpg")
    return root


@unittest.skipUnless(HAS_DEPS, "Thiếu thư viện chạy pipeline Random Forest")
class TestTrainRF(unittest.TestCase):
    def test_rf_fusion_smoke_and_cache_reuse(self):
        import evaluate
        import train_rf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = _make_dataset(root / "data")
            cache_dir = root / "cache"
            models_dir = root / "models"
            res_dir = root / "results"

            records = train_rf.run_training(
                data_dir=data_dir,
                features=("fusion", "fusion"),
                cache_dir=cache_dir,
                models_dir=models_dir,
                results_dir=res_dir,
                n_estimators=5,
                n_jobs=1,
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["model"], "rf_fusion")
            self.assertEqual(records[0]["n_features"], 1849)
            self.assertEqual(records[0]["params"]["n_estimators"], 5)
            self.assertIn("val_f1_macro", records[0])

            saved_metrics = json.loads((res_dir / "rf_fusion_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_metrics["params"], records[0]["params"])
            self.assertEqual(saved_metrics["val_f1_macro"], records[0]["val_f1_macro"])

            for name in ("rf_fusion_metrics.json", "rf_fusion_report.txt", "rf_fusion_cm.png"):
                self.assertTrue((res_dir / name).is_file())
            self.assertTrue((models_dir / "rf_fusion.joblib").is_file())
            for split in ("train", "val", "test"):
                self.assertTrue((cache_dir / f"{split}.npz").is_file())

            rows = evaluate.compare_models(res_dir)
            self.assertEqual(len(rows), 1)

            # Lần 2 (kể cả truyền features dạng chuỗi đơn) phải nạp lại cache .npz, không trích lại.
            with patch.object(
                train_rf,
                "extract_split_features",
                side_effect=AssertionError("Phải dùng cache"),
            ):
                rec_str = train_rf.run_training(
                    data_dir=data_dir,
                    features="fusion",
                    cache_dir=cache_dir,
                    models_dir=models_dir,
                    results_dir=res_dir,
                    n_estimators=5,
                    n_jobs=1,
                )
            self.assertEqual(len(rec_str), 1)

    def test_cache_partial_merge_atomic_recovery_and_path_invalidation(self):
        import numpy as np

        import train_rf
        from features.loader import extract_split_features, load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = _make_dataset(root / "data")
            cache_dir = root / "cache"
            _, splits = load_split_paths(data_dir)

            # 1. Cache hsv trước, sau đó yêu cầu (hsv, lbp) chỉ được trích bù lbp và giữ lại hsv.
            train_rf.load_or_extract_split(
                "train", splits["train"][0], splits["train"][1], ("hsv",), cache_dir, n_jobs=1
            )
            seen = []
            orig_extract = extract_split_features
            with patch.object(
                train_rf,
                "extract_split_features",
                side_effect=lambda *a, **kw: (seen.append(kw.get("feature_names")), orig_extract(*a, **kw))[1],
            ):
                out = train_rf.load_or_extract_split(
                    "train", splits["train"][0], splits["train"][1], ("hsv", "lbp"), cache_dir, n_jobs=1
                )
            self.assertEqual(seen, [("lbp",)])
            self.assertEqual(out["hsv"].shape, (4, 57))
            self.assertEqual(out["lbp"].shape, (4, 28))

            # 2. Lỗi giữa lúc ghi không làm hỏng cache cũ và không để sót file .tmp.
            cache_file = cache_dir / "train.npz"
            prev_bytes = cache_file.read_bytes()
            with patch.object(train_rf.np, "savez", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    train_rf.load_or_extract_split(
                        "train", splits["train"][0], splits["train"][1], ("hsv", "hog"), cache_dir, n_jobs=1
                    )
            self.assertEqual(cache_file.read_bytes(), prev_bytes)
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])

            # 3. File cache hỏng được coi là cache miss và tự khôi phục sạch.
            cache_file.write_bytes(b"corrupted-not-a-zip")
            recovered = train_rf.load_or_extract_split(
                "train", splits["train"][0], splits["train"][1], ("hsv",), cache_dir, n_jobs=1
            )
            self.assertEqual(recovered["hsv"].shape, (4, 57))
            with np.load(cache_file, allow_pickle=False) as z:
                self.assertIn("paths", z.files)

            # 4. Đổi tên ảnh giữ nguyên số ảnh mỗi lớp (2-2) -> bắt buộc hủy cache cũ và trích lại.
            (data_dir / "train" / "Tomato___A" / "0.jpg").rename(
                data_dir / "train" / "Tomato___A" / "renamed_0.jpg"
            )
            _, renamed_splits = load_split_paths(data_dir)
            seen_renamed = []
            with patch.object(
                train_rf,
                "extract_split_features",
                side_effect=lambda *a, **kw: (
                    seen_renamed.append(kw.get("feature_names")),
                    orig_extract(*a, **kw),
                )[1],
            ):
                train_rf.load_or_extract_split(
                    "train", renamed_splits["train"][0], renamed_splits["train"][1], ("hsv",), cache_dir, n_jobs=1
                )
            self.assertEqual(seen_renamed, [("hsv",)])

    def test_run_training_validates_args_before_loading(self):
        import train_rf

        with patch.object(
            train_rf, "load_split_paths", side_effect=AssertionError("Phải báo lỗi trước khi đọc dữ liệu")
        ):
            for kw in (
                dict(features=()),
                dict(features="bad"),
                dict(features=("hsv", "bad")),
                dict(n_estimators=0),
                dict(n_estimators=True),
                dict(max_depth=0),
                dict(min_samples_leaf=0),
                dict(seed=-1),
                dict(n_jobs=0),
                dict(class_weight="invalid"),
            ):
                with self.assertRaises(ValueError):
                    train_rf.run_training("missing_dir", **kw)


if __name__ == "__main__":
    unittest.main()
