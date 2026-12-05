"""Unit tests cho script huấn luyện Random Forest (train_rf.py - TV3)."""

import importlib.util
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


@unittest.skipUnless(HAS_DEPS, "Thiếu thư viện chạy pipeline Random Forest")
class TestTrainRF(unittest.TestCase):
    def test_rf_fusion_smoke_and_cache_reuse(self):
        import numpy as np
        from PIL import Image

        import evaluate
        import train_rf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            for split in ("train", "val", "test"):
                for cls_idx, cls in enumerate(("Tomato___A", "Tomato___B")):
                    folder = data_dir / split / cls
                    folder.mkdir(parents=True)
                    for i in range(2):
                        rng = np.random.default_rng(i + cls_idx * 10)
                        arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                        Image.fromarray(arr).save(folder / f"{i}.jpg")

            cache_dir = root / "cache"
            models_dir = root / "models"
            res_dir = root / "results"

            records = train_rf.run_training(
                data_dir=data_dir,
                features=("fusion",),
                cache_dir=cache_dir,
                models_dir=models_dir,
                results_dir=res_dir,
                n_estimators=5,
                n_jobs=1,
            )
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["model"], "rf_fusion")
            self.assertEqual(records[0]["n_features"], 1849)

            for name in ("rf_fusion_metrics.json", "rf_fusion_report.txt", "rf_fusion_cm.png"):
                self.assertTrue((res_dir / name).is_file())
            self.assertTrue((models_dir / "rf_fusion.joblib").is_file())
            for split in ("train", "val", "test"):
                self.assertTrue((cache_dir / f"{split}.npz").is_file())

            rows = evaluate.compare_models(res_dir)
            self.assertEqual(len(rows), 1)

            # Lần 2 phải nạp lại cache .npz, không được trích đặc trưng lại.
            with patch.object(
                train_rf,
                "extract_split_features",
                side_effect=AssertionError("Phải dùng cache"),
            ):
                train_rf.run_training(
                    data_dir=data_dir,
                    features=("fusion",),
                    cache_dir=cache_dir,
                    models_dir=models_dir,
                    results_dir=res_dir,
                    n_estimators=5,
                    n_jobs=1,
                )


if __name__ == "__main__":
    unittest.main()
