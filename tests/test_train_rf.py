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
            self.assertTrue((cache_dir / "features_clahe1_seg1.npz").is_file())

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
                    max_features=0.2,
                    n_jobs=1,
                )
            self.assertEqual(len(rec_str), 1)
            self.assertEqual(rec_str[0]["params"]["max_features"], 0.2)

    def test_tune_rf_and_max_features(self):
        import numpy as np

        import train_rf

        rng = np.random.default_rng(7)
        X_tr = np.vstack([rng.normal(-1.5, 0.3, (6, 8)), rng.normal(1.5, 0.3, (6, 8))]).astype(np.float32)
        X_va = np.vstack([rng.normal(-1.5, 0.3, (4, 8)), rng.normal(1.5, 0.3, (4, 8))]).astype(np.float32)
        X_te = np.vstack([rng.normal(-1.5, 0.3, (4, 8)), rng.normal(1.5, 0.3, (4, 8))]).astype(np.float32)
        y_tr = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        y_va = np.array([0] * 4 + [1] * 4, dtype=np.int64)
        y_te = np.array([0] * 4 + [1] * 4, dtype=np.int64)

        best, trials = train_rf.tune_rf(
            X_tr,
            y_tr,
            X_va,
            y_va,
            n_estimators_list=(5, 10),
            max_depth_list=(None, 3),
            min_samples_leaf_list=(1,),
            class_weight_list=(None, "balanced"),
            max_features_list=("sqrt", 0.5),
            n_jobs=1,
            seed=42,
        )
        self.assertEqual(len(trials), 16)
        self.assertIn("max_features", best)

        # Kiểm tra chọn best trên val_f1 chưa làm tròn (chênh ở chữ số thập phân thứ 5).
        with patch.object(train_rf, "f1_score", side_effect=[0.80001, 0.80004]):
            best_raw, raw_trials = train_rf.tune_rf(
                X_tr, y_tr, X_va, y_va,
                n_estimators_list=(5, 10),
                max_depth_list=(None,),
                min_samples_leaf_list=(1,),
                class_weight_list=(None,),
                max_features_list=("sqrt",),
                n_jobs=1,
            )
        self.assertEqual(best_raw["n_estimators"], 10)
        self.assertEqual([t["val_f1_macro"] for t in raw_trials], [0.8, 0.8])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(
                train_rf,
                "tune_rf",
                return_value=(
                    {
                        "n_estimators": 5,
                        "max_depth": 4,
                        "min_samples_leaf": 1,
                        "class_weight": "balanced",
                        "max_features": 0.2,
                    },
                    [{"n_estimators": 5, "val_f1_macro": 1.0}],
                ),
            ):
                rec = train_rf.train_one_feature(
                    "fusion",
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    X_te,
                    y_te,
                    ["Tomato___A", "Tomato___B"],
                    models_dir=root / "models",
                    results_dir=root / "results",
                    tune=True,
                    n_jobs=1,
                )
            self.assertEqual(rec["params"]["max_features"], 0.2)
            self.assertEqual(rec["params"]["class_weight"], "balanced")
            self.assertEqual(len(rec["trials"]), 1)

    def test_cache_partial_merge_atomic_recovery_and_path_invalidation(self):
        import numpy as np

        from features.loader import extract_split_features, load_or_extract_cached, load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = _make_dataset(root / "data")
            cache_file = root / "cache" / "features_clahe1_seg1.npz"
            classes, splits = load_split_paths(data_dir)

            # 1. Cache hsv trước, sau đó yêu cầu (hsv, lbp) chỉ được trích bù lbp và giữ lại hsv.
            load_or_extract_cached(
                classes, splits, ("hsv",), cache_path=cache_file, n_jobs=1
            )
            seen = []
            orig_extract = extract_split_features

            def spy_extract(*a, **kw):
                seen.append(kw.get("feature_names"))
                return orig_extract(*a, **kw)

            out = load_or_extract_cached(
                classes, splits, ("hsv", "lbp"), cache_path=cache_file, n_jobs=1, extract_fn=spy_extract
            )
            self.assertEqual(seen, [("lbp",), ("lbp",), ("lbp",)])
            self.assertEqual(out["train"]["hsv"].shape, (4, 57))
            self.assertEqual(out["train"]["lbp"].shape, (4, 28))

            # 2. Lỗi giữa lúc ghi không làm hỏng cache cũ và không để sót file .tmp.
            prev_bytes = cache_file.read_bytes()
            with patch.object(np, "savez", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    load_or_extract_cached(
                        classes, splits, ("hsv", "hog"), cache_path=cache_file, n_jobs=1
                    )
            self.assertEqual(cache_file.read_bytes(), prev_bytes)
            self.assertEqual(list(cache_file.parent.glob("*.tmp")), [])

            # 3. File cache hỏng được coi là cache miss và tự khôi phục sạch.
            cache_file.write_bytes(b"corrupted-not-a-zip")
            recovered = load_or_extract_cached(
                classes, splits, ("hsv",), cache_path=cache_file, n_jobs=1
            )
            self.assertEqual(recovered["train"]["hsv"].shape, (4, 57))
            with np.load(cache_file, allow_pickle=False) as z:
                self.assertIn("paths_train", z.files)

            # 4. Đổi tên ảnh giữ nguyên số ảnh mỗi lớp (2-2) -> bắt buộc hủy cache cũ và trích lại.
            (data_dir / "train" / "Tomato___A" / "0.jpg").rename(
                data_dir / "train" / "Tomato___A" / "renamed_0.jpg"
            )
            renamed_classes, renamed_splits = load_split_paths(data_dir)
            seen_renamed = []
            load_or_extract_cached(
                renamed_classes,
                renamed_splits,
                ("hsv",),
                cache_path=cache_file,
                n_jobs=1,
                extract_fn=lambda *a, **kw: (seen_renamed.append(kw.get("feature_names")), orig_extract(*a, **kw))[1],
            )
            self.assertEqual(seen_renamed, [("hsv",), ("hsv",), ("hsv",)])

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
                dict(max_features=0),
                dict(max_features=1.5),
                dict(max_features="bad"),
                dict(max_features=True),
            ):
                with self.assertRaises(ValueError):
                    train_rf.run_training("missing_dir", **kw)


class TestExpRFNotebook(unittest.TestCase):
    def test_exp_rf_notebook_valid_json_and_syntax(self):
        nb_path = ROOT / "notebooks" / "exp_rf.ipynb"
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
