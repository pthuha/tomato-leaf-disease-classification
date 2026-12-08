"""Smoke tests cho script huấn luyện SVM (train_svm.py)."""

import argparse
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


def _make_split_dataset(root: Path, counts: dict[str, int] | None = None) -> Path:
    import numpy as np
    from PIL import Image

    counts = counts or {"Tomato___A": 3, "Tomato___B": 3}
    rng = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        for cls_idx, (cls_name, n_imgs) in enumerate(counts.items()):
            cls_dir = root / split / cls_name
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n_imgs):
                arr = np.full((64, 64, 3), 180, dtype=np.uint8)
                if cls_idx == 0:
                    arr[12:52, 12:52] = (45, 140, 55)
                else:
                    patch_arr = rng.integers(80, 210, size=(40, 40, 3), dtype=np.uint8)
                    patch_arr[:, :, 0] = 180
                    arr[12:52, 12:52] = patch_arr
                Image.fromarray(arr, mode="RGB").save(cls_dir / f"img_{i}.png")
    return root


@unittest.skipUnless(HAS_DEPS, "Thiếu thư viện ML/ảnh để chạy smoke test train_svm")
class TestTrainSVM(unittest.TestCase):
    def test_end_to_end_all_features_and_cache_reuse(self):
        import joblib
        from sklearn.pipeline import Pipeline
        from sklearn.svm import SVC

        import evaluate
        import train_svm

        expected_dims = {"hsv": 57, "lbp": 28, "hog": 1764, "fusion": 1849}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _make_split_dataset(tmp_path / "data")
            models_dir = tmp_path / "models"
            results_dir = tmp_path / "results"
            cache_dir = tmp_path / "cache"

            records = train_svm.run_training(
                data_dir,
                features=("hsv", "lbp", "hog", "fusion"),
                models_dir=models_dir,
                results_dir=results_dir,
                cache_dir=cache_dir,
                c_values=(1.0, 10.0),
                gamma_values=("scale",),
                class_weights=(None, "balanced"),
                n_jobs=1,
            )

            self.assertEqual([r["model"] for r in records], [f"svm_{f}" for f in expected_dims])
            for rec in records:
                feat = rec["feature"]
                run_name = rec["model"]
                self.assertEqual(rec["classifier"], "svm")
                self.assertEqual(rec["n_features"], expected_dims[feat])
                self.assertIs(rec["clahe"], True)
                self.assertIs(rec["segment"], True)
                self.assertIsNone(rec["pca"])
                for field in evaluate.COMPARISON_FIELDS:
                    self.assertIn(field, rec)

                self.assertTrue((results_dir / f"{run_name}_metrics.json").is_file())
                self.assertTrue((results_dir / f"{run_name}_report.txt").is_file())
                self.assertTrue((results_dir / f"{run_name}_cm.png").is_file())

                ckpt = joblib.load(models_dir / f"{run_name}.joblib")
                if feat == "fusion":
                    self.assertIsInstance(ckpt["model"], SVC)
                    self.assertIsNone(rec["scaler"])
                else:
                    self.assertIsInstance(ckpt["model"], Pipeline)
                    self.assertIn("scaler", ckpt["model"].named_steps)
                    self.assertEqual(rec["scaler"], "StandardScaler")

            rows = evaluate.compare_models(results_dir)
            self.assertEqual(len(rows), 4)
            self.assertTrue((results_dir / "comparison.csv").is_file())
            self.assertTrue((results_dir / "comparison.png").is_file())

            with patch.object(
                train_svm,
                "extract_split_features",
                side_effect=AssertionError("should use cache"),
            ):
                cached_records = train_svm.run_training(
                    data_dir,
                    features=("hsv", "lbp", "hog", "fusion"),
                    models_dir=models_dir,
                    results_dir=results_dir,
                    cache_dir=cache_dir,
                    c_values=(1.0, 1),
                    gamma_values=("scale",),
                    class_weights=(None,),
                    n_jobs=1,
                )
            self.assertEqual(len(cached_records), 4)

            with patch.object(
                train_svm,
                "load_split_paths",
                side_effect=AssertionError("should validate grid first"),
            ):
                with self.assertRaises(ValueError):
                    train_svm.run_training(tmp_path / "missing", c_values=(0.0,))
                with self.assertRaises(ValueError):
                    train_svm.run_training(tmp_path / "missing", class_weights=("none",))

            gen_records = train_svm.run_training(
                data_dir,
                features=("hsv", "lbp"),
                models_dir=models_dir,
                results_dir=results_dir,
                cache_dir=cache_dir,
                c_values=(c for c in (1.0,)),
                gamma_values=(g for g in ("scale",)),
                class_weights=(cw for cw in (None,)),
                n_jobs=1,
            )
            self.assertEqual(len(gen_records), 2)

    def test_partial_cache_and_stale_cache_invalidation(self):
        import train_svm
        from features.loader import extract_split_features, load_split_paths

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _make_split_dataset(tmp_path / "data")
            cache_dir = tmp_path / "cache"
            classes, splits = load_split_paths(data_dir)

            train_svm.load_or_extract_splits(
                classes, splits, ("hsv",), n_jobs=1, cache_dir=cache_dir
            )

            seen_features = []
            orig_extract = extract_split_features

            def spy_extract(*args, **kwargs):
                seen_features.append(kwargs.get("feature_names"))
                return orig_extract(*args, **kwargs)

            with patch.object(train_svm, "extract_split_features", side_effect=spy_extract):
                out = train_svm.load_or_extract_splits(
                    classes, splits, ("hsv", "lbp"), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(seen_features, [("lbp",), ("lbp",), ("lbp",)])
            self.assertEqual(out["train"]["hsv"].shape, (6, 57))
            self.assertEqual(out["train"]["lbp"].shape, (6, 28))

            # Cache đủ key cần thiết -> chỉ đọc đúng feature yêu cầu, không chạm key khác.
            orig_load = train_svm.np.load
            read_keys = []

            class _SpyNpz:
                def __init__(self, inner):
                    self._inner = inner
                    self.files = inner.files

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

                def __getitem__(self, key):
                    read_keys.append(key)
                    return self._inner[key]

            with patch.object(
                train_svm.np, "load", side_effect=lambda *a, **kw: _SpyNpz(orig_load(*a, **kw))
            ):
                out_lazy = train_svm.load_or_extract_splits(
                    classes, splits, ("hsv",), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(out_lazy["train"]["hsv"].shape, (6, 57))
            self.assertFalse(any(k.endswith("_lbp") for k in read_keys))

            # Lỗi lúc ghi không làm hỏng cache cũ và không để sót file .tmp.
            cache_path = cache_dir / "features_clahe1_seg1.npz"
            prev_bytes = cache_path.read_bytes()
            with patch.object(train_svm.np, "savez", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    train_svm.load_or_extract_splits(
                        classes, splits, ("hsv", "hog"), n_jobs=1, cache_dir=cache_dir
                    )
            self.assertEqual(cache_path.read_bytes(), prev_bytes)
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])

            # File cache hỏng được coi như cache miss và tự trích lại sạch sẽ.
            cache_path.write_bytes(b"corrupted-not-a-zip")
            out_recovered = train_svm.load_or_extract_splits(
                classes, splits, ("hsv",), n_jobs=1, cache_dir=cache_dir
            )
            self.assertEqual(out_recovered["train"]["hsv"].shape, (6, 57))
            self.assertEqual(list(cache_dir.glob("*.tmp")), [])

            # Đổi tên ảnh nhưng giữ nguyên số lượng (3-3) -> vẫn phải hủy cache cũ.
            (data_dir / "train" / "Tomato___A" / "img_0.png").rename(
                data_dir / "train" / "Tomato___A" / "img_renamed.png"
            )
            renamed_classes, renamed_splits = load_split_paths(data_dir)
            seen_renamed = []
            with patch.object(
                train_svm,
                "extract_split_features",
                side_effect=lambda *a, **kw: (
                    seen_renamed.append(kw.get("feature_names")),
                    orig_extract(*a, **kw),
                )[1],
            ):
                train_svm.load_or_extract_splits(
                    renamed_classes, renamed_splits, ("hsv",), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(seen_renamed, [("hsv",), ("hsv",), ("hsv",)])

            # Thêm 1 ảnh để đổi nhãn -> cache cũ phải bị hủy và trích lại sạch sẽ.
            data_changed = _make_split_dataset(
                tmp_path / "data_changed", counts={"Tomato___A": 4, "Tomato___B": 3}
            )
            new_classes, new_splits = load_split_paths(data_changed)
            out_new = train_svm.load_or_extract_splits(
                new_classes, new_splits, ("hsv", "lbp"), n_jobs=1, cache_dir=cache_dir
            )
            self.assertEqual(out_new["train"]["hsv"].shape, (7, 57))
            self.assertEqual(out_new["test"]["lbp"].shape, (7, 28))

            # Đã cache hsv/lbp -> gọi (hog, fusion) chỉ trích hog rồi tự ghép fusion; đủ 3 cơ sở thì ghép không cần trích.
            import numpy as np
            from features.fusion import fuse_features

            seen_partial_fusion = []
            with patch.object(
                train_svm,
                "extract_split_features",
                side_effect=lambda *a, **kw: (
                    seen_partial_fusion.append(kw.get("feature_names")),
                    orig_extract(*a, **kw),
                )[1],
            ):
                out_pf = train_svm.load_or_extract_splits(
                    new_classes, new_splits, ("hog", "fusion"), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(seen_partial_fusion, [("hog",), ("hog",), ("hog",)])
            self.assertEqual(out_pf["train"]["fusion"].shape, (7, 1849))
            self.assertTrue(
                np.allclose(
                    out_pf["train"]["fusion"][0],
                    fuse_features(
                        out_new["train"]["hsv"][0],
                        out_new["train"]["lbp"][0],
                        out_pf["train"]["hog"][0],
                    ),
                )
            )
            with train_svm.np.load(cache_path, allow_pickle=False) as z:
                self.assertIn("train_fusion", z.files)
                stripped = {k: z[k].copy() for k in z.files if not k.endswith("_fusion")}
            with open(cache_path, "wb") as f:
                train_svm.np.savez(f, **stripped)

            with patch.object(
                train_svm,
                "extract_split_features",
                side_effect=AssertionError("should fuse from cached base features"),
            ):
                out_fus = train_svm.load_or_extract_splits(
                    new_classes, new_splits, ("fusion",), n_jobs=1, cache_dir=cache_dir
                )
            self.assertEqual(out_fus["train"]["fusion"].shape, (7, 1849))
            self.assertTrue(
                np.allclose(
                    out_fus["train"]["fusion"][0],
                    fuse_features(
                        out_new["train"]["hsv"][0],
                        out_new["train"]["lbp"][0],
                        out_pf["train"]["hog"][0],
                    ),
                )
            )
            with train_svm.np.load(cache_path, allow_pickle=False) as z:
                self.assertIn("train_fusion", z.files)

    def test_ablation_run_names_preserve_baseline(self):
        import numpy as np

        import train_svm

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _make_split_dataset(tmp_path / "data")
            models_dir = tmp_path / "models"
            results_dir = tmp_path / "results"

            train_svm.run_training(
                data_dir,
                features=("hsv",),
                models_dir=models_dir,
                results_dir=results_dir,
                c_values=(1.0,),
                gamma_values=("scale",),
                class_weights=(None,),
                n_jobs=1,
            )
            base_model = (models_dir / "svm_hsv.joblib").read_bytes()
            base_metrics = (results_dir / "svm_hsv_metrics.json").read_bytes()

            recs_noclahe = train_svm.run_training(
                data_dir,
                features=("hsv",),
                models_dir=models_dir,
                results_dir=results_dir,
                use_clahe=False,
                use_segment=True,
                c_values=(1.0,),
                gamma_values=("scale",),
                class_weights=(None,),
                n_jobs=1,
            )
            self.assertEqual(recs_noclahe[0]["model"], "svm_hsv_noclahe")
            self.assertTrue((models_dir / "svm_hsv_noclahe.joblib").is_file())
            self.assertTrue((results_dir / "svm_hsv_noclahe_metrics.json").is_file())
            self.assertEqual((models_dir / "svm_hsv.joblib").read_bytes(), base_model)
            self.assertEqual((results_dir / "svm_hsv_metrics.json").read_bytes(), base_metrics)

            rng = np.random.default_rng(7)
            X = rng.normal(size=(6, 4)).astype(np.float32)
            y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
            classes = ["Tomato___A", "Tomato___B"]

            rec_noseg = train_svm.tune_and_evaluate_svm(
                "hsv",
                X,
                y,
                X,
                y,
                X,
                y,
                classes,
                c_values=(1.0,),
                gamma_values=("scale",),
                class_weights=(None,),
                use_clahe=True,
                use_segment=False,
                models_dir=models_dir,
                results_dir=results_dir,
                n_jobs=1,
            )
            self.assertEqual(rec_noseg["model"], "svm_hsv_noseg")

            rec_raw = train_svm.tune_and_evaluate_svm(
                "hsv",
                X,
                y,
                X,
                y,
                X,
                y,
                classes,
                c_values=(1.0,),
                gamma_values=("scale",),
                class_weights=(None,),
                use_clahe=False,
                use_segment=False,
                models_dir=models_dir,
                results_dir=results_dir,
                n_jobs=1,
            )
            self.assertEqual(rec_raw["model"], "svm_hsv_noclahe_noseg")

    def test_parallel_tuning_matches_sequential(self):
        import json
        import joblib
        import numpy as np
        from sklearn.svm import SVC

        import train_svm

        rng = np.random.default_rng(11)
        X_tr = np.vstack([rng.normal(-1.0, 0.4, (6, 6)), rng.normal(1.0, 0.4, (6, 6))]).astype(np.float32)
        X_va = np.vstack([rng.normal(-1.0, 0.4, (4, 6)), rng.normal(1.0, 0.4, (4, 6))]).astype(np.float32)
        X_te = np.vstack([rng.normal(-1.0, 0.4, (4, 6)), rng.normal(1.0, 0.4, (4, 6))]).astype(np.float32)
        y_tr = np.array([0] * 6 + [1] * 6, dtype=np.int64)
        y_va = np.array([0] * 4 + [1] * 4, dtype=np.int64)
        y_te = np.array([0] * 4 + [1] * 4, dtype=np.int64)
        classes = ["Tomato___A", "Tomato___B"]

        eval_res = train_svm._fit_eval_svc(X_tr, y_tr, X_va, y_va, 1.0, "scale", None, 200.0)
        self.assertEqual(len(eval_res), 4)
        self.assertFalse(any(isinstance(x, SVC) for x in eval_res))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rec_seq = train_svm.tune_and_evaluate_svm(
                "hsv",
                X_tr,
                y_tr,
                X_va,
                y_va,
                X_te,
                y_te,
                classes,
                c_values=(0.5, 1.0, 10.0),
                gamma_values=("scale", 0.1),
                class_weights=(None, "balanced"),
                use_clahe=True,
                use_segment=True,
                models_dir=tmp_path / "m_seq",
                results_dir=tmp_path / "r_seq",
                n_jobs=1,
            )
            rec_par = train_svm.tune_and_evaluate_svm(
                "hsv",
                X_tr,
                y_tr,
                X_va,
                y_va,
                X_te,
                y_te,
                classes,
                c_values=(0.5, 1.0, 10.0),
                gamma_values=("scale", 0.1),
                class_weights=(None, "balanced"),
                use_clahe=True,
                use_segment=True,
                models_dir=tmp_path / "m_par",
                results_dir=tmp_path / "r_par",
                n_jobs=2,
                cache_size=400.0,
            )
            for key in ("C", "gamma", "class_weight", "val_f1_macro", "accuracy"):
                self.assertEqual(rec_seq[key], rec_par[key])

            ckpt = joblib.load(tmp_path / "m_par" / "svm_hsv.joblib")
            self.assertEqual(ckpt["model"].named_steps["svm"].cache_size, 400.0)
            self.assertEqual(len(rec_par["trials"]), 12)
            self.assertEqual(rec_seq["trials"], rec_par["trials"])
            saved_json = json.loads((tmp_path / "r_par" / "svm_hsv_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_json["trials"], rec_par["trials"])

            with patch.object(
                train_svm, "_fit_eval_svc", side_effect=AssertionError("should not double-fit")
            ):
                rec_single = train_svm.tune_and_evaluate_svm(
                    "hsv",
                    X_tr,
                    y_tr,
                    X_va,
                    y_va,
                    X_te,
                    y_te,
                    classes,
                    c_values=(1.0, 1),
                    gamma_values=("scale",),
                    class_weights=(None,),
                    use_clahe=True,
                    use_segment=True,
                    models_dir=tmp_path / "m_single",
                    results_dir=tmp_path / "r_single",
                    n_jobs=1,
                )
            self.assertEqual(len(rec_single["trials"]), 1)
            self.assertGreaterEqual(rec_single["val_f1_macro"], 0.0)

            best_p, direct_trials = train_svm.tune_svm(
                X_tr,
                y_tr,
                X_va,
                y_va,
                c_values=(1.0, 10.0),
                gamma_values=("scale",),
                class_weights=(None,),
                n_jobs=1,
            )
            self.assertEqual(set(best_p.keys()), {"C", "gamma", "class_weight"})
            self.assertEqual(len(direct_trials), 2)

    def test_validate_grid_rejects_invalid_python_args(self):
        import numpy as np

        import train_svm

        for kw in (
            dict(c_values=(True,), gamma_values=("scale",), class_weights=(None,)),
            dict(c_values=(np.bool_(True),), gamma_values=("scale",), class_weights=(None,)),
            dict(c_values=(0,), gamma_values=("scale",), class_weights=(None,)),
            dict(c_values=(np.nan,), gamma_values=("scale",), class_weights=(None,)),
            dict(c_values=(), gamma_values=("scale",), class_weights=(None,)),
            dict(c_values=(1.0,), gamma_values=("bad",), class_weights=(None,)),
            dict(c_values=(1.0,), gamma_values=(True,), class_weights=(None,)),
            dict(c_values=(1.0,), gamma_values=(-0.1,), class_weights=(None,)),
            dict(c_values=(1.0,), gamma_values=("scale",), class_weights=("bad",)),
            dict(c_values=(1.0,), gamma_values=("scale",), class_weights=("none",)),
        ):
            with self.assertRaises(ValueError):
                train_svm._validate_grid(**kw)
        self.assertEqual(
            train_svm._validate_grid(
                (10, 10.0, 1.0, 1), ("scale", 0.1, 0.1, "scale"), (None, "balanced", None)
            ),
            ([10.0, 1.0], ["scale", 0.1], [None, "balanced"]),
        )

    def test_cli_arg_parsers(self):
        import train_svm

        self.assertEqual(train_svm._parse_gamma("scale"), "scale")
        self.assertEqual(train_svm._parse_gamma("auto"), "auto")
        self.assertAlmostEqual(train_svm._parse_gamma("0.1"), 0.1)
        for bad in ("0", "-0.5", "nan", "bad"):
            with self.assertRaises(argparse.ArgumentTypeError):
                train_svm._parse_gamma(bad)

        self.assertAlmostEqual(train_svm._positive_float("1.5"), 1.5)
        for bad in ("0", "-1", "inf", "abc"):
            with self.assertRaises(argparse.ArgumentTypeError):
                train_svm._positive_float(bad)

        self.assertIsNone(train_svm._parse_class_weight("none"))
        self.assertEqual(train_svm._parse_class_weight("balanced"), "balanced")
        with self.assertRaises(argparse.ArgumentTypeError):
            train_svm._parse_class_weight("other")


class TestExpSVMNotebook(unittest.TestCase):
    def test_exp_svm_notebook_valid_json_and_syntax(self):
        import json
        import re

        nb_path = ROOT / "notebooks" / "exp_svm.ipynb"
        raw = nb_path.read_text(encoding="utf-8")
        for pat in (
            r"ghp_[A-Za-z0-9_]{6,}",
            r"github_pat_[A-Za-z0-9_]{6,}",
            r"gho_[A-Za-z0-9_]{6,}",
            r"ghu_[A-Za-z0-9_]{6,}",
        ):
            self.assertIsNone(re.search(pat, raw))

        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        ids = [c.get("id") for c in nb["cells"]]
        self.assertTrue(all(isinstance(cid, str) and cid for cid in ids))
        self.assertEqual(len(ids), len(set(ids)))

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for i, cell in enumerate(code_cells):
            for out in cell.get("outputs", []):
                self.assertNotEqual(out.get("output_type"), "error")
            lines = "".join(cell["source"]).splitlines()
            clean_lines = []
            skip_cont = False
            for line in lines:
                stripped = line.lstrip()
                indent = line[: len(line) - len(stripped)]
                if skip_cont:
                    skip_cont = line.rstrip().endswith("\\")
                    continue
                if stripped.startswith(("%", "!")):
                    skip_cont = line.rstrip().endswith("\\")
                    clean_lines.append(f"{indent}pass")
                    continue
                clean_lines.append(line)
            compile("\n".join(clean_lines), f"{nb_path.name}#cell{i}", "exec")

        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        self.assertIn('W2_RESULTS_PATH = f"{PROJECT_PATH}/results"', all_code)
        self.assertIn('RESULTS_PATH = f"{PROJECT_PATH}/results/results_exp_svm"', all_code)
        self.assertIn('Path(W2_RESULTS_PATH) / f"svm_{feat}_metrics.json"', all_code)
        self.assertNotIn("svm-cell-04", ids)
        self.assertNotIn("svm-cell-05", ids)
        self.assertNotIn('os.listdir("/kaggle/input")', all_code)
        self.assertNotIn("%cd /kaggle/working/", all_code)
        for dead in ("shutil", "EXP_FIG_PATH", "BRANCH", "short_names", "metrics_fus"):
            self.assertNotIn(dead, all_code)


if __name__ == "__main__":
    unittest.main()
