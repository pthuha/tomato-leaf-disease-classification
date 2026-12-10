"""Demo Streamlit phân loại bệnh lá cà chua — CS231 (SVM / Random Forest / KNN)."""

import csv
import io
import time
from collections.abc import Iterable
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError

from features.fusion import fuse_features
from features.hog import extract_hog
from features.hsv import extract_hsv
from features.lbp import extract_lbp
from features.loader import IMAGE_EXTS, VALID_FEATURES
from features.preprocess import preprocess_image

try:
    import streamlit as st
except ImportError:
    st = None

# Thứ tự khớp đúng tên thư mục PlantVillage đã sắp xếp của features/loader.py.
DISEASE_VI: dict[str, str] = {
    "Tomato___Bacterial_spot": "Đốm vi khuẩn (Bacterial Spot)",
    "Tomato___Early_blight": "Đốm vòng / Cháy lá sớm (Early Blight)",
    "Tomato___Late_blight": "Mốc sương / Cháy lá muộn (Late Blight)",
    "Tomato___Leaf_Mold": "Mốc lá (Leaf Mold)",
    "Tomato___Septoria_leaf_spot": "Đốm lá Septoria (Septoria Leaf Spot)",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Nhện đỏ hai chấm (Spider Mites)",
    "Tomato___Target_Spot": "Đốm mắt cua / Đốm đích (Target Spot)",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Xoăn vàng lá (Yellow Leaf Curl Virus)",
    "Tomato___Tomato_mosaic_virus": "Khảm lá cà chua (Tomato Mosaic Virus)",
    "Tomato___healthy": "Lá khỏe mạnh (Healthy)",
}
DEFAULT_CLASSES = list(DISEASE_VI)
DIM_TO_FEATURE = {57: "hsv", 28: "lbp", 1764: "hog", 1849: "fusion"}
CLASSIFIER_LABELS = {"svm": "SVM", "rf": "Random Forest", "knn": "KNN"}


def format_label(class_name: str) -> str:
    """Ánh xạ tên lớp PlantVillage sang tên bệnh tiếng Việt."""
    return DISEASE_VI.get(class_name, class_name)


def discover_models(models_dir: Path) -> list[Path]:
    """Liệt kê tất cả checkpoint .joblib trong thư mục models."""
    if not models_dir.is_dir():
        return []
    return sorted(models_dir.glob("*.joblib"))


def discover_samples(samples_dir: Path) -> list[Path]:
    """Liệt kê các ảnh mẫu trong thư mục demo_samples."""
    if not samples_dir.is_dir():
        return []
    return sorted(
        p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def _infer_feature(stem: str, model: object) -> str:
    tokens = stem.lower().split("_")
    for feat in VALID_FEATURES:
        if feat in tokens:
            return feat
    n_in = getattr(model, "n_features_in_", None)
    if n_in in DIM_TO_FEATURE:
        return DIM_TO_FEATURE[int(n_in)]
    raise ValueError(
        f"Không xác định được bộ đặc trưng của '{stem}.joblib' "
        f"(cần có tên thuộc {VALID_FEATURES} hoặc n_features_in_ thuộc {tuple(DIM_TO_FEATURE)})."
    )


def load_checkpoint(path: Path) -> dict:
    """Đọc chuẩn hóa 3 định dạng checkpoint của repo: train_svm, train_rf, train_knn."""
    raw = joblib.load(path)
    if isinstance(raw, dict):
        model = raw.get("model")
        classes = list(raw.get("classes") or raw.get("class_names") or DEFAULT_CLASSES)
        feature = raw.get("feature")
        use_clahe = bool(raw["use_clahe"]) if "use_clahe" in raw else ("_noclahe" not in path.stem.lower())
        use_segment = bool(raw["use_segment"]) if "use_segment" in raw else ("_noseg" not in path.stem.lower())
    else:
        # train_knn.py lưu trực tiếp sklearn Pipeline không bọc dict.
        model = raw
        classes = list(DEFAULT_CLASSES)
        feature = None
        use_clahe = "_noclahe" not in path.stem.lower()
        use_segment = "_noseg" not in path.stem.lower()

    if model is None or not hasattr(model, "predict"):
        raise ValueError(f"File '{path.name}' không chứa mô hình phân loại hợp lệ.")

    if not feature:
        feature = _infer_feature(path.stem, model)
    if feature not in VALID_FEATURES:
        raise ValueError(f"Đặc trưng '{feature}' không hợp lệ trong '{path.name}'.")

    prefix = path.stem.lower().split("_", 1)[0]
    return {
        "name": path.stem,
        "path": path,
        "model": model,
        "classes": classes,
        "feature": feature,
        "classifier": CLASSIFIER_LABELS.get(prefix, type(model).__name__),
        "use_clahe": use_clahe,
        "use_segment": use_segment,
    }


def _load_checkpoint_cached(path_str: str, mtime_ns: int) -> dict:
    del mtime_ns  # Chỉ dùng làm cache key để tự reload khi ghi đè file .joblib.
    return load_checkpoint(Path(path_str))


if st is not None:
    _load_checkpoint_cached = st.cache_resource(_load_checkpoint_cached)


def extract_features_map(
    rgb: np.ndarray, mask: np.ndarray, needed: Iterable[str]
) -> dict[str, np.ndarray]:
    """Trích xuất mỗi đặc trưng gốc tối đa 1 lần cho toàn bộ model đang chọn."""
    req = set(needed)
    need_fusion = "fusion" in req
    vecs: dict[str, np.ndarray] = {}
    if need_fusion or "hsv" in req:
        vecs["hsv"] = extract_hsv(rgb, mask)
    if need_fusion or "lbp" in req:
        vecs["lbp"] = extract_lbp(rgb, mask)
    if need_fusion or "hog" in req:
        vecs["hog"] = extract_hog(rgb, mask)
    if need_fusion:
        vecs["fusion"] = fuse_features(vecs["hsv"], vecs["lbp"], vecs["hog"])
    return {name: vecs[name].reshape(1, -1) for name in req}


def _resolve_class_name(raw_label: object, classes: list[str]) -> str:
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if 0 <= idx < len(classes):
            return classes[idx]
    return str(raw_label)


def predict_topk(
    model: object, classes: list[str], X: np.ndarray, k: int = 3
) -> tuple[str, list[tuple[str, float]], str]:
    """Dự đoán nhãn chính và Top-k điểm tin cậy cho SVM, RF hoặc KNN."""
    pred_raw = model.predict(X)[0]
    pred_label = _resolve_class_name(pred_raw, classes)

    model_classes = getattr(model, "classes_", None)
    if hasattr(model, "predict_proba"):
        scores = np.asarray(model.predict_proba(X)[0], dtype=np.float64)
        score_kind = "Xác suất"
    elif hasattr(model, "decision_function"):
        # shortcut: SVC mặc định không bật probability=True nên dùng softmax trên OvR margins; bật probability=True khi train nếu cần xác suất hiệu chuẩn.
        raw = np.asarray(model.decision_function(X), dtype=np.float64).ravel()
        if raw.size == 1:
            raw = np.array([-raw[0], raw[0]], dtype=np.float64)
        exp_s = np.exp(raw - np.max(raw))
        scores = exp_s / exp_s.sum()
        score_kind = "Điểm softmax (SVM)"
    else:
        scores = np.ones(1, dtype=np.float64)
        model_classes = [pred_raw]
        score_kind = "Nhãn dự đoán"

    if model_classes is not None and len(model_classes) == len(scores):
        labels = [_resolve_class_name(c, classes) for c in model_classes]
    else:
        labels = [_resolve_class_name(i, classes) for i in range(len(scores))]

    order = np.argsort(scores)[::-1][:k]
    top_items = [(labels[int(i)], float(scores[int(i)])) for i in order]
    return pred_label, top_items, score_kind


def _default_model_selection(paths: list[Path]) -> list[str]:
    names = [p.stem for p in paths]
    preferred = [n for n in ("svm_fusion", "rf_fusion", "knn_fusion") if n in names]
    return preferred if preferred else names[:1]


def _render_demo_tab(
    selected_paths: list[Path],
    sample_paths: list[Path],
    use_clahe: bool,
    use_segment: bool,
) -> None:
    if not selected_paths:
        st.info(
            "Chưa có model `.joblib` nào được chọn. Hãy đặt file checkpoint vào thư mục `models/` "
            "(hoặc chạy nhanh 1 trong các lệnh bên dưới) rồi tải lại trang — bạn vẫn có thể chọn ảnh để xem bước tiền xử lý."
        )
        with st.expander("Lệnh tạo nhanh model SVM / RF / KNN (fusion)"):
            st.code(
                "python train_svm.py --data-dir <tomato_split> --features fusion --c-values 5.0 --gamma-values 1.0 --class-weights balanced\n"
                "python train_rf.py  --data-dir <tomato_split> --features fusion --n-estimators 400 --max-depth 20 --min-samples-leaf 4 --max-features 0.2 --class-weight balanced\n"
                "python train_knn.py --data-dir <tomato_split> --features fusion",
                language="bash",
            )

    raw_bytes: bytes | None = None
    ground_truth: str | None = None
    source_mode = (
        st.radio("Nguồn ảnh", ["Ảnh mẫu có sẵn (tập test)", "Tải ảnh lên"], horizontal=True)
        if sample_paths
        else "Tải ảnh lên"
    )
    if source_mode == "Ảnh mẫu có sẵn (tập test)":
        chosen_sample = st.selectbox(
            "Chọn ảnh lá cà chua mẫu",
            options=sample_paths,
            format_func=lambda p: (
                f"{format_label(p.stem)} — {p.name}" if p.stem in DISEASE_VI else p.name
            ),
        )
        raw_bytes = chosen_sample.read_bytes()
        if chosen_sample.stem in DISEASE_VI:
            ground_truth = chosen_sample.stem
    else:
        uploaded = st.file_uploader(
            "Chọn ảnh lá cà chua (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"]
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()

    if raw_bytes is None:
        return

    try:
        orig_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        t_pre = time.perf_counter()
        rgb, mask = preprocess_image(
            io.BytesIO(raw_bytes), use_clahe=use_clahe, use_segment=use_segment
        )
        pre_ms = (time.perf_counter() - t_pre) * 1000.0
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        st.error(f"Không đọc được ảnh đầu vào: {exc}")
        return

    if ground_truth is not None:
        st.caption(f"Nhãn thực tế của ảnh mẫu: **{format_label(ground_truth)}** (`{ground_truth}`)")

    st.subheader("1. Pipeline tiền xử lý ảnh")
    c1, c2, c3 = st.columns(3)
    c1.image(orig_img, caption="Ảnh gốc", width="stretch")
    c2.image(
        rgb,
        caption="Resize 128×128 + CLAHE" if use_clahe else "Resize 128×128 (tắt CLAHE)",
        width="stretch",
    )
    masked_vis = np.where(mask[..., None], rgb, 0.0)
    leaf_pct = float(mask.mean()) * 100.0
    c3.image(
        masked_vis,
        caption=f"Leaf Mask tách nền ({leaf_pct:.1f}% lá)" if use_segment else "Không tách nền (100%)",
        width="stretch",
    )
    st.caption(f"Thời gian tiền xử lý: `{pre_ms:.1f} ms`")

    if not selected_paths:
        return

    bundles: list[dict] = []
    for path in selected_paths:
        try:
            bundles.append(_load_checkpoint_cached(str(path), path.stat().st_mtime_ns))
        except Exception as exc:
            st.error(f"Lỗi đọc model `{path.name}`: {exc}")
    if not bundles:
        return

    mismatched = [
        b["name"]
        for b in bundles
        if b["use_clahe"] != use_clahe or b["use_segment"] != use_segment
    ]
    if mismatched:
        st.warning(
            f"Cấu hình CLAHE/Leaf Mask đang khác lúc huấn luyện của: `{', '.join(mismatched)}` "
            "(hữu ích để minh họa Ablation, nhưng độ chính xác có thể giảm)."
        )

    t_feat = time.perf_counter()
    feat_map = extract_features_map(rgb, mask, {b["feature"] for b in bundles})
    feat_ms = (time.perf_counter() - t_feat) * 1000.0

    st.subheader("2. Kết quả phân loại")
    results: list[dict] = []
    for bundle in bundles:
        X = feat_map[bundle["feature"]]
        try:
            t_inf = time.perf_counter()
            pred_label, top3, score_kind = predict_topk(bundle["model"], bundle["classes"], X, k=3)
            infer_ms = (time.perf_counter() - t_inf) * 1000.0
        except Exception as exc:
            st.error(f"Lỗi dự đoán với `{bundle['name']}`: {exc}")
            continue

        top1_score = next((s for lbl, s in top3 if lbl == pred_label), top3[0][1])
        results.append(
            {
                "bundle": bundle,
                "pred_label": pred_label,
                "pred_vi": format_label(pred_label),
                "top1_score": top1_score,
                "top3": top3,
                "score_kind": score_kind,
                "infer_ms": infer_ms,
            }
        )

    if not results:
        return

    if len(results) == 1:
        r = results[0]
        st.success(
            f"**{r['pred_vi']}** (`{r['pred_label']}`) — "
            f"{r['bundle']['classifier']} ({r['bundle']['feature'].upper()}) | "
            f"Trích đặc trưng: `{feat_ms:.1f} ms` · Suy luận: `{r['infer_ms']:.2f} ms`"
        )
    else:
        summary_rows = [
            {
                "Model": r["bundle"]["name"],
                "Thuật toán": r["bundle"]["classifier"],
                "Đặc trưng": r["bundle"]["feature"].upper(),
                "Dự đoán (Tiếng Việt)": r["pred_vi"],
                "Nhãn gốc": r["pred_label"],
                "Độ tin cậy": f"{r['top1_score'] * 100:.1f}%",
                "Infer (ms)": round(r["infer_ms"], 2),
            }
            for r in results
        ]
        st.dataframe(summary_rows, width="stretch", hide_index=True)
        st.caption(f"Thời gian trích đặc trưng dùng chung: `{feat_ms:.1f} ms`")

    # Chi tiết Top-3 cho từng model (tối đa 3 cột/hàng).
    for row_start in range(0, len(results), 3):
        chunk = results[row_start : row_start + 3]
        cols = st.columns(len(chunk))
        for col, r in zip(cols, chunk):
            with col:
                b = r["bundle"]
                st.markdown(f"**{b['name']}** — {b['classifier']} (`{b['feature'].upper()}`)")
                st.caption(f"{r['score_kind']} · Infer `{r['infer_ms']:.2f} ms`")
                for cls_name, score in r["top3"]:
                    st.write(f"**{format_label(cls_name)}** — `{score * 100:.1f}%`")
                    st.progress(min(max(score, 0.0), 1.0))


def _render_results_tab(results_dir: Path) -> None:
    csv_path = results_dir / "comparison.csv"
    if csv_path.is_file():
        st.subheader("Bảng tổng hợp 3 mô hình × 4 bộ đặc trưng")
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            st.dataframe(list(csv.DictReader(f)), width="stretch", hide_index=True)

    comp_png = results_dir / "comparison.png"
    if comp_png.is_file():
        st.image(str(comp_png), caption="So sánh F1-macro / Accuracy giữa các mô hình", width="stretch")

    cm_files = sorted(results_dir.glob("*_cm.png")) if results_dir.is_dir() else []
    if cm_files:
        st.subheader("Confusion Matrix")
        chosen_cm = st.selectbox("Chọn mô hình", [p.name for p in cm_files])
        st.image(str(results_dir / chosen_cm), caption=chosen_cm, width="stretch")
    elif not csv_path.is_file() and not comp_png.is_file():
        st.info(f"Chưa tìm thấy kết quả tổng hợp trong `{results_dir}`.")


def main() -> None:
    if st is None:
        raise SystemExit("Thiếu thư viện streamlit. Cài bằng `pip install streamlit` rồi chạy `streamlit run app.py`.")

    st.set_page_config(page_title="Phân loại bệnh lá cà chua — CS231", layout="wide")
    st.title("Phân loại bệnh lá cà chua — Feature Engineering (CS231)")

    models_dir = Path(st.sidebar.text_input("Thư mục model (.joblib)", value="models"))
    model_paths = discover_models(models_dir)
    path_by_name = {p.stem: p for p in model_paths}

    selected_names = st.sidebar.multiselect(
        "Chọn model (SVM / RF / KNN)",
        options=list(path_by_name),
        default=_default_model_selection(model_paths),
        help="Chọn 1 hoặc nhiều checkpoint .joblib để dự đoán và so sánh trực tiếp.",
    )
    selected_paths = [path_by_name[n] for n in selected_names]

    st.sidebar.divider()
    use_clahe = st.sidebar.checkbox("Bật CLAHE (cân bằng sáng)", value=True)
    use_segment = st.sidebar.checkbox("Bật Leaf Mask (tách nền)", value=True)

    sample_paths = discover_samples(Path("demo_samples"))
    tab_demo, tab_results = st.tabs(["Demo dự đoán", "Kết quả thực nghiệm"])
    with tab_demo:
        _render_demo_tab(
            selected_paths, sample_paths, use_clahe=use_clahe, use_segment=use_segment
        )
    with tab_results:
        _render_results_tab(Path("results"))


if __name__ == "__main__":
    main()
