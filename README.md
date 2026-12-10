# Phân loại bệnh lá cây cà chua — Feature Engineering (CS231)

Đồ án môn **CS231 - Nhập môn Thị giác máy tính** (UIT - ĐHQG-HCM): tập trung vào **xử lý và trích xuất đặc trưng ảnh** cho bài toán phân loại 10 lớp lá cà chua trên tập **PlantVillage** (9 lớp bệnh + 1 lớp khỏe mạnh), thực hiện trong **4 tuần**.

Nhóm gồm **3 thành viên**, tách biệt hẳn file và nhánh Git: mỗi người phụ trách **1 phần trích xuất đặc trưng + 1 mô hình phân loại** (`KNN`, `SVM`, `Random Forest`), và **mỗi mô hình được huấn luyện trên cả 3 đặc trưng (`HSV`, `LBP`, `HOG`) + `Fusion`**.

---

## 1. Khung dùng chung & Quy ước ghép code

- **Dữ liệu:** dùng chung bộ đã chia cố định `train / val / test` (`70/15/15`, `seed=42`) bằng `split_data.py`.
- **Interface đặc trưng (`features/`):**
  - Định dạng ảnh dùng chung: `rgb` là `np.float32` shape `(128, 128, 3)` trong miền **`[0.0, 1.0]`**, `mask` là `bool` shape `(128, 128)` (`True` = vùng lá, `False` = nền).
  - Tiền xử lý (`features/preprocess.py`): `preprocess_image(path, use_clahe=True, use_segment=True) -> tuple[np.ndarray, np.ndarray]` trả về `(rgb, mask)`.
  - Trích xuất (`features/{hsv,lbp,hog}.py`): `extract_hsv(rgb, mask)`, `extract_lbp(rgb, mask)`, `extract_hog(rgb, mask)` đều trả về vector 1D `float32` không có `NaN/Inf`.
  - Ghép đặc trưng (`features/fusion.py`): `fuse_features(hsv, lbp, hog) -> np.ndarray` ghép đúng thứ tự `[HSV | LBP | HOG]` kèm Block-wise L2 Normalization.
  - Bộ đọc dữ liệu (`features/loader.py`): `load_split_paths(data_dir)` và `extract_split_features(paths, feature_names=..., use_clahe=True, use_segment=True)`.
- **Chuẩn đầu ra (`evaluate.py`):** mọi script huấn luyện gọi `evaluate.save_eval_outputs(...)` với tên chạy dạng `{model}_{feature}` (ví dụ `knn_hsv`, `svm_fusion`, `rf_hog`) kèm metadata (`classifier`, `feature`, `n_features`, `segment`, `clahe`, `pca`, `train_seconds`, `infer_ms_per_image`) để tổng hợp chung vào `results/`.

---

## 2. Phân công task chi tiết cho 3 thành viên

| Thành viên | Nhánh Git | Phần đặc trưng (`features/`) | Mô hình (`train_*.py` & notebook) | Thí nghiệm & phân tích riêng (báo cáo/slide) |
|---|---|---|---|---|
| **TV1** | `feat/tv1-hsv-knn` | `features/preprocess.py` (resize `128×128`, **CLAHE** kênh `L*`, tách nền **Leaf Mask**)<br>`features/hsv.py` (`extract_hsv`: masked histogram + color moments) | `train_knn.py`<br>`notebooks/exp_knn.ipynb`<br>Train **KNN** trên `hsv`, `lbp`, `hog`, `fusion` | • Tune `k ∈ {3, 5, 7, 9}`, `weights`, khoảng cách (`euclidean` / `manhattan` / `cosine`)<br>• So sánh **không PCA vs có PCA** (`0.90 / 0.95 / 0.99`) về F1-macro và tốc độ infer (`ms/ảnh`)<br>• Phân tích 3 cặp bệnh KNN hay nhầm nhất |
| **TV2** | `feat/tv2-lbp-svm` | `features/lbp.py` (`extract_lbp`: Uniform LBP đa tỉ lệ trên vùng lá)<br>`features/fusion.py` (ghép `HSV + LBP + HOG` kèm **Block-wise L2 Normalization**) | `train_svm.py`<br>`notebooks/exp_svm.ipynb`<br>Train **SVM (RBF)** trên `hsv`, `lbp`, `hog`, `fusion` | • Tune `(C, gamma)` và kiểm chứng `class_weight="balanced"`<br>• Chạy **Ablation tiền xử lý** trên `fusion`: `Raw` → `Chỉ CLAHE` → `Chỉ Tách nền` → `Cả hai`, kèm ảnh minh họa trước/sau<br>• Phân tích lỗi sai của SVM |
| **TV3** | `feat/tv3-hog-rf` | `features/hog.py` (`extract_hog`: HOG trên ảnh xám đã che nền)<br>`features/loader.py` (đọc `train/val/test`, trích xuất song song 4 bộ đặc trưng) | `train_rf.py`<br>`notebooks/exp_rf.ipynb`<br>Train **Random Forest** trên `hsv`, `lbp`, `hog`, `fusion` | • Tune `n_estimators`, `max_depth`, `min_samples_leaf`<br>• Tổng hợp **`feature_importances_`** trên `fusion` để vẽ biểu đồ **% đóng góp của HSV vs LBP vs HOG**<br>• Gom `results/*_metrics.json` của cả nhóm, chạy `evaluate.py` xuất bảng/biểu đồ tổng hợp |

---

## 3. Kế hoạch phối hợp 4 tuần

| Tuần | Mục tiêu chính | Đầu ra (Deliverables) | Phụ trách |
|---|---|---|---|
| **Tuần 1** | Chốt dataset `70/15/15`; mỗi người code xong module `features/*` theo quy ước chung và tạo PR merge vào `main` | `split_summary.csv`, `features/{preprocess,hsv,lbp,hog,fusion,loader}.py` | Cả nhóm |
| **Tuần 2** | Kéo `main` về; mỗi người code `train_knn.py` / `train_svm.py` / `train_rf.py`, chạy bản đầu trên cả 4 bộ (`hsv`, `lbp`, `hog`, `fusion`) | Checkpoint `.joblib` và `results/*_metrics.json` ban đầu | TV1 / TV2 / TV3 |
| **Tuần 3** | Chạy thí nghiệm riêng (PCA / Ablation tiền xử lý / Feature Importance) và tinh chỉnh siêu tham số trên `val` | `notebooks/exp_*.ipynb`, `*_report.txt`, `*_cm.png` đầy đủ | TV1 / TV2 / TV3 |
| **Tuần 4** | Gom toàn bộ `results/`, chạy `evaluate.py` tổng hợp ma trận **3 mô hình × 4 bộ đặc trưng**, phân tích lỗi sai & hoàn thiện báo cáo/slide | `comparison.csv`, `comparison.png`, Báo cáo & Slide | Cả nhóm |

---

## 4. Cấu trúc thư mục

```text
tomato-leaf-disease-classification/
├── split_data.py              # [Có sẵn] Lọc 10 lớp Tomato và chia train/val/test (70/15/15)
├── evaluate.py                # [Có sẵn] Tính metric, vẽ confusion matrix và tổng hợp bảng/biểu đồ so sánh
├── app.py                     # Demo Streamlit so sánh SVM / RF / KNN và trực quan hóa tiền xử lý
├── demo_samples/              # Ảnh lá mẫu từ tập test để chạy demo nhanh
├── requirements.txt           # [Có sẵn] Danh sách thư viện (thuần CPU, không cần TensorFlow)
├── notebooks/
│   ├── split_data.ipynb       # [Có sẵn] Notebook chia dữ liệu & đóng gói Kaggle Dataset
│   └── exp_{knn,svm,rf}.ipynb # [TV1 / TV2 / TV3] Notebook thực nghiệm & trực quan hóa riêng
├── features/                  # [Tuần 1] TV1: preprocess, hsv | TV2: lbp, fusion | TV3: hog, loader
├── train_{knn,svm,rf}.py      # [Tuần 2] TV1: train_knn.py | TV2: train_svm.py | TV3: train_rf.py
├── tests/
│   └── test_pipeline.py       # [Có sẵn] Kiểm tra cú pháp, chia dữ liệu và hàm tổng hợp kết quả
└── README.md
```

---

## 5. Cài đặt & Chạy khung có sẵn

```bash
# 1. Clone repo và cài thư viện
git clone https://github.com/pthuha/tomato-leaf-disease-classification.git
cd tomato-leaf-disease-classification
pip install -r requirements.txt

# 2. (Tùy chọn) Chia lại dữ liệu từ PlantVillage gốc nếu không dùng bộ đã chia sẵn ở Mục 6
# python split_data.py --source /kaggle/input/plantvillage-dataset/color --output /kaggle/working/tomato_split

# 3. Kiểm tra tự động khung repo
python -m unittest discover -s tests -v

# 4. Sau khi 3 thành viên đẩy đủ results/*_metrics.json, tổng hợp bảng & biểu đồ so sánh
python evaluate.py --results-dir results

# 5. Chạy demo Streamlit (chọn ảnh mẫu trong demo_samples/ hoặc tải ảnh mới, so sánh SVM/RF/KNN)
# Lưu ý: tạo trước ít nhất 1 checkpoint .joblib trong models/, ví dụ SVM + Fusion tốt nhất:
# python train_svm.py --data-dir <tomato_split> --features fusion --c-values 5.0 --gamma-values 1.0 --class-weights balanced
streamlit run app.py
```

---

## 6. Dataset & Data Leakage

👉 Download Tomato Split Dataset trên Kaggle: https://www.kaggle.com/datasets/thuhahaha/tomato-dataset/data

Dataset được chia từ bản gốc `abdallahalidev/plantvillage-dataset` (`color/`) với `seed=42` (`70/15/15`).
- **Cảnh báo rò rỉ dữ liệu (Data Leakage):** Không tự chia ngẫu nhiên từ `vipoooool/new-plant-diseases-dataset` (`Augmented`) vì các biến thể xoay/lật của cùng 1 lá sẽ rơi vào cả `train` và `test`, làm độ chính xác test bị ảo.

*Các thành viên chạy git pull origin main trước khi tách nhánh feat/tv.*
