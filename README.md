# Phân loại bệnh lá cây cà chua (CS231 - Nhập môn Thị giác máy tính)

Đồ án môn **CS231 - Nhập môn Thị giác máy tính** (UIT - ĐHQG-HCM): xây dựng và so sánh **3 phương pháp** phân loại 10 lớp lá cà chua trên tập **PlantVillage** (9 lớp bệnh + 1 lớp khỏe mạnh), thực hiện trong **4 tuần**.

---

## 1. Ba mô hình so sánh

| STT | Mô hình | Loại | Đầu vào & Đặc trưng | Script | Phụ trách |
|---|---|---|---|---|---|
| 1 | **HSV + HOG + KNN** | Học máy truyền thống | Ảnh `128x128`: HSV 3D histogram (512d) + HOG (1764d) + `StandardScaler` + KNN | `train_classical.py` | TV1 |
| 2 | **Custom CNN** | Deep Learning (từ đầu) | Ảnh `128x128` chuẩn hóa `[0, 1]`, 3 block Conv-BN-ReLU-Pool + GAP | `train_cnn.py --model custom_cnn` | TV2 |
| 3 | **VGG16 Transfer Learning** | Deep Learning (Pretrained) | Ảnh `224x224` (`vgg16.preprocess_input`), đóng băng backbone → fine-tune `block5` | `train_cnn.py --model vgg16` | TV3 |

---

## 2. Cấu trúc thư mục

```text
tomato-leaf-disease-classification/
├── split_data.py          # Lọc 10 lớp Tomato và chia train/val/test (70/15/15)
├── train_classical.py     # Huấn luyện & đánh giá HSV+HOG+KNN (tìm k tốt nhất trên val)
├── train_cnn.py           # Huấn luyện & đánh giá Custom CNN / VGG16 Transfer Learning
├── evaluate.py            # Tính metric, vẽ confusion matrix/history, tổng hợp bảng so sánh
├── requirements.txt       # Danh sách thư viện cần thiết
├── tests/
│   └── test_pipeline.py   # Tự kiểm tra cú pháp, chia dữ liệu, bảng so sánh (+ smoke test ML)
└── README.md
```

---

## 3. Kế hoạch thực hiện 4 tuần (nhóm 3 thành viên)

| Tuần | Mục tiêu chính | Đầu ra (Deliverables) | Phụ trách |
|---|---|---|---|
| **Tuần 1** | Chốt dataset PlantVillage (10 lớp Tomato), chia `70/15/15`, thống kê phân bố lớp | `split_summary.csv`, biểu đồ phân bố dữ liệu | Cả nhóm |
| **Tuần 2** | Huấn luyện bản đầu 3 model song song (`TV1`: HSV+HOG+KNN, `TV2`: Custom CNN, `TV3`: VGG16) | Log train & checkpoint ban đầu của cả 3 model | TV1 / TV2 / TV3 |
| **Tuần 3** | Tinh chỉnh tham số (`k`, hyperparameter, fine-tune `block5`) và xuất kết quả từng model | `*_metrics.json`, `*_report.txt`, `*_cm.png`, `*_history.png` trong `results/` | TV1 / TV2 / TV3 |
| **Tuần 4** | Tổng hợp so sánh (`evaluate.py`), phân tích lỗi sai, hoàn thiện báo cáo & slide | `comparison.csv`, `comparison.png`, Báo cáo & Slide | Cả nhóm |

---

## 4. Hướng dẫn chạy trên Kaggle / Colab

> Môi trường khuyến nghị: **Kaggle Notebook (GPU T4)** hoặc **Google Colab (GPU T4)**.

```bash
# 1. Clone repo và cài thư viện (nếu thiếu)
git clone <url-repo-cua-nhom>
cd tomato-leaf-disease-classification
pip install -r requirements.txt

# 2. (Tùy chọn) Nếu tự chia lại từ bộ gốc thay vì dùng dataset đã chia sẵn ở Mục 5:
# python split_data.py --source /kaggle/input/plantvillage-dataset/color --output /kaggle/working/tomato_split

# 3. Huấn luyện Model 1: HSV + HOG + KNN (trỏ --data-dir tới dataset chung trên Kaggle)
python train_classical.py --data-dir /kaggle/input/tomato-dataset

# 4. Huấn luyện Model 2: Custom CNN
python train_cnn.py --model custom_cnn --data-dir /kaggle/input/tomato-dataset --epochs 20

# 5. Huấn luyện Model 3: VGG16 Transfer Learning (Stage 1 + Fine-tune block5)
python train_cnn.py --model vgg16 --data-dir /kaggle/input/tomato-dataset --epochs 10 --finetune-epochs 10

# 6. Tổng hợp bảng & biểu đồ so sánh 3 mô hình trong thư mục results/
python evaluate.py --results-dir results
```

Kết quả được lưu trong `results/`: `*_metrics.json`, `*_report.txt`, `*_cm.png`, `*_history.png`, `comparison.csv`, `comparison.png`.

---

## 5. Dataset & Data Leakage

Dataset được sử dụng trong project được lưu trữ trên Kaggle:

👉 Download Tomato Split Dataset trên Kaggle: https://www.kaggle.com/datasets/thuhahaha/tomato-dataset/data

Dataset được chia từ bản gốc `abdallahalidev/plantvillage-dataset` (`color/`) thành 3 tập với `seed=42`:

- Train: 70%
- Validation: 15%
- Test: 15%

- **Cảnh báo rò rỉ dữ liệu (Data Leakage):** Không tự chia ngẫu nhiên từ `vipoooool/new-plant-diseases-dataset` (`New Plant Diseases Dataset(Augmented)/train`) vì các biến thể xoay/lật của cùng một lá sẽ rơi vào cả `train` và `test`, làm độ chính xác test bị ảo.
