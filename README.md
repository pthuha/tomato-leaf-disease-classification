# Phân loại bệnh lá cây cà chua (CS231 - Nhập môn Thị giác máy tính)

Đồ án môn **CS231 - Nhập môn Thị giác máy tính** (UIT - ĐHQG-HCM): xây dựng và so sánh **3 phương pháp** phân loại 10 lớp lá cà chua trên tập **PlantVillage** (9 lớp bệnh + 1 lớp khỏe mạnh), thực hiện trong **4 tuần**.

---

## 1. Ba mô hình so sánh

| STT | Mô hình | Loại | Đầu vào & Đặc trưng | Script |
|---|---|---|---|---|
| 1 | **HSV + HOG + KNN** | Học máy truyền thống | Ảnh `128x128`: HSV 3D histogram (512d) + HOG (1764d) + `StandardScaler` + KNN | `train_classical.py` |
| 2 | **Custom CNN** | Deep Learning (từ đầu) | Ảnh `128x128` chuẩn hóa `[0, 1]`, 3 block Conv-BN-ReLU-Pool + GAP | `train_cnn.py --model custom_cnn` |
| 3 | **VGG16 Transfer Learning** | Deep Learning (Pretrained) | Ảnh `224x224` (`vgg16.preprocess_input`), đóng băng backbone → fine-tune `block5` | `train_cnn.py --model vgg16` |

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

## 3. Kế hoạch thực hiện 4 tuần (gợi ý nhóm 3 thành viên)

| Tuần | Mục tiêu chính | Đầu ra (Deliverables) | Phân công gợi ý |
|---|---|---|---|
| **Tuần 1** | Chốt dataset PlantVillage (10 lớp Tomato), chia `70/15/15`, thống kê phân bố lớp | `split_summary.csv`, biểu đồ phân bố dữ liệu | TV1 |
| **Tuần 2** | Cài đặt & chạy Model 1 (**HSV+HOG + KNN**), tinh chỉnh `k` trên tập `val` | `hsv_hog_knn_metrics.json`, `hsv_hog_knn_cm.png` | TV1 |
| **Tuần 3** | Huấn luyện Model 2 (**Custom CNN**) và Model 3 (**VGG16 Transfer Learning**) trên Kaggle/Colab GPU | `custom_cnn_*`, `vgg16_*` (`metrics.json`, `cm.png`, `history.png`) | TV2 |
| **Tuần 4** | Tổng hợp bảng so sánh 3 mô hình (`comparison.csv`), phân tích lỗi sai & viết báo cáo / làm slide | `comparison.csv`, `comparison.png`, Báo cáo & Slide | TV3 + cả nhóm |

---

## 4. Hướng dẫn chạy trên Kaggle / Colab

> Môi trường khuyến nghị: **Kaggle Notebook (GPU T4)** hoặc **Google Colab (GPU T4)**.

```bash
# 1. Clone repo và cài thư viện (nếu thiếu)
git clone <url-repo-cua-nhom>
cd tomato-leaf-disease-classification
pip install -r requirements.txt

# 2. Chia dữ liệu (tự dò đường dẫn PlantVillage trên Kaggle hoặc truyền --source)
python split_data.py --source /kaggle/input/plantvillage-dataset/color --output /kaggle/working/tomato_split

# 3. Huấn luyện Model 1: HSV + HOG + KNN
python train_classical.py --data-dir /kaggle/working/tomato_split

# 4. Huấn luyện Model 2: Custom CNN
python train_cnn.py --model custom_cnn --data-dir /kaggle/working/tomato_split --epochs 20

# 5. Huấn luyện Model 3: VGG16 Transfer Learning (Stage 1 + Fine-tune block5)
python train_cnn.py --model vgg16 --data-dir /kaggle/working/tomato_split --epochs 10 --finetune-epochs 10

# 6. Tổng hợp bảng & biểu đồ so sánh 3 mô hình trong thư mục results/
python evaluate.py --results-dir results
```

Kết quả được lưu trong `results/`: `*_metrics.json`, `*_report.txt`, `*_cm.png`, `*_history.png`, `comparison.csv`, `comparison.png`.

---

## 5. Lưu ý quan trọng về Dataset & Data Leakage

- **Khuyến nghị dùng bản gốc:** `abdallahalidev/plantvillage-dataset` (thư mục `color/`) rồi chạy `split_data.py` để chia `70% / 15% / 15%`.
- **Cảnh báo rò rỉ dữ liệu (Data Leakage):** Nếu dùng `vipoooool/new-plant-diseases-dataset` (`New Plant Diseases Dataset(Augmented)/train`), thư mục `train` đã được augment sẵn từ ảnh gốc. Việc tự chia ngẫu nhiên từ thư mục đó sẽ khiến các biến thể xoay/lật của **cùng một lá** xuất hiện ở cả `train` và `test`, làm độ chính xác test bị ảo.
