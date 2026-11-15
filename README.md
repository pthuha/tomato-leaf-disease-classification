# Phân loại bệnh trên lá cây cà chua  
### Tomato Leaf Disease Classification

**Môn học:** CS231 - Nhập môn Thị giác máy tính  
**Trường:** Đại học Công nghệ Thông tin - ĐHQG-HCM  
**Nhóm:** 3 thành viên  

---

## 1. Mô tả đề tài

Xây dựng hệ thống phân loại bệnh trên lá cây cà chua dựa trên ảnh số, sử dụng và so sánh **3 phương pháp**:

| STT | Phương pháp              | Loại                | Mô tả ngắn                                      |
|-----|--------------------------|---------------------|-------------------------------------------------|
| 1   | **HOG + KNN**            | Truyền thống        | Trích xuất đặc trưng HOG + phân loại K-Nearest Neighbors |
| 2   | **Custom CNN**           | Deep Learning       | Mạng CNN tự xây dựng từ đầu                     |
| 3   | **VGG16 Transfer Learning** | Deep Learning    | Sử dụng VGG16 pretrained + fine-tune            |

**Dataset:** PlantVillage (Tomato) – 10 lớp bệnh/sức khỏe.

---

## 2. Cấu trúc thư mục

```
tomato-leaf-disease-classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/                       # Hướng dẫn tải dữ liệu (không commit ảnh)
│   └── README.md
│
├── notebooks/                  # Các notebook chính (Kaggle / local)
│   ├── 01_data_exploration.ipynb
│   ├── 02_hog_knn.ipynb
│   ├── 03_custom_cnn.ipynb
│   ├── 04_vgg16_transfer.ipynb
│   └── 05_comparison_and_demo.ipynb
│
├── src/                        # Source code tái sử dụng
│   ├── data/
│   │   ├── __init__.py
│   │   ├── prepare_dataset.py
│   │   └── split_data.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── hog_extractor.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── custom_cnn.py
│   │   └── vgg16_model.py
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py
│       └── visualization.py
│
├── models/                     # Lưu trọng số model đã train
│   ├── hog_knn/
│   ├── custom_cnn/
│   └── vgg16/
│
├── results/                    # Kết quả thực nghiệm
│   ├── figures/                # Confusion matrix, training curves...
│   └── metrics/                # CSV / JSON kết quả
│
├── demo/                       # Ứng dụng demo
│   ├── app.py                  # Gradio hoặc Streamlit
│   └── README.md
│
└── docs/                       # Báo cáo & Slide
    ├── BaoCao_DoAn.pdf
    └── Slide_BaoVe.pptx
```

---

## 3. Cách thiết lập môi trường

### Trên Kaggle (khuyến nghị)

1. Tạo notebook mới trên Kaggle.
2. Thêm dataset: `PlantVillage Dataset` (hoặc New Plant Diseases Dataset).
3. Bật GPU (T4).
4. Copy nội dung các notebook trong thư mục `notebooks/` vào.

### Local (nếu cần)

```bash
git clone <url-repo-của-nhóm>
cd tomato-leaf-disease-classification
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## 4. Các bước thực hiện (tóm tắt)

| Tuần | Nội dung chính                          | Người phụ trách chính |
|------|-----------------------------------------|-----------------------|
| 1    | Chuẩn bị data + HOG + KNN               | TV1                   |
| 2    | Custom CNN + VGG16                      | TV2                   |
| 3    | So sánh + Phân tích + Demo              | TV3 (+ cả nhóm)       |
| 4    | Báo cáo + Slide + Rehearsal             | TV3 (+ cả nhóm)       |

Chi tiết phân công xem file `PhanCong_CongViec_DoAn_TomatoLeaf.xlsx`.

---

## 5. Dataset

- **Nguồn:** PlantVillage Dataset (Tomato subset)
- **Số lớp:** 10
  - Tomato___healthy
  - Tomato___Bacterial_spot
  - Tomato___Early_blight
  - Tomato___Late_blight
  - Tomato___Leaf_Mold
  - Tomato___Septoria_leaf_spot
  - Tomato___Spider_mites Two-spotted_spider_mite
  - Tomato___Target_Spot
  - Tomato___Tomato_mosaic_virus
  - Tomato___Tomato_Yellow_Leaf_Curl_Virus
- **Chia tập:** Train 70% / Val 15% / Test 15%

> Lưu ý: Không commit toàn bộ ảnh vào GitHub. Chỉ lưu đường dẫn / hướng dẫn tải.

---

## 6. Độ đo đánh giá

- Accuracy
- Precision, Recall, F1-score (macro & weighted)
- Confusion Matrix
- Thời gian train / inference (tùy chọn)

---

## 7. Demo

Chạy demo:

```bash
cd demo
python app.py
```

Hoặc dùng Gradio/Streamlit trên Kaggle / Hugging Face Spaces.

---

## 8. Thành viên nhóm

| Thành viên | Vai trò chính                          |
|------------|----------------------------------------|
| TV1        | Classical (HOG+KNN) + Data + Backend Demo |
| TV2        | Deep Learning (Custom CNN + VGG16)     |
| TV3        | Báo cáo + Slide + Demo UI + Tổng hợp   |

*(Cập nhật tên thật khi có)*

---

## 9. Tài liệu tham khảo

- Slide môn CS231 (T5, T7, T8)
- PlantVillage Dataset paper
- VGG16 original paper
- scikit-image HOG documentation
- TensorFlow / Keras Transfer Learning guide

---

**Cập nhật lần cuối:** Tháng 11/2026
