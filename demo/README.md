# Demo ứng dụng

## Mục tiêu

Cho phép người dùng upload ảnh lá cà chua và nhận kết quả dự đoán từ **3 mô hình**:
1. HOG + KNN
2. Custom CNN
3. VGG16

## Công nghệ đề xuất

- **Gradio** (nhẹ, dễ deploy trên Kaggle / Hugging Face)
- hoặc **Streamlit**

## Cách chạy (khi đã có model)

```bash
# Cài đặt
pip install gradio tensorflow scikit-learn scikit-image joblib

# Chạy
python app.py
```

## File cần chuẩn bị trước khi demo

- `models/hog_knn/knn_model.joblib` + scaler (nếu có)
- `models/custom_cnn/best_model.keras`
- `models/vgg16/best_model.keras`
- Danh sách tên lớp (class_names)

## Lưu ý khi bảo vệ

- Nên có **video backup** phòng trường hợp máy bảo vệ không chạy được.
- Test trước trên nhiều ảnh (cả ảnh đẹp và ảnh khó).
