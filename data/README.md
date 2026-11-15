# Hướng dẫn dữ liệu

## Dataset sử dụng

**PlantVillage – Tomato subset** (10 lớp)

### Cách lấy dữ liệu trên Kaggle

1. Tìm và Add Dataset:
   - `abdallahalidev/plantvillage-dataset`
   - hoặc `vipoooool/new-plant-diseases-dataset`
   - hoặc các bản PlantVillage khác có phần Tomato

2. Trong notebook, đường dẫn thường là:
   ```
   /kaggle/input/plantvillage-dataset/color/
   ```
   hoặc
   ```
   /kaggle/input/new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/...
   ```

### Cấu trúc mong muốn sau khi chuẩn bị

```
data/
├── train/
│   ├── Tomato___healthy/
│   ├── Tomato___Bacterial_spot/
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

### Lưu ý quan trọng

- **Không commit** thư mục chứa ảnh gốc lên GitHub (file quá lớn).
- Chỉ commit code chia dữ liệu và thống kê.
- Khi nộp bài, giảng viên chỉ cần xem code + kết quả, không cần toàn bộ dataset.
