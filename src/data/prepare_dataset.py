"""
Chuẩn bị và thống kê dataset Tomato từ PlantVillage.
"""

import os
from pathlib import Path
from collections import Counter
import pandas as pd


def list_tomato_classes(base_path: str) -> list:
    """Liệt kê các thư mục lớp Tomato."""
    classes = [
        d for d in os.listdir(base_path)
        if os.path.isdir(os.path.join(base_path, d))
        and ("Tomato" in d or "tomato" in d)
    ]
    return sorted(classes)


def count_images_per_class(base_path: str, classes: list = None) -> pd.DataFrame:
    """Đếm số ảnh mỗi lớp."""
    if classes is None:
        classes = list_tomato_classes(base_path)

    counts = {}
    for cls in classes:
        cls_path = os.path.join(base_path, cls)
        counts[cls] = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

    df = pd.DataFrame(list(counts.items()), columns=["Class", "Count"])
    df = df.sort_values("Count", ascending=False).reset_index(drop=True)
    return df


def print_dataset_summary(base_path: str):
    """In tóm tắt dataset."""
    classes = list_tomato_classes(base_path)
    df = count_images_per_class(base_path, classes)
    print("=" * 60)
    print("DATASET SUMMARY - Tomato Leaf Disease")
    print("=" * 60)
    print(f"Số lớp: {len(classes)}")
    print(f"Tổng số ảnh: {df['Count'].sum()}")
    print("\nSố ảnh theo từng lớp:")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    # Ví dụ đường dẫn trên Kaggle
    BASE = "/kaggle/input/plantvillage-dataset/color"
    if os.path.exists(BASE):
        print_dataset_summary(BASE)
    else:
        print("Chưa tìm thấy dataset. Hãy chỉnh đường dẫn BASE.")
