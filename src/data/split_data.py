"""
Chia dữ liệu thành Train / Val / Test.
"""

import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split


def split_class_folder(
    src_class_dir: str,
    dst_base: str,
    class_name: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
):
    """
    Chia ảnh của 1 lớp thành train/val/test.
    test_ratio = 1 - train_ratio - val_ratio
    """
    random.seed(seed)
    images = [
        f for f in os.listdir(src_class_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }

    for split_name, file_list in splits.items():
        dst_dir = os.path.join(dst_base, split_name, class_name)
        os.makedirs(dst_dir, exist_ok=True)
        for fname in file_list:
            src = os.path.join(src_class_dir, fname)
            dst = os.path.join(dst_dir, fname)
            # Dùng copy để giữ nguyên dữ liệu gốc
            shutil.copy2(src, dst)

    return {k: len(v) for k, v in splits.items()}


def split_dataset(
    source_dir: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42
):
    """
    Chia toàn bộ dataset Tomato.
    """
    classes = [
        d for d in os.listdir(source_dir)
        if os.path.isdir(os.path.join(source_dir, d))
        and ("Tomato" in d or "tomato" in d)
    ]

    print(f"Tìm thấy {len(classes)} lớp. Bắt đầu chia...")
    summary = []

    for cls in sorted(classes):
        src = os.path.join(source_dir, cls)
        counts = split_class_folder(
            src, output_dir, cls,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed
        )
        summary.append({"Class": cls, **counts})
        print(f"  {cls}: train={counts['train']}, val={counts['val']}, test={counts['test']}")

    print("\nHoàn thành chia dữ liệu!")
    return summary


if __name__ == "__main__":
    SOURCE = "/kaggle/input/plantvillage-dataset/color"
    OUTPUT = "/kaggle/working/tomato_split"
    if os.path.exists(SOURCE):
        split_dataset(SOURCE, OUTPUT)
    else:
        print("Chỉnh lại đường dẫn SOURCE.")
