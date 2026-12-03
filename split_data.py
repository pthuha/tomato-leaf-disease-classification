"""Chia dataset PlantVillage (chỉ lấy các lớp Tomato) thành train/val/test."""

import argparse
import csv
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

KAGGLE_CANDIDATES = [
    "/kaggle/input/plantvillage-dataset/color",
    "/kaggle/input/datasets/abdallahalidev/plantvillage-dataset/color",
    "/kaggle/input/plantvillage-dataset/PlantVillage",
    "/kaggle/input/tomato-leaf-disease/tomato",
]


def find_tomato_classes(source_dir: Path) -> list[str]:
    """Trả về danh sách tên thư mục lớp Tomato đã sắp xếp."""
    source_dir = Path(source_dir)
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {source_dir}")

    classes = sorted(
        d.name
        for d in source_dir.iterdir()
        if d.is_dir() and "tomato" in d.name.lower()
    )
    if not classes:
        raise ValueError(f"Không tìm thấy lớp Tomato nào trong: {source_dir}")
    return classes


def detect_source_dir() -> Path:
    """Tự động dò đường dẫn PlantVillage trên Kaggle."""
    for candidate in KAGGLE_CANDIDATES:
        path = Path(candidate)
        if path.is_dir():
            return path
    raise FileNotFoundError(
        "Không tự tìm thấy dataset. Hãy truyền --source <đường_dẫn_thư_mục_lớp>."
    )


def split_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    overwrite: bool = False,
) -> list[dict]:
    """Chia ảnh từng lớp Tomato thành train/val/test và ghi split_summary.csv."""
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 and train_ratio + val_ratio < 1):
        raise ValueError(
            "Tỉ lệ train_ratio và val_ratio phải nằm trong (0, 1) và tổng < 1."
        )

    source_path = Path(source_dir)
    output_path = Path(output_dir)

    if "augmented" in str(source_path).lower():
        print(
            "[WARNING] Đường dẫn có chứa 'augmented'. Chia ngẫu nhiên trên bản "
            "New Plant Diseases Dataset(Augmented) có thể gây rò rỉ dữ liệu "
            "(ảnh biến thể của cùng 1 lá rơi vào cả train và test). "
            "Khuyến nghị dùng bản gốc abdallahalidev/plantvillage-dataset."
        )

    classes = find_tomato_classes(source_path)
    existing = [output_path / s for s in ("train", "val", "test") if (output_path / s).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Thư mục đầu ra đã có dữ liệu split: {output_path}. Dùng --overwrite để ghi đè."
        )

    rng = random.Random(seed)
    # Validate every class before removing old splits so invalid input never wipes good data.
    planned: list[tuple[str, dict[str, list[Path]], int]] = []
    for cls in classes:
        images = sorted(
            p
            for p in (source_path / cls).iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        rng.shuffle(images)

        n = len(images)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        splits = {
            "train": images[:n_train],
            "val": images[n_train : n_train + n_val],
            "test": images[n_train + n_val :],
        }
        if n == 0 or any(len(v) == 0 for v in splits.values()):
            raise ValueError(f"Lớp '{cls}' không đủ ảnh để chia (tổng={n}).")
        planned.append((cls, splits, n))

    for split_dir in existing:
        shutil.rmtree(split_dir)

    output_path.mkdir(parents=True, exist_ok=True)
    summary: list[dict] = []

    # shortcut: copies image files into output_dir (~300MB on PlantVillage); switch to CSV manifest if dataset grows much larger
    for cls, splits, n in planned:
        for split_name, files in splits.items():
            dst_dir = output_path / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src_file in files:
                shutil.copy2(src_file, dst_dir / src_file.name)

        summary.append(
            {
                "Class": cls,
                "Train": len(splits["train"]),
                "Val": len(splits["val"]),
                "Test": len(splits["test"]),
                "Total": n,
            }
        )

    csv_path = output_path / "split_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Class", "Train", "Val", "Test", "Total"]
        )
        writer.writeheader()
        writer.writerows(summary)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chia dữ liệu PlantVillage Tomato thành train/val/test."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Thư mục gốc chứa các thư mục lớp (tự dò trên Kaggle nếu bỏ trống).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/tomato_split"),
        help="Thư mục đầu ra chứa train/val/test.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Xóa train/val/test cũ trong --output trước khi chia lại.",
    )
    args = parser.parse_args()

    source_dir = args.source if args.source is not None else detect_source_dir()
    summary = split_dataset(
        source_dir=source_dir,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        overwrite=args.overwrite,
    )

    print(f"Đã chia dữ liệu từ {source_dir} -> {args.output}")
    print(f"{'Class':48} {'Train':>6} {'Val':>6} {'Test':>6} {'Total':>6}")
    print("-" * 76)
    for row in summary:
        print(
            f"{row['Class']:48} {row['Train']:6d} {row['Val']:6d} "
            f"{row['Test']:6d} {row['Total']:6d}"
        )
    print("-" * 76)
    print(
        f"{'TOTAL':48} "
        f"{sum(r['Train'] for r in summary):6d} "
        f"{sum(r['Val'] for r in summary):6d} "
        f"{sum(r['Test'] for r in summary):6d} "
        f"{sum(r['Total'] for r in summary):6d}"
    )


if __name__ == "__main__":
    main()
