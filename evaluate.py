"""Đánh giá mô hình, vẽ biểu đồ và tổng hợp bảng so sánh mô hình x đặc trưng."""

import argparse
import csv
import json
from pathlib import Path

COMPARISON_FIELDS = [
    "model",
    "classifier",
    "feature",
    "n_features",
    "segment",
    "clahe",
    "pca",
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
    "train_seconds",
    "infer_ms_per_image",
]


def compute_metrics(y_true, y_pred, class_names=None):
    """Tính các độ đo phân loại, classification report và confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    labels = list(range(len(class_names))) if class_names is not None else None
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
    }
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return metrics, report, cm


def save_eval_outputs(
    model_name: str,
    y_true,
    y_pred,
    class_names: list[str],
    results_dir: str | Path = "results",
    extra: dict | None = None,
) -> dict:
    """Lưu JSON metrics, text classification report và ảnh confusion matrix."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics, report, cm = compute_metrics(y_true, y_pred, class_names=class_names)
    record = {"model": model_name, **metrics, **(extra or {})}

    (out_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{model_name}_report.txt").write_text(report, encoding="utf-8")

    short_names = [c.replace("Tomato___", "") for c in class_names]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:d}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    ax.set_xticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=45, ha="right")
    ax.set_yticks(range(len(short_names)))
    ax.set_yticklabels(short_names)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(out_dir / f"{model_name}_cm.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[{model_name}] Accuracy={record['accuracy']:.4f}, F1-macro={record['f1_macro']:.4f}")
    return record


def plot_history(history, model_name: str, results_dir: str | Path = "results") -> Path:
    """Vẽ đường cong accuracy/loss theo epoch và lưu PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = history.history if hasattr(history, "history") else history
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / f"{model_name}_history.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist.get("accuracy", []), label="Train")
    axes[0].plot(hist.get("val_accuracy", []), label="Val")
    axes[0].set_title(f"{model_name} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(hist.get("loss", []), label="Train")
    axes[1].plot(hist.get("val_loss", []), label="Val")
    axes[1].set_title(f"{model_name} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return save_path


def compare_models(results_dir: str | Path = "results") -> list[dict]:
    """Đọc các file *_metrics.json, xuất comparison.csv và biểu đồ so sánh."""
    out_dir = Path(results_dir)
    metric_files = sorted(out_dir.glob("*_metrics.json"))
    if not metric_files:
        raise FileNotFoundError(f"Không tìm thấy file *_metrics.json trong {out_dir}")

    rows = [json.loads(p.read_text(encoding="utf-8")) for p in metric_files]
    rows.sort(key=lambda r: float(r.get("f1_macro", 0.0)), reverse=True)

    csv_path = out_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in COMPARISON_FIELDS})

    print(
        f"{'Run':22} {'Dim':>6} {'Acc':>8} {'P-macro':>8} {'R-macro':>8} "
        f"{'F1-macro':>9} {'Train(s)':>9} {'Infer(ms)':>10}"
    )
    print("-" * 88)
    for r in rows:
        print(
            f"{str(r.get('model', '')):22} "
            f"{str(r.get('n_features', '-')):>6} "
            f"{float(r.get('accuracy', 0)):8.4f} "
            f"{float(r.get('precision_macro', 0)):8.4f} "
            f"{float(r.get('recall_macro', 0)):8.4f} "
            f"{float(r.get('f1_macro', 0)):9.4f} "
            f"{str(r.get('train_seconds', '-')):>9} "
            f"{str(r.get('infer_ms_per_image', '-')):>10}"
        )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        names = [r["model"] for r in rows]
        accs = [float(r.get("accuracy", 0.0)) for r in rows]
        f1s = [float(r.get("f1_macro", 0.0)) for r in rows]
        y = np.arange(len(names))
        height = 0.35

        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.5 * len(names) + 1.5)))
        ax.barh(y - height / 2, accs, height, label="Accuracy")
        ax.barh(y + height / 2, f1s, height, label="F1-macro")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Score")
        ax.set_title("So sánh mô hình × đặc trưng (Tomato Leaf Disease)")
        ax.legend()
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "comparison.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    except ImportError as exc:
        print(f"[WARNING] Không vẽ được comparison.png do thiếu thư viện: {exc}")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả so sánh các model.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    compare_models(args.results_dir)


if __name__ == "__main__":
    main()
