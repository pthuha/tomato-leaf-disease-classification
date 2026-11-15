"""
Các hàm đánh giá và lưu kết quả.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)


def evaluate_classification(y_true, y_pred, class_names=None):
    """
    Tính các độ đo cơ bản.
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    results = {
        "accuracy": acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
        "f1_weighted": f1_w,
    }

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)

    return results, report, cm


def save_metrics_to_csv(results: dict, path: str):
    df = pd.DataFrame([results])
    df.to_csv(path, index=False)
    print(f"Đã lưu metrics → {path}")
