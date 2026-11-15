"""
Vẽ biểu đồ và confusion matrix.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix", save_path=None):
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Đã lưu → {save_path}")
    plt.show()


def plot_training_history(history, save_path=None):
    """
    history: đối tượng History của Keras hoặc dict có loss/accuracy.
    """
    if hasattr(history, 'history'):
        hist = history.history
    else:
        hist = history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    axes[0].plot(hist.get('accuracy', hist.get('acc', [])), label='Train')
    axes[0].plot(hist.get('val_accuracy', hist.get('val_acc', [])), label='Val')
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(hist.get('loss', []), label='Train')
    axes[1].plot(hist.get('val_loss', []), label='Val')
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Đã lưu → {save_path}")
    plt.show()
