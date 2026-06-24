"""
evaluate.py
-----------
Model evaluation: ROC Curve, Confusion Matrix, Classification Report.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, ConfusionMatrixDisplay
)


def plot_training_history(history, save_dir="results/plots"):
    """Plot training vs validation accuracy and loss."""
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight='bold')

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title("Accuracy over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title("Loss over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_history.png", dpi=150)
    plt.close()
    print(f"[INFO] Training history saved to {save_dir}/training_history.png")


def plot_roc_curve(model, X_test, y_test, save_dir="results/plots"):
    """Generate and save ROC curve."""
    os.makedirs(save_dir, exist_ok=True)

    y_pred_prob = model.predict(X_test).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/roc_curve.png", dpi=150)
    plt.close()
    print(f"[INFO] ROC Curve saved → AUC: {roc_auc:.4f}")


def plot_confusion_matrix(model, X_test, y_test, save_dir="results/plots"):
    """Generate and save confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)

    y_pred = (model.predict(X_test) > 0.5).astype(int).ravel()
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Malignant", "Benign"])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title("Confusion Matrix", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/confusion_matrix.png", dpi=150)
    plt.close()
    print(f"[INFO] Confusion Matrix saved to {save_dir}/confusion_matrix.png")

    print("\n[REPORT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))


def evaluate(model, history, X_test, y_test):
    """Run full evaluation pipeline."""
    plot_training_history(history)
    plot_roc_curve(model, X_test, y_test)
    plot_confusion_matrix(model, X_test, y_test)


if __name__ == "__main__":
    from train import train
    model, history, X_test, y_test = train()
    evaluate(model, history, X_test, y_test)
