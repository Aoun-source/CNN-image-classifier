"""
CNN Image Classifier - Utility Functions
Author: Syed Aoun Haider
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]


def plot_training_history(history, output_dir='outputs'):
    """Plot and save training/validation accuracy and loss curves."""
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history.history['loss'],     label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss',   linewidth=2)
    axes[0].set_title('Loss over Epochs', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history.history['accuracy'],     label='Train Acc', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Val Acc',   linewidth=2)
    axes[1].set_title('Accuracy over Epochs', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training curves saved to {path}")


def plot_confusion_matrix(y_true, y_pred, output_dir='outputs'):
    """Plot and save a styled confusion matrix heatmap."""
    os.makedirs(output_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_title('Normalized Confusion Matrix', fontsize=15, pad=15)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True',      fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()

    path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {path}")


def plot_sample_predictions(model, X_test, y_test, output_dir='outputs', n=20):
    """Visualize sample predictions with true vs predicted labels."""
    os.makedirs(output_dir, exist_ok=True)
    preds = model.predict(X_test[:n], verbose=0).argmax(axis=1)
    trues = y_test[:n].argmax(axis=1)

    fig = plt.figure(figsize=(20, 8))
    gs  = gridspec.GridSpec(2, 10, figure=fig)
    for i in range(n):
        ax = fig.add_subplot(gs[i // 10, i % 10])
        img = X_test[i]
        # Denormalize for display
        img = (img - img.min()) / (img.max() - img.min())
        ax.imshow(img)
        color = 'green' if preds[i] == trues[i] else 'red'
        ax.set_title(f"P:{CLASS_NAMES[preds[i]]}\nT:{CLASS_NAMES[trues[i]]}",
                     fontsize=7, color=color)
        ax.axis('off')
    plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=14, y=1.01)
    plt.tight_layout()

    path = os.path.join(output_dir, 'sample_predictions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Sample predictions saved to {path}")


def print_classification_report(y_true, y_pred):
    """Print a detailed per-class classification report."""
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))


def save_metrics(metrics: dict, filepath: str):
    """Save metrics dictionary to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to {filepath}")


def load_metrics(filepath: str) -> dict:
    """Load metrics from a JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)
