"""
CNN Image Classifier - Evaluation Script
Author: Syed Aoun Haider

Usage:
    python evaluate.py --model checkpoints/best_model.h5
"""

import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

from utils import (
    plot_confusion_matrix,
    plot_sample_predictions,
    print_classification_report,
    load_metrics
)


NUM_CLASSES = 10


def evaluate(model_path: str):
    """Load model and run full evaluation on CIFAR-10 test set."""
    # ── Load data
    (X_train, _), (X_test, y_test_raw) = cifar10.load_data()
    X_train = X_train.astype('float32') / 255.0
    X_test  = X_test.astype('float32')  / 255.0

    mean = X_train.mean(axis=(0, 1, 2))
    std  = X_train.std(axis=(0, 1, 2))
    X_test = (X_test - mean) / std

    y_test = to_categorical(y_test_raw, NUM_CLASSES)

    # ── Load model
    print(f"Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)

    # ── Inference
    y_pred_probs = model.predict(X_test, verbose=1)
    y_pred = y_pred_probs.argmax(axis=1)
    y_true = y_test_raw.flatten()

    # ── Report
    loss, acc, top3 = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n=== Evaluation Results ===")
    print(f"  Test Loss          : {loss:.4f}")
    print(f"  Test Accuracy      : {acc  * 100:.2f}%")
    print(f"  Top-3 Accuracy     : {top3 * 100:.2f}%")

    print_classification_report(y_true, y_pred)
    plot_confusion_matrix(y_true, y_pred, output_dir='outputs')
    plot_sample_predictions(model, X_test, y_test, output_dir='outputs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate CNN model on CIFAR-10')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.h5',
                        help='Path to trained model (.h5)')
    args = parser.parse_args()
    evaluate(args.model)
