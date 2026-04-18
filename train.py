"""
CNN Image Classifier - Training Pipeline
Project: CIFAR-10 Image Classification
Author: Syed Aoun Haider
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model import build_cnn_model, compile_model, get_callbacks
from utils import plot_training_history, save_metrics

# ─────────────────────────── Config ──────────────────────────────
BATCH_SIZE    = 64
EPOCHS        = 60
NUM_CLASSES   = 10
IMG_SHAPE     = (32, 32, 3)
LEARNING_RATE = 1e-3
CHECKPOINT    = 'checkpoints/best_model.h5'
METRICS_FILE  = 'outputs/metrics.json'

CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

os.makedirs('checkpoints', exist_ok=True)
os.makedirs('outputs', exist_ok=True)


def load_data():
    """Load and preprocess CIFAR-10 dataset."""
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    # Normalize to [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test  = X_test.astype('float32')  / 255.0

    # Per-channel mean/std normalization
    mean = X_train.mean(axis=(0, 1, 2))
    std  = X_train.std(axis=(0, 1, 2))
    X_train = (X_train - mean) / std
    X_test  = (X_test  - mean) / std

    # One-hot encode labels
    y_train = to_categorical(y_train, NUM_CLASSES)
    y_test  = to_categorical(y_test,  NUM_CLASSES)

    print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")
    return (X_train, y_train), (X_test, y_test), mean, std


def build_augmentation_pipeline():
    """Build ImageDataGenerator with aggressive augmentation for training."""
    return ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
        shear_range=0.1,
        fill_mode='nearest'
    )


def train():
    # ── Load data
    (X_train, y_train), (X_test, y_test), mean, std = load_data()

    # ── Build model
    model = build_cnn_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES)
    model = compile_model(model, learning_rate=LEARNING_RATE)
    model.summary()

    # ── Augmentation
    datagen = build_augmentation_pipeline()
    datagen.fit(X_train)

    # ── Train
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        callbacks=get_callbacks(CHECKPOINT),
        verbose=1
    )

    # ── Evaluate
    loss, acc, top3 = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n=== Test Results ===")
    print(f"  Loss     : {loss:.4f}")
    print(f"  Accuracy : {acc * 100:.2f}%")
    print(f"  Top-3 Acc: {top3 * 100:.2f}%")

    # ── Save metrics
    metrics = {
        'test_loss': round(float(loss), 4),
        'test_accuracy': round(float(acc), 4),
        'test_top3_accuracy': round(float(top3), 4),
        'epochs_trained': len(history.history['loss']),
        'normalization_mean': mean.tolist(),
        'normalization_std': std.tolist()
    }
    save_metrics(metrics, METRICS_FILE)

    # ── Plot training curves
    plot_training_history(history, output_dir='outputs')

    print(f"\nModel saved to  : {CHECKPOINT}")
    print(f"Metrics saved to: {METRICS_FILE}")
    return model, history


if __name__ == '__main__':
    train()
