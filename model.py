"""
CNN Image Classifier - Model Architecture
Project: CIFAR-10 Image Classification using Convolutional Neural Networks
Author: Syed Aoun Haider
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_cnn_model(input_shape=(32, 32, 3), num_classes=10, dropout_rate=0.4):
    """
    Build a CNN model for CIFAR-10 image classification.

    Architecture:
        - 3 Convolutional blocks (Conv -> BN -> ReLU -> MaxPool)
        - Global Average Pooling
        - Dense classifier head with Dropout

    Args:
        input_shape (tuple): Shape of input images. Default (32, 32, 3).
        num_classes (int): Number of output classes. Default 10.
        dropout_rate (float): Dropout rate for regularization. Default 0.4.

    Returns:
        tf.keras.Model: Compiled CNN model.
    """
    model = models.Sequential([
        # --- Block 1 ---
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # --- Classifier Head ---
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.BatchNormalization(),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation='softmax'),
    ], name='CIFAR10_CNN')

    return model


def compile_model(model, learning_rate=1e-3):
    """Compile the model with Adam optimizer and categorical crossentropy loss."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=3, name='top3_acc')]
    )
    return model


def get_callbacks(checkpoint_path='checkpoints/best_model.h5'):
    """Return training callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path, monitor='val_accuracy',
            save_best_only=True, verbose=1
        ),
    ]


if __name__ == '__main__':
    model = build_cnn_model()
    compile_model(model)
    model.summary()
