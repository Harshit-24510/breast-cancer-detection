"""
train.py
--------
Training loop with callbacks for breast cancer detection model.
"""

import os
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from preprocess import load_data, preprocess
from model import build_model


def train(epochs=50, batch_size=32, dropout_rate=0.3, learning_rate=0.001):
    """
    Full training pipeline with validation tracking.

    Args:
        epochs (int): Max training epochs.
        batch_size (int): Batch size.
        dropout_rate (float): Dropout regularization rate.
        learning_rate (float): Optimizer learning rate.

    Returns:
        model, history
    """
    # Load and preprocess data
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocess(X, y)

    # Build model
    model = build_model(
        input_dim=X_train.shape[1],
        dropout_rate=dropout_rate,
        learning_rate=learning_rate
    )

    # Callbacks
    os.makedirs("models/saved_model", exist_ok=True)
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint("models/saved_model/best_model.h5", monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
    ]

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Final test evaluation
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[RESULT] Test Accuracy: {test_acc * 100:.2f}%")
    print(f"[RESULT] Test Loss: {test_loss:.4f}")

    return model, history, X_test, y_test


if __name__ == "__main__":
    model, history, X_test, y_test = train()
