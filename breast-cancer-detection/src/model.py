"""
model.py
--------
Deep Neural Network architecture for binary breast cancer classification.
"""

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam


def build_model(input_dim: int, dropout_rate: float = 0.3, learning_rate: float = 0.001):
    """
    Build and compile the DNN model.

    Architecture:
        - Dense(256) → BatchNorm → Dropout
        - Dense(128) → BatchNorm → Dropout
        - Dense(64)  → BatchNorm → Dropout
        - Dense(1, sigmoid) — binary output

    Args:
        input_dim (int): Number of input features.
        dropout_rate (float): Dropout probability for regularization.
        learning_rate (float): Adam optimizer learning rate.

    Returns:
        Compiled Keras model.
    """
    model = Sequential([
        # Layer 1
        Dense(256, activation='relu', input_shape=(input_dim,)),
        BatchNormalization(),
        Dropout(dropout_rate),

        # Layer 2
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),

        # Layer 3
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(dropout_rate),

        # Output
        Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model


if __name__ == "__main__":
    model = build_model(input_dim=30)
