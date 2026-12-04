"""Keras Embedding baselines for the emotion classification task."""
from __future__ import annotations

from typing import Literal

import keras
from keras import layers
import numpy as np

from src import config

ModelKind = Literal["simple_rnn", "lstm"]

DEFAULT_EMBEDDING_DIM = 100
DEFAULT_RECURRENT_UNITS = 64
DEFAULT_DROPOUT = 0.5
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 20
DEFAULT_EARLY_STOPPING_PATIENCE = 3


def build_classifier(
    model_kind: ModelKind,
    vocab_size: int,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    max_length: int = config.MAX_LENGTH,
    num_classes: int = len(config.LABELS),
    recurrent_units: int = DEFAULT_RECURRENT_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    seed: int = config.SEED,
) -> keras.Model:
    """Create and compile an Embedding + SimpleRNN/LSTM classifier."""
    if model_kind not in ("simple_rnn", "lstm"):
        raise ValueError(f"Unsupported model_kind: {model_kind!r}")
    if vocab_size < 2:
        raise ValueError("vocab_size must include at least padding and OOV tokens.")
    if min(embedding_dim, max_length, num_classes, recurrent_units) < 1:
        raise ValueError("Model dimensions must be positive integers.")
    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be in [0, 1).")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")

    keras.utils.set_random_seed(seed)
    tokens = keras.Input(shape=(max_length,), dtype="int32", name="tokens")
    embedded = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        embeddings_initializer=keras.initializers.RandomUniform(seed=seed),
        mask_zero=True,
        name="embedding",
    )(tokens)

    recurrent_layer = (
        layers.SimpleRNN if model_kind == "simple_rnn" else layers.LSTM
    )
    features = recurrent_layer(recurrent_units, name=model_kind)(embedded)
    features = layers.Dropout(dropout_rate, seed=seed + 1, name="dropout")(features)
    probabilities = layers.Dense(num_classes, activation="softmax", name="emotion")(
        features
    )
    model = keras.Model(inputs=tokens, outputs=probabilities, name=model_kind)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model


def train_classifier(
    model_kind: ModelKind,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    vocab_size: int,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    max_length: int = config.MAX_LENGTH,
    num_classes: int = len(config.LABELS),
    recurrent_units: int = DEFAULT_RECURRENT_UNITS,
    dropout_rate: float = DEFAULT_DROPOUT,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    epochs: int = DEFAULT_EPOCHS,
    patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    class_weight: dict[int, float] | None = None,
    seed: int = config.SEED,
    verbose: int = 1,
) -> tuple[keras.Model, keras.callbacks.History]:
    """Train one baseline and restore the weights from its best validation loss."""
    if x_train.ndim != 2 or x_validation.ndim != 2:
        raise ValueError("Training and validation inputs must be 2D padded sequences.")
    if y_train.ndim != 1 or y_validation.ndim != 1:
        raise ValueError("Training and validation labels must be 1D integer arrays.")
    if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
        raise ValueError("Each input sequence must have exactly one label.")
    if x_train.shape[1] != max_length or x_validation.shape[1] != max_length:
        raise ValueError(f"Input sequences must have max_length={max_length}.")
    if len(x_train) == 0 or len(x_validation) == 0:
        raise ValueError("Training and validation data must not be empty.")
    if batch_size < 1 or epochs < 1 or patience < 0:
        raise ValueError("batch_size and epochs must be positive; patience cannot be negative.")

    model = build_classifier(
        model_kind=model_kind,
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes,
        recurrent_units=recurrent_units,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate,
        seed=seed,
    )
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(1, patience // 2),
            min_lr=1e-6,
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        class_weight=class_weight,
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
        shuffle=True,
    )
    return model, history
