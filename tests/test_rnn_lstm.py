import numpy as np
import pytest

from src.models.rnn_lstm import build_classifier, train_classifier


@pytest.mark.parametrize("model_kind", ["simple_rnn", "lstm"])
def test_build_classifier_shapes_and_random_embedding(model_kind):
    model = build_classifier(
        model_kind=model_kind,
        vocab_size=12,
        embedding_dim=5,
        max_length=4,
        num_classes=3,
        recurrent_units=6,
        seed=17,
    )

    assert model.input_shape == (None, 4)
    assert model.output_shape == (None, 3)
    embedding = model.get_layer("embedding")
    assert embedding.get_weights()[0].shape == (12, 5)
    assert embedding.mask_zero is True
    assert np.any(embedding.get_weights()[0] != 0)


def test_train_classifier_returns_validation_history():
    x_train = np.asarray([[0, 2, 3], [0, 4, 5], [6, 7, 0], [8, 9, 0]], dtype="int32")
    y_train = np.asarray([0, 1, 0, 1], dtype="int32")
    x_validation = np.asarray([[0, 2, 4], [6, 8, 0]], dtype="int32")
    y_validation = np.asarray([0, 1], dtype="int32")

    model, history = train_classifier(
        model_kind="simple_rnn",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        vocab_size=10,
        embedding_dim=4,
        max_length=3,
        num_classes=2,
        recurrent_units=4,
        batch_size=2,
        epochs=2,
        patience=1,
        verbose=0,
    )

    assert len(history.epoch) <= 2
    assert {"loss", "accuracy", "val_loss", "val_accuracy"} <= history.history.keys()
    assert model.predict(x_validation, verbose=0).shape == (2, 2)


def test_train_classifier_rejects_mismatched_sequence_length():
    with pytest.raises(ValueError, match="max_length"):
        train_classifier(
            model_kind="simple_rnn",
            x_train=np.ones((2, 3), dtype="int32"),
            y_train=np.asarray([0, 1], dtype="int32"),
            x_validation=np.ones((2, 3), dtype="int32"),
            y_validation=np.asarray([0, 1], dtype="int32"),
            vocab_size=5,
            max_length=4,
            epochs=1,
            verbose=0,
        )
