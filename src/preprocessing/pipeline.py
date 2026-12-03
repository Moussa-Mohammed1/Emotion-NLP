"""Preprocessing pipeline: loading, de-duplication, stratified split, tokenization,
encoding, class weights, and the save/load needed to reproduce it at inference.

Tokenization follows the Keras `Tokenizer` conventions (index 0 = padding,
index 1 = OOV, then words by decreasing train frequency) and padding uses
`keras.utils.pad_sequences`. The tokenizer itself is implemented here because
Keras 3 only ships `TextVectorization`, which requires TensorFlow, and this
project runs Keras on the JAX backend. Keeping it in plain Python also means the
Streamlit app needs neither TensorFlow nor any fitted object other than a JSON file.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src import config
from src.preprocessing.clean_text import CLEANING_VERSION, clean_text


# --------------------------------------------------------------------------- data
def load_emotion_dataframes() -> dict[str, pd.DataFrame]:
    """Load dair-ai/emotion (official split config) as pandas DataFrames."""
    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion", "split")
    frames = {}
    for split, d in ds.items():
        df = d.to_pandas()
        df["label_name"] = df["label"].map(config.ID2LABEL)
        df["origin_split"] = split
        frames[split] = df
    return frames


def deduplicate(df: pd.DataFrame, text_col: str = "clean_text") -> tuple[pd.DataFrame, dict]:
    """Drop texts with contradictory labels entirely, then exact duplicates.

    A text carrying two labels cannot be learned and would make the metrics noisy,
    so all its copies are removed rather than arbitrarily keeping one label.
    """
    n_labels = df.groupby(text_col)["label"].transform("nunique")
    conflicting = df[n_labels > 1]
    df = df[n_labels == 1]
    before = len(df)
    df = df.drop_duplicates(subset=[text_col]).reset_index(drop=True)
    report = {
        "conflicting_texts": int(conflicting[text_col].nunique()),
        "conflicting_rows_removed": int(len(conflicting)),
        "duplicate_rows_removed": int(before - len(df)),
        "rows_kept": int(len(df)),
    }
    return df, report


def stratified_split(df: pd.DataFrame, val_size: float = config.VAL_SIZE,
                     test_size: float = config.TEST_SIZE, seed: int = config.SEED):
    """Stratified train / validation / test split on the label."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def check_no_leakage(*splits: pd.DataFrame, text_col: str = "clean_text") -> dict:
    """Count texts shared by each pair of splits; all counts must be 0."""
    sets = [set(s[text_col]) for s in splits]
    out = {}
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            out[f"{i}-{j}"] = len(sets[i] & sets[j])
    return out


# ---------------------------------------------------------------------- tokenizer
class EmotionTokenizer:
    """Word-level tokenizer with Keras `Tokenizer` index conventions.

    0 is reserved for padding, 1 for `oov_token`; words are indexed by decreasing
    frequency (ties broken by first appearance, as in Keras). Words seen fewer than
    `min_freq` times in the fitting corpus are left out of the vocabulary and
    therefore encoded as OOV, which also gives the model OOV examples to learn from.
    """

    def __init__(self, oov_token: str = config.OOV_TOKEN, min_freq: int = config.MIN_WORD_FREQ,
                 num_words: int | None = None):
        self.oov_token = oov_token
        self.min_freq = min_freq
        self.num_words = num_words
        self.word_counts: dict[str, int] = {}
        self.word_index: dict[str, int] = {}

    def fit_on_texts(self, texts) -> "EmotionTokenizer":
        counts = Counter()
        for t in texts:
            counts.update(t.split())
        self.word_counts = dict(counts)
        # Counter.most_common keeps insertion order for ties (stable sort).
        kept = [w for w, c in counts.most_common() if c >= self.min_freq]
        if self.num_words is not None:
            kept = kept[: self.num_words - 2]
        self.word_index = {self.oov_token: 1, **{w: i + 2 for i, w in enumerate(kept)}}
        return self

    @property
    def vocab_size(self) -> int:
        """Size of the embedding input dimension (padding + OOV + words)."""
        return len(self.word_index) + 1

    def texts_to_sequences(self, texts) -> list[list[int]]:
        wi, oov = self.word_index, 1
        return [[wi.get(w, oov) for w in t.split()] for t in texts]

    def to_json(self) -> str:
        return json.dumps({
            "oov_token": self.oov_token, "min_freq": self.min_freq, "num_words": self.num_words,
            "word_index": self.word_index, "word_counts": self.word_counts,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "EmotionTokenizer":
        d = json.loads(s)
        tok = cls(d["oov_token"], d["min_freq"], d["num_words"])
        tok.word_index = {k: int(v) for k, v in d["word_index"].items()}
        tok.word_counts = d["word_counts"]
        return tok


def pad(sequences, max_length: int = config.MAX_LENGTH,
        padding: str = config.PADDING, truncating: str = config.TRUNCATING) -> np.ndarray:
    from keras.utils import pad_sequences

    return pad_sequences(sequences, maxlen=max_length, padding=padding,
                         truncating=truncating, value=0, dtype="int32")


# ------------------------------------------------------------------------- labels
def encode_labels(names) -> np.ndarray:
    return np.array([config.LABEL2ID[n] for n in names], dtype="int32")


def balanced_class_weights(y: np.ndarray) -> dict[int, float]:
    """weight_c = n_samples / (n_classes * count_c), for `model.fit(class_weight=...)`."""
    classes = np.arange(len(config.LABELS))
    w = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(v) for c, v in zip(classes, w)}


# ------------------------------------------------------------------ save / reload
def save_artifacts(tokenizer: EmotionTokenizer, class_weights: dict[int, float],
                   out_dir: Path = config.ARTIFACTS, extra: dict | None = None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(tokenizer.to_json(), encoding="utf-8")
    params = {
        "cleaning_version": CLEANING_VERSION,
        "max_length": config.MAX_LENGTH,
        "padding": config.PADDING,
        "truncating": config.TRUNCATING,
        "oov_token": tokenizer.oov_token,
        "oov_index": 1,
        "pad_index": 0,
        "min_word_freq": tokenizer.min_freq,
        "vocab_size": tokenizer.vocab_size,
        "seed": config.SEED,
        **(extra or {}),
    }
    (out_dir / "preprocessing.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    labels = {"labels": config.LABELS, "label2id": config.LABEL2ID,
              "class_weights": {config.ID2LABEL[k]: v for k, v in class_weights.items()}}
    (out_dir / "label_encoder.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")


class Preprocessor:
    """Inference-time pipeline rebuilt only from the saved artifacts."""

    def __init__(self, artifacts_dir: Path = config.ARTIFACTS):
        d = Path(artifacts_dir)
        self.params = json.loads((d / "preprocessing.json").read_text(encoding="utf-8"))
        self.tokenizer = EmotionTokenizer.from_json((d / "tokenizer.json").read_text(encoding="utf-8"))
        self.labels = json.loads((d / "label_encoder.json").read_text(encoding="utf-8"))["labels"]
        if self.params["cleaning_version"] != CLEANING_VERSION:
            raise ValueError("Artifacts were built with another version of clean_text().")

    def transform(self, texts) -> np.ndarray:
        cleaned = [clean_text(t) for t in texts]
        seqs = self.tokenizer.texts_to_sequences(cleaned)
        return pad(seqs, self.params["max_length"], self.params["padding"], self.params["truncating"])
