import numpy as np
import pytest

from src.preprocessing.clean_text import clean_text
from src.preprocessing.pipeline import EmotionTokenizer, check_no_leakage, deduplicate, pad
import pandas as pd


@pytest.mark.parametrize("raw, expected", [
    ("I DON'T like this!!!", "i do not like this"),
    ("i dont like this", "i do not like this"),
    ("i don t like this", "i do not like this"),
    ("I can't, I won't, I cannot", "i can not i will not i can not"),
    ("i didnt feel humiliated", "i did not feel humiliated"),
    ("soooo happy 😍 http://t.co/x @bob #love", "soo happy love"),
    ("   lots   of\tspaces\n", "lots of spaces"),
    ("", ""),
    (None, ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_clean_text_is_idempotent_on_corpus_format():
    s = "i feel not sure about it"
    assert clean_text(clean_text(s)) == clean_text(s) == s


def test_tokenizer_indices_and_oov():
    tok = EmotionTokenizer(min_freq=2).fit_on_texts(["a a b", "a b c"])
    assert tok.word_index == {"<OOV>": 1, "a": 2, "b": 3}  # c seen once -> OOV
    assert tok.vocab_size == 4
    assert tok.texts_to_sequences(["a c zzz"]) == [[2, 1, 1]]
    again = EmotionTokenizer.from_json(tok.to_json())
    assert again.word_index == tok.word_index


def test_pad_pre_and_truncate_post():
    out = pad([[1, 2, 3], [4, 5, 6, 7, 8, 9]], max_length=4, padding="pre", truncating="post")
    assert out.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_deduplicate_drops_conflicts_and_duplicates():
    df = pd.DataFrame({"clean_text": ["x", "x", "y", "y", "z"], "label": [0, 1, 2, 2, 3]})
    out, rep = deduplicate(df)
    assert sorted(out.clean_text) == ["y", "z"]
    assert rep["conflicting_texts"] == 1 and rep["duplicate_rows_removed"] == 1


def test_check_no_leakage():
    a = pd.DataFrame({"clean_text": ["x", "y"]})
    b = pd.DataFrame({"clean_text": ["y", "z"]})
    assert check_no_leakage(a, b) == {"0-1": 1}
