"""Text normalization shared by training and inference.

The dair-ai/emotion corpus is already lowercased, without punctuation, and with
contractions split on the apostrophe ("don t", "can t", "i m"). Messages typed by
real customers are not: they contain capitals, punctuation, URLs, mentions and
"don't". `clean_text` maps both onto the same representation so the model sees
at inference exactly the kind of text it was trained on.

Negations are kept and made explicit ("don't" / "don t" -> "do not") because they
flip the emotion ("happy" vs "not happy"). No stop-word removal for the same reason:
"not", "no", "never" are in every standard stop-word list.
"""
import re

CLEANING_VERSION = "1.0"

NEGATION_WORDS = {"not", "no", "never", "nothing", "nobody", "nowhere", "neither", "nor", "cannot"}

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_HTML = re.compile(r"<[^>]+>")
_APOSTROPHE = re.compile(r"[’'`´]")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_REPEAT = re.compile(r"(\w)\1{2,}")  # "soooo" -> "soo"
_SPACES = re.compile(r"\s+")

# Contractions as they appear once apostrophes are replaced by a space.
_IRREGULAR_NEG = {
    r"\bwon t\b": "will not",
    r"\bcan t\b": "can not",
    r"\bain t\b": "is not",
    r"\bshan t\b": "shall not",
}
_IRREGULAR_NEG = {re.compile(k): v for k, v in _IRREGULAR_NEG.items()}
_REGULAR_NEG = re.compile(r"\b(\w+)n t\b")  # didn t -> did not, isn t -> is not

# The corpus also writes many contractions with no apostrophe at all ("dont", "didnt",
# "cant"): both spellings must end up as the same tokens.
_GLUED_IRREGULAR = {r"\bcant\b": "can not", r"\bwont\b": "will not", r"\baint\b": "is not",
                    r"\bcannot\b": "can not"}
_GLUED_IRREGULAR = {re.compile(k): v for k, v in _GLUED_IRREGULAR.items()}
_GLUED_REGULAR = re.compile(
    r"\b(do|does|did|is|are|was|were|has|have|had|could|would|should|must|need|might)nt\b"
)


def expand_negations(text: str) -> str:
    for pattern, repl in {**_IRREGULAR_NEG, **_GLUED_IRREGULAR}.items():
        text = pattern.sub(repl, text)
    text = _GLUED_REGULAR.sub(r"\1 not", text)
    return _REGULAR_NEG.sub(r"\1 not", text)


def clean_text(text: str) -> str:
    """Lowercase, strip noise with regexes, make negations explicit, normalize spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(r" \1 ", text)
    text = _HTML.sub(" ", text)
    text = _APOSTROPHE.sub(" ", text)        # "don't" -> "don t", as in the corpus
    text = _NON_ALPHA.sub(" ", text)         # digits, punctuation, emojis
    text = _REPEAT.sub(r"\1\1", text)
    text = _SPACES.sub(" ", text).strip()
    text = expand_negations(text)
    return _SPACES.sub(" ", text).strip()
