"""Project-wide constants: paths, seed, labels and preprocessing hyper-parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"

SEED = 42

# Label order is the one defined by dair-ai/emotion (ClassLabel feature).
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
ID2LABEL = {i: name for i, name in enumerate(LABELS)}

BUSINESS_ACTIONS = {
    "sadness": "Geste commercial + réponse empathique",
    "joy": "Fidélisation + demande d'avis",
    "love": "Intégration au programme ambassadeur",
    "anger": "Escalade prioritaire (conseiller senior)",
    "fear": "Réassurance + support dédié",
    "surprise": "Analyse manuelle + remontée feedback produit",
}

# Split proportions (train / validation / test), see notebooks/02_preprocessing.ipynb.
VAL_SIZE = 0.10
TEST_SIZE = 0.10

# Tokenization / sequences, justified in notebooks/01 and 02.
OOV_TOKEN = "<OOV>"
MIN_WORD_FREQ = 2       # words seen once in train are mapped to <OOV>
MAX_LENGTH = 55         # covers ~99.5 % of cleaned train messages
PADDING = "pre"         # zeros before the text: last RNN steps see real tokens
TRUNCATING = "post"     # keep the beginning ("i feel ..."), drop the tail
