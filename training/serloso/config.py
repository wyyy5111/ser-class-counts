"""Global configuration: corpora, label spaces, affective geometry, paths."""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("SERLOSO_ROOT", Path.cwd())).resolve()
OUT = ROOT / "outputs"
FEAT_DIR = OUT / "features"
RUN_DIR = OUT / "runs"
RESULT_DIR = OUT / "results"
TABLE_DIR = OUT / "tables"
FIG_DIR = OUT / "figures"
WHISPER_DIR = ROOT / "Whisper Large-v3"
MANIFEST_PATH = OUT / "manifest.csv"

for _p in (OUT, FEAT_DIR, RUN_DIR, RESULT_DIR, TABLE_DIR, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------
# Canonical label vocabulary (union of all corpora).
EMOTIONS = [
    "anger",
    "boredom",
    "disgust",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

# Rough (valence, arousal) coordinates in [-1, 1].  Used by the
# affect-geometry prior; these are textbook values, not fitted on test data.
EMOTION_VA = {
    "anger": (-0.65, 0.70),
    "boredom": (-0.35, -0.55),
    "disgust": (-0.70, 0.30),
    "fear": (-0.60, 0.75),
    "happiness": (0.80, 0.55),
    "neutral": (0.00, 0.00),
    "sadness": (-0.70, -0.40),
    "surprise": (0.25, 0.80),
}

DATASETS = {
    "BodEMODB": {
        "lang": "bo",
        "dir": "BodEMODB",
        "classes": ["anger", "fear", "happiness", "neutral", "sadness", "surprise"],
        "label_map": {
            "anger": "anger",
            "fear": "fear",
            "happiness": "happiness",
            "neutral": "neutral",
            "sadness": "sadness",
            "surprise": "surprise",
        },
        "split_by": "speaker",
    },
    "EmoDB": {
        "lang": "de",
        "dir": "EmoDB",
        "classes": ["anger", "boredom", "disgust", "fear", "happiness", "neutral", "sadness"],
        "label_map": {
            "anger": "anger",
            "boredom": "boredom",
            "disgust": "disgust",
            "fear": "fear",
            "happiness": "happiness",
            "neutral": "neutral",
            "sadness": "sadness",
        },
        "split_by": "speaker",
    },
    "CASIA": {
        "lang": "zh",
        "dir": "CASIA",
        "classes": ["anger", "fear", "happiness", "neutral", "sadness", "surprise"],
        "label_map": {
            "angry": "anger",
            "fear": "fear",
            "happy": "happiness",
            "neutral": "neutral",
            "sad": "sadness",
            "surprise": "surprise",
        },
        "split_by": "speaker",
    },

}

DATASET_ORDER = ["BodEMODB", "EmoDB", "CASIA"]

# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
WHISPER_LAYERS = [8, 16, 24, 32]  # 1-indexed encoder layers, quartiles
TOKEN_POOL = 32                  # temporal tokens stored per layer
SAMPLE_RATE = 16_000
MAX_SEC = 10.0                   # energy-centred crop for long utterances
PEAK_NORM = 0.95
FEATURE_VERSION = "wlv3-L8-16-24-32-T32-v1"

# ---------------------------------------------------------------------------
# Optimization defaults
# ---------------------------------------------------------------------------
DEFAULT_EPOCHS = 100
DEFAULT_BATCH = 64
DEFAULT_LR = 1e-3
DEFAULT_WD = 1e-2
DEFAULT_SEEDS = [0, 1, 2]
DEFAULT_DROPOUT = 0.3
DEFAULT_DIM = 256
DEFAULT_HEADS = 4
DEFAULT_ENC_LAYERS = 2

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def dataset_classes(dataset: str) -> list[str]:
    return list(DATASETS[dataset]["classes"])


def va_matrix(classes: list[str]):
    """Return (C, 2) valence/arousal coordinates for a class list."""
    import numpy as np

    return np.asarray([EMOTION_VA[c] for c in classes], dtype=np.float32)
