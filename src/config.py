"""Project-wide settings: paths, random seed, genre subsets and feature lists.

Change things here, not inside the individual modules, so every member works
with the same data, the same folds and the same colours.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The Kaggle file goes here (see README). SGM_DATA (or run_all.py --data) overrides it.
DATA_RAW = Path(os.environ.get("SGM_DATA", ROOT / "data" / "raw" / "dataset.csv"))
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 42
N_FOLDS = 5

# Two fixed experiments. Labels must match the track_genre column exactly.
SUBSETS = {
    "easy": ["classical", "heavy-metal", "hip-hop", "edm",
             "jazz", "country", "latin", "ambient"],
    "hard": ["rock", "alt-rock", "indie", "punk", "grunge", "hard-rock"],
}

# Features used by every model. popularity is left out on purpose: it is not
# an audio property. key and time_signature are categorical codes with little
# genre signal; they are inspected in the EDA but not used in the models.
CONTINUOUS = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
]
BINARY = ["mode", "explicit"]
FEATURES = CONTINUOUS + BINARY

# Columns that must exist in the raw Kaggle file.
RAW_REQUIRED = [
    "track_id", "artists", "album_name", "track_name", "popularity",
    "duration_ms", "explicit", "danceability", "energy", "key", "loudness",
    "mode", "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "time_signature", "track_genre",
]

# Fixed colour per genre so every figure in the slides matches.
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def genre_colors(subset):
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(SUBSETS[subset])}


def fast_mode():
    """Smaller grids and samples for a quick check run (run_all.py --fast)."""
    return os.environ.get("SGM_FAST", "0") == "1"
