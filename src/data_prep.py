"""Step 1 - Data preparation (owner: Nguyen Phu Nam Hai). Lectures DM1, DM2.

* load and check the raw Kaggle file
* clean impossible values and missing rows
* build the easy and hard genre subsets, removing duplicate songs
* create the shared folds (stratified by genre, grouped by song)
* compare no scaling vs min-max vs z-score with k-NN
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from . import config
from .utils import cv_evaluate, log, long_rows, save_csv


def load_raw(path=config.DATA_RAW):
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}.\nDownload dataset.csv from "
            "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset "
            "and put it in data/raw/.")
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    missing = [c for c in config.RAW_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Columns missing from the raw file: {missing}")
    return df


def _norm(s):
    return s.astype(str).str.lower().str.strip()


def clean(df):
    """Remove rows that cannot be used. Returns the cleaned frame and a log."""
    steps = [("raw rows", len(df))]
    df = df.dropna(subset=config.RAW_REQUIRED).copy()
    steps.append(("after dropping rows with missing values", len(df)))
    df = df[(df["duration_ms"] > 0) & (df["tempo"] > 0)]
    steps.append(("after dropping duration = 0 or tempo = 0", len(df)))
    df["duration_min"] = df["duration_ms"] / 60000.0
    df["explicit"] = df["explicit"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    df["mode"] = df["mode"].astype(int)
    df["primary_artist"] = _norm(df["artists"].str.split(";").str[0])
    df["song_key"] = _norm(df["artists"]) + " | " + _norm(df["track_name"])
    return df, steps


def build_subset(df, genres):
    """Keep the chosen genres and make every song appear once, with one label."""
    available = set(df["track_genre"].unique())
    unknown = [g for g in genres if g not in available]
    if unknown:
        raise ValueError(f"Genres not found in track_genre: {unknown}.\n"
                         f"Available: {sorted(available)}")
    sub = df[df["track_genre"].isin(genres)].copy()
    steps = [("rows in chosen genres", len(sub))]

    # Same song listed under two or more of the chosen genres -> label is
    # ambiguous, drop every copy. A "song" is artist + title, so a single and
    # an album version with different track_ids count as the same song.
    n_genres = sub.groupby("song_key")["track_genre"].nunique()
    multi = n_genres[n_genres > 1].index
    sub = sub[~sub["song_key"].isin(multi)]
    steps.append((f"after removing {len(multi)} songs listed under several genres", len(sub)))

    # Same song twice inside one genre -> keep the first copy.
    sub = sub.drop_duplicates(subset="song_key", keep="first")
    steps.append(("after removing repeated copies of the same song", len(sub)))
    return sub.reset_index(drop=True), steps


def add_folds(sub):
    """Shared folds used by every model in the project.

    fold: stratified by genre, grouped by song (no song in train and test).
    artist_fold: grouped by primary artist (used to test the 'artist effect').
    """
    y = sub["track_genre"].to_numpy()
    for col, groups in [("fold", sub["song_key"]), ("artist_fold", sub["primary_artist"])]:
        sgkf = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True,
                                    random_state=config.SEED)
        fold = np.empty(len(sub), dtype=int)
        for f, (_, te) in enumerate(sgkf.split(np.zeros(len(sub)), y, groups)):
            fold[te] = f
        sub[col] = fold
    return sub


def scaling_comparison(subset, sub):
    """DM2: does the choice of normalisation change a distance-based model?"""
    X = sub[config.FEATURES].to_numpy(dtype=float)
    y = sub["track_genre"].to_numpy()
    folds = sub["fold"].to_numpy()
    scalers = {"none": FunctionTransformer(), "min-max": MinMaxScaler(),
               "z-score": StandardScaler()}
    rows, long = [], []
    for name, scaler in scalers.items():
        res = cv_evaluate(make_pipeline(scaler, KNeighborsClassifier(n_neighbors=15)),
                          X, y, folds, with_scores=False)
        s = res["summary"]
        rows.append({"scaling": name, "accuracy": s["accuracy"],
                     "accuracy_std": s["accuracy_std"]})
        long += long_rows(subset, "prep", "kNN(k=15)", f"scaling={name}", "full", s)
    table = pd.DataFrame(rows)
    save_csv(table, "scaling_comparison", subset)
    return table, long


def run(subsets=("easy", "hard")):
    log("Loading raw data")
    raw = load_raw()
    df, clean_log = clean(raw)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    # Full cleaned table (all 125 genres) for the recommender demo.
    df[["track_id", "artists", "track_name", "track_genre", "popularity", "song_key"]
       + config.FEATURES].to_csv(config.DATA_PROCESSED / "all_genres.csv", index=False)
    save_csv(pd.DataFrame(clean_log, columns=["step", "rows"]), "cleaning_log")
    save_csv(raw["track_genre"].value_counts().rename_axis("genre").reset_index(name="tracks"),
             "raw_genre_counts")

    long = []
    for subset in subsets:
        sub, steps = build_subset(df, config.SUBSETS[subset])
        sub = add_folds(sub)
        cols = (["track_id", "artists", "primary_artist", "track_name", "song_key",
                 "track_genre", "popularity", "key", "time_signature"]
                + config.FEATURES + ["fold", "artist_fold"])
        sub[cols].to_csv(config.DATA_PROCESSED / f"{subset}.csv", index=False)
        save_csv(pd.DataFrame(steps, columns=["step", "rows"]), "subset_log", subset)
        counts = sub["track_genre"].value_counts().rename_axis("genre").reset_index(name="tracks")
        save_csv(counts, "genre_counts", subset)

        # Leakage check: no song may appear in two different folds.
        assert sub.groupby("song_key")["fold"].nunique().max() == 1
        log(f"[{subset}] {len(sub)} tracks, {sub['track_genre'].nunique()} genres; "
            f"smallest genre {counts['tracks'].min()} tracks")
        table, rows = scaling_comparison(subset, sub)
        long += rows
        log(f"[{subset}] scaling comparison (kNN k=15):\n{table.round(3).to_string(index=False)}")
    return long
