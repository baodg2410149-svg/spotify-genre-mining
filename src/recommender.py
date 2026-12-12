"""Optional demo (owner: Nguyen Phu Nam Hai). Lecture DM2: similarity measures.

Given a song, list the most similar tracks across ALL 125 genres, once with
cosine similarity and once with Euclidean distance on standardised audio
features. Shows k-NN as a recommender (DM1: recommendation systems).

    python -m src.recommender "song title"
"""
import sys

import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from . import config
from .utils import log, save_csv


def load_all():
    path = config.DATA_PROCESSED / "all_genres.csv"
    if not path.exists():
        raise FileNotFoundError("Run the prep step first: python run_all.py --steps prep")
    df = pd.read_csv(path).drop_duplicates("song_key").reset_index(drop=True)
    return df


def recommend(query, n=5, df=None):
    df = load_all() if df is None else df
    hits = df[df["track_name"].str.lower().str.contains(query.lower(), regex=False, na=False)]
    if hits.empty:
        raise ValueError(f"No track title contains '{query}'.")
    seed = hits.sort_values("popularity", ascending=False).index[0]
    Z = StandardScaler().fit_transform(df[config.FEATURES])
    out = []
    for metric in ["cosine", "euclidean"]:
        nn = NearestNeighbors(n_neighbors=n + 1, metric=metric,
                              algorithm="brute" if metric == "cosine" else "auto").fit(Z)
        dist, idx = nn.kneighbors(Z[seed:seed + 1])
        for rank, (d, i) in enumerate(zip(dist[0][1:], idx[0][1:]), start=1):
            out.append({"metric": metric, "rank": rank, "track_name": df.at[i, "track_name"],
                        "artists": df.at[i, "artists"], "genre": df.at[i, "track_genre"],
                        "distance": round(float(d), 4)})
    s = df.loc[seed]
    return s, pd.DataFrame(out)


def run(subsets=("easy",)):
    """Demo for the slides: the most popular track of the first easy-set genre."""
    df = load_all()
    first = config.SUBSETS["easy"][0]
    title = df[df["track_genre"] == first].sort_values("popularity", ascending=False)["track_name"].iloc[0]
    seed, table = recommend(title, df=df)
    table.insert(0, "query", f"{seed['track_name']} - {seed['artists']} ({seed['track_genre']})")
    save_csv(table, "recommender_example")
    log(f"Recommender demo saved for '{seed['track_name']}'")
    return []


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Clair de Lune"
    seed, table = recommend(q)
    print(f"\nQuery: {seed['track_name']} - {seed['artists']} ({seed['track_genre']})\n")
    print(table.to_string(index=False))
