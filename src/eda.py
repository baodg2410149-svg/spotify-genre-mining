"""Step 2 - Exploratory data analysis (owner: Nguyen Phu Nam Hai). Lectures DM2, DM3.

Figures for the slides:
* genre_counts            how many tracks per genre after cleaning
* feature_boxplots        distribution of each feature per genre
* genre_fingerprint       mean of each feature per genre (z-scored) - the
                          quickest way to see which features separate genres
* correlation_matrix      Pearson correlation between features
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .utils import load_subset, log, save_csv, save_fig


def _heatmap(ax, mat, row_labels, col_labels, cmap="RdBu_r", vmin=-1, vmax=1, fmt="{:.2f}"):
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if abs(mat[i, j]) > 0.6 * max(abs(vmin), abs(vmax)) else "black")
    return im


def run_subset(subset):
    df, X, y = load_subset(subset)
    genres = config.SUBSETS[subset]
    colors = config.genre_colors(subset)

    # 1. tracks per genre
    counts = df["track_genre"].value_counts().reindex(genres)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(counts.index, counts.values, color=[colors[g] for g in counts.index])
    ax.set_ylabel("tracks after cleaning")
    ax.set_title(f"Tracks per genre ({subset} set, n = {len(df)})")
    ax.tick_params(axis="x", rotation=30)
    save_fig(fig, "genre_counts", subset)

    # 2. per-genre box plots
    feats = config.CONTINUOUS
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5))
    for ax, f in zip(axes.ravel(), feats):
        data = [df.loc[df["track_genre"] == g, f] for g in genres]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, g in zip(bp["boxes"], genres):
            patch.set_facecolor(colors[g])
            patch.set_alpha(0.8)
        ax.set_title(f)
        ax.set_xticks(range(1, len(genres) + 1), genres, rotation=60, fontsize=7)
    fig.suptitle(f"Feature distributions per genre ({subset} set)")
    fig.tight_layout()
    save_fig(fig, "feature_boxplots", subset)

    # 3. genre fingerprint: per-genre mean of standardised features
    Z = (df[config.FEATURES] - df[config.FEATURES].mean()) / df[config.FEATURES].std()
    Z["track_genre"] = df["track_genre"]
    finger = Z.groupby("track_genre")[config.FEATURES].mean().reindex(genres)
    save_csv(finger.round(3), "genre_fingerprint", subset, index=True)
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(genres) + 1.8))
    im = _heatmap(ax, finger.to_numpy(), genres, config.FEATURES, vmin=-1.5, vmax=1.5)
    fig.colorbar(im, ax=ax, label="mean z-score")
    ax.set_title(f"Genre fingerprint: average standardised feature value ({subset} set)")
    save_fig(fig, "genre_fingerprint", subset)

    # 4. correlation matrix
    corr = df[config.FEATURES].corr()
    save_csv(corr.round(3), "correlation_matrix", subset, index=True)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = _heatmap(ax, corr.to_numpy(), config.FEATURES, config.FEATURES)
    fig.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title(f"Feature correlation ({subset} set)")
    save_fig(fig, "correlation_matrix", subset)

    # strongest correlated pairs, for the slide text
    pairs = []
    for i, a in enumerate(config.FEATURES):
        for b in config.FEATURES[i + 1:]:
            pairs.append({"feature_a": a, "feature_b": b, "r": corr.loc[a, b]})
    pairs = pd.DataFrame(pairs).sort_values("r", key=np.abs, ascending=False)
    save_csv(pairs.round(3), "top_correlations", subset)

    # 5. categorical codes we left out of the models: how much do they vary by genre?
    for col in ["key", "time_signature"]:
        tab = pd.crosstab(df["track_genre"], df[col], normalize="index").reindex(genres)
        save_csv(tab.round(3), f"{col}_share_by_genre", subset, index=True)
    log(f"[{subset}] EDA figures saved; top correlation: "
        f"{pairs.iloc[0]['feature_a']} vs {pairs.iloc[0]['feature_b']} (r = {pairs.iloc[0]['r']:.2f})")


def run(subsets=("easy", "hard")):
    for s in subsets:
        run_subset(s)
    return []
