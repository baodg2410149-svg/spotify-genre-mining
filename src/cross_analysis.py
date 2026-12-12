"""Step 7 - Cross-analysis (owner: Chu Ngoc Minh Khoi). Links Data Mining and
Machine Learning: do clustering and classification find the SAME genres hard?

For every pair of genres (g, h):
  co-clustering rate  s(g,h) = sum_k n(g,k) n(h,k) / (n(g) n(h))
      = chance that a random track of g and a random track of h fall in the
        same cluster (from the best clustering, which never saw labels)
  confusion rate      c(g,h) = (C[g,h] + C[h,g]) / 2, with C the row-normalised
        confusion matrix of the best classifier
Then the Pearson correlation between s and c over all pairs (DM3 statistics).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from . import config
from .metrics import contingency
from .utils import log, save_csv, save_fig


def run_subset(subset):
    genres = config.SUBSETS[subset]
    res_dir = config.RESULTS / subset
    clus = pd.read_csv(res_dir / "best_clustering_labels.csv")
    cm = pd.read_csv(res_dir / "best_classifier_confusion.csv", index_col=0).reindex(
        index=genres, columns=genres)
    C = cm.to_numpy(dtype=float)
    C = C / C.sum(axis=1, keepdims=True)

    n, b, _ = contingency(clus["track_genre"].to_numpy(), clus["cluster"].to_numpy())
    n = n[[list(b).index(g) for g in genres]].astype(float)
    sizes = n.sum(axis=1)

    rows = []
    for i, j in itertools.combinations(range(len(genres)), 2):
        s = (n[i] * n[j]).sum() / (sizes[i] * sizes[j])
        c = (C[i, j] + C[j, i]) / 2
        rows.append({"genre_a": genres[i], "genre_b": genres[j],
                     "co_clustering_rate": s, "confusion_rate": c})
    pairs = pd.DataFrame(rows)
    r, p = pearsonr(pairs["co_clustering_rate"], pairs["confusion_rate"])
    pairs = pairs.sort_values("confusion_rate", ascending=False)
    save_csv(pairs.round(4), "genre_pair_difficulty", subset)

    top_c = pairs.nlargest(5, "confusion_rate")[["genre_a", "genre_b", "confusion_rate"]]
    top_s = pairs.nlargest(5, "co_clustering_rate")[["genre_a", "genre_b", "co_clustering_rate"]]
    overlap = len({tuple(x) for x in top_c[["genre_a", "genre_b"]].to_numpy()} &
                  {tuple(x) for x in top_s[["genre_a", "genre_b"]].to_numpy()})
    side = pd.concat([top_c.reset_index(drop=True).add_prefix("classifier_"),
                      top_s.reset_index(drop=True).add_prefix("clustering_")], axis=1)
    save_csv(side.round(4), "top5_hard_pairs_side_by_side", subset)

    # per genre: how coherent is the genre as a cluster vs how well is it classified
    coherence = n.max(axis=1) / sizes
    recall = np.diag(C)
    per_genre = pd.DataFrame({"genre": genres, "cluster_coherence": coherence, "classifier_recall": recall})
    r2, p2 = pearsonr(coherence, recall) if len(genres) > 2 else (np.nan, np.nan)
    save_csv(per_genre.round(4), "per_genre_coherence_vs_recall", subset)

    summary = {"subset": subset, "pairs": len(pairs), "pearson_r_pairs": r, "p_value_pairs": p,
               "top5_overlap": overlap, "pearson_r_genres": r2, "p_value_genres": p2,
               "best_clustering": (res_dir / "best_clustering.txt").read_text(),
               "best_classifier": (res_dir / "best_classifier.txt").read_text()}

    # figure: scatter of the genre pairs
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    ax.scatter(pairs["co_clustering_rate"], pairs["confusion_rate"], color="#1f77b4")
    for _, row in pairs.nlargest(4, "confusion_rate").iterrows():
        ax.annotate(f"{row.genre_a} / {row.genre_b}", (row.co_clustering_rate, row.confusion_rate),
                    fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("co-clustering rate (clustering, no labels)")
    ax.set_ylabel("confusion rate (best classifier)")
    ax.set_title(f"Genre pairs: Pearson r = {r:.2f} (p = {p:.3g})")
    ax = axes[1]
    colors = config.genre_colors(subset)
    for _, row in per_genre.iterrows():
        ax.scatter(row.cluster_coherence, row.classifier_recall, color=colors[row.genre], s=60)
        ax.annotate(row.genre, (row.cluster_coherence, row.classifier_recall), fontsize=8,
                    xytext=(4, 2), textcoords="offset points")
    ax.set_xlabel("cluster coherence (share in its main cluster)")
    ax.set_ylabel("classifier recall")
    ax.set_title(f"Genres: r = {r2:.2f}")
    fig.suptitle(f"Do clustering and classification struggle with the same genres? ({subset})")
    fig.tight_layout()
    save_fig(fig, "cross_analysis", subset)
    log(f"[{subset}] cross-analysis: r(pairs) = {r:.2f}, top-5 overlap = {overlap}/5")
    return summary


def easy_vs_hard(summaries):
    """One figure comparing the two subsets (best NMI and best accuracy)."""
    save_csv(pd.DataFrame(summaries).round(4), "cross_analysis_summary")
    rows = []
    for subset in config.SUBSETS:
        d = config.RESULTS / subset
        if not (d / "clustering_scorecard.csv").exists() or not (d / "best_models_summary.csv").exists():
            continue
        card = pd.read_csv(d / "clustering_scorecard.csv")
        best = pd.read_csv(d / "best_models_summary.csv")
        rows.append({"subset": subset, "genres": len(config.SUBSETS[subset]),
                     "chance_accuracy": 1 / len(config.SUBSETS[subset]),
                     "best_clustering_nmi": card["nmi"].max(),
                     "best_classifier_accuracy": best["acc_full"].max(),
                     "best_classifier_auc": best["auc_macro_ovr"].max()})
    if len(rows) < 2:
        return
    t = pd.DataFrame(rows)
    save_csv(t.round(4), "easy_vs_hard")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(t))
    ax.bar(x - 0.27, t["best_clustering_nmi"], 0.27, label="best clustering NMI")
    ax.bar(x, t["best_classifier_accuracy"], 0.27, label="best classifier accuracy")
    ax.bar(x + 0.27, t["chance_accuracy"], 0.27, label="chance accuracy", color="#bbbbbb")
    ax.set_xticks(x, [f"{s} set\n({g} genres)" for s, g in zip(t.subset, t.genres)])
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Easy vs hard genres: where audio features stop working")
    save_fig(fig, "easy_vs_hard")


def run(subsets=("easy", "hard")):
    summaries = [run_subset(s) for s in subsets]
    easy_vs_hard(summaries)
    return []
