"""Step 5 - Clustering. Lecture DM3 Clustering.

Owners: K-means and AHC - Nguyen Sy Nam; DBSCAN and SOM - Vu Anh Quan.

The genre labels are NEVER given to the algorithms. They are only used
afterwards, by the external indices, to ask: do the clusters match the genres?

Feature spaces: 'full' = 12 standardised features; 'pca' = the PCA components
that keep 90% of the variance (from dim_reduction.py).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from . import config
from .dim_reduction import pca_scratch, pca_transform, standardise
from .metrics import contingency, davies_bouldin, evaluate, nmi, quantization_error
from .utils import load_json, load_subset, log, save_csv, save_fig, stratified_sample


# ------------------------------------------------------------------ K-means
def kmeans_scratch(X, K, n_init=10, max_iter=300, tol=1e-6, seed=config.SEED):
    """K-means exactly as the DM3 pseudocode: random prototypes, assign each
    point to the nearest prototype, move each prototype to the mean of its
    points, repeat until the prototypes stop moving. Best of n_init runs."""
    rng = np.random.default_rng(seed)
    x2 = (X ** 2).sum(axis=1)[:, None]
    best = None
    for _ in range(n_init):
        W = X[rng.choice(len(X), K, replace=False)].copy()
        for _ in range(max_iter):
            d2 = x2 - 2 * X @ W.T + (W ** 2).sum(axis=1)[None, :]
            labels = d2.argmin(axis=1)
            W_new = np.vstack([X[labels == k].mean(axis=0) if np.any(labels == k)
                               else X[rng.integers(len(X))] for k in range(K)])
            shift = np.abs(W_new - W).max()
            W = W_new
            if shift < tol:
                break
        sse = float(np.maximum(d2[np.arange(len(X)), labels], 0).sum())
        if best is None or sse < best[2]:
            best = (labels, W, sse)
    return best


# --------------------------------------------------------------------- SOM
def som_scratch(X, rows=10, cols=10, epochs=20, alpha0=0.5, alpha_end=0.01,
                sigma_end=0.5, seed=config.SEED):
    """Self-organizing map (DM3): every node has a prototype; for each input
    the best matching unit (BMU) and its map neighbours move towards it.
    The neighbourhood is a Gaussian kernel whose width shrinks over time."""
    rng = np.random.default_rng(seed)
    W = X[rng.choice(len(X), rows * cols, replace=False)].copy()
    grid = np.array([(r, c) for r in range(rows) for c in range(cols)], dtype=float)
    sigma0 = max(rows, cols) / 2.0
    total = epochs * len(X)
    t = 0
    qe = []
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            frac = t / total
            alpha = alpha0 * (alpha_end / alpha0) ** frac
            sigma = sigma0 * (sigma_end / sigma0) ** frac
            bmu = np.argmin(((W - X[i]) ** 2).sum(axis=1))
            h = np.exp(-((grid - grid[bmu]) ** 2).sum(axis=1) / (2 * sigma ** 2))
            W += alpha * h[:, None] * (X[i] - W)
            t += 1
        bmus = som_bmus(X, W)
        qe.append(float(np.linalg.norm(X - W[bmus], axis=1).mean()))
    return W, grid, qe


def som_bmus(X, W):
    d2 = (X ** 2).sum(1)[:, None] - 2 * X @ W.T + (W ** 2).sum(1)[None, :]
    return d2.argmin(axis=1)


# ------------------------------------------------------------- helpers
def k_distance_knee(X, k):
    """Sorted distance to the k-th neighbour, and the knee of that curve
    (the point farthest from the straight line joining its ends)."""
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    d = np.sort(nn.kneighbors(X)[0][:, -1])
    x = np.linspace(0, 1, len(d))
    y = (d - d.min()) / (d.max() - d.min())
    knee = int(np.argmax(np.abs(y - x)))
    return d, float(d[knee])


def plot_contingency(true, pred, genres, title, name, subset):
    n, b, c = contingency(true, pred)
    order_rows = [list(b).index(g) for g in genres if g in b]
    n = n[order_rows]
    col_order = np.lexsort((-n.max(axis=0), n.argmax(axis=0)))
    n = n[:, col_order]
    share = n / n.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(0.55 * n.shape[1] + 3, 0.45 * len(genres) + 1.6))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(genres)), [g for g in genres if g in b])
    ax.set_xticks(range(n.shape[1]), [str(c[k]) for k in col_order])
    ax.set_xlabel("cluster")
    for i in range(n.shape[0]):
        for j in range(n.shape[1]):
            if n[i, j]:
                ax.text(j, i, n[i, j], ha="center", va="center", fontsize=6,
                        color="white" if share[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="share of the genre's tracks")
    ax.set_title(title)
    save_fig(fig, name, subset)


def run_subset(subset):
    fast = config.fast_mode()
    df, X, y = load_subset(subset)
    genres = config.SUBSETS[subset]
    K = len(genres)
    Z = standardise(X)
    k90 = load_json("pca_summary", subset)["k90"]
    comps, _, mean = pca_scratch(Z)
    spaces = {"full": Z, "pca": pca_transform(Z, comps, mean, k90)}
    rows, labels_store = [], {}

    def record(algo, space, labels, Xeval, ytrue, note=""):
        res = evaluate(Xeval, ytrue, labels)
        rows.append({"algorithm": algo, "space": space, "note": note, **res})
        return res

    # ----------------------------------------------------------- K-means
    n_init = 3 if fast else 10
    for space, S in spaces.items():
        lab, W, sse = kmeans_scratch(S, K, n_init=n_init)
        record("K-means (own code)", space, lab, S, y)
        labels_store[("K-means", space)] = lab
        if space == "full":
            sk = KMeans(K, init="random", n_init=n_init, random_state=config.SEED).fit(S)
            agreement = pd.DataFrame([{
                "sse_own": sse, "sse_sklearn": sk.inertia_,
                "nmi_between_own_and_sklearn": nmi(lab, sk.labels_)}])
            save_csv(agreement.round(4), "kmeans_own_vs_sklearn", subset)
    log(f"[{subset}] K-means done (NMI full = {rows[0]['nmi']:.3f})")

    # K scan: elbow on the quantization error + Davies-Bouldin
    ks = range(2, 11) if fast else range(2, 16)
    scan = []
    for k in ks:
        lab, W, sse = kmeans_scratch(Z, k, n_init=3 if fast else 5)
        scan.append({"K": k, "sse": sse, "quantization_error": quantization_error(Z, lab),
                     "davies_bouldin": davies_bouldin(Z, lab), "nmi_vs_genres": nmi(y, lab)})
    scan = pd.DataFrame(scan)
    save_csv(scan.round(4), "kmeans_k_scan", subset)
    fig, ax1 = plt.subplots(figsize=(7, 3.8))
    ax1.plot(scan["K"], scan["quantization_error"], "o-", color="#1f77b4")
    ax1.set_xlabel("K")
    ax1.set_ylabel("intra-class error (quantization)", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(scan["K"], scan["davies_bouldin"], "s--", color="#d62728")
    ax2.set_ylabel("Davies-Bouldin (lower = better)", color="#d62728")
    ax1.axvline(K, color="grey", ls=":")
    ax1.set_title(f"Choosing K for K-means ({subset}); dotted line = number of genres")
    save_fig(fig, "kmeans_choose_k", subset)

    # stability over random starts (the lecture: run many times)
    seeds = range(8 if fast else 20)
    runs = [kmeans_scratch(Z, K, n_init=1, seed=s)[0] for s in seeds]
    pair = [nmi(a, b) for a, b in itertools.combinations(runs, 2)]
    save_csv(pd.DataFrame([{"runs": len(runs), "mean_pairwise_nmi": np.mean(pair),
                            "min_pairwise_nmi": np.min(pair)}]).round(4),
             "kmeans_stability", subset)

    # --------------------------------------------------------------- AHC
    sample = stratified_sample(y, 1500 if fast else 3000)
    for space, S in spaces.items():
        for method in ["single", "complete"]:
            Lk = linkage(S[sample], method=method)
            lab = fcluster(Lk, K, criterion="maxclust")
            record(f"AHC {method} linkage", space, lab, S[sample], y[sample],
                   note=f"sample of {len(sample)}")
            if space == "full":
                sizes = np.sort(np.bincount(lab)[1:])[::-1]
                save_csv(pd.DataFrame({"cluster_rank": range(1, len(sizes) + 1), "size": sizes}),
                         f"ahc_{method}_cluster_sizes", subset)
                fig, ax = plt.subplots(figsize=(8, 3.6))
                dendrogram(Lk, truncate_mode="lastp", p=30, ax=ax, no_labels=True,
                           color_threshold=Lk[-(K - 1), 2])
                ax.set_title(f"AHC {method} linkage ({subset}, {len(sample)} tracks, "
                             f"largest cluster = {sizes[0]} tracks)")
                ax.set_ylabel("merge distance")
                save_fig(fig, f"ahc_{method}_dendrogram", subset)
    log(f"[{subset}] AHC done")

    # Genre family tree: AHC on the genre centroids
    cent = np.vstack([Z[y == g].mean(axis=0) for g in genres])
    Lg = linkage(cent, method="complete")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    dendrogram(Lg, labels=genres, ax=ax, leaf_rotation=30)
    ax.set_ylabel("distance between genre centroids")
    ax.set_title(f"Genre family tree: complete-linkage AHC on genre centroids ({subset})")
    save_fig(fig, "genre_family_tree", subset)
    dist = pd.DataFrame(np.linalg.norm(cent[:, None] - cent[None], axis=2), index=genres, columns=genres)
    save_csv(dist.round(3), "genre_centroid_distances", subset, index=True)

    # ------------------------------------------------------------ DBSCAN
    S = spaces["pca"]
    min_pts = 2 * S.shape[1]
    kd, eps_knee = k_distance_knee(S, min_pts)
    grid = []
    for q in [80, 85, 90, 92.5, 95, 97.5]:
        eps = float(np.percentile(kd, q))
        lab = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(S)
        r = evaluate(S, y, lab)
        grid.append({"eps_percentile": q, "eps": eps, **r})
    save_csv(pd.DataFrame(grid).round(4), "dbscan_eps_sensitivity", subset)
    lab = DBSCAN(eps=eps_knee, min_samples=min_pts).fit_predict(S)
    res = record("DBSCAN", "pca", lab, S, y)
    labels_store[("DBSCAN", "pca")] = lab
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(kd)
    ax.axhline(eps_knee, color="#d62728", ls="--", label=f"knee: eps = {eps_knee:.2f}")
    ax.set_xlabel("points sorted by distance")
    ax.set_ylabel(f"distance to {min_pts}-th neighbour")
    ax.set_title(f"Choosing eps for DBSCAN, minPts = {min_pts} ({subset})")
    ax.legend()
    save_fig(fig, "dbscan_k_distance", subset)
    log(f"[{subset}] DBSCAN: {res['n_clusters']} clusters, {res['noise_share']*100:.1f}% noise")

    # --------------------------------------------------------------- SOM
    rows_, cols_ = (6, 6) if fast else (10, 10)
    epochs = 5 if fast else 20
    for space in ["full"]:
        S = spaces[space]
        W, grid_xy, qe = som_scratch(S, rows_, cols_, epochs)
        bmus = som_bmus(S, W)
        # two-level clustering: group the map nodes into K clusters with K-means
        node_lab, _, _ = kmeans_scratch(W, K, n_init=10)
        lab = node_lab[bmus]
        record("SOM + K-means on nodes", space, lab, S, y)
        labels_store[("SOM", space)] = lab
        save_csv(pd.DataFrame({"epoch": range(1, len(qe) + 1), "mean_quantization_error": qe}).round(4),
                 "som_training", subset)
        _plot_som(subset, y, bmus, W, rows_, cols_, genres)
    log(f"[{subset}] SOM done")

    # ---------------------------------------------------------- scorecard
    card = pd.DataFrame(rows)
    card["note"] = card["note"].replace("", "all tracks")
    save_csv(card.round(4), "clustering_scorecard", subset)
    full_cov = card[card["note"] == "all tracks"].copy()
    best = full_cov.sort_values("nmi", ascending=False).iloc[0]
    key = ("K-means" if best["algorithm"].startswith("K-means") else
           "DBSCAN" if best["algorithm"] == "DBSCAN" else "SOM", best["space"])
    best_lab = labels_store[key]
    pd.DataFrame({"row": np.arange(len(y)), "track_genre": y, "cluster": best_lab}).to_csv(
        config.RESULTS / subset / "best_clustering_labels.csv", index=False)
    (config.RESULTS / subset / "best_clustering.txt").write_text(
        f"{best['algorithm']} ({best['space']}), NMI = {round(best['nmi'], 4):.3f}")
    plot_contingency(y, best_lab, genres,
                     f"Genres vs clusters: {best['algorithm']} ({best['space']}), NMI = {best['nmi']:.2f}",
                     "best_clustering_contingency", subset)
    plot_contingency(y, labels_store[("K-means", "full")], genres,
                     f"Genres vs K-means clusters ({subset})", "kmeans_contingency", subset)

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    lbl = card["algorithm"] + "\n(" + card["space"] + ")"
    x = np.arange(len(card))
    ax.bar(x - 0.2, card["nmi"], 0.4, label="NMI")
    ax.bar(x + 0.2, card["rand"], 0.4, label="Rand")
    ax.set_xticks(x, lbl, rotation=40, ha="right", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title(f"Do the clusters match the genres? ({subset})")
    ax.legend()
    save_fig(fig, "clustering_scorecard", subset)
    log(f"[{subset}] best clustering: {best['algorithm']} ({best['space']}) NMI = {best['nmi']:.3f}")

    long = []
    for _, r in card.iterrows():
        for m in ["nmi", "rand", "jaccard", "accuracy", "davies_bouldin", "dunn"]:
            long.append({"subset": subset, "step": "clustering", "method": r["algorithm"],
                         "setting": r["note"], "feature_set": r["space"],
                         "metric": m, "mean": r[m], "std": np.nan})
    return long


def _plot_som(subset, y, bmus, W, rows, cols, genres):
    colors = config.genre_colors(subset)
    n_nodes = rows * cols
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for node in range(n_nodes):
        r, c = divmod(node, cols)
        hits = y[bmus == node]
        if len(hits) == 0:
            continue
        vals, cnt = np.unique(hits, return_counts=True)
        g = vals[cnt.argmax()]
        purity = cnt.max() / len(hits)
        ax.scatter(c, rows - 1 - r, s=40 + 600 * len(hits) / np.bincount(bmus).max(),
                   color=colors[g], alpha=0.3 + 0.7 * purity, edgecolor="k", lw=0.3)
    ax.set_xlim(-0.7, cols - 0.3)
    ax.set_ylim(-0.7, rows - 0.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("SOM hit map: colour = majority genre,\nsize = tracks, faded = mixed node")
    ax.legend(handles=[Patch(color=colors[g], label=g) for g in genres],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, frameon=False)
    # U-matrix: mean distance from each node to its grid neighbours
    U = np.zeros((rows, cols))
    Wg = W.reshape(rows, cols, -1)
    for r in range(rows):
        for c in range(cols):
            nb = [Wg[rr, cc] for rr, cc in [(r-1, c), (r+1, c), (r, c-1), (r, c+1)]
                  if 0 <= rr < rows and 0 <= cc < cols]
            U[r, c] = np.mean([np.linalg.norm(Wg[r, c] - v) for v in nb])
    im = axes[1].imshow(U, cmap="bone_r")
    axes[1].set_title("U-matrix: dark ridges = borders between groups")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(im, ax=axes[1])
    fig.suptitle(f"Self-organizing map, {rows}x{cols} nodes ({subset})")
    fig.tight_layout()
    save_fig(fig, "som_maps", subset)


def run(subsets=("easy", "hard")):
    out = []
    for s in subsets:
        out += run_subset(s)
    return out
