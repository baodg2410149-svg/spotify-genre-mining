"""Step 3 - PCA and SVD (owner: Bui Tuan Nghia). Lecture DM3 Statistics & PCA.

PCA is written from the lecture: centre the data, build the covariance
matrix, take its eigenvectors, sort by eigenvalue. The result is checked
against SVD of the centred data and against scikit-learn.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from . import config
from .utils import load_subset, log, save_csv, save_fig, save_json, stratified_sample


def standardise(X):
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)


def pca_scratch(X):
    """Eigen-decomposition of the covariance matrix (DM3).

    Returns (components [d x d, columns = PCs], eigenvalues, mean)."""
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = Xc.T @ Xc / (len(X) - 1)
    eigval, eigvec = np.linalg.eigh(cov)          # symmetric matrix -> eigh
    order = np.argsort(eigval)[::-1]
    eigval, eigvec = eigval[order], eigvec[:, order]
    # fix the sign so results are reproducible (largest loading positive)
    signs = np.sign(eigvec[np.abs(eigvec).argmax(axis=0), range(eigvec.shape[1])])
    return eigvec * signs, eigval, mean


def pca_transform(X, components, mean, k):
    return (X - mean) @ components[:, :k]


def n_components_for(ratio_cum, target):
    return int(np.searchsorted(ratio_cum, target) + 1)


def run_subset(subset):
    df, X, y = load_subset(subset)
    Z = standardise(X)
    comps, eigval, mean = pca_scratch(Z)
    ratio = eigval / eigval.sum()
    cum = np.cumsum(ratio)
    k80, k90 = n_components_for(cum, 0.80), n_components_for(cum, 0.90)

    # Check 1: SVD of the centred data gives the same variances (DM3: SVD)
    Zc = Z - Z.mean(axis=0)
    s = np.linalg.svd(Zc, compute_uv=False)
    svd_eig = s ** 2 / (len(Z) - 1)
    # Check 2: scikit-learn
    sk = PCA().fit(Z)
    check = {
        "max_abs_diff_eigenvalues_vs_svd": float(np.max(np.abs(svd_eig - eigval))),
        "max_abs_diff_ratio_vs_sklearn": float(np.max(np.abs(sk.explained_variance_ratio_ - ratio))),
    }

    table = pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(ratio))],
                          "eigenvalue": eigval, "explained_ratio": ratio,
                          "cumulative_ratio": cum})
    save_csv(table.round(4), "pca_explained", subset)
    loadings = pd.DataFrame(comps[:, :4], index=config.FEATURES,
                            columns=["PC1", "PC2", "PC3", "PC4"])
    save_csv(loadings.round(3), "pca_loadings", subset, index=True)
    save_json({"k80": k80, "k90": k90, **check}, "pca_summary", subset)

    # scree + cumulative
    fig, ax = plt.subplots(figsize=(7, 3.8))
    idx = np.arange(1, len(ratio) + 1)
    ax.bar(idx, ratio, color="#1f77b4", label="explained variance")
    ax.plot(idx, cum, "o-", color="#d62728", label="cumulative")
    for t, k in [(0.8, k80), (0.9, k90)]:
        ax.axhline(t, ls="--", lw=0.8, color="grey")
        ax.text(len(ratio) + 0.3, t, f"{int(t*100)}% -> {k} PCs", va="center", fontsize=8)
    ax.set_xticks(idx)
    ax.set_xlabel("principal component")
    ax.set_ylabel("share of variance")
    ax.set_title(f"PCA scree plot ({subset} set): {k90} of {len(ratio)} components keep 90%")
    ax.legend(loc="center right")
    save_fig(fig, "pca_scree", subset)

    # loadings heatmap
    fig, ax = plt.subplots(figsize=(5, 5.5))
    m = loadings.to_numpy()
    im = ax.imshow(m, cmap="RdBu_r", vmin=-0.7, vmax=0.7, aspect="auto")
    ax.set_xticks(range(4), loadings.columns)
    ax.set_yticks(range(len(config.FEATURES)), config.FEATURES)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title(f"What each component measures ({subset})")
    save_fig(fig, "pca_loadings", subset)

    # 2-D projection coloured by genre
    P = pca_transform(Z, comps, mean, 2)
    sample = stratified_sample(y, 4000)
    colors = config.genre_colors(subset)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for g in config.SUBSETS[subset]:
        m = sample[y[sample] == g]
        ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.5, color=colors[g], label=g)
    ax.set_xlabel(f"PC1 ({ratio[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ratio[1]*100:.1f}%)")
    ax.set_title(f"Tracks projected on the first two components ({subset})")
    ax.legend(markerscale=3, fontsize=8, ncol=2)
    save_fig(fig, "pca_scatter", subset)

    log(f"[{subset}] PCA: {k80} PCs for 80%, {k90} PCs for 90%; "
        f"PC1 explains {ratio[0]*100:.1f}%; SVD check diff = {check['max_abs_diff_eigenvalues_vs_svd']:.2e}")
    return []


def run(subsets=("easy", "hard")):
    out = []
    for s in subsets:
        out += run_subset(s)
    return out
