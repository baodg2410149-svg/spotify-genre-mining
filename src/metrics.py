"""Clustering evaluation indices (owner: Vu Anh Quan). Lecture DM3 Clustering.

Written from the lecture formulas; they reproduce the lecture's 10-object
example: Acc = 0.9, MI = 6.954, NMI = 0.563, Rand = 0.711, Jaccard = 0.434.

External (compare clusters C with true labels B):
  accuracy  Acc = 1/N * sum_k max_l n_lk
  MI        sum_l sum_k n_lk log2(N n_lk / (n_Bl n_Ck))   (lecture convention, not divided by N)
  NMI       MI / sqrt( (sum_l n_Bl log2(n_Bl/N)) (sum_k n_Ck log2(n_Ck/N)) )
  Rand      (N00 + N11) / (N00 + N01 + N10 + N11)
  Jaccard   N11 / (N11 + N10 + N01)
Internal (geometry only):
  quantization error  sum_i d(x_i, w_k(i))
  Davies-Bouldin      1/K sum_i max_{j!=i} (mu_i + mu_j) / d(w_i, w_j)
                      (the slide writes 1/N; 1/K is the standard definition)
  Dunn                min_{i!=j} d(w_i, w_j) / max_l diameter(l)
"""
import numpy as np
from scipy.spatial.distance import cdist


def contingency(true, pred):
    """Rows = true labels B_l, columns = clusters C_k."""
    b, bi = np.unique(true, return_inverse=True)
    c, ci = np.unique(pred, return_inverse=True)
    n = np.zeros((len(b), len(c)), dtype=np.int64)
    np.add.at(n, (bi, ci), 1)
    return n, b, c


def accuracy(true, pred):
    n, _, _ = contingency(true, pred)
    return n.max(axis=0).sum() / n.sum()


def mutual_information_sum(true, pred):
    """MI exactly as on the lecture slide (sum, not divided by N)."""
    n, _, _ = contingency(true, pred)
    N = n.sum()
    nb, nc = n.sum(axis=1, keepdims=True), n.sum(axis=0, keepdims=True)
    mask = n > 0
    return float((n[mask] * np.log2(N * n[mask] / (nb @ nc)[mask])).sum())


def mutual_information(true, pred):
    """MI in bits per object (= the slide value / N)."""
    n, _, _ = contingency(true, pred)
    return mutual_information_sum(true, pred) / n.sum()


def nmi(true, pred):
    n, _, _ = contingency(true, pred)
    N = n.sum()
    nb, nc = n.sum(axis=1), n.sum(axis=0)
    hb = (nb * np.log2(nb / N)).sum()
    hc = (nc * np.log2(nc / N)).sum()
    if hb == 0 or hc == 0:
        return 0.0
    return mutual_information_sum(true, pred) / np.sqrt(hb * hc)


def pair_counts(true, pred):
    """N11, N10, N01, N00 from the contingency table (no O(N^2) loop)."""
    n, _, _ = contingency(true, pred)
    comb2 = lambda x: x * (x - 1) // 2
    N = n.sum()
    n11 = comb2(n).sum()
    same_b = comb2(n.sum(axis=1)).sum()
    same_c = comb2(n.sum(axis=0)).sum()
    n10, n01 = same_b - n11, same_c - n11
    n00 = comb2(N) - n11 - n10 - n01
    return int(n11), int(n10), int(n01), int(n00)


def rand_index(true, pred):
    n11, n10, n01, n00 = pair_counts(true, pred)
    return (n00 + n11) / (n00 + n01 + n10 + n11)


def jaccard_index(true, pred):
    n11, n10, n01, _ = pair_counts(true, pred)
    return n11 / (n11 + n10 + n01)


# ----------------------------------------------------------------- internal
def _centroids(X, labels):
    ks = np.unique(labels)
    return ks, np.vstack([X[labels == k].mean(axis=0) for k in ks])


def quantization_error(X, labels):
    ks, W = _centroids(X, labels)
    return float(sum(np.linalg.norm(X[labels == k] - W[i], axis=1).sum()
                     for i, k in enumerate(ks)))


def davies_bouldin(X, labels):
    ks, W = _centroids(X, labels)
    if len(ks) < 2:
        return np.nan
    mu = np.array([np.linalg.norm(X[labels == k] - W[i], axis=1).mean()
                   for i, k in enumerate(ks)])
    D = cdist(W, W)
    np.fill_diagonal(D, np.inf)
    return float(np.mean(np.max((mu[:, None] + mu[None, :]) / D, axis=1)))


def _diameter(P, chunk=2000):
    best = 0.0
    for s in range(0, len(P), chunk):
        best = max(best, cdist(P[s:s + chunk], P).max())
    return best


def dunn(X, labels):
    ks, W = _centroids(X, labels)
    if len(ks) < 2:
        return np.nan
    D = cdist(W, W)
    np.fill_diagonal(D, np.inf)
    diam = max(_diameter(X[labels == k]) for k in ks)
    return float(D.min() / diam) if diam > 0 else np.nan


def evaluate(X, true, pred):
    """All indices at once. DBSCAN noise (label -1) counts as its own group for
    the external indices and is left out of the internal ones."""
    pred = np.asarray(pred)
    keep = pred != -1
    out = {
        "n_clusters": int(len(np.unique(pred[keep]))),
        "noise_share": float(1 - keep.mean()),
        "accuracy": accuracy(true, pred),
        "mi_bits": mutual_information(true, pred),
        "nmi": nmi(true, pred),
        "rand": rand_index(true, pred),
        "jaccard": jaccard_index(true, pred),
    }
    if out["n_clusters"] >= 2:
        out["davies_bouldin"] = davies_bouldin(X[keep], pred[keep])
        out["dunn"] = dunn(X[keep], pred[keep])
    else:
        out["davies_bouldin"] = out["dunn"] = np.nan
    return out
