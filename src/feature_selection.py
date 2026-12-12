"""Step 4 - Feature selection (owner: Bui Tuan Nghia). Lecture DM2.5.

All three families from the lecture:
* filters   : variance (on min-max scaled data) and Laplacian score (unsupervised)
* wrappers  : forward search and backward search around k-NN
* embedded  : Random Forest impurity importance and L1-penalised linear SVM
Then: do the rankings agree, and how few features are enough?
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

from . import config
from .utils import (cv_evaluate, load_subset, log, long_rows, save_csv, save_fig,
                    save_json, stratified_sample)

FEATS = list(config.FEATURES)


def knn_model():
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))


def acc(X, y, folds, cols):
    return cv_evaluate(knn_model(), X[:, cols], y, folds, with_scores=False)["summary"]["accuracy"]


# ---------------------------------------------------------------- filters
def variance_scores(X):
    return MinMaxScaler().fit_transform(X).var(axis=0)


def laplacian_score(X, n_neighbors=5):
    """Laplacian score (He, Cai & Niyogi, 2005). Lower = better feature:
    a good feature keeps neighbouring points close to each other."""
    Z = StandardScaler().fit_transform(X)
    W = kneighbors_graph(Z, n_neighbors, mode="distance", include_self=False)
    W = W.maximum(W.T)                                   # symmetric graph
    t = np.mean(W.data ** 2)
    W.data = np.exp(-(W.data ** 2) / t)                  # heat kernel weights
    d = np.asarray(W.sum(axis=1)).ravel()
    D = sparse.diags(d)
    L = D - W
    scores = []
    for r in range(Z.shape[1]):
        f = Z[:, r]
        f_t = f - (f @ d) / d.sum()
        scores.append((f_t @ (L @ f_t)) / (f_t @ (d * f_t)))
    return np.array(scores)


# --------------------------------------------------------------- wrappers
def forward_search(X, y, folds):
    chosen, remaining, path = [], list(range(X.shape[1])), []
    while remaining:
        trial = {j: acc(X, y, folds, chosen + [j]) for j in remaining}
        best = max(trial, key=trial.get)
        chosen.append(best)
        remaining.remove(best)
        path.append({"step": len(chosen), "feature_added": FEATS[best],
                     "n_features": len(chosen), "accuracy": trial[best]})
    return pd.DataFrame(path)


def backward_search(X, y, folds):
    current = list(range(X.shape[1]))
    path = [{"step": 0, "feature_removed": "-", "n_features": len(current),
             "accuracy": acc(X, y, folds, current)}]
    while len(current) > 1:
        trial = {j: acc(X, y, folds, [c for c in current if c != j]) for j in current}
        drop = max(trial, key=trial.get)       # removing it hurts least
        current.remove(drop)
        path.append({"step": len(path), "feature_removed": FEATS[drop],
                     "n_features": len(current), "accuracy": trial[drop]})
    last = pd.DataFrame(path)
    survivor = FEATS[current[0]]
    return last, survivor


# --------------------------------------------------------------- embedded
def embedded_importance(X, y, folds):
    rf_imp, l1_imp, l1_nonzero = [], [], []
    n_trees = 100 if config.fast_mode() else 300
    for f in np.unique(folds):
        tr = folds != f
        rf = RandomForestClassifier(n_estimators=n_trees, random_state=config.SEED, n_jobs=-1)
        rf.fit(X[tr], y[tr])
        rf_imp.append(rf.feature_importances_)
        Z = StandardScaler().fit(X[tr]).transform(X[tr])
        svm = LinearSVC(penalty="l1", dual=False, C=0.05, max_iter=5000).fit(Z, y[tr])
        coef = np.abs(svm.coef_)
        l1_imp.append(coef.mean(axis=0))
        l1_nonzero.append((coef > 1e-8).any(axis=0))
    return (np.mean(rf_imp, axis=0), np.mean(l1_imp, axis=0),
            np.mean(l1_nonzero, axis=0))


def rank_desc(v):
    """rank 1 = most important (largest value)."""
    order = np.argsort(-v)
    r = np.empty(len(v), dtype=int)
    r[order] = np.arange(1, len(v) + 1)
    return r


def run_subset(subset):
    df, X, y = load_subset(subset)
    folds = df["fold"].to_numpy()
    long = []

    log(f"[{subset}] filters")
    var = variance_scores(X)
    sample = stratified_sample(y, 3000)
    lap = laplacian_score(X[sample])

    # Lecture lab-work (DM2.5 slide 18): only the max-variance feature vs all features
    top_var = int(np.argmax(var))
    acc_one, acc_all = acc(X, y, folds, [top_var]), acc(X, y, folds, list(range(X.shape[1])))
    save_csv(pd.DataFrame([{"setting": f"only {FEATS[top_var]} (max variance)", "accuracy": acc_one},
                           {"setting": "all features", "accuracy": acc_all}]),
             "max_variance_feature_vs_all", subset)

    log(f"[{subset}] forward and backward search (k-NN wrapper)")
    fwd = forward_search(X, y, folds)
    bwd, survivor = backward_search(X, y, folds)
    save_csv(fwd.round(4), "forward_search_path", subset)
    save_csv(bwd.round(4), "backward_search_path", subset)

    log(f"[{subset}] embedded (Random Forest, L1 linear SVM)")
    rf_imp, l1_imp, l1_nz = embedded_importance(X, y, folds)

    # ranks: forward = order of addition; backward = reverse order of removal
    fwd_rank = np.empty(len(FEATS), dtype=int)
    for i, name in enumerate(fwd["feature_added"]):
        fwd_rank[FEATS.index(name)] = i + 1
    removed = list(bwd["feature_removed"][1:]) + [survivor]
    bwd_rank = np.empty(len(FEATS), dtype=int)
    for i, name in enumerate(reversed(removed)):
        bwd_rank[FEATS.index(name)] = i + 1

    ranks = pd.DataFrame({
        "feature": FEATS,
        "variance": var, "variance_rank": rank_desc(var),
        "laplacian_score": lap, "laplacian_rank": rank_desc(-lap),   # lower score = better
        "forward_rank": fwd_rank, "backward_rank": bwd_rank,
        "rf_importance": rf_imp, "rf_rank": rank_desc(rf_imp),
        "l1_importance": l1_imp, "l1_rank": rank_desc(l1_imp), "l1_nonzero_share": l1_nz,
    })
    ranks["mean_rank"] = ranks[[c for c in ranks.columns if c.endswith("_rank")]].mean(axis=1)
    ranks = ranks.sort_values("mean_rank")
    save_csv(ranks.round(4), "feature_rankings", subset)

    # agreement: Jaccard index between the top-5 sets of every pair of methods
    methods = ["variance", "laplacian", "forward", "backward", "rf", "l1"]
    tops = {m: set(ranks.loc[ranks[f"{m}_rank"] <= 5, "feature"]) for m in methods}
    jac = np.array([[len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for b in methods]
                    for a in methods])
    save_csv(pd.DataFrame(jac, index=methods, columns=methods).round(3),
             "top5_agreement_jaccard", subset, index=True)

    # selected set: smallest forward prefix within 0.5 points of the best accuracy
    best = fwd["accuracy"].max()
    n_sel = int(fwd.loc[fwd["accuracy"] >= best - 0.005, "n_features"].min())
    selected = [str(f) for f in fwd["feature_added"][:n_sel]]
    save_json({"selected": selected, "n_selected": n_sel,
               "best_forward_accuracy": best, "accuracy_all_features": acc_all},
              "selected_features", subset)
    long.append({"subset": subset, "step": "feature_selection", "method": "kNN(k=15)",
                 "setting": f"forward-selected {n_sel} features", "feature_set": "selected",
                 "metric": "accuracy", "mean": float(fwd.loc[n_sel - 1, "accuracy"]), "std": np.nan})

    # figures
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(fwd["n_features"], fwd["accuracy"], "o-", label="forward search")
    ax.plot(bwd["n_features"], bwd["accuracy"], "s--", label="backward search")
    ax.axvline(n_sel, color="grey", ls=":", lw=1)
    ax.text(n_sel + 0.1, ax.get_ylim()[0] + 0.01, f"{n_sel} features chosen", fontsize=8)
    for _, r in fwd.iterrows():
        ax.annotate(r["feature_added"], (r["n_features"], r["accuracy"]), fontsize=6,
                    rotation=35, xytext=(2, 4), textcoords="offset points")
    ax.set_xlabel("number of features")
    ax.set_ylabel("k-NN CV accuracy")
    ax.set_title(f"Wrapper search: accuracy vs number of features ({subset})")
    ax.legend()
    save_fig(fig, "wrapper_search", subset)

    fig, ax = plt.subplots(figsize=(8, 5))
    rank_cols = [f"{m}_rank" for m in methods]
    m = ranks[rank_cols].to_numpy()
    im = ax.imshow(m, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(methods)), methods)
    ax.set_yticks(range(len(ranks)), ranks["feature"])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                    color="white" if m[i, j] <= 4 else "black")
    fig.colorbar(im, ax=ax, label="rank (1 = most important)")
    ax.set_title(f"Feature rankings by six methods ({subset})")
    save_fig(fig, "feature_rankings", subset)

    log(f"[{subset}] selected {n_sel} features: {selected}; "
        f"forward-best acc {best:.3f} vs all-features {acc_all:.3f}")
    return long


def run(subsets=("easy", "hard")):
    out = []
    for s in subsets:
        out += run_subset(s)
    return out
