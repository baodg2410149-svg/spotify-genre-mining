"""Step 6 - Classification. Lectures DM4 (k-NN, Perceptron, SVM, validation)
and DM5 (Decision Tree, bagging, Random Forest).

Owners: k-NN, Perceptron, SVM and the validation set-up - Duong Gia Bao;
        Decision Tree, bagging, Random Forest - Chu Ngoc Minh Khoi.

Every model is evaluated with utils.cv_evaluate on the shared folds, so all
numbers are directly comparable. Scaling and PCA sit inside a Pipeline and are
fitted on the training folds only (no leakage).
"""
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import auc, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .utils import cv_evaluate, load_json, load_subset, log, long_rows, save_csv, save_fig

SEED = config.SEED


def pipe(model, pca_k=None):
    steps = [("scale", StandardScaler())]
    if pca_k:
        steps.append(("pca", PCA(n_components=pca_k, random_state=SEED)))
    steps.append(("model", model))
    return Pipeline(steps)


def grids(fast):
    knn = [(f"k={k}, {m}", KNeighborsClassifier(n_neighbors=k, metric=m,
                                                algorithm="brute" if m == "cosine" else "auto"))
           for m in ["euclidean", "manhattan", "cosine"]
           for k in ([5, 15, 41] if fast else [1, 3, 5, 9, 15, 25, 41])]
    perceptron = [("default", Perceptron(max_iter=1000, random_state=SEED))]
    svm = [("linear, C=1", SVC(kernel="linear", C=1))] if fast else [
        ("linear, C=0.1", SVC(kernel="linear", C=0.1)),
        ("linear, C=1", SVC(kernel="linear", C=1)),
        ("poly d=2, C=1", SVC(kernel="poly", degree=2, C=1)),
        ("poly d=3, C=1", SVC(kernel="poly", degree=3, C=1)),
        ("rbf, C=0.1", SVC(kernel="rbf", C=0.1)),
        ("rbf, C=1", SVC(kernel="rbf", C=1)),
        ("rbf, C=10", SVC(kernel="rbf", C=10)),
    ]
    if fast:
        svm.append(("rbf, C=1", SVC(kernel="rbf", C=1)))
    depths = [2, 4, 8, 12, None] if fast else [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, None]
    tree = [(f"{c}, depth={d}", DecisionTreeClassifier(criterion=c, max_depth=d, random_state=SEED))
            for c in ["gini", "entropy"] for d in depths]
    n = [50] if fast else [50, 100, 300]
    ens = [("single deep tree", DecisionTreeClassifier(random_state=SEED)),
           (f"bagging, {n[-1]} trees (all features per split)",
            BaggingClassifier(DecisionTreeClassifier(), n_estimators=n[-1],
                              random_state=SEED, n_jobs=-1))]
    ens += [(f"RF, {t} trees, m=sqrt(d)",
             RandomForestClassifier(n_estimators=t, max_features="sqrt", random_state=SEED, n_jobs=-1))
            for t in n]
    ens += [(f"RF, {n[-1]} trees, m=log2(d)",
             RandomForestClassifier(n_estimators=n[-1], max_features="log2", random_state=SEED, n_jobs=-1))]
    return {"k-NN": knn, "Perceptron": perceptron, "SVM": svm,
            "Decision Tree": tree, "Ensemble": ens}


def run_subset(subset):
    fast = config.fast_mode()
    df, X, y = load_subset(subset)
    folds = df["fold"].to_numpy()
    genres = config.SUBSETS[subset]
    k90 = load_json("pca_summary", subset)["k90"]
    selected = load_json("selected_features", subset)["selected"]
    sel_idx = [config.FEATURES.index(f) for f in selected]

    runs, long, cache = [], [], {}

    def evaluate(family, setting, model, feature_set="full", fold_col="fold", scores=True):
        Xf = X[:, sel_idx] if feature_set == "selected" else X
        est = pipe(model, k90 if feature_set == "pca" else None)
        res = cv_evaluate(est, Xf, y, df[fold_col].to_numpy(), with_scores=scores,
                          train_score=family != "k-NN")
        s = res["summary"]
        runs.append({"family": family, "setting": setting, "feature_set": feature_set,
                     "folds": fold_col, **s})
        long.extend(long_rows(subset, "classification", family, setting,
                              feature_set + ("" if fold_col == "fold" else " (artist folds)"), s))
        cache[(family, setting, feature_set, fold_col)] = res
        return res

    # 1. grids on the full feature set
    G = grids(fast)
    for family, configs in G.items():
        log(f"[{subset}] {family}: {len(configs)} settings")
        for setting, model in configs:
            evaluate(family, setting, model)

    table = pd.DataFrame(runs)
    full = table[(table["feature_set"] == "full") & (table["folds"] == "fold")]

    # 2. best setting of each family -> rerun on PCA and selected features
    fam_map = {"k-NN": "k-NN", "Perceptron": "Perceptron", "SVM": "SVM",
               "Decision Tree": "Decision Tree", "Ensemble": "Random Forest / bagging"}
    best_rows = full.loc[full.groupby("family")["accuracy"].idxmax()]
    models = {fam: dict(G[fam])[set_] for fam, set_ in zip(best_rows["family"], best_rows["setting"])}
    for fam, set_ in zip(best_rows["family"], best_rows["setting"]):
        for fs in ["pca", "selected"]:
            evaluate(fam, set_, models[fam], feature_set=fs)
    log(f"[{subset}] feature-set comparison done")

    # 3. artist effect: best k-NN and best ensemble with folds grouped by artist
    for fam in ["k-NN", "Ensemble"]:
        set_ = best_rows.loc[best_rows["family"] == fam, "setting"].iloc[0]
        evaluate(fam, set_, models[fam], fold_col="artist_fold", scores=False)

    table = pd.DataFrame(runs)
    save_csv(table.round(4), "classification_all_runs", subset)

    # ---- summary table of best models
    summary = []
    for fam, set_ in zip(best_rows["family"], best_rows["setting"]):
        r = {"model": fam_map[fam], "best_setting": set_}
        for fs in ["full", "pca", "selected"]:
            row = table[(table.family == fam) & (table.setting == set_) &
                        (table.feature_set == fs) & (table.folds == "fold")].iloc[0]
            r[f"acc_{fs}"] = row["accuracy"]
            r[f"acc_{fs}_std"] = row["accuracy_std"]
        row = table[(table.family == fam) & (table.setting == set_) &
                    (table.feature_set == "full") & (table.folds == "fold")].iloc[0]
        r.update({"precision_macro": row["precision_macro"], "recall_macro": row["recall_macro"],
                  "auc_macro_ovr": row["auc_macro_ovr"],
                  "train_accuracy": row.get("train_accuracy", np.nan)})
        summary.append(r)
    summary = pd.DataFrame(summary).sort_values("acc_full", ascending=False)
    save_csv(summary.round(4), "best_models_summary", subset)

    artist = []
    for fam in ["k-NN", "Ensemble"]:
        set_ = best_rows.loc[best_rows["family"] == fam, "setting"].iloc[0]
        a = table[(table.family == fam) & (table.setting == set_) & (table.feature_set == "full")]
        artist.append({"model": fam_map[fam], "setting": set_,
                       "acc_song_grouped_folds": a[a.folds == "fold"]["accuracy"].iloc[0],
                       "acc_artist_grouped_folds": a[a.folds == "artist_fold"]["accuracy"].iloc[0]})
    save_csv(pd.DataFrame(artist).round(4), "artist_effect", subset)

    # ---- headline classifier: best overall on the full features
    top = full.sort_values("accuracy", ascending=False).iloc[0]
    res = cache[(top["family"], top["setting"], "full", "fold")]
    (config.RESULTS / subset / "best_classifier.txt").write_text(
        f"{fam_map[top['family']]} ({top['setting']}), accuracy = {round(top['accuracy'], 4):.3f}")
    classes = list(res["classes"])
    cm = pd.DataFrame(res["confusion"], index=classes, columns=classes).reindex(index=genres, columns=genres)
    save_csv(cm, "best_classifier_confusion", subset, index=True)
    pd.DataFrame({"row": np.arange(len(y)), "track_genre": y, "predicted": res["oof_pred"]}).to_csv(
        config.RESULTS / subset / "best_classifier_oof.csv", index=False)
    per_class = []
    for g in genres:
        tp = cm.loc[g, g]
        per_class.append({"genre": g, "precision": tp / cm[g].sum(), "recall": tp / cm.loc[g].sum(),
                          "support": int(cm.loc[g].sum())})
    save_csv(pd.DataFrame(per_class).round(4), "best_classifier_per_genre", subset)

    _figures(subset, table, summary, cm, res, genres, top, fam_map, X, y, folds)
    log(f"[{subset}] best classifier: {fam_map[top['family']]} ({top['setting']}) "
        f"accuracy = {top['accuracy']:.3f} +/- {top['accuracy_std']:.3f}")
    return long


def _figures(subset, table, summary, cm, res, genres, top, fam_map, X, y, folds):
    full = table[(table.feature_set == "full") & (table.folds == "fold")]

    # k-NN: accuracy vs k for three distances
    knn = full[full.family == "k-NN"].copy()
    knn["k"] = knn.setting.str.extract(r"k=(\d+)").astype(int)
    knn["metric"] = knn.setting.str.split(", ").str[1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m, g in knn.groupby("metric"):
        ax.errorbar(g.k, g.accuracy, yerr=g.accuracy_std, marker="o", capsize=3, label=m)
    ax.set_xscale("log")
    ax.set_xticks(sorted(knn.k.unique()), [str(v) for v in sorted(knn.k.unique())])
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("CV accuracy")
    ax.set_title(f"k-NN: effect of k and of the distance ({subset})")
    ax.legend()
    save_fig(fig, "knn_k_and_distance", subset)

    # SVM kernels
    svm = full[full.family == "SVM"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(svm.setting, svm.accuracy, yerr=svm.accuracy_std, capsize=3, color="#9467bd")
    ax.set_ylabel("CV accuracy")
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(max(0, svm.accuracy.min() - 0.15), min(1, svm.accuracy.max() + 0.08))
    ax.set_title(f"SVM: linear vs polynomial vs RBF kernel ({subset})")
    save_fig(fig, "svm_kernels", subset)

    # Decision tree: overfitting curve
    tree = full[full.family == "Decision Tree"].copy()
    tree["criterion"] = tree.setting.str.split(",").str[0]
    tree["depth"] = tree.setting.str.extract(r"depth=(\w+)")[0].replace("None", "40").astype(int)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for c, g in tree.groupby("criterion"):
        g = g.sort_values("depth")
        ax.plot(g.depth, g.train_accuracy, "--", label=f"{c}: training")
        ax.plot(g.depth, g.accuracy, "o-", label=f"{c}: cross-validation")
    ax.set_xlabel("max depth (40 = unlimited)")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Decision tree: deeper trees overfit ({subset})")
    ax.legend(fontsize=8)
    save_fig(fig, "tree_depth_overfitting", subset)

    # Ensembles
    ens = full[full.family == "Ensemble"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(ens.setting, ens.accuracy, xerr=ens.accuracy_std, capsize=3, color="#2ca02c")
    ax.set_xlim(max(0, ens.accuracy.min() - 0.1), min(1, ens.accuracy.max() + 0.05))
    ax.set_xlabel("CV accuracy")
    ax.set_title(f"Single tree vs bagging vs Random Forest ({subset})")
    save_fig(fig, "ensembles", subset)

    # Model comparison x feature set
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(summary))
    for i, fs in enumerate(["full", "pca", "selected"]):
        ax.bar(x + (i - 1) * 0.27, summary[f"acc_{fs}"], 0.27, yerr=summary[f"acc_{fs}_std"],
               capsize=2, label={"full": "all 12 features", "pca": "PCA (90% variance)",
                                 "selected": "forward-selected features"}[fs])
    ax.set_xticks(x, summary.model)
    ax.set_ylabel("CV accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"Best setting of each model on three feature sets ({subset})")
    ax.legend(fontsize=8)
    save_fig(fig, "model_comparison", subset)

    # Confusion matrix (row-normalised = recall per genre)
    m = cm.to_numpy(dtype=float)
    share = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(0.7 * len(genres) + 2.5, 0.6 * len(genres) + 1.8))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(genres)), genres, rotation=40, ha="right")
    ax.set_yticks(range(len(genres)), genres)
    ax.set_xlabel("predicted genre")
    ax.set_ylabel("true genre")
    for i in range(len(genres)):
        for j in range(len(genres)):
            ax.text(j, i, f"{share[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if share[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"Confusion matrix: {fam_map[top['family']]} ({subset})")
    save_fig(fig, "confusion_matrix", subset)

    # ROC curves (one-vs-rest) from the out-of-fold scores
    scores, classes = res["oof_scores"], list(res["classes"])
    colors = config.genre_colors(subset)
    fig, ax = plt.subplots(figsize=(6, 5))
    for g in genres:
        j = classes.index(g)
        fpr, tpr, _ = roc_curve(y == g, scores[:, j])
        ax.plot(fpr, tpr, color=colors[g], label=f"{g} (AUC {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC curves, one genre vs the rest ({subset})")
    ax.legend(fontsize=7)
    save_fig(fig, "roc_curves", subset)

    # Perceptron: which genre pairs are linearly separable?
    n = len(genres)
    pair_acc = np.full((n, n), np.nan)
    for a, b in itertools.combinations(range(n), 2):
        mask = np.isin(y, [genres[a], genres[b]])
        r = cv_evaluate(pipe(Perceptron(max_iter=1000, random_state=SEED)),
                        X[mask], y[mask], folds[mask], with_scores=False)
        pair_acc[a, b] = pair_acc[b, a] = r["summary"]["accuracy"]
    save_csv(pd.DataFrame(pair_acc, index=genres, columns=genres).round(3),
             "perceptron_pairwise_accuracy", subset, index=True)
    fig, ax = plt.subplots(figsize=(0.7 * n + 2.5, 0.6 * n + 1.8))
    im = ax.imshow(pair_acc, cmap="RdYlGn", vmin=0.5, vmax=1)
    ax.set_xticks(range(n), genres, rotation=40, ha="right")
    ax.set_yticks(range(n), genres)
    for i in range(n):
        for j in range(n):
            if i != j:
                ax.text(j, i, f"{pair_acc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="accuracy")
    ax.set_title(f"Perceptron on every pair of genres: one straight line enough? ({subset})")
    save_fig(fig, "perceptron_pairwise", subset)


def run(subsets=("easy", "hard")):
    out = []
    for s in subsets:
        out += run_subset(s)
    return out
