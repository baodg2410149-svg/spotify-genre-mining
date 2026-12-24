"""Step - Feature analysis. Lectures DM2.5 (feature selection) and DM5 (Decision Tree,
entropy, information gain).

Answers three questions about the classification problem:

1. The label. What exactly is track_genre, and how reliable is it?
   (songs listed under several genres, class balance)
2. Which features determine the label, and which do not?
   * information gain of each feature on its own (DM5 entropy formula)
   * which features the Decision Tree actually splits on: importance, number of
     splits, root feature, features never used, stability over the 5 folds
   * one summary table that puts all the rankings of the project side by side
3. The features we left out (popularity, key, time_signature). What happens if
   they are added back? popularity is a snapshot of how much a track is played
   now, not a property of its sound: an old track that becomes popular later
   changes value while the song stays the same.

Only writes new files; every earlier result stays as it is.
"""
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

from . import config
from .utils import cv_evaluate, load_subset, log, long_rows, save_csv, save_fig

FEATS = list(config.FEATURES)
EXCLUDED = ["popularity", "key", "time_signature"]


# ------------------------------------------------------------------ helpers
def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def information_gain(x, y, bins=10):
    """IG(Y; X) = H(Y) - sum_v p(v) H(Y | X = v)   (DM5).
    Continuous features are cut into `bins` equal-frequency intervals first.
    Also returns the gain ratio IG / H(X), which does not favour features with
    many distinct values."""
    if len(np.unique(x)) > bins:
        edges = np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))
        xb = np.digitize(x, edges[1:-1], right=True)
    else:
        xb = x
    h_y = entropy(y)
    cond = 0.0
    for v in np.unique(xb):
        m = xb == v
        cond += m.mean() * entropy(y[m])
    ig = h_y - cond
    h_x = entropy(xb)
    return ig, (ig / h_x if h_x > 0 else 0.0)


def _nanmean(a):
    """Mean over folds, ignoring folds where the feature was not used."""
    with np.errstate(all="ignore"):
        n = (~np.isnan(a)).sum(axis=0)
        return np.where(n > 0, np.nansum(a, axis=0) / np.maximum(n, 1), np.nan)


def best_tree_params(subset):
    """Read the best Decision Tree setting found by the classification step."""
    path = config.RESULTS / subset / "best_models_summary.csv"
    crit, depth = "gini", 10
    if path.exists():
        t = pd.read_csv(path)
        row = t[t["model"] == "Decision Tree"]
        if len(row):
            s = row["best_setting"].iloc[0]
            crit = s.split(",")[0].strip()
            m = re.search(r"depth=(\w+)", s)
            depth = None if (m is None or m.group(1) == "None") else int(m.group(1))
    return crit, depth


def rank_desc(v):
    order = np.argsort(-np.asarray(v))
    r = np.empty(len(v), dtype=int)
    r[order] = np.arange(1, len(v) + 1)
    return r


# ------------------------------------------------------------------ 1. label
def label_analysis():
    """How many songs carry more than one genre label in the full dataset?"""
    path = config.DATA_PROCESSED / "all_genres.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    per_song = df.groupby("song_key")["track_genre"].nunique()
    multi = per_song > 1
    rows = [
        ("tracks (rows) after cleaning", f"{len(df):,}"),
        ("distinct songs (artist + title)", f"{len(per_song):,}"),
        ("genre labels", f"{df['track_genre'].nunique()}"),
        ("songs listed under 2 or more genres", f"{int(multi.sum()):,}"),
        ("share of songs with 2 or more genres", f"{multi.mean():.1%}"),
        ("most genres for one song", f"{int(per_song.max())}"),
    ]
    t = pd.DataFrame(rows, columns=["measure", "value"])
    save_csv(t, "label_analysis")
    return t


# ------------------------------------------------------------------ per set
def run_subset(subset):
    fast = config.fast_mode()
    df, X, y = load_subset(subset)
    folds = df["fold"].to_numpy()
    genres = config.SUBSETS[subset]
    long = []

    # label balance
    counts = df["track_genre"].value_counts().reindex(genres)
    save_csv(pd.DataFrame({"genre": counts.index, "tracks": counts.values,
                           "share": (counts / counts.sum()).round(4).values}),
             "label_balance", subset)

    # 2a. information gain of each feature alone
    ig = pd.DataFrame([{"feature": f, **dict(zip(["information_gain", "gain_ratio"],
                                                 information_gain(X[:, i], y)))}
                       for i, f in enumerate(FEATS)])
    ig["ig_rank"] = rank_desc(ig["information_gain"])
    ig = ig.sort_values("information_gain", ascending=False)
    ig.insert(1, "label_entropy_bits", round(entropy(y), 4))
    save_csv(ig.round(4), "information_gain", subset)

    # 2b. what the Decision Tree really uses (fit on each training fold)
    crit, depth = best_tree_params(subset)
    imp, splits, roots, first_depth = [], [], [], []
    for f in np.unique(folds):
        tr = folds != f
        tree = DecisionTreeClassifier(criterion=crit, max_depth=depth,
                                      random_state=config.SEED).fit(X[tr], y[tr])
        imp.append(tree.feature_importances_)
        t = tree.tree_
        used = t.feature[t.feature >= 0]
        splits.append(np.bincount(used, minlength=len(FEATS)))
        roots.append(FEATS[t.feature[0]])
        # depth at which each feature is first used
        node_depth = np.zeros(t.node_count, dtype=int)
        stack = [(0, 0)]
        while stack:
            node, d = stack.pop()
            node_depth[node] = d
            if t.children_left[node] != -1:
                stack += [(t.children_left[node], d + 1), (t.children_right[node], d + 1)]
        fd = np.full(len(FEATS), np.nan)
        for node in range(t.node_count):
            j = t.feature[node]
            if j >= 0 and (np.isnan(fd[j]) or node_depth[node] < fd[j]):
                fd[j] = node_depth[node]
        first_depth.append(fd)
    imp, splits, first_depth = np.array(imp), np.array(splits), np.array(first_depth)
    usage = pd.DataFrame({
        "feature": FEATS,
        "tree_importance": imp.mean(axis=0),
        "tree_importance_std": imp.std(axis=0, ddof=1),
        "splits_per_tree": splits.mean(axis=0),
        "first_used_at_depth": _nanmean(first_depth),
        "folds_where_used": (splits > 0).sum(axis=0),
    })
    usage["tree_rank"] = rank_desc(usage["tree_importance"])
    usage = usage.sort_values("tree_importance", ascending=False)
    save_csv(usage.round(4), "decision_tree_feature_usage", subset)
    root_counts = pd.Series(roots).value_counts()
    save_csv(root_counts.rename_axis("root_feature").reset_index(name="folds"),
             "decision_tree_root_feature", subset)

    # figure: tree importance with fold-to-fold spread
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(usage["feature"][::-1], usage["tree_importance"][::-1],
            xerr=usage["tree_importance_std"][::-1], color="#2ca02c", capsize=3)
    ax.set_xlabel("importance in the Decision Tree (share of impurity reduction)")
    ax.set_title(f"Which features the Decision Tree uses ({subset}; {crit}, depth={depth})\n"
                 f"root split: {root_counts.index[0]} in {root_counts.iloc[0]} of 5 folds")
    save_fig(fig, "decision_tree_feature_usage", subset)

    # figure: the top of the tree, fitted on all tracks
    tree_all = DecisionTreeClassifier(criterion=crit, max_depth=depth,
                                      random_state=config.SEED).fit(X, y)
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(tree_all, max_depth=2, feature_names=FEATS, class_names=list(tree_all.classes_),
              filled=True, impurity=False, proportion=True, fontsize=8, ax=ax)
    ax.set_title(f"Top three levels of the Decision Tree ({subset})")
    save_fig(fig, "decision_tree_top", subset)

    # 2c. all rankings side by side
    fr_path = config.RESULTS / subset / "feature_rankings.csv"
    table = ig[["feature", "ig_rank"]].merge(usage[["feature", "tree_rank", "folds_where_used"]], on="feature")
    if fr_path.exists():
        fr = pd.read_csv(fr_path)[["feature", "variance_rank", "laplacian_rank", "forward_rank",
                                   "backward_rank", "rf_rank", "l1_rank"]]
        table = table.merge(fr, on="feature")
    rank_cols = [c for c in table.columns if c.endswith("_rank")]
    table["mean_rank"] = table[rank_cols].mean(axis=1)
    sel_path = config.RESULTS / subset / "selected_features.json"
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())["selected"]
        table["kept_by_forward_search"] = table["feature"].isin(sel)
    table = table.sort_values("mean_rank")
    save_csv(table.round(3), "feature_usefulness", subset)

    # 3. excluded features: add them back to the best model
    n_trees = 100 if fast else 300
    rf = lambda: RandomForestClassifier(n_estimators=n_trees, max_features="sqrt",
                                        random_state=config.SEED, n_jobs=-1)
    extra = df[EXCLUDED].to_numpy(dtype=float)
    audio_only = [i for i, f in enumerate(FEATS) if f not in config.BINARY]
    variants = [
        ("12 features (used in the project)", X),
        ("10 audio features (without mode, explicit)", X[:, audio_only]),
        ("12 + key + time_signature", np.column_stack([X, extra[:, 1:]])),
        ("12 + popularity", np.column_stack([X, extra[:, :1]])),
        ("12 + popularity + key + time_signature", np.column_stack([X, extra])),
    ]
    rows = []
    for name, Xv in variants:
        s = cv_evaluate(rf(), Xv, y, folds, with_scores=False)["summary"]
        rows.append({"feature_set": name, "n_features": Xv.shape[1],
                     "accuracy": s["accuracy"], "accuracy_std": s["accuracy_std"]})
        long += long_rows(subset, "feature_analysis", "Random Forest", name, "ablation", s)
    abl = pd.DataFrame(rows)
    abl["change_vs_project"] = abl["accuracy"] - abl["accuracy"].iloc[0]
    save_csv(abl.round(4), "excluded_feature_ablation", subset)

    # importance of popularity when it is allowed in
    rf_pop = rf().fit(np.column_stack([X, extra[:, :1]]), y)
    pop_imp = pd.DataFrame({"feature": FEATS + ["popularity"],
                            "rf_importance": rf_pop.feature_importances_})
    pop_imp["rank"] = rank_desc(pop_imp["rf_importance"])
    save_csv(pop_imp.sort_values("rank").round(4), "importance_with_popularity", subset)

    pop = df.groupby("track_genre")["popularity"].describe()[["mean", "50%", "std"]].reindex(genres)
    save_csv(pop.round(2).rename(columns={"50%": "median"}), "popularity_by_genre", subset, index=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    colors = ["#1f77b4", "#7f7f7f", "#9467bd", "#d62728", "#ff7f0e"]
    ax.barh(abl["feature_set"][::-1], abl["accuracy"][::-1], xerr=abl["accuracy_std"][::-1],
            color=colors[::-1], capsize=3)
    ax.set_xlim(max(0, abl["accuracy"].min() - 0.1), min(1, abl["accuracy"].max() + 0.05))
    ax.set_xlabel("Random Forest CV accuracy")
    ax.set_title("Adding back the excluded features")
    ax = axes[1]
    data = [df.loc[df["track_genre"] == g, "popularity"] for g in genres]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(genres) + 1), genres, rotation=40, ha="right")
    ax.set_ylabel("popularity (0-100)")
    ax.set_title("Popularity differs by genre, not by sound")
    fig.suptitle(f"Excluded features ({subset} set)")
    fig.tight_layout()
    save_fig(fig, "excluded_features", subset)

    log(f"[{subset}] feature analysis: top information gain = {ig['feature'].iloc[0]}; "
        f"tree root = {root_counts.index[0]}; never used by the tree: "
        f"{list(usage.loc[usage['folds_where_used'] == 0, 'feature']) or 'none'}; "
        f"+popularity changes RF accuracy by {abl['change_vs_project'].iloc[3]:+.3f}")
    return long


def usefulness_across_sets(subsets):
    """Which features are useful in both genre sets, in one only, or in none?"""
    tabs = {}
    for s in subsets:
        p = config.RESULTS / s / "feature_usefulness.csv"
        if p.exists():
            tabs[s] = pd.read_csv(p).set_index("feature")["mean_rank"]
    if len(tabs) < 2:
        return
    t = pd.DataFrame(tabs)
    half = len(FEATS) / 2
    def verdict(r):
        good = [s for s in t.columns if r[s] <= half]
        if len(good) == len(t.columns):
            return "useful in both sets"
        if good:
            return f"useful only in {good[0]} set"
        return "weak in both sets"
    t["verdict"] = t.apply(verdict, axis=1)
    t = t.sort_values(list(t.columns[:1]))
    save_csv(t.round(2), "feature_usefulness_across_sets", index=True)


def run(subsets=("easy", "hard")):
    label_analysis()
    out = []
    for s in subsets:
        out += run_subset(s)
    usefulness_across_sets(subsets)
    return out
