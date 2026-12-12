"""Shared helpers: folders, saving results and figures, loading a frozen subset,
and the cross-validation routine every classifier uses."""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)

from . import config

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
    "axes.spines.right": False,
})


# ----------------------------------------------------------------- folders
def out_dir(kind, subset=None):
    base = config.RESULTS if kind == "results" else config.FIGURES
    path = base / subset if subset else base
    path.mkdir(parents=True, exist_ok=True)
    return path


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_csv(df, name, subset=None, index=False):
    path = out_dir("results", subset) / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def save_json(obj, name, subset=None):
    path = out_dir("results", subset) / f"{name}.json"
    path.write_text(json.dumps(obj, indent=2))
    return path


def load_json(name, subset=None):
    return json.loads((out_dir("results", subset) / f"{name}.json").read_text())


def save_fig(fig, name, subset=None):
    path = out_dir("figures", subset) / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------ data access
def load_subset(subset):
    """Return the frozen subset produced by data_prep.py."""
    path = config.DATA_PROCESSED / f"{subset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python run_all.py --steps prep")
    df = pd.read_csv(path)
    X = df[config.FEATURES].to_numpy(dtype=float)
    y = df["track_genre"].to_numpy()
    return df, X, y


def stratified_sample(y, n_max, seed=config.SEED):
    """Indices of a class-balanced random sample of at most n_max rows."""
    rng = np.random.default_rng(seed)
    if len(y) <= n_max:
        return np.arange(len(y))
    classes = np.unique(y)
    per_class = n_max // len(classes)
    idx = [rng.choice(np.where(y == c)[0], min(per_class, (y == c).sum()), replace=False)
           for c in classes]
    return np.sort(np.concatenate(idx))


# ------------------------------------------------------ cross-validation
def macro_ovr_auc(y_true, scores, classes):
    """Macro one-vs-rest ROC AUC. Works with probabilities or decision scores,
    because AUC only depends on how the scores rank the samples."""
    aucs = []
    for j, c in enumerate(classes):
        pos = (y_true == c)
        if 0 < pos.sum() < len(pos):
            aucs.append(roc_auc_score(pos, scores[:, j]))
    return float(np.mean(aucs))


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    s = model.decision_function(X)
    return s if s.ndim == 2 else np.column_stack([-s, s])


def cv_evaluate(estimator, X, y, folds, with_scores=True, train_score=False):
    """Evaluate an estimator on the shared folds.

    Every model in the project goes through this function, so all of them see
    exactly the same train/test splits. Preprocessing (scaling, PCA) must be
    inside the estimator (a Pipeline), so it is fitted on the training part
    of each fold only.
    """
    classes = np.unique(y)
    per_fold = []
    oof_pred = np.empty(len(y), dtype=object)
    oof_scores = np.zeros((len(y), len(classes))) if with_scores else None
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        model = clone(estimator).fit(X[tr], y[tr])
        pred = model.predict(X[te])
        oof_pred[te] = pred
        row = {
            "fold": int(f),
            "accuracy": accuracy_score(y[te], pred),
            "precision_macro": precision_score(y[te], pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y[te], pred, average="macro", zero_division=0),
        }
        if train_score:
            row["train_accuracy"] = accuracy_score(y[tr], model.predict(X[tr]))
        if with_scores:
            s = _scores(model, X[te])
            oof_scores[te] = s
            row["auc_macro_ovr"] = macro_ovr_auc(y[te], s, classes)
        per_fold.append(row)
        cm += confusion_matrix(y[te], pred, labels=classes)
    folds_df = pd.DataFrame(per_fold)
    summary = {}
    for col in folds_df.columns.drop("fold"):
        summary[col] = folds_df[col].mean()
        summary[col + "_std"] = folds_df[col].std(ddof=1)
    return {"summary": summary, "per_fold": folds_df, "confusion": cm,
            "classes": classes, "oof_pred": oof_pred, "oof_scores": oof_scores}


def long_rows(subset, step, method, setting, feature_set, summary):
    """Convert a summary dict into rows for results/all_results.csv."""
    rows = []
    for k, v in summary.items():
        if k.endswith("_std"):
            continue
        rows.append({"subset": subset, "step": step, "method": method,
                     "setting": setting, "feature_set": feature_set,
                     "metric": k, "mean": v, "std": summary.get(k + "_std", np.nan)})
    return rows
