"""Run the whole project, or some steps of it.

    python run_all.py                      # everything, both genre sets
    python run_all.py --fast               # quick check (smaller grids)
    python run_all.py --steps cluster      # one step (needs the earlier ones done once)
    python run_all.py --subsets easy       # one genre set only

Steps, in order:
    prep      data cleaning, subsets, shared folds, scaling comparison  (Hai)
    eda       exploratory figures                                         (Hai)
    pca       PCA from scratch + SVD check                                (Nghia)
    fs        feature selection: filter, wrapper, embedded                (Nghia)
    cluster   K-means, AHC (Nam); DBSCAN, SOM (Quan)
    classify  k-NN, Perceptron, SVM (Bao); Decision Tree, Random Forest (Khoi)
    cross     clustering vs classification, easy vs hard                  (Khoi)
    demo      nearest-track recommender                                   (Hai)

Outputs: results/ (CSV, JSON), figures/ (PNG), results/key_numbers.md
"""
import argparse
import os
import time

STEPS = ["prep", "eda", "pca", "fs", "cluster", "classify", "cross", "demo"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    ap.add_argument("--subsets", nargs="+", default=["easy", "hard"], choices=["easy", "hard"])
    ap.add_argument("--fast", action="store_true", help="smaller grids and samples")
    ap.add_argument("--data", help="path to dataset.csv (default: data/raw/dataset.csv)")
    args = ap.parse_args()
    if args.fast:
        os.environ["SGM_FAST"] = "1"
    if args.data:
        os.environ["SGM_DATA"] = os.path.abspath(args.data)

    import pandas as pd
    from src import (classification, clustering, config, cross_analysis, data_prep,
                     dim_reduction, eda, feature_selection, recommender)
    from src.summary import write_key_numbers
    from src.utils import log

    modules = {"prep": data_prep, "eda": eda, "pca": dim_reduction, "fs": feature_selection,
               "cluster": clustering, "classify": classification, "cross": cross_analysis,
               "demo": recommender}
    all_path = config.RESULTS / "all_results.csv"
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for step in [s for s in STEPS if s in args.steps]:
        t0 = time.time()
        log(f"===== step: {step} =====")
        rows = modules[step].run(tuple(args.subsets))
        if rows:
            new = pd.DataFrame(rows)
            if all_path.exists():
                old = pd.read_csv(all_path)
                old = old[~(old["step"].isin(new["step"].unique()) & old["subset"].isin(args.subsets))]
                new = pd.concat([old, new], ignore_index=True)
            new.to_csv(all_path, index=False)
        log(f"step {step} finished in {time.time() - t0:.0f} s")
    write_key_numbers()
    log(f"All done in {(time.time() - start) / 60:.1f} min. "
        f"See results/key_numbers.md and the figures/ folder.")


if __name__ == "__main__":
    main()
