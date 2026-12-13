
"""
Main execution script for the Spotify Genre Mining project.
This script provides a centralized interface for running the complete
machine learning pipeline or selecting individual stages for execution.
It supports different execution modes, allowing users to perform full
experiments, quick tests, or focused analysis on specific genre subsets.

Usage:
    python run_all.py
        Run the complete pipeline with both easy and hard genre subsets.

    python run_all.py --fast
        Execute a faster version of the pipeline using smaller parameter
        grids and samples, mainly for testing and debugging purposes.

    python run_all.py --steps cluster
        Run only the clustering stage. Required outputs from previous
        stages must already be available.

    python run_all.py --subsets easy
        Execute the pipeline using only the easy genre subset.

Pipeline stages (executed in the following order):
    prep:
        Data preprocessing, cleaning, genre subset creation, shared
        cross-validation folds, and feature scaling comparison.
    eda:
        Exploratory Data Analysis, including statistical analysis,
        data distribution inspection, and visualization generation.
    pca:
        Principal Component Analysis implemented from scratch,
        followed by a comparison with Singular Value Decomposition (SVD).
    fs:
        Feature selection using filter, wrapper, and embedded methods
        to identify the most relevant features for model training.
    cluster:
        Unsupervised learning experiments using K-means and
        Agglomerative Hierarchical Clustering (AHC) by Nam,
        as well as DBSCAN and Self-Organizing Maps (SOM) by Quan.
    classify:
        Supervised learning experiments using k-Nearest Neighbors
        (k-NN), Perceptron, and Support Vector Machine (SVM) by Bao,
        together with Decision Tree and Random Forest classifiers.
    cross:
        Comparative analysis between clustering and classification
        results, including performance differences between easy
        and hard genre subsets.
    demo:
        A nearest-track recommendation demonstration that identifies
        similar music tracks based on their feature representations.

Generated outputs:
    results/:
        Stores experimental results, evaluation metrics, and other
        numerical outputs in CSV and JSON formats.
    figures/:
        Contains PNG visualizations and figures generated throughout
        the different stages of the pipeline.
    results/key_numbers.md:
        Provides a summary of the most important numerical findings
        and experimental results.

Note:
    The pipeline is designed to run in a predefined order because
    later stages may depend on data and results generated earlier.
    Individual stages can be executed separately once their required
    dependencies have been successfully generated.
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