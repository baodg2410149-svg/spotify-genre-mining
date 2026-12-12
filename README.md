# Music Genre Discovery and Classification from Spotify Audio Features

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

**Can audio features alone tell music genres apart?**

We answer the question twice on the same tracks:

- **Data Mining (no labels):** cluster the tracks, then check whether the clusters match the real genres.
- **Machine Learning (with labels):** train classifiers and see which genres they confuse.

Then we compare the two: do clustering and classification struggle with the same genres?

---

## Results

| | Distinct-genre set (8 genres) | Rock-family set (6 genres) |
|---|---|---|
| Tracks after cleaning | 5,583 | 3,744 |
| Best clustering, NMI | 0.28 (K-means) | 0.07 (SOM) |
| Best classifier, accuracy | **68.5%** (Random Forest) | **43.7%** (Random Forest) |
| Chance accuracy | 12.5% | 16.7% |
| Best classifier, macro AUC | 0.94 | 0.76 |
| Clustering vs classifier, Pearson r over genre pairs | 0.69 (p < 0.001) | 0.47 (p = 0.07, not significant) |

**Main findings**

1. Genre information is in the audio features, but genres are not natural clusters: classifiers reach 5x chance while clustering recovers little structure.
2. Pairs of genres that clustering merges are also the ones the classifier confuses (e.g. classical / ambient, edm / latin).
3. PCA lowers accuracy for every model: the directions with the most variance (loud vs acoustic) are not the ones that separate genres.
4. Removing noisy features helps: 9 forward-selected features beat all 12 for k-NN (0.625 vs 0.601).
5. Part of "genre" is "artist": Random Forest drops from 0.685 to 0.625 when no artist appears in both train and test.
6. Inside the rock family, audio features almost fail ("rock" recall 0.09), and 471 songs carry two rock-family labels at once.

Full numbers: [`results/key_numbers.md`](results/key_numbers.md) · Figures: [`figures/`](figures/)

<p align="center">
  <img src="figures/easy/genre_fingerprint.png" width="80%"><br>
  <img src="figures/easy/cross_analysis.png" width="80%">
</p>

---

## Quick start

Requires Python 3.10 or newer. The dataset is included, so no download is needed.

```bash
git clone https://github.com/<your-account>/spotify-genre-mining.git
cd spotify-genre-mining

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt

python run_all.py --fast          # quick check, about 3-5 minutes
python run_all.py                 # full run, about 6-20 minutes
```

Outputs are written to `results/` (CSV, JSON, `key_numbers.md`) and `figures/` (PNG).

<details>
<summary>Run only some steps</summary>

```bash
python run_all.py --steps prep eda          # data preparation and EDA only
python run_all.py --steps cluster           # clustering only (prep and pca must have run once)
python run_all.py --subsets easy            # distinct-genre set only
python -m src.recommender "Clair de Lune"   # nearest tracks to a song across all 125 genres
```

Steps run in this order: `prep → eda → pca → fs → cluster → classify → cross → demo`.
Once they have all run, any step can be rerun on its own.
</details>

---

## Methods

- **Data preparation:** cleaning, duplicate removal, z-score vs min-max scaling
- **Exploration:** genre fingerprints, feature distributions, correlations
- **Dimensionality reduction:** PCA from the covariance matrix, checked against SVD
- **Feature selection:** variance and Laplacian score filters, forward and backward search, Random Forest and L1 importance
- **Clustering:** K-means, AHC (single and complete linkage), DBSCAN, Self-Organizing Map
- **Clustering evaluation:** accuracy, MI, NMI, Rand, Jaccard, Davies–Bouldin, Dunn
- **Classification:** k-NN, Perceptron, SVM (linear, polynomial, RBF), Decision Tree, bagging, Random Forest, 5-fold cross-validation
- **Cross-analysis:** genre pairs merged by clustering vs genre pairs confused by the classifier

**Written from scratch:** PCA, K-means, SOM, all clustering indices, Laplacian score, forward and
backward search, and the cross-analysis. Our indices reproduce the lecture's 10-object example
(Acc 0.9, MI 6.954, NMI 0.563, Rand 0.711, Jaccard 0.434).
**From libraries:** AHC linkage (SciPy); DBSCAN, k-NN, Perceptron, SVM, trees and forests (scikit-learn).

<details>
<summary>Design decisions</summary>

- **Features:** 10 continuous audio features (danceability, energy, loudness, speechiness,
  acousticness, instrumentalness, liveness, valence, tempo, duration) plus mode and explicit.
  `popularity` is excluded because it describes listeners, not sound.
- **Genre sets:** distinct set = classical, heavy-metal, hip-hop, edm, jazz, country, latin, ambient;
  rock-family set = rock, alt-rock, indie, punk, grunge, hard-rock. Edit them in `src/config.py`.
- **Duplicates:** a song is artist + title. Songs listed under two chosen genres are dropped;
  repeated copies inside one genre are reduced to one.
- **No leakage:** 5 folds stratified by genre and grouped by song, shared by every model.
  Scaling and PCA are fitted inside each training fold (scikit-learn Pipeline).
- **Clustering never sees the labels;** genres are used only by the external indices afterwards.
  AHC runs on a stratified sample of 3,000 tracks; DBSCAN runs in the PCA space (90% variance).
- **Index conventions:** MI as in the lecture (sum, not divided by N); Davies–Bouldin with 1/K;
  Dunn = smallest centroid distance / largest cluster diameter; DBSCAN noise is its own group
  for external indices.
</details>

---

## Project structure

```
spotify-genre-mining/
├── run_all.py            # runs the whole pipeline
├── requirements.txt
├── data/raw/dataset.csv  # Spotify Tracks Dataset (114,000 tracks, 125 genres)
├── src/
│   ├── config.py         # paths, seed, genre sets, features
│   ├── utils.py          # I/O helpers, shared cross-validation
│   ├── data_prep.py      # prep
│   ├── eda.py            # eda
│   ├── dim_reduction.py  # pca
│   ├── feature_selection.py
│   ├── metrics.py        # clustering indices
│   ├── clustering.py
│   ├── classification.py
│   ├── cross_analysis.py
│   ├── recommender.py
│   └── summary.py        # writes results/key_numbers.md
├── results/              # generated
└── figures/              # generated
```

## Dataset

[Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
by Maharshi Pandya (Kaggle), collected with the Spotify Web API: 114,000 tracks across 125 genres,
about 1,000 per genre. A copy is included in `data/raw/` so the project runs after cloning.
The Hugging Face mirror of the dataset lists a BSD license; all credit for the data goes to its author.
