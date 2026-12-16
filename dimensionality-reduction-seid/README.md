<div align="center">

# 🔬 Dimensionality Reduction

### Feature selection and feature extraction with Python and scikit-learn
**PCA · LDA · t-SNE · UMAP · Autoencoder · ICA**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![UMAP](https://img.shields.io/badge/UMAP-learn-6A5ACD)
![Status](https://img.shields.io/badge/status-complete-2EA44F)

</div>

---

## 👤 Student information

| | |
|---|---|
| **Name** | **Seid Dereje** |
| **ID** | **1707/16** |
| **Section** | **B** |
| **Course** | Fundamentals of Machine Learning, Chapter 4: Unsupervised Learning (Part II) |
| **Department** | Software Engineering, Kombolcha Institute of Technology |

---

## 📑 Table of contents

1. [About the project](#-about-the-project)
2. [Results at a glance](#-results-at-a-glance)
3. [Project structure](#-project-structure)
4. [Quick start](#-quick-start)
5. [What is dimensionality reduction?](#-what-is-dimensionality-reduction)
6. [Feature selection](#-feature-selection-script-3_feature_selectionpy)
7. [Feature extraction](#-feature-extraction-scripts-4a-4f)
   - [PCA](#4a--pca--principal-component-analysis) · [LDA](#4b--lda--linear-discriminant-analysis) · [t-SNE](#4c--t-sne) · [UMAP](#4d--umap) · [Autoencoder](#4e--autoencoder) · [ICA](#4f--ica--independent-component-analysis)
8. [Comparison of all methods](#-comparison-of-all-methods)
9. [Which method should I choose?](#-which-method-should-i-choose)
10. [Best practices and pitfalls](#-best-practices-and-common-pitfalls)
11. [Reproducibility](#-reproducibility)
12. [References](#-references)

---

## 🎯 About the project

This project explains and **demonstrates dimensionality reduction (DR)** with working code. Every
algorithm has its own script that contains three things: *what it is*, *how it works* (in the file's
docstring) and a *tested Python demonstration* that prints its results and saves figures.

What makes the experiments reliable:

- **No data leakage.** Scalers, selectors and PCA are placed inside scikit-learn `Pipeline`s, so during
  cross-validation they are fitted on the training folds only.
- **Repeated cross-validation** (5 folds × 3 repeats = 15 scores) instead of a single lucky split.
- **Baselines.** Every reduced model is compared with the full-feature model.
- **From-scratch checks.** PCA and LDA are re-implemented with NumPy and compared with scikit-learn.
- **One fixed seed** (`SEED = 7`) so every number can be reproduced.
- **Honest reporting.** Where a method did *not* win (the autoencoder on small data), the result is
  reported as it is.

Datasets (all built into scikit-learn, **no download needed**):

| Dataset | Size | Used for |
|---|---|---|
| Breast Cancer Wisconsin | 569 samples · 30 features · 2 classes | feature selection, PCA |
| Wine | 178 samples · 13 features · 3 classes | LDA |
| Digits | 1 797 images (8×8) · 64 features · 10 classes | PCA, t-SNE, UMAP, autoencoder |
| Swiss roll (synthetic) | 1 500 points in 3-D | t-SNE and UMAP on a curved surface |
| Mixed signals (synthetic) | 3 sources · 3 "microphones" | ICA |

---

## 📊 Results at a glance

| Method | Data | Main result |
|---|---|---|
| **Feature selection** | Breast Cancer | A correlation filter keeps **20 of 30** features at **0.975** accuracy (all 30: 0.976). L1 (0.968) and RFE (0.963) beat ANOVA top-8 (0.951). |
| **PCA** | Breast Cancer | **10 components** keep 95 % of the variance of 30 features and give **0.979** accuracy (all 30: 0.976). |
| **LDA** | Wine | 2-D LDA → **0.991** accuracy, 2-D PCA → 0.959. |
| **t-SNE** | Swiss roll, Digits | Unrolls the roll (correlation **0.883** vs PCA 0.218); separates the ten digits (**0.973** vs PCA 0.556). |
| **UMAP** | Swiss roll, Digits | Best unrolling (**0.949**); digits **0.977**; transforms unseen images (**0.969**). |
| **Autoencoder** | Digits | Did **not** beat PCA at equal code size (8 units: MSE 0.0282 vs 0.0248). |
| **ICA** | Mixed signals | Recovers all 3 sources (correlation 1.0, 1.0, 1.0); PCA does not (0.719, 0.757, 0.664). |

> 📄 A complete written report with all figures is included: **[`Dimensionality_Reduction_Report.pdf`](Dimensionality_Reduction_Report.pdf)**

---

## 🗂 Project structure

```text
dimensionality-reduction-seid/
├── README.md                          ← this file
├── Dimensionality_Reduction_Report.pdf ← full written report (13 pages)
├── requirements.txt                   ← Python packages
├── common.py                          ← seed, figure saving, results.json helper
├── run_all.py                         ← runs every script, saves logs
│
├── 3_feature_selection.py             ← filter / wrapper / embedded selection
├── 4A_pca.py                          ← PCA (maximum variance)
├── 4B_lda.py                          ← LDA (maximum class separation)
├── 4C_tsne.py                         ← t-SNE (local similarity)
├── 4D_umap.py                         ← UMAP (local + global structure)
├── 4E_autoencoder.py                  ← autoencoder (neural compression)
├── 4F_ica.py                          ← ICA (independent sources)
│
└── results/                           ← figures (.png), results.json, logs/
```

| File | Algorithm | Main idea | Dataset |
|---|---|---|---|
| `3_feature_selection.py` | Filter, wrapper, embedded | Keep the best original columns | Breast Cancer |
| `4A_pca.py` | PCA | Preserve maximum variance | Breast Cancer, Digits |
| `4B_lda.py` | LDA | Maximise class separation | Wine |
| `4C_tsne.py` | t-SNE | Preserve local similarity for pictures | Swiss roll, Digits |
| `4D_umap.py` | UMAP | Preserve local and some global structure | Swiss roll, Digits |
| `4E_autoencoder.py` | Autoencoder | Learn a compressed code with a neural network | Digits |
| `4F_ica.py` | ICA | Separate statistically independent sources | Mixed signals |

---

## 🚀 Quick start

```bash
# 1. get the project
git clone <your-repository-url>
cd dimensionality-reduction-seid

# 2. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. install the packages
pip install -r requirements.txt

# 4. run everything (about 1.5 minutes)
python run_all.py

# ... or run one algorithm at a time
python 4A_pca.py
python 4B_lda.py
python 4C_tsne.py
python 4D_umap.py
python 4E_autoencoder.py
python 4F_ica.py
python 3_feature_selection.py
```

- Every script **prints its results** and **saves its figures** into `results/`.
- Numbers are collected in `results/results.json`; console output is kept in `results/logs/`.
- Want the plot windows to pop up as well? Set `SHOW_PLOTS=1` (Windows PowerShell: `$env:SHOW_PLOTS=1`).

---

## 🧠 What is dimensionality reduction?

A dataset is a table: every row is an observation and every column is a **feature** (a dimension).
Dimensionality reduction replaces the *n* original columns by a much smaller set of *k* columns while
keeping as much of the useful structure as possible. A good analogy is a **map**: a flat map is a
lower-dimensional picture of a round planet, and a good map keeps the distances that matter for your journey.

**Why use it?**

| Problem | How DR helps |
|---|---|
| **Curse of dimensionality**: in high dimensions points become sparse and every point is "far" from every other | Fewer dimensions make distances meaningful again |
| **Overfitting**: each noisy feature is a chance to memorise accidental patterns | Fewer inputs, simpler models |
| **Speed and memory** | Faster training, smaller storage |
| **Visualisation**: humans see 2-D or 3-D only | Draw 64-pixel images or 30 measurements on one page |
| **Redundancy**: radius, perimeter and area measure almost the same thing | Merge or remove duplicates |

**Two families**

| Family | Idea | Methods here |
|---|---|---|
| **Feature selection** | Keep a *subset* of the original columns | variance, correlation, ANOVA, mutual information, RFE, L1, random forest |
| **Feature extraction** | *Build new* columns from all the old ones | PCA, LDA, ICA (linear) · t-SNE, UMAP, autoencoder (non-linear) |

**General workflow:** clean the data → **scale** → choose a method and *k* → fit → transform → **evaluate**
(explained variance, reconstruction error, downstream accuracy, neighbourhood preservation).

---

## ✂️ Feature selection (script `3_feature_selection.py`)

| Family | How features are judged | Cost | Used here |
|---|---|---|---|
| **Filter** | A statistic per feature, no model | low | variance threshold, correlation filter, ANOVA F-test, mutual information |
| **Wrapper** | Retrain a model on subsets | high | Recursive Feature Elimination (RFE) |
| **Embedded** | Selection during training | medium | L1 (Lasso-type) logistic regression, random-forest importance |

**Findings on Breast Cancer (30 features):**

- **Variance threshold** (scaled to 0–1, threshold 0.015) flags 11 features, mostly "standard-error" columns.
  Caution: low variance can also come from one outlier, so this is only a first screen.
- **Correlation filter** (|r| > 0.90): **21 redundant pairs**; the strongest are mean radius–mean perimeter (r = 0.998)
  and worst radius–worst perimeter (r = 0.994). Dropping 10 columns leaves 20.
- **ANOVA and mutual information** share 7 of their top 8 features, but both pick six size-related columns
  (mean/worst radius, perimeter, area), which are largely duplicates.
- **RFE** and **L1** choose more *complementary* features (for example worst texture and worst smoothness).
  L1 kept 9 features.
- **Random forest** ranks worst perimeter (0.137), worst radius (0.121) and worst concave points (0.119) highest.

**Leak-free accuracy (RBF-SVM, 5-fold × 3 repeats):**

| Feature set | Features | CV accuracy | ± std |
|---|---|---|---|
| All 30 features | 30 | 0.976 | 0.011 |
| Correlation filter (abs r > 0.90) | 20 | 0.975 | 0.013 |
| ANOVA top-8 | 8 | 0.951 | 0.023 |
| Mutual-info top-8 | 8 | 0.951 | 0.023 |
| RFE-logistic 8 | 8 | 0.963 | 0.011 |
| L1-logistic selector | 9 | 0.968 | 0.015 |
| Random-forest top-8 | 8 | 0.957 | 0.023 |

**Take-aways:** (1) a third of the columns are pure duplication, removing them costs nothing;
(2) methods that look at features *together* (L1, RFE) beat one-by-one filters; (3) with ANOVA the
accuracy climbs from 0.907 (1 feature) to 0.951 (8 features), stays level to 15 features (0.954) and reaches the
full-feature level (0.979) at 20 features, so an 8-feature subset costs about 2.5 percentage points.

<p align="center"><img src="results/3C_selection_comparison.png" width="92%" alt="Selection comparison"></p>
<p align="center"><img src="results/3A_variance_correlation.png" width="92%" alt="Variance and correlation"></p>

**Selection or extraction?** Selection keeps the original, **explainable** columns. Extraction builds new
combined columns that are usually more compact but harder to explain.

---

## 🧩 Feature extraction (scripts `4A`–`4F`)

### 4A · PCA — Principal Component Analysis
*Unsupervised · linear · "preserves maximum variance"* → `4A_pca.py`

**How it works:** standardise → covariance matrix → eigenvectors (directions) and eigenvalues (variance) → keep the top *k* → project `Z = X · W_k`.

**Results**

- PC1 explains **44.3 %** and PC2 **19.0 %** of the Breast Cancer variance.
  **5 / 7 / 10 components** are enough for 80 / 90 / 95 %.
- All 30 PC1 loadings are positive (largest on concavity features, ≈ 0.26): PC1 acts like a "tumour size / severity" score.
- Logistic regression: **0.979** with 10 components vs **0.976** with all 30 features; even 2 components give 0.951.
- Digits: **31** components keep 90 % and **40** keep 95 % of the pixel variance.
- ✅ **From-scratch check:** NumPy eigen-decomposition matches scikit-learn (variance ratios differ by < 1e-15).

<p align="center"><img src="results/4A_pca_breast_cancer.png" width="95%" alt="PCA breast cancer"></p>
<p align="center"><img src="results/4A_eigen_digits.png" width="75%" alt="Eigen digits"></p>

**Use for:** compression, denoising, pre-processing. **Limits:** only linear structure; components are hard to name.

---

### 4B · LDA — Linear Discriminant Analysis
*Supervised · linear · "maximises class separation"* → `4B_lda.py`

**How it works:** class means and overall mean → within-class scatter `S_W` and between-class scatter `S_B` → eigenproblem of `S_W⁻¹ S_B` → keep leading eigenvectors. With *C* classes there are **at most C − 1 axes**.

**Results (Wine, 3 classes)**

- Two LDA axes carry **68.7 %** and **31.3 %** of the between-class variance.
- 7-NN accuracy on 2 components: **LDA 0.991** vs PCA 0.959.
- ✅ **From-scratch check:** the scatter-matrix implementation gives axes with correlation 1.0 and 1.0 to scikit-learn's.

<p align="center"><img src="results/4B_pca_vs_lda.png" width="80%" alt="PCA vs LDA"></p>

**Use for:** features for a classifier when labels exist. **Limits:** needs labels, assumes Gaussian classes with similar spread, at most C − 1 features.

---

### 4C · t-SNE
*Unsupervised · non-linear · "preserves local similarity"* → `4C_tsne.py`

**How it works:** distances → neighbour probabilities (Gaussian, width set by **perplexity**) → place points in 2-D using a heavy-tailed Student-t → minimise the KL divergence by gradient descent.

**Results**

- **Swiss roll:** PCA only looks at the roll from the side (trustworthiness 0.931, unrolling correlation 0.218);
  t-SNE follows the sheet (1.0, 0.883) but breaks it into pieces.
- **Digits:** ten clean islands (10-NN accuracy **0.973**, PCA only 0.556). Perplexity 5 / 30 / 100 gives 0.973 / 0.973 / 0.965: stable, but the shapes change.

<p align="center"><img src="results/4C_tsne_digits.png" width="98%" alt="t-SNE digits"></p>

**Use for:** 2-D / 3-D exploration. **Limits:** distances *between* clusters and cluster *sizes* mean nothing; slow on big data; no `.transform()` for new points; results vary with the seed.

---

### 4D · UMAP
*Unsupervised · non-linear · "local and some global structure"* → `4D_umap.py`

**How it works:** weighted k-nearest-neighbour graph → initial layout → optimise the layout so its graph matches the original (cross-entropy). `n_neighbors` controls local vs global focus, `min_dist` controls packing.

**Results**

- **Swiss roll:** best unrolling, correlation **0.949** (trustworthiness 0.999).
- **Digits:** accuracy **0.977** (n_neighbors 5 / 15 / 50 → 0.978 / 0.977 / 0.963).
- **New data:** fitted on 1 437 images, UMAP placed 360 unseen images correctly (10-NN accuracy **0.969**), something t-SNE cannot do.

<p align="center"><img src="results/4D_swiss_roll_comparison.png" width="98%" alt="Swiss roll comparison"></p>
<p align="center"><img src="results/4D_umap_digits.png" width="85%" alt="UMAP digits"></p>

**Use for:** visualisation and general reduction, including transforming new samples.

---

### 4E · Autoencoder
*Unsupervised · non-linear · "learns a compressed representation with a neural network"* → `4E_autoencoder.py`

```text
input (64) → 48 → CODE (2 / 8 / 16) → 48 → output (64)
            └─ encoder ─┘            └─ decoder ─┘
```

**How it works:** the network is trained to rebuild its own input through a narrow code; the reconstruction error (MSE) is minimised; afterwards only the encoder is used. Built with scikit-learn's `MLPRegressor`, so **TensorFlow/PyTorch are not needed**.

**Results (test MSE, lower is better)**

| Code size | Autoencoder | PCA |
|---|---|---|
| 2 | 0.0561 | 0.0547 |
| 8 | 0.0282 | 0.0248 |
| 16 | 0.0189 | 0.0121 |

> ⚠️ **Honest note:** on a small dataset like Digits, PCA is already almost optimal, so the autoencoder
> **does not win**. Autoencoders shine with larger, more strongly non-linear data. A 2-unit code also
> separates the classes poorly (10-NN accuracy 0.571), so use t-SNE or UMAP for 2-D pictures.

<p align="center"><img src="results/4E_reconstruction.png" width="75%" alt="Reconstruction"></p>

---

### 4F · ICA — Independent Component Analysis
*Unsupervised · linear · "separates statistically independent sources"* → `4F_ica.py`

**How it works:** model `X = A·S` → centre and whiten (PCA step) → rotate to maximise non-Gaussianity (FastICA). Order, sign and scale of the outputs are arbitrary.

**Experiment:** a slow sine, a sawtooth and spiky noise are mixed by a 3×3 matrix (three "microphones") and unmixed.
ICA recovers every source (|correlation| = **1.0, 1.0, 1.0**); PCA stays mixed (0.719, 0.757, 0.664).

<p align="center"><img src="results/4F_ica.png" width="75%" alt="ICA"></p>

---

## ⚖️ Comparison of all methods

| Method | Type | Properties | Optimises | Best for |
|---|---|---|---|---|
| PCA | Extraction | Linear · unsupervised | Retained variance | Compression, denoising, pre-processing |
| LDA | Extraction | Linear · supervised | Class separation | Features for a classifier |
| t-SNE | Extraction | Non-linear · unsupervised | Neighbour probabilities | 2-D / 3-D visualisation |
| UMAP | Extraction | Non-linear · unsupervised (supervised optional) | Neighbour-graph similarity | Visualisation and general reduction |
| Autoencoder | Extraction | Non-linear · unsupervised | Reconstruction error | Large, complex data (images, sensors) |
| ICA | Extraction | Linear · unsupervised | Statistical independence | Source separation (audio, EEG) |
| Filter / wrapper / embedded | Selection | Mostly supervised | Relevance of original columns | When every variable must stay explainable |

---

## 🧭 Which method should I choose?

```text
Must keep the original variable names?  ── yes ─▶  FEATURE SELECTION (L1 / RFE / correlation filter)
        │ no
Mixed signals from several sources?     ── yes ─▶  ICA
        │ no
Only want to LOOK at the data (2-D)?    ── yes ─▶  UMAP or t-SNE
        │ no
Have labels, want features for a model? ── yes ─▶  LDA
        │ no
General compression / pre-processing?   ── yes ─▶  PCA
        │ no
Large, strongly non-linear data?        ── yes ─▶  Autoencoder (compare with PCA first!)
```

---

## ✅ Best practices and common pitfalls

- **Scale first.** Large-unit features otherwise dominate PCA, distances and L1 penalties.
- **Avoid leakage.** Fit scaler, selector and PCA on training data only (see the `Pipeline`s in the scripts).
- **Always compare with a baseline** model that uses all features.
- **Choose *k* with evidence:** cumulative explained variance, plus the accuracy curve of the final task.
- **Do not over-read t-SNE / UMAP pictures.** Gaps, cluster sizes and distances between clusters can be artefacts; try several seeds and parameters.
- **Interpretability costs:** a principal component mixes all features; use selection when you must explain decisions.
- **Expect information loss.** The smallest feature set is not automatically the best one.

---

## 🔁 Reproducibility

- Fixed seed `SEED = 7` in `common.py`; cross-validation is repeated with fixed splits.
- Built with Python 3.12 and scikit-learn 1.x; `umap-learn` needs `numba` (installed automatically).
- UMAP and t-SNE may differ slightly between library versions or operating systems; the conclusions stay the same.
- All numbers quoted in this README come from `results/results.json`.

---

## 📚 References

1. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, JMLR 12, 2011.
2. Pearson (1901) and Hotelling (1933): Principal Component Analysis.
3. Fisher, *The use of multiple measurements in taxonomic problems*, Annals of Eugenics, 1936 (LDA).
4. van der Maaten & Hinton, *Visualizing Data using t-SNE*, JMLR 9, 2008.
5. McInnes, Healy & Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, 2018.
6. Hinton & Salakhutdinov, *Reducing the Dimensionality of Data with Neural Networks*, Science 313, 2006.
7. Hyvärinen & Oja, *Independent Component Analysis: Algorithms and Applications*, Neural Networks 13, 2000.

---

<div align="center">

**Seid Dereje** · ID **1707/16** · Section **B**
Software Engineering · Kombolcha Institute of Technology

</div>
