"""
Part 4A - PCA (Principal Component Analysis)            "preserves maximum variance"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  PCA is an UNSUPERVISED, LINEAR feature-extraction method. It builds new
  features (principal components) that are weighted sums of the old ones.
  PC1 points where the data vary most, PC2 is the next direction and is
  perpendicular to PC1, and so on.

HOW IT WORKS
  1. Standardise the data (mean 0, standard deviation 1).
  2. Compute the covariance matrix.
  3. Find its eigenvectors (directions) and eigenvalues (variance per direction).
  4. Sort by eigenvalue, keep the top k eigenvectors W_k.
  5. Project:  Z = X_std @ W_k

DATA : Breast Cancer (30 features) for accuracy tests, Digits (64 pixels) for images.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, banner, record, save_fig

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


def cv_acc(model, X, y):
    s = cross_val_score(model, X, y, cv=CV, n_jobs=-1)
    return round(float(s.mean()), 3), round(float(s.std()), 3)


# ------------------------------------------------------------------ 1. from scratch
banner("4A  PCA  -  step 1: PCA from scratch (to see HOW it works)")
dg = load_digits()
Xd, yd = dg.data, dg.target
Xd_s = StandardScaler().fit_transform(Xd)
cov = np.cov(Xd_s, rowvar=False)
vals, vecs = np.linalg.eigh(cov)
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]
manual_ratio = vals[:5] / vals.sum()
sk_ratio = PCA().fit(Xd_s).explained_variance_ratio_[:5]
Z_manual = Xd_s @ vecs[:, :2]
Z_sk = PCA(2).fit_transform(Xd_s)
axis_corr = [abs(np.corrcoef(Z_manual[:, j], Z_sk[:, j])[0, 1]) for j in range(2)]
print("manual  variance ratios (PC1..PC5):", np.round(manual_ratio, 4))
print("sklearn variance ratios (PC1..PC5):", np.round(sk_ratio, 4))
print("largest difference :", f"{np.abs(manual_ratio - sk_ratio).max():.2e}")
print("axis correlation manual vs sklearn (sign may flip):", np.round(axis_corr, 6))
record("pca_manual_check", {"max_ratio_diff": float(np.abs(manual_ratio - sk_ratio).max()),
                            "axis_corr": [round(float(a), 6) for a in axis_corr]})

# ------------------------------------------------------------------ 2. breast cancer
banner("4A  PCA  -  step 2: Breast Cancer (30 -> k features)")
bc = load_breast_cancer(as_frame=True)
X, y = bc.data, bc.target
names = np.array(X.columns)
Xs = StandardScaler().fit_transform(X)
pca = PCA().fit(Xs)
cum = np.cumsum(pca.explained_variance_ratio_)
n80, n90, n95 = [int(np.argmax(cum >= t) + 1) for t in (.80, .90, .95)]
print(f"PC1 explains {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%}")
print(f"components for 80% / 90% / 95% variance: {n80} / {n90} / {n95}")
record("pca_bc_var", {"pc1": round(float(pca.explained_variance_ratio_[0]), 3),
                      "pc2": round(float(pca.explained_variance_ratio_[1]), 3),
                      "comp_for_80": n80, "comp_for_90": n90, "comp_for_95": n95})

load = pd.Series(pca.components_[0], index=names).sort_values()
print("PC1 loadings - smallest:", load.head(3).round(3).to_dict())
print("PC1 loadings - largest :", load.tail(3).round(3).to_dict())
print("all PC1 loadings positive:", bool((load > 0).all()))
record("pc1_top_loadings", {"most_negative": load.head(3).round(3).to_dict(),
                            "most_positive": load.tail(3).round(3).to_dict()})

base = cv_acc(make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), X, y)
grid = [1, 2, 3, 5, 7, 10, 15, 30]
acc = {k: cv_acc(make_pipeline(StandardScaler(), PCA(k), LogisticRegression(max_iter=3000)), X, y)
       for k in grid}
print(f"\nCV accuracy, all 30 features: {base[0]}")
for k in grid:
    print(f"CV accuracy, {k:2d} components : {acc[k][0]}")
record("pca_bc_acc", {"all_30": base[0], **{str(k): v[0] for k, v in acc.items()}})

Z = PCA(2).fit_transform(Xs)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].bar(range(1, 31), pca.explained_variance_ratio_, color="#9DB4D8", label="per component")
ax[0].plot(range(1, 31), cum, "o-", ms=3, color="#C0392B", label="cumulative")
ax[0].axhline(.95, ls="--", color="gray", lw=.8)
ax[0].legend(); ax[0].set_title("Scree plot - breast cancer"); ax[0].set_xlabel("component")
ax[1].plot(grid, [acc[k][0] for k in grid], "s-", label="PCA + logistic regression")
ax[1].axhline(base[0], color="green", ls="--", label="30 original features")
ax[1].legend(); ax[1].set_title("Accuracy vs. number of components"); ax[1].set_xlabel("components")
for c, lab, col in ((0, "malignant", "#D1495B"), (1, "benign", "#00798C")):
    ax[2].scatter(Z[y == c, 0], Z[y == c, 1], s=9, alpha=.75, c=col, label=lab)
ax[2].legend(); ax[2].set_title("PCA 30 -> 2"); ax[2].set_xlabel("PC1"); ax[2].set_ylabel("PC2")
save_fig("4A_pca_breast_cancer.png")

# ------------------------------------------------------------------ 3. digits
banner("4A  PCA  -  step 3: Digits ('eigen-digits')")
cum_d = np.cumsum(PCA().fit(Xd_s).explained_variance_ratio_)
k90, k95 = int(np.argmax(cum_d >= .90) + 1), int(np.argmax(cum_d >= .95) + 1)
print(f"Digits: {k90} components keep 90% variance, {k95} keep 95% (of 64)")
record("pca_digits_comp_for_90_95", [k90, k95])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
p8 = PCA(8).fit(Xd)
ax[0].imshow(np.hstack([p8.components_[i].reshape(8, 8) for i in range(8)]), cmap="RdBu_r")
ax[0].axis("off")
ax[0].set_title("First 8 principal axes of Digits drawn as 8x8 images")
ax[1].plot(cum_d, color="#C0392B")
ax[1].set_title("Digits: cumulative variance"); ax[1].set_xlabel("components")
save_fig("4A_eigen_digits.png")
