"""
Part 4B - LDA (Linear Discriminant Analysis)             "maximises class separation"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  LDA is a SUPERVISED, LINEAR feature-extraction method. PCA ignores the labels
  and may pick a direction with big variance but no class information. LDA uses
  the labels and looks for axes that push the class means far apart while
  keeping every class compact. With C classes it gives AT MOST C - 1 axes.

HOW IT WORKS
  1. Compute the mean of every class and the overall mean.
  2. Within-class scatter   S_W = sum of the scatter inside each class.
  3. Between-class scatter  S_B = scatter of the class means around the overall mean.
  4. Solve the eigenproblem of  S_W^-1 S_B.
  5. Keep the leading eigenvectors and project the data.

DATA : Wine - 178 wines, 13 chemical features, 3 cultivars.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, banner, record, save_fig

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

banner("4B  LDA  -  Wine (13 features, 3 classes)")
wine = load_wine()
X, y = wine.data, wine.target
Xs = StandardScaler().fit_transform(X)
print("shape:", X.shape, "| classes:", [str(n) for n in wine.target_names])

# ------------------------------------------------------------- from scratch
classes = np.unique(y)
overall = Xs.mean(axis=0)
S_W = np.zeros((13, 13))
S_B = np.zeros((13, 13))
for c in classes:
    Xc = Xs[y == c]
    mc = Xc.mean(axis=0)
    S_W += (Xc - mc).T @ (Xc - mc)
    d = (mc - overall).reshape(-1, 1)
    S_B += len(Xc) * (d @ d.T)
vals, vecs = np.linalg.eig(np.linalg.pinv(S_W) @ S_B)
order = np.argsort(vals.real)[::-1]
W = vecs[:, order[:2]].real
Z_manual = Xs @ W
print("\nfrom scratch - two largest eigenvalues:", np.round(vals.real[order[:2]], 3),
      "(the others are ~0, because C - 1 = 2)")

# ------------------------------------------------------------- scikit-learn
lda = LDA(n_components=2).fit(Xs, y)
Zl = lda.transform(Xs)
axis_corr = [abs(np.corrcoef(Z_manual[:, j], Zl[:, j])[0, 1]) for j in range(2)]
print("sklearn LDA explained variance ratio:", np.round(lda.explained_variance_ratio_, 3))
print("axis correlation manual vs sklearn   :", np.round(axis_corr, 4))
record("wine_lda_ratio", lda.explained_variance_ratio_.round(3).tolist())
record("wine_lda_manual_corr", [round(float(a), 4) for a in axis_corr])

# ------------------------------------------------------------- compare with PCA
Zp = PCA(2).fit_transform(Xs)


def cv_acc(model):
    s = cross_val_score(model, X, y, cv=CV, n_jobs=-1)
    return round(float(s.mean()), 3)


a_l = cv_acc(make_pipeline(StandardScaler(), LDA(n_components=2), KNeighborsClassifier(7)))
a_p = cv_acc(make_pipeline(StandardScaler(), PCA(2), KNeighborsClassifier(7)))
print(f"\n7-NN accuracy on 2 PCA components: {a_p}")
print(f"7-NN accuracy on 2 LDA components: {a_l}")
record("wine_2d_knn_acc", {"LDA": a_l, "PCA": a_p})

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for a, Zm, t, lab in ((ax[0], Zp, f"PCA on Wine (ignores labels)  kNN acc {a_p}", "PC"),
                      (ax[1], Zl, f"LDA on Wine (uses labels)  kNN acc {a_l}", "LD")):
    for c, nm in zip(classes, wine.target_names):
        a.scatter(Zm[y == c, 0], Zm[y == c, 1], s=18, label=nm)
    a.set_title(t, fontsize=9); a.set_xlabel(f"{lab}1"); a.set_ylabel(f"{lab}2"); a.legend(fontsize=7)
save_fig("4B_pca_vs_lda.png")
