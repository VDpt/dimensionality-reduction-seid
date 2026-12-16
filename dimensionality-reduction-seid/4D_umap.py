"""
Part 4D - UMAP (Uniform Manifold Approximation and Projection)   "local + some global structure"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

INSTALL FIRST:   pip install umap-learn

WHAT IS IT?
  UMAP is a NON-LINEAR, UNSUPERVISED method based on manifold theory. Like t-SNE
  it keeps local neighbourhoods, but it is usually faster, keeps more of the
  global layout, and - unlike t-SNE - it CAN transform NEW data (.transform()).

HOW IT WORKS
  1. Build a weighted k-nearest-neighbour graph (fuzzy topological representation).
     n_neighbors decides local (small) versus global (large) focus.
  2. Start a low-dimensional layout (spectral embedding).
  3. Optimise the layout so that its graph matches the original graph
     (cross-entropy loss). min_dist decides how tightly points may pack.

TESTS : (a) Swiss roll  (b) Digits and the parameters  (c) transforming NEW data
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import SEED, banner, record, save_fig

try:
    import umap
except ImportError:
    raise SystemExit("umap-learn is not installed. Run:  pip install umap-learn")


def knn_cv(Z, y):
    return round(float(cross_val_score(KNeighborsClassifier(10), Z, y,
                 cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()), 3)


# ---------------------------------------------------------------- (a) Swiss roll
banner("4D  UMAP  -  (a) Swiss roll (PCA, t-SNE and UMAP side by side)")
Xr, tr = make_swiss_roll(1500, noise=.05, random_state=SEED)
Z_pca = PCA(2).fit_transform(Xr)
Z_tsne = TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(Xr)
Z_umap = umap.UMAP(n_neighbors=15, min_dist=.1, random_state=SEED).fit_transform(Xr)
unroll = lambda Z: round(float(max(abs(np.corrcoef(Z[:, j], tr)[0, 1]) for j in (0, 1))), 3)
trust = lambda Z: round(float(trustworthiness(Xr, Z, n_neighbors=12)), 3)
for name, Z in (("PCA", Z_pca), ("t-SNE", Z_tsne), ("UMAP", Z_umap)):
    print(f"{name:6s} trustworthiness {trust(Z)}   unrolling correlation {unroll(Z)}")
    record("swiss_trust", {name: trust(Z)}, merge=True)
    record("swiss_unrolling_corr", {name: unroll(Z)}, merge=True)

fig = plt.figure(figsize=(15, 4))
ax = fig.add_subplot(1, 4, 1, projection="3d")
ax.scatter(Xr[:, 0], Xr[:, 1], Xr[:, 2], c=tr, cmap="Spectral", s=3)
ax.set_title("3-D Swiss roll")
for i, (Z, t) in enumerate(((Z_pca, "PCA"), (Z_tsne, "t-SNE"), (Z_umap, "UMAP")), 2):
    a = fig.add_subplot(1, 4, i)
    a.scatter(Z[:, 0], Z[:, 1], c=tr, cmap="Spectral", s=3)
    a.set_title(f"{t}  (trust {trust(Z)})")
save_fig("4D_swiss_roll_comparison.png")

# ---------------------------------------------------------------- (b) Digits
banner("4D  UMAP  -  (b) Digits and the two parameters")
dg = load_digits()
Xd, yd = dg.data, dg.target
Xd_s = StandardScaler().fit_transform(Xd)
settings = [(5, 0.1), (15, 0.1), (50, 0.5)]
emb, params = {}, {}
for nn, md in settings:
    emb[(nn, md)] = umap.UMAP(n_neighbors=nn, min_dist=md, random_state=SEED).fit_transform(Xd_s)
    res = {"trust": round(float(trustworthiness(Xd_s, emb[(nn, md)], n_neighbors=10)), 3),
           "knn": knn_cv(emb[(nn, md)], yd)}
    params[f"n_neighbors={nn}, min_dist={md}"] = res
    print(f"n_neighbors={nn:2d} min_dist={md}: {res}")
record("umap_params", params)
record("digits_2d", {"UMAP": params["n_neighbors=15, min_dist=0.1"]}, merge=True)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for a, ((nn, md), Z) in zip(ax, emb.items()):
    sc = a.scatter(Z[:, 0], Z[:, 1], c=yd, cmap="tab10", s=5)
    a.set_title(f"n_neighbors={nn}, min_dist={md}", fontsize=10); a.set_xticks([]); a.set_yticks([])
plt.colorbar(sc, ax=ax[-1], label="digit")
save_fig("4D_umap_digits.png")

# ---------------------------------------------------------------- (c) new data
banner("4D  UMAP  -  (c) .transform() on NEW data (t-SNE cannot do this)")
Xtr, Xte, ytr, yte = train_test_split(Xd_s, yd, test_size=.2, stratify=yd, random_state=SEED)
model = umap.UMAP(n_neighbors=15, min_dist=.1, random_state=SEED).fit(Xtr)
Ztr, Zte = model.embedding_, model.transform(Xte)
acc = round(float(KNeighborsClassifier(10).fit(Ztr, ytr).score(Zte, yte)), 3)
print(f"fit on {len(Xtr)} images, transformed {len(Xte)} unseen images -> 10-NN accuracy {acc}")
record("umap_transform_knn", acc)

plt.figure(figsize=(7, 5.5))
plt.scatter(Ztr[:, 0], Ztr[:, 1], c="lightgray", s=6, label="training images")
sc = plt.scatter(Zte[:, 0], Zte[:, 1], c=yte, cmap="tab10", s=16, edgecolor="k", lw=.2, label="new (test) images")
plt.colorbar(sc, label="digit")
plt.title(f"UMAP .transform(): unseen digits land in the right islands (acc {acc})", fontsize=9)
plt.legend(fontsize=8)
save_fig("4D_umap_transform.png")
