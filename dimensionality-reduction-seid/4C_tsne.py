"""
Part 4C - t-SNE (t-distributed Stochastic Neighbour Embedding)   "preserves local similarity"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  t-SNE is a NON-LINEAR, UNSUPERVISED method made for drawing high-dimensional
  data in 2-D or 3-D. Points that are neighbours in the original space stay
  neighbours in the picture.

HOW IT WORKS
  1. Turn pairwise distances into neighbour probabilities P with a Gaussian
     whose width is set by the PERPLEXITY (roughly "how many neighbours count").
  2. Place the points in 2-D and compute probabilities Q with a heavy-tailed
     Student-t distribution (this avoids the "crowding problem").
  3. Move the points by gradient descent to minimise KL(P || Q).

WARNINGS  Distances BETWEEN clusters and cluster SIZES are not meaningful;
          results change with the random seed; there is no .transform() for new data.

TESTS : (a) Swiss roll - a curved sheet whose true "unrolled" position is known.
        (b) Digits     - effect of the perplexity, compared with PCA.
"""
import time

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from common import SEED, banner, record, save_fig


def knn_cv(Z, y):
    return round(float(cross_val_score(KNeighborsClassifier(10), Z, y,
                 cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()), 3)


# ---------------------------------------------------------------- (a) Swiss roll
banner("4C  t-SNE  -  (a) Swiss roll")
Xr, tr = make_swiss_roll(1500, noise=.05, random_state=SEED)
Z_pca = PCA(2).fit_transform(Xr)
Z_tsne = TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(Xr)
unroll = lambda Z: round(float(max(abs(np.corrcoef(Z[:, j], tr)[0, 1]) for j in (0, 1))), 3)
for name, Z in (("PCA", Z_pca), ("t-SNE", Z_tsne)):
    t = round(float(trustworthiness(Xr, Z, n_neighbors=12)), 3)
    print(f"{name:6s} trustworthiness {t}   unrolling correlation {unroll(Z)}")
    record("swiss_trust", {name: t}, merge=True)
    record("swiss_unrolling_corr", {name: unroll(Z)}, merge=True)

fig = plt.figure(figsize=(12, 4))
ax = fig.add_subplot(1, 3, 1, projection="3d")
ax.scatter(Xr[:, 0], Xr[:, 1], Xr[:, 2], c=tr, cmap="Spectral", s=3)
ax.set_title("3-D Swiss roll")
for i, (Z, t) in enumerate(((Z_pca, "PCA"), (Z_tsne, "t-SNE")), 2):
    a = fig.add_subplot(1, 3, i)
    a.scatter(Z[:, 0], Z[:, 1], c=tr, cmap="Spectral", s=3)
    a.set_title(t)
save_fig("4C_swiss_roll_pca_tsne.png")

# ---------------------------------------------------------------- (b) Digits
banner("4C  t-SNE  -  (b) Digits and the perplexity")
dg = load_digits()
Xd, yd = dg.data, dg.target
Xd_s = StandardScaler().fit_transform(Xd)
Zp = PCA(2).fit_transform(Xd_s)
record("digits_2d", {"PCA": {"trust": round(float(trustworthiness(Xd_s, Zp, n_neighbors=10)), 3),
                             "knn": knn_cv(Zp, yd)}}, merge=True)
print("PCA", {"trust": round(float(trustworthiness(Xd_s, Zp, n_neighbors=10)), 3), "knn": knn_cv(Zp, yd)})

emb = {}
for p in (5, 30, 100):
    t0 = time.time()
    tsne = TSNE(2, perplexity=p, init="pca", random_state=SEED)
    emb[p] = tsne.fit_transform(Xd_s)
    res = {"trust": round(float(trustworthiness(Xd_s, emb[p], n_neighbors=10)), 3), "knn": knn_cv(emb[p], yd)}
    print(f"t-SNE perplexity {p:3d}: {res}   KL divergence {tsne.kl_divergence_:.3f}   ({time.time() - t0:.0f}s)")
    record("digits_2d", {f"t-SNE p={p}": res}, merge=True)
    if p == 30:
        record("tsne_kl_p30", round(float(tsne.kl_divergence_), 3))

fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
panels = [(Zp, "PCA (linear): classes overlap")] + [(emb[p], f"t-SNE, perplexity {p}") for p in (5, 30, 100)]
for a, (Z, t) in zip(ax, panels):
    sc = a.scatter(Z[:, 0], Z[:, 1], c=yd, cmap="tab10", s=5)
    a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
plt.colorbar(sc, ax=ax[-1], label="digit")
save_fig("4C_tsne_digits.png")
