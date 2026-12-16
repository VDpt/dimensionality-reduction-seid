"""
Part 4F - ICA (Independent Component Analysis)       "separates statistically independent sources"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  ICA is an UNSUPERVISED, LINEAR method that splits a mixed signal into
  components that are statistically INDEPENDENT and non-Gaussian. Classic use:
  the "cocktail-party problem" - several microphones record several speakers
  at once and ICA recovers every voice.

HOW IT WORKS
  Model:  X = A S    (observed mixtures = mixing matrix x hidden sources)
  1. Centre and whiten the data (a PCA step: uncorrelated, unit variance).
  2. Rotate to find an unmixing matrix W so that S = W X is as NON-GAUSSIAN as
     possible (kurtosis or negentropy). FastICA does this with a fixed-point loop.
  PCA only decorrelates; ICA goes further and makes the outputs independent.
  The ORDER, SIGN and SCALE of the recovered sources are arbitrary.

EXPERIMENT : three sources (slow sine, sawtooth, spiky Laplace noise) are mixed by a
             3x3 matrix (three "microphones") and then unmixed.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA, PCA

from common import SEED, banner, record, save_fig

banner("4F  ICA  -  three sources, three microphones")
rng = np.random.RandomState(3)
t = np.linspace(0, 10, 3000)
S = np.c_[np.sin(2 * np.pi * 0.7 * t),                    # slow tone
          2 * ((1.3 * t) % 1) - 1,                          # sawtooth
          rng.laplace(size=t.size) * .35]                   # spiky, noise-like voice
S += .03 * rng.normal(size=S.shape)
A = np.array([[.9, .6, .3], [.4, 1.0, .7], [.2, .5, 1.1]])  # mixing matrix
M = S @ A.T
print("sources", S.shape, "-> mixtures", M.shape)

S_ica = FastICA(3, whiten="unit-variance", random_state=SEED, max_iter=1000).fit_transform(M)
S_pca = PCA(3, whiten=True).fit_transform(M)
match = lambda E: np.abs(np.corrcoef(S.T, E.T)[:3, 3:]).max(axis=1).round(3).tolist()
res = {"ICA": match(S_ica), "PCA": match(S_pca)}
print("best |correlation| of each true source with the recovered signals")
print("  ICA:", res["ICA"])
print("  PCA:", res["PCA"])
record("ica_match", res)

fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True)
titles = ["True sources", "Microphone mixtures",
          "ICA output (|corr| " + ", ".join(f"{x:.2f}" for x in res["ICA"]) + ")",
          "PCA output (|corr| " + ", ".join(f"{x:.2f}" for x in res["PCA"]) + ")"]
for a, d, nm in zip(axes, [S, M, S_ica, S_pca], titles):
    a.plot(d[:700], lw=.8); a.set_title(nm, fontsize=9); a.grid(False)
save_fig("4F_ica.png")
