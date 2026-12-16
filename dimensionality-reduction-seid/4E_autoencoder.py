"""
Part 4E - Autoencoder                      "learns compressed representations with a neural network"
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  An autoencoder is a neural network trained to REPRODUCE ITS OWN INPUT after
  squeezing it through a narrow middle layer, the CODE (bottleneck).
  Because the code is small, the network must learn a compact summary.

      input (64) -> 48 -> CODE (2 / 8 / 16) -> 48 -> output (64)
                   |__ encoder __|   |__ decoder __|

HOW IT WORKS
  1. The encoder compresses the 64 pixels to a short code.
  2. The decoder rebuilds the 64 pixels from the code.
  3. Train by minimising the reconstruction error (mean squared error).
  4. Afterwards keep only the encoder to get the reduced features.
  With purely linear layers an autoencoder learns the same subspace as PCA;
  non-linear activations (tanh here) allow curved mappings.

This version uses scikit-learn's MLPRegressor, so no TensorFlow/PyTorch is needed.
HONEST NOTE : on a small dataset such as Digits PCA is already almost optimal,
              so the autoencoder is NOT expected to win. We measure it, not assume it.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

from common import SEED, banner, record, save_fig

banner("4E  AUTOENCODER  -  Digits (64 -> code -> 64)")
dg = load_digits()
X = MinMaxScaler().fit_transform(dg.data)
y = dg.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, stratify=y, random_state=SEED)
print(f"train {Xtr.shape}   test {Xte.shape}")


def train_ae(code):
    return MLPRegressor(hidden_layer_sizes=(48, code, 48), activation="tanh",
                        max_iter=1500, random_state=SEED).fit(Xtr, Xtr)      # target = input


def encode(A, m):
    """Run only the ENCODER half (first two layers) to get the code."""
    return np.tanh(np.tanh(A @ m.coefs_[0] + m.intercepts_[0]) @ m.coefs_[1] + m.intercepts_[1])


mse = lambda a, b: float(np.mean((a - b) ** 2))
ae = {c: train_ae(c) for c in (2, 8, 16)}
ae_mse, pca_mse = {}, {}
print("\ncode size | autoencoder MSE | PCA MSE")
for c, m in ae.items():
    ae_mse[c] = mse(m.predict(Xte), Xte)
    p = PCA(c).fit(Xtr)
    pca_mse[c] = mse(p.inverse_transform(p.transform(Xte)), Xte)
    print(f"{c:9d} | {ae_mse[c]:15.4f} | {pca_mse[c]:.4f}")
record("recon_mse", {f"code_{c}": {"autoencoder": round(ae_mse[c], 4), "pca": round(pca_mse[c], 4)} for c in ae})

Z2 = encode(Xte, ae[2])
acc2 = round(float(cross_val_score(KNeighborsClassifier(10), Z2, yte,
             cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()), 3)
print(f"\n10-NN accuracy on the 2-D code (test images): {acc2}")
record("ae2_knn_acc", acc2)

# reconstruction pictures
n = 10
p8 = PCA(8).fit(Xtr)
rows = [("Original test digits", Xte[:n]),
        (f"PCA with 8 components (MSE {pca_mse[8]:.4f})", p8.inverse_transform(p8.transform(Xte[:n]))),
        (f"Autoencoder with 8-unit code (MSE {ae_mse[8]:.4f})", ae[8].predict(Xte[:n]))]
fig, ax = plt.subplots(3, 1, figsize=(9, 3.8))
for a, (t, M) in zip(ax, rows):
    a.imshow(np.hstack([M[i].reshape(8, 8) for i in range(n)]), cmap="gray_r")
    a.set_title(t, fontsize=9); a.axis("off")
save_fig("4E_reconstruction.png")

# 2-D code + training loss
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sc = ax[0].scatter(Z2[:, 0], Z2[:, 1], c=yte, cmap="tab10", s=12)
plt.colorbar(sc, ax=ax[0], label="digit")
ax[0].set_title("Autoencoder 2-D code (test images)"); ax[0].set_xlabel("code 1"); ax[0].set_ylabel("code 2")
ax[1].plot(ae[8].loss_curve_, color="#7A5FC0")
ax[1].set_title("Training loss (8-unit code)"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("loss")
save_fig("4E_code_and_loss.png")
