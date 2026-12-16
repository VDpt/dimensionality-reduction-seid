"""
Part 3 - Feature SELECTION techniques
Course : Fundamentals of Machine Learning - Chapter 4 (Unsupervised Learning)
Author : Seid Dereje (ID 1707/16, Section B)

WHAT IS IT?
  Feature selection keeps a SUBSET of the original columns and drops the rest.
  The kept columns keep their original meaning, so the model stays explainable.

THREE FAMILIES
  Filter   : score every feature with a statistic (variance, correlation,
             ANOVA F-test, mutual information) - fast, ignores the model.
  Wrapper  : train a model again and again on different subsets (RFE) - slow.
  Embedded : selection happens while the model trains (L1 penalty, random forest).

DATA : Breast Cancer Wisconsin - 569 tumours, 30 measurements, 2 classes.
FAIRNESS : every selector sits INSIDE a scikit-learn Pipeline, so during
           cross-validation it is fitted on the training folds only (no leakage).
"""
from functools import partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from common import SEED, banner, record, save_fig

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)


class CorrFilter(BaseEstimator, TransformerMixin):
    """Drop a feature if it is correlated (|r| > thr) with an EARLIER kept feature."""

    def __init__(self, thr=0.90):
        self.thr = thr

    def fit(self, A, y=None):
        c = np.abs(np.corrcoef(A.T))
        keep = np.ones(c.shape[0], bool)
        for i in range(c.shape[0]):
            if keep[i]:
                keep[(c[i] > self.thr) & (np.arange(c.shape[0]) > i)] = False
        self.keep_ = keep
        return self

    def transform(self, A):
        return A[:, self.keep_]


def cv_acc(model, X, y):
    s = cross_val_score(model, X, y, cv=CV, n_jobs=-1)
    return round(float(s.mean()), 3), round(float(s.std()), 3)


banner("PART 3  FEATURE SELECTION  (Breast Cancer, 30 features)")
bc = load_breast_cancer(as_frame=True)
X, y = bc.data, bc.target
names = np.array(X.columns)
print("shape:", X.shape, "| class counts:", np.bincount(y))
record("bc_shape", list(X.shape))

# ---------------------------------------------------------------- 3.1 variance
Xmm = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=names)
var = Xmm.var().sort_values()
dropped_var = list(var[var < 0.015].index)
print(f"\n3.1 Variance threshold 0.015 -> drops {len(dropped_var)} features")
print(var.head(5).round(4).to_string())
record("variance_lowest5", var.head(5).round(4).to_dict())
record("variance_dropped", dropped_var)

# ------------------------------------------------------------ 3.2 correlation
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
pairs = upper.stack()
pairs = pairs[pairs > .90].sort_values(ascending=False)
dropped_corr = [c for c in upper.columns if (upper[c] > .90).any()]
print(f"\n3.2 Correlation filter |r|>0.90 -> {len(pairs)} pairs, drops {len(dropped_corr)}, keeps {30 - len(dropped_corr)}")
print(pairs.head(4).round(3).to_string())
record("corr_pairs_gt_0.90", int(len(pairs)))
record("corr_top_pairs", {f"{a} | {b}": round(float(r), 3) for (a, b), r in pairs.head(6).items()})
record("corr_dropped", dropped_corr)
record("corr_kept_count", int(30 - len(dropped_corr)))

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
var.plot.barh(ax=ax[0], color="#3B7DD8")
ax[0].axvline(.015, color="crimson", ls="--", label="threshold 0.015")
ax[0].set_title("3.1  Variance of each feature (scaled to 0-1)")
ax[0].legend()
ax[0].tick_params(axis="y", labelsize=6)
im = ax[1].imshow(X.corr(), cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_xticks(range(30)); ax[1].set_yticks(range(30))
ax[1].set_xticklabels(names, rotation=90, fontsize=5)
ax[1].set_yticklabels(names, fontsize=5)
ax[1].set_title("3.2  Correlation matrix (blocks = redundant features)")
ax[1].grid(False)
plt.colorbar(im, ax=ax[1], fraction=.046)
save_fig("3A_variance_correlation.png")

# ------------------------------------------------------------ 3.3 univariate
f_scores = pd.Series(f_classif(X, y)[0], index=names).sort_values(ascending=False)
mi_scores = pd.Series(mutual_info_classif(X, y, random_state=SEED), index=names).sort_values(ascending=False)
top_f, top_mi = list(f_scores.index[:8]), list(mi_scores.index[:8])
print("\n3.3 ANOVA top-8 :", top_f)
print("    MI    top-8 :", top_mi)
print("    overlap     :", len(set(top_f) & set(top_mi)), "of 8")
record("anova_top8", top_f)
record("mi_top8", top_mi)
record("anova_mi_overlap_top8", len(set(top_f) & set(top_mi)))

# -------------------------------------------------------------------- 3.4 RFE
Xs = StandardScaler().fit_transform(X)
rfe = RFE(LogisticRegression(max_iter=3000), n_features_to_select=8).fit(Xs, y)
print("\n3.4 RFE (8)      :", list(names[rfe.support_]))
record("rfe_8", list(names[rfe.support_]))

# ------------------------------------------------------------- 3.5 embedded
l1 = LogisticRegression(penalty="l1", solver="liblinear", C=.15, random_state=SEED).fit(Xs, y)
nz = np.abs(l1.coef_[0]) > 0
print(f"\n3.5 L1 logistic keeps {nz.sum()} features:", list(names[nz]))
record("l1_kept_count", int(nz.sum()))
record("l1_kept", list(names[nz]))
rf = RandomForestClassifier(300, random_state=SEED).fit(X, y)
imp = pd.Series(rf.feature_importances_, index=names).sort_values(ascending=False)
print("    Random-forest top-8:", list(imp.index[:8]))
record("rf_top8", list(imp.index[:8]))
record("rf_top8_importance", imp.head(8).round(3).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5))
f_scores.head(12)[::-1].plot.barh(ax=ax[0], color="#2E9E6B")
ax[0].set_title("3.3  ANOVA F-score (top 12)")
imp.head(12)[::-1].plot.barh(ax=ax[1], color="#D9822B")
ax[1].set_title("3.5  Random-forest importance (top 12)")
save_fig("3B_feature_scores.png")

# ------------------------------------------------ 3.6 leak-free accuracy test
clf = lambda: SVC(kernel="rbf", C=3, gamma="scale")
experiments = {
    "All 30 features": make_pipeline(StandardScaler(), clf()),
    "Correlation filter (|r|>0.90)": make_pipeline(StandardScaler(), CorrFilter(.90), clf()),
    "ANOVA top-8": make_pipeline(StandardScaler(), SelectKBest(f_classif, k=8), clf()),
    "Mutual-info top-8": make_pipeline(StandardScaler(), SelectKBest(
        partial(mutual_info_classif, random_state=SEED), k=8), clf()),
    "RFE-logistic 8": make_pipeline(StandardScaler(), RFE(
        LogisticRegression(max_iter=3000), n_features_to_select=8), clf()),
    "L1-logistic selector": make_pipeline(StandardScaler(), SelectFromModel(
        LogisticRegression(penalty="l1", solver="liblinear", C=.15, random_state=SEED)), clf()),
    "Random-forest top-8": make_pipeline(StandardScaler(), SelectFromModel(
        RandomForestClassifier(200, random_state=SEED), max_features=8, threshold=-np.inf), clf()),
}
print("\n3.6 Cross-validated accuracy (SVM, 5-fold x 3 repeats)")
rows = []
for name, model in experiments.items():
    m, s = cv_acc(model, X, y)
    rows.append((name, m, s))
    print(f"    {name:32s} {m:.3f} +- {s:.3f}")
sel = pd.DataFrame(rows, columns=["method", "mean", "std"])
record("selection_cv", {r.method: [r["mean"], r["std"]] for _, r in sel.iterrows()})

ks = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30]
kc = [cv_acc(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), clf()), X, y) for k in ks]
record("k_curve", {k: a[0] for k, a in zip(ks, kc)})
print("    accuracy vs k:", {k: a[0] for k, a in zip(ks, kc)})

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
ax[0].barh(sel.method[::-1], sel["mean"][::-1], xerr=sel["std"][::-1], color="#7A5FC0")
ax[0].set_xlim(.90, 1.0)
ax[0].set_title("3.6  CV accuracy per selection strategy (SVM)")
ax[1].errorbar(ks, [a[0] for a in kc], yerr=[a[1] for a in kc], marker="o", capsize=3, color="#C0392B")
ax[1].set_xlabel("k = number of ANOVA-selected features")
ax[1].set_ylabel("CV accuracy")
ax[1].set_title("Accuracy versus number of features kept")
save_fig("3C_selection_comparison.png")
