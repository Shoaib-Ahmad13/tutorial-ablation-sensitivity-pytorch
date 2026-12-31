"""The handout's code, unchanged except that figures are saved instead of shown.

It is the reference: the PyTorch version in 01_handout_pytorch.py must give the same conclusions.

    python scripts/00_handout_sklearn.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG, MET = ROOT / "results" / "figures", ROOT / "results" / "metrics"
FIG.mkdir(parents=True, exist_ok=True); MET.mkdir(parents=True, exist_ok=True)

# Load the Breast Cancer dataset (569 samples, 30 features, 2 classes)
data = load_breast_cancer()
X, y = data.data, data.target
names = data.feature_names
print("Samples:", X.shape[0], " Features:", X.shape[1])

# 5-fold stratified cross-validation, same folds for every experiment
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)


def build(scale=True, layers=(32, 16), alpha=1e-3, lr=1e-3, seed=0):
    mlp = MLPClassifier(hidden_layer_sizes=layers, alpha=alpha,
                        learning_rate_init=lr, max_iter=1000, random_state=seed)
    return make_pipeline(StandardScaler(), mlp) if scale else mlp


def evaluate(model, X_=X):
    scores = cross_val_score(model, X_, y, cv=cv, scoring="accuracy")
    return scores.mean() * 100, scores.std() * 100


# Full model: scaling + two hidden layers + L2 regularisation
base_acc, base_std = evaluate(build())
print(f"Full model accuracy: {base_acc:.2f} % (± {base_std:.2f})")

# Remove ONE component at a time and keep everything else fixed
mean_cols = [i for i, n in enumerate(names) if n.startswith("mean")]
error_cols = [i for i, n in enumerate(names) if "error" in n]
worst_cols = [i for i, n in enumerate(names) if n.startswith("worst")]
drop = lambda cols: np.delete(X, cols, axis=1)

variants = {
    "Full model": (build(), X),
    "- feature scaling": (build(scale=False), X),
    "- second hidden layer": (build(layers=(32,)), X),
    "- L2 regularisation": (build(alpha=0.0), X),
    "- 'mean' features": (build(), drop(mean_cols)),
    "- 'error' features": (build(), drop(error_cols)),
    "- 'worst' features": (build(), drop(worst_cols)),
}
rows = []
for name, (model, X_) in variants.items():
    acc, std = evaluate(model, X_)
    rows.append({"Variant": name, "Accuracy (%)": acc, "Std": std, "Change vs full (pp)": acc - base_acc})
ablation = pd.DataFrame(rows)
print(ablation.round(2).to_string(index=False))

# One-at-a-time (OAT) sweeps around the full model
lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
acc_lr = [evaluate(build(lr=v))[0] for v in lrs]
acc_alpha = [evaluate(build(alpha=v))[0] for v in alphas]
print("LR sweep   :", dict(zip(lrs, np.round(acc_lr, 2))))
print("alpha sweep:", dict(zip(alphas, np.round(acc_alpha, 2))))

# Robustness: random seed and noise added to the inputs
seed_acc = [evaluate(build(seed=s))[0] for s in range(5)]
print(f"Random seeds : {np.mean(seed_acc):.2f} ± {np.std(seed_acc):.2f} %")
rng = np.random.default_rng(0)
noise = {}
for sigma in [0.05, 0.10, 0.20]:
    X_noisy = X + rng.normal(0, sigma * X.std(axis=0), X.shape)
    noise[sigma] = evaluate(build(), X_noisy)[0]
    print(f"Noise {int(sigma*100):>2d} % of std : {noise[sigma]:.2f} %")

# Input sensitivity: shuffle one feature at a time on held-out data
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = build().fit(X_tr, y_tr)
imp = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=0)
top = pd.Series(imp.importances_mean * 100, index=names).nlargest(8)
print("Permutation importance (pp):"); print(top.round(2).to_string())

top[::-1].plot.barh(figsize=(7, 3.6), color="#002060")
plt.xlabel("Drop in accuracy when the feature is shuffled (pp)")
plt.title("Input sensitivity (permutation importance) - scikit-learn")
plt.tight_layout(); plt.savefig(FIG / "sklearn_permutation_importance.png", dpi=110); plt.close()

json.dump({"framework": "scikit-learn", "baseline": [base_acc, base_std],
           "ablation": ablation.to_dict(orient="records"),
           "lr_sweep": dict(zip(map(str, lrs), acc_lr)), "alpha_sweep": dict(zip(map(str, alphas), acc_alpha)),
           "seeds": seed_acc, "noise": {str(k): v for k, v in noise.items()},
           "permutation_top8_pp": top.to_dict()},
          open(MET / "handout_sklearn.json", "w"), indent=2)
