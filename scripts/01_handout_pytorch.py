"""The whole handout, with the MLP written in PyTorch.

Baseline -> ablation (one component removed at a time) -> learning-rate and L2 sweeps (one at a time)
-> robustness to the random seed and to input noise -> input sensitivity (permutation importance).
The scikit-learn reference numbers from 00_handout_sklearn.py are shown next to the PyTorch ones.

    python scripts/01_handout_pytorch.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from abl.breast_cancer import GROUPS, NAMES, X, build, drop, evaluate, y
from abl.plots import GREY, NAVY, RED, ablation_bars, plt

FIG, MET = ROOT / "results" / "figures", ROOT / "results" / "metrics"
FIG.mkdir(parents=True, exist_ok=True); MET.mkdir(parents=True, exist_ok=True)
REF = MET / "handout_sklearn.json"
ref = json.load(open(REF)) if REF.exists() else None
t0 = time.perf_counter()

print("Samples:", X.shape[0], " Features:", X.shape[1])

# ---------------------------------------------------------------- baseline
base_acc, base_std = evaluate(build())
print(f"Full model accuracy: {base_acc:.2f} % (± {base_std:.2f})")

# ---------------------------------------------------------------- ablation
variants = {
    "Full model": (build(), None),
    "- feature scaling": (build(scale=False), None),
    "- second hidden layer": (build(layers=(32,)), None),
    "- L2 regularisation": (build(alpha=0.0), None),
    "- 'mean' features": (build(), drop(GROUPS["mean"])),
    "- 'error' features": (build(), drop(GROUPS["error"])),
    "- 'worst' features": (build(), drop(GROUPS["worst"])),
}
rows = []
for name, (model, X_) in variants.items():
    acc, std = evaluate(model, X_)
    rows.append({"Variant": name, "Accuracy (%)": acc, "Std": std, "Change vs full (pp)": acc - base_acc})
ablation = pd.DataFrame(rows)
if ref:
    ablation["sklearn (%)"] = [r["Accuracy (%)"] for r in ref["ablation"]]
print(ablation.round(2).to_string(index=False))
ablation_bars(ablation, base_acc, "Ablation: one component removed at a time (PyTorch MLP)",
              FIG / "01_ablation.png", xlim=(85, 100), ref="sklearn (%)" if ref else None,
              ref_label="scikit-learn (handout code)")

# ---------------------------------------------------------------- one-at-a-time sensitivity
lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
alphas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
lr_res = [evaluate(build(lr=v)) for v in lrs]
al_res = [evaluate(build(alpha=v)) for v in alphas]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, xs, res, key, c, m, title, xl in [
        (ax[0], lrs, lr_res, "lr_sweep", NAVY, "o", "Sensitivity to learning rate", "Learning rate"),
        (ax[1], alphas, al_res, "alpha_sweep", RED, "s", "Sensitivity to regularisation", "L2 penalty (alpha)")]:
    mean, std = np.array(res).T
    a.fill_between(xs, mean - std, mean + std, color=c, alpha=0.12, lw=0, label="± 1 std (folds)")
    a.semilogx(xs, mean, marker=m, color=c, label="PyTorch")
    if ref:
        a.semilogx(xs, list(ref[key].values()), ls=":", marker=m, mfc="white", color=GREY, label="scikit-learn")
    a.set_xlabel(xl); a.set_title(title); a.set_ylim(90, 100)
ax[0].set_ylabel("CV accuracy (%)"); ax[0].legend(loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "01_sensitivity_lr_alpha.png"); plt.close(fig)
print("LR sweep   :", {v: round(r[0], 2) for v, r in zip(lrs, lr_res)})
print("alpha sweep:", {v: round(r[0], 2) for v, r in zip(alphas, al_res)})

# ---------------------------------------------------------------- robustness
seed_acc = [evaluate(build(seed=s))[0] for s in range(5)]
print(f"Random seeds : {np.mean(seed_acc):.2f} ± {np.std(seed_acc):.2f} %")
rng = np.random.default_rng(0)
noise = {}
for sigma in [0.05, 0.10, 0.20]:
    X_noisy = X + rng.normal(0, sigma * X.std(axis=0), X.shape)
    noise[sigma] = evaluate(build(), X_noisy)[0]
    print(f"Noise {int(sigma * 100):>2d} % of std : {noise[sigma]:.2f} %")

# ---------------------------------------------------------------- input sensitivity
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
model = build().fit(X_tr, y_tr)
imp = permutation_importance(model, X_te, y_te, n_repeats=20, random_state=0)
imp_all = pd.Series(imp.importances_mean * 100, index=NAMES)
top = imp_all.nlargest(8)
print("Permutation importance (pp):"); print(top.round(2).to_string())
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(top.index[::-1], top.values[::-1], color=NAVY,
        xerr=(pd.Series(imp.importances_std * 100, index=NAMES)[top.index][::-1]), error_kw={"elinewidth": 1})
ax.set_xlabel("Drop in accuracy when the feature is shuffled (pp)")
ax.set_title("Input sensitivity (permutation importance), PyTorch MLP"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "01_permutation_importance.png"); plt.close(fig)

json.dump({"framework": "pytorch", "baseline": [base_acc, base_std],
           "ablation": ablation.to_dict(orient="records"),
           "lr_sweep": {str(k): v for k, v in zip(lrs, lr_res)}, "alpha_sweep": {str(k): v for k, v in zip(alphas, al_res)},
           "seeds": seed_acc, "noise": {str(k): v for k, v in noise.items()},
           "permutation_pp": imp_all.to_dict(), "permutation_top8_pp": top.to_dict(),
           "runtime_s": time.perf_counter() - t0},
          open(MET / "handout_pytorch.json", "w"), indent=2)
print(f"done in {time.perf_counter() - t0:.0f} s")
