"""Task 1: remove the FIRST hidden layer instead of the second, and compare.

Full model (32 -> 16), minus the first layer (16 only), minus the second layer (32 only).
A single 5-fold run cannot separate a 1 pp difference from noise (the handout's fold std is ~1 pp), so every
variant is trained with 10 seeds on the same 5 folds (50 fits each) and compared pairwise (same seed, same fold).
The handout's scikit-learn MLP is run the same way as a check.

    python scripts/02_task1_remove_first_layer.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from abl.breast_cancer import CV, X, build, y
from abl.plots import LIGHT, NAVY, RED, plt

FIG, MET = ROOT / "results" / "figures", ROOT / "results" / "metrics"
SEEDS = range(10)
VARIANTS = {"Full model (32 → 16)": None, "- first hidden layer (16)": 0, "- second hidden layer (32)": 1}


def sk_build(drop_layer, seed):
    layers = [32, 16]
    if drop_layer is not None:
        del layers[drop_layer]
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=tuple(layers), alpha=1e-3,
                                                         learning_rate_init=1e-3, max_iter=1000, random_state=seed))


def run(framework):
    out = {}
    for name, dl in VARIANTS.items():
        test, train, epochs, secs = [], [], [], []
        for s in SEEDS:
            model = build(drop_layer=dl, seed=s) if framework == "pytorch" else sk_build(dl, s)
            r = cross_validate(model, X, y, cv=CV, scoring="accuracy", return_train_score=True,
                               return_estimator=True)
            test += list(r["test_score"] * 100); train += list(r["train_score"] * 100)
            epochs += [e[-1].n_iter_ for e in r["estimator"]]; secs += list(r["fit_time"])
        out[name] = {"test": test, "train": train, "epochs": epochs, "fit_s": secs}
        print(f"  {framework:8s} {name:28s} test {np.mean(test):.2f} ± {np.std(test):.2f} %"
              f" | train {np.mean(train):.2f} % | epochs {np.mean(epochs):.0f}", flush=True)
    return out


t0 = time.perf_counter()
CACHE = MET / "task1_remove_first_layer.json"
if CACHE.exists() and "--rerun" not in sys.argv:       # reuse the saved fits (delete the file or pass --rerun)
    res = json.load(open(CACHE))["results"]
else:
    res = {fw: run(fw) for fw in ["pytorch", "sklearn"]}
n_params = {name: build(drop_layer=dl)[-1].n_parameters(X.shape[1]) for name, dl in VARIANTS.items()}

rows = []
full = "Full model (32 → 16)"
for fw, r in res.items():
    for name in VARIANTS:
        diff = np.array(r[name]["test"]) - np.array(r[full]["test"])
        p = wilcoxon(diff).pvalue if name != full and np.any(diff) else np.nan
        rows.append({"Framework": fw, "Variant": name, "Hidden layers": name.split("(")[-1].rstrip(")"),
                     "Parameters": n_params[name],
                     "Test acc (%)": np.mean(r[name]["test"]), "Std (50 fits)": np.std(r[name]["test"]),
                     "Train acc (%)": np.mean(r[name]["train"]),
                     "Change vs full (pp)": diff.mean(), "Wilcoxon p": p,
                     "Epochs": np.mean(r[name]["epochs"]), "Fit time (s)": np.mean(r[name]["fit_s"])})
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
table.to_csv(MET / "task1_remove_first_layer.csv", index=False)
json.dump({"seeds": list(SEEDS), "results": res, "params": n_params}, open(MET / "task1_remove_first_layer.json", "w"))

# figure: distributions of the 50 fold-accuracies per variant, both frameworks
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for a, fw in zip(ax, res):
    data = [res[fw][n]["test"] for n in VARIANTS]
    bp = a.boxplot(data, orientation="horizontal", tick_labels=list(VARIANTS), widths=0.5, patch_artist=True,
                   medianprops={"color": "white", "lw": 1.5})
    for patch, c in zip(bp["boxes"], [NAVY, RED, LIGHT]):
        patch.set_facecolor(c)
    for i, d in enumerate(data, start=1):
        a.plot(np.mean(d), i, "D", color="black", ms=5, zorder=3)
        a.text(np.mean(d), i + 0.33, f"{np.mean(d):.2f}", ha="center", fontsize=8)
    a.set_title(f"{'PyTorch' if fw == 'pytorch' else 'scikit-learn'} MLP: 10 seeds × 5 folds")
    a.set_xlabel("Fold accuracy (%)"); a.invert_yaxis(); a.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "02_task1_remove_first_layer.png"); plt.close(fig)
print(f"done in {time.perf_counter() - t0:.0f} s")
