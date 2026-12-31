"""Task 2: sensitivity to the number of neurons (8, 16, 32, 64, 128).

One-at-a-time, like the handout's sweeps. Three sweeps, each changing one width and keeping everything else at
the baseline:
  * first hidden layer  : (n, 16)
  * second hidden layer : (32, n)
  * one hidden layer    : (n,)
Each point is 5 seeds × the same 5 folds (25 fits). Training accuracy is recorded too, to see over-fitting.

    python scripts/03_task2_neuron_sensitivity.py
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate

from abl.breast_cancer import CV, X, build, y
from abl.plots import LIGHT, NAVY, RED, plt

FIG, MET = ROOT / "results" / "figures", ROOT / "results" / "metrics"
NEURONS = [8, 16, 32, 64, 128]
SEEDS = range(5)
SWEEPS = {"first hidden layer (n, 16)": lambda n: (n, 16),
          "second hidden layer (32, n)": lambda n: (32, n),
          "one hidden layer (n,)": lambda n: (n,)}

t0 = time.perf_counter()
CACHE = MET / "task2_neuron_sensitivity.csv"
rows = []
if CACHE.exists() and "--rerun" not in sys.argv:       # reuse the saved fits (delete the file or pass --rerun)
    rows = pd.read_csv(CACHE).to_dict(orient="records")
else:
    for sweep, layers_of in SWEEPS.items():
        for n in NEURONS:
            test, train, secs = [], [], []
            for s in SEEDS:
                r = cross_validate(build(layers=layers_of(n), seed=s), X, y, cv=CV, scoring="accuracy",
                                   return_train_score=True)
                test += list(r["test_score"] * 100); train += list(r["train_score"] * 100); secs += list(r["fit_time"])
            model = build(layers=layers_of(n))[-1]
            rows.append({"Sweep": sweep, "Neurons": n, "Layers": str(layers_of(n)),
                         "Parameters": model.n_parameters(X.shape[1]),
                         "Test acc (%)": np.mean(test), "Std (25 fits)": np.std(test),
                         "Train acc (%)": np.mean(train), "Gap (pp)": np.mean(train) - np.mean(test),
                         "Fit time (s)": np.mean(secs)})
            print(f"  {sweep:28s} n={n:<4d} test {np.mean(test):.2f} ± {np.std(test):.2f} | train {np.mean(train):.2f}",
                  flush=True)
table = pd.DataFrame(rows)
print(table.round(3).to_string(index=False))
table.to_csv(MET / "task2_neuron_sensitivity.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for (sweep, g), c, m, dx in zip(table.groupby("Sweep", sort=False), [NAVY, RED, LIGHT], ["o", "s", "^"],
                                [0.92, 1.0, 1.08]):
    ax[0].errorbar(g["Neurons"] * dx, g["Test acc (%)"], yerr=g["Std (25 fits)"], color=c, marker=m, capsize=3,
                   label=sweep)
    ax[1].plot(g["Neurons"], g["Gap (pp)"], color=c, marker=m, label=sweep)
for a in ax:
    a.set_xscale("log", base=2); a.set_xticks(NEURONS); a.set_xticklabels(NEURONS); a.set_xlabel("Neurons (n)")
ax[0].set_ylim(94, 100); ax[0].set_ylabel("CV test accuracy (%)"); ax[0].set_title("Sensitivity to the number of neurons")
ax[0].legend(fontsize=8, loc="lower right")
ax[1].set_ylabel("Train − test accuracy (pp)"); ax[1].set_title("Over-fitting gap")
fig.tight_layout(); fig.savefig(FIG / "03_task2_neuron_sensitivity.png"); plt.close(fig)
print(f"done in {time.perf_counter() - t0:.0f} s")
