"""Builds notebooks/ablation_sensitivity.ipynb; execute it with:

    jupyter nbconvert --to notebook --execute --inplace notebooks/ablation_sensitivity.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# Ablation and Sensitivity Analysis: PyTorch MLP and my Blue Marker U-Net

* **Ablation study**: remove one component at a time and measure how much the score drops.
* **Sensitivity analysis**: change one setting at a time (or perturb the input) and measure how much the score moves.

The heavy experiments are run by `scripts/`. This notebook runs the handout's baseline live, then loads and explains
the saved results.""")
code("""%config InlineBackend.figure_format = "png"
import sys, os, json
sys.path.insert(0, os.path.abspath(".."))
import numpy as np, pandas as pd, torch
from IPython.display import Image as Show, display
torch.set_num_threads(2)
pd.set_option("display.width", 160); pd.set_option("display.precision", 2)
FIG, MET = "../results/figures", "../results/metrics"
load = lambda f: json.load(open(f"{MET}/{f}"))""")

md("""## 1. The handout, live: the MLP in PyTorch

`TorchMLPClassifier` (in `abl/mlp.py`) is a PyTorch network with a scikit-learn interface, so the handout's
`make_pipeline(StandardScaler(), ...)` and `cross_val_score` work unchanged.""")
code("""from abl.breast_cancer import X, build, evaluate, GROUPS
print("Samples:", X.shape[0], " Features:", X.shape[1], "| groups:", {k: len(v) for k, v in GROUPS.items()})
base_acc, base_std = evaluate(build())
print(f"Full model accuracy (PyTorch): {base_acc:.2f} % (± {base_std:.2f})")
print(build()[-1])""")

md("### Ablation: one component removed at a time")
code("""h, s = load("handout_pytorch.json"), load("handout_sklearn.json")
abl = pd.DataFrame(h["ablation"])
abl""")
code("""display(Show(f"{FIG}/01_ablation.png", width=760))""")
md("""Removing **feature scaling** is the only large effect (about −5 to −7 pp in both frameworks), followed by the
**'worst' features**. The other changes are within one standard deviation, so they are neutral.""")

md("### Sensitivity to the learning rate and the L2 penalty (one at a time)")
code("""display(Show(f"{FIG}/01_sensitivity_lr_alpha.png", width=860))""")

md("### Robustness to the random seed and to input noise")
code("""print(f"Seeds  PyTorch {np.mean(h['seeds']):.2f} ± {np.std(h['seeds']):.2f} %   "
      f"scikit-learn {np.mean(s['seeds']):.2f} ± {np.std(s['seeds']):.2f} %")
pd.DataFrame({"noise (% of std)": [5, 10, 20],
              "PyTorch (%)": list(h["noise"].values()), "scikit-learn (%)": list(s["noise"].values())})""")

md("### Input sensitivity (permutation importance)")
code("""display(Show(f"{FIG}/01_permutation_importance.png", width=620))
pd.DataFrame({"PyTorch (pp)": pd.Series(h["permutation_pp"]).nlargest(8)})""")
md("""The ranking differs from the handout's scikit-learn model. Many of the 30 features are strongly correlated
(radius, perimeter and area measure almost the same thing), so shuffling one of them costs little: the model
still finds the same information in the others. Which correlated feature a network ends up relying on depends on
its random start, so **individual permutation importances are unstable; feature groups are not**. The group
ablation above gives the same answer in both frameworks.""")

md("""## 2. Task 1: remove the first hidden layer instead of the second

The handout's fold standard deviation is about 1 pp, so a single 5-fold run cannot show a 0.5 pp difference.
Each variant is therefore trained with **10 seeds on the same 5 folds (50 fits)** and compared fit by fit with a
Wilcoxon signed-rank test.""")
code("""t1 = pd.read_csv(f"{MET}/task1_remove_first_layer.csv")
t1[["Framework", "Variant", "Parameters", "Test acc (%)", "Std (50 fits)", "Train acc (%)",
    "Change vs full (pp)", "Wilcoxon p", "Epochs"]]""")
code("""display(Show(f"{FIG}/02_task1_remove_first_layer.png", width=900))""")

md("""## 3. Task 2: sensitivity to the number of neurons (8, 16, 32, 64, 128)

Three one-at-a-time sweeps, each 5 seeds × 5 folds.""")
code("""t2 = pd.read_csv(f"{MET}/task2_neuron_sensitivity.csv")
t2[["Sweep", "Neurons", "Parameters", "Test acc (%)", "Std (25 fits)", "Train acc (%)", "Gap (pp)"]]""")
code("""display(Show(f"{FIG}/03_task2_neuron_sensitivity.png", width=900))""")

md("""## 4. Task 3: my case study, the Blue Marker U-Net from Tutorial 10

The same two methods applied to my own segmentation model. The photos are private, so this section only loads the
saved results (`scripts/04_task3_blue_marker_unet.py` produced them).""")
code("""t3 = load("task3_blue_marker.json")
pd.DataFrame(t3["ablation"])[["Variant", "Test IoU (%)", "Std", "Change vs full (pp)", "Test Dice (%)",
                              "Precision (%)", "Recall (%)", "Parameters"]]""")
code("""display(Show(f"{FIG}/04_task3_ablation.png", width=760))
display(Show(f"{FIG}/04_task3_curves.png", width=700))""")
md("### Sensitivity: base filters and image size")
code("""pd.DataFrame(t3["sensitivity"])""")
code("""display(Show(f"{FIG}/04_task3_sensitivity.png", width=860))""")
md("### Robustness and input sensitivity (trained model, no retraining)")
code("""display(Show(f"{FIG}/04_task3_robustness.png", width=1000))
pd.DataFrame(t3["channel_permutation_pp"], index=["mean drop (pp)", "std"]).T""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "ablation_sensitivity.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
