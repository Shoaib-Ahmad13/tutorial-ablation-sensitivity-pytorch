<div align="center">

# Ablation and Sensitivity Analysis in PyTorch

**Tutorial · RAI-833 Deep Learning**

MLP classifier (Breast Cancer) · Removing hidden layers · Neuron sweep · My Blue Marker U-Net as a case study

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-reference-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-8%20passing-2ea44f)
![CPU](https://img.shields.io/badge/runs%20on-CPU-555555)

<img src="results/figures/hero_ablation.png" width="900" alt="Ablation results for the MLP and for my U-Net">

*Left: the handout's MLP. Right: my own U-Net that segments a blue marker in my photos. Each bar removes one component.*

</div>

---

## Overview

An **ablation study** removes one component of a model at a time and measures how much the score drops; the
components whose removal hurts are the ones that matter. A **sensitivity analysis** changes one setting or
perturbs the input and measures how much the score moves, showing how stable the result is.

The handout applies both to a small scikit-learn MLP on the Breast Cancer dataset. This repository:

| Part | Description | Code |
|---|---|---|
| **Handout (reference)** | The handout's scikit-learn code, unchanged; reproduces the PDF's numbers exactly | [`scripts/00_handout_sklearn.py`](scripts/00_handout_sklearn.py) |
| **Handout in PyTorch** | The same experiments with an MLP written in PyTorch (a scikit-learn-compatible estimator) | [`scripts/01_handout_pytorch.py`](scripts/01_handout_pytorch.py) |
| **Task 1** | Remove the **first** hidden layer instead of the second, and compare | [`scripts/02_task1_remove_first_layer.py`](scripts/02_task1_remove_first_layer.py) |
| **Task 2** | Sensitivity to the **number of neurons** (8, 16, 32, 64, 128) | [`scripts/03_task2_neuron_sensitivity.py`](scripts/03_task2_neuron_sensitivity.py) |
| **Task 3** | Ablation and sensitivity analysis of my **case study**: the U-Net from Tutorial 10, trained on my own photos | [`scripts/04_task3_blue_marker_unet.py`](scripts/04_task3_blue_marker_unet.py) |

An executed walkthrough is in [`notebooks/ablation_sensitivity.ipynb`](notebooks/ablation_sensitivity.ipynb).

## Key results

<table>
<tr><th>MLP on Breast Cancer (5-fold CV accuracy)</th><th>My U-Net on Blue Marker photos (test IoU, 3 seeds)</th></tr>
<tr><td>

| Removed | PyTorch | scikit-learn |
|---|---:|---:|
| nothing (full model) | 98.24 % | 97.54 % |
| feature scaling | **−6.7 pp** | **−4.7 pp** |
| 'worst' features | −2.8 pp | −1.2 pp |
| first hidden layer *(Task 1, 50 fits)* | −0.1 pp | +0.2 pp |
| second hidden layer *(50 fits)* | 0.0 pp | −0.1 pp |

</td><td>

| Removed | Test IoU | Change |
|---|---:|---:|
| nothing (full model) | 74.9 % | – |
| colour (grayscale input) | 54.5 % | **−20.5 pp** |
| BatchNorm | 62.5 % | **−12.4 pp** |
| skip connections | 69.9 % | −5.0 pp |
| data augmentation | 72.7 % | −2.3 pp |
| Dice loss (BCE only) | 76.4 % | +1.4 pp |

</td></tr>
</table>

**Main findings**
- **What matters in the MLP is the data pipeline, not the architecture.** Feature scaling is the only large effect.
  Removing either hidden layer, the L2 penalty, or changing the width from 8 to 128 neurons moves accuracy by less
  than the fold-to-fold noise.
- **Task 1:** removing the first or the second hidden layer gives the same accuracy (differences ≤ 0.2 pp over
  50 fits each; the one-hidden-layer networks only need 40–55 % more epochs to converge).
- **Task 2:** accuracy stays within 97.3–98.0 % from 8 to 128 neurons, in every layer.
- **Task 3:** my U-Net depends above all on **colour** and **BatchNorm**, then on the **skip connections**. The
  Dice term turned out to be unnecessary. It is very sensitive to **pixel noise** but not to the threshold, the
  number of filters (16–64) or the image size (64–160 px).
- **Single runs mislead.** One 5-fold run said "removing the second layer costs 1.06 pp"; 50 runs show it costs
  nothing. Every comparison here is judged against the run-to-run spread.

---

## Table of contents
1. [Method](#1-method)
2. [The handout: scikit-learn reference and PyTorch reproduction](#2-the-handout-scikit-learn-reference-and-pytorch-reproduction)
3. [Task 1: remove the first hidden layer instead of the second](#3-task-1-remove-the-first-hidden-layer-instead-of-the-second)
4. [Task 2: sensitivity to the number of neurons](#4-task-2-sensitivity-to-the-number-of-neurons)
5. [Task 3: my case study, the Blue Marker U-Net](#5-task-3-my-case-study-the-blue-marker-u-net)
6. [Getting started](#6-getting-started)
7. [Project structure](#7-project-structure)
8. [Notes and limitations](#8-notes-and-limitations)
9. [References](#9-references)

---

## 1. Method

| | Ablation study | Sensitivity analysis |
|---|---|---|
| Question | *Which parts of the model matter?* | *How stable is the result?* |
| What changes | one component is **removed** (a layer, a feature group, a pre-processing step) | one setting is **varied** over a range, or the input is **perturbed** (noise, shuffling) |
| Rule | change exactly one thing, keep everything else (data, folds, seed) fixed | one at a time (OAT): the others stay at the baseline |
| Reading the result | a drop larger than the run-to-run spread means the component matters | a flat curve means the model is robust to that setting |

The **run-to-run spread** is the key to reading both. The handout uses the standard deviation over 5 folds
(~1 pp). For the tasks I also repeat every variant with several random seeds, because a difference is only real
if it is clearly larger than what changing the seed alone produces.

### The MLP in PyTorch

[`abl/mlp.py`](abl/mlp.py) implements `TorchMLPClassifier`, a PyTorch network wrapped as a scikit-learn estimator.
The handout's `make_pipeline(StandardScaler(), ...)`, `cross_val_score` and `permutation_importance` work with it
unchanged. It follows `MLPClassifier`'s training rules so the two can be compared:

| | scikit-learn `MLPClassifier` | `TorchMLPClassifier` |
|---|---|---|
| Layers | ReLU hidden layers, logistic output | `nn.Linear` + `nn.ReLU`, one output logit |
| Loss | log-loss + `alpha/2 · ‖W‖² / batch` | `BCEWithLogitsLoss` + the same L2 term |
| Optimiser | Adam, batches of `min(200, n)` | `torch.optim.Adam`, same batches |
| Initialisation | Glorot uniform | same formula |
| Stopping | no improvement > 1e-4 for 10 epochs, max 1000 | same rule |
| Extra | – | `drop_layer=i` removes hidden layer *i* (used in Task 1) |

---

## 2. The handout: scikit-learn reference and PyTorch reproduction

```bash
python scripts/00_handout_sklearn.py     # the handout's code: reproduces the PDF exactly
python scripts/01_handout_pytorch.py     # the same experiments in PyTorch
```
The handout uses scikit-learn's Breast Cancer dataset (30 features in three groups: *mean*, *error* and *worst*),
an MLP with hidden layers 32 → 16, L2 penalty 1e-3, Adam at lr 1e-3, and 5-fold stratified cross-validation with
fixed folds.

### Ablation

| Variant | PDF | scikit-learn (rerun) | **PyTorch** | PyTorch change (pp) |
|---|---:|---:|---:|---:|
| Full model | 97.54 ± 1.02 | 97.54 ± 1.02 | **98.24 ± 0.96** | – |
| − feature scaling | 92.80 | 92.80 | 91.56 ± 2.12 | **−6.68** |
| − second hidden layer | 97.54 | 97.54 | 97.19 ± 1.88 | −1.06 |
| − L2 regularisation | 97.54 | 97.54 | 98.24 ± 0.96 | 0.00 |
| − 'mean' features | 97.36 | 97.36 | 97.36 ± 0.79 | −0.88 |
| − 'error' features | 97.54 | 97.54 | 97.19 ± 1.04 | −1.06 |
| − 'worst' features | 96.31 | 96.31 | 95.43 ± 2.31 | **−2.81** |

![Ablation](results/figures/01_ablation.png)

The rerun of the handout's code matches the PDF to two decimals. The PyTorch MLP gives the **same picture**:
scaling is by far the most important component and the 'worst' features come second. Every other change stays
within about one standard deviation, so it is neutral on this dataset.

**Why scaling matters so much.** The feature averages range from about 0.004 (*fractal dimension error*) to about 880 (*worst area*), a factor of over 200 000.
Without standardisation, the large features dominate the first layer's weighted sums and the gradients, so the
network effectively ignores the small ones and Adam struggles to converge.

### Sensitivity to the learning rate and the L2 penalty

![Sensitivity](results/figures/01_sensitivity_lr_alpha.png)

| | Range tested | PyTorch accuracy | scikit-learn |
|---|---|---|---|
| Learning rate | 1e-4 … 3e-2 (300×) | 97.0 – 98.2 % | 97.0 – 97.9 % |
| L2 penalty α | 1e-5 … 1 (100 000×) | 97.9 – 98.2 % | 97.4 – 97.7 % |

Both curves are flat within the fold spread (the shaded band), as in the handout: the model is **not sensitive**
to these settings. The only visible trend is a small drop at the largest learning rates, where Adam's steps
become noisy.

### Robustness to the random seed and to input noise

| | PDF / scikit-learn | PyTorch |
|---|---:|---:|
| 5 random seeds | 97.50 ± 0.13 % | 97.96 ± 0.26 % |
| Noise 5 % of each feature's std | 97.54 % | 98.24 % |
| Noise 10 % | 97.89 % | 98.07 % |
| Noise 20 % | 97.19 % | 97.71 % |

### Input sensitivity (permutation importance)

<table><tr>
<td><img src="results/figures/sklearn_permutation_importance.png" width="430"></td>
<td><img src="results/figures/01_permutation_importance.png" width="430"></td>
</tr><tr><td align="center"><i>scikit-learn (as in the PDF)</i></td><td align="center"><i>PyTorch</i></td></tr></table>

The two models rank the individual features differently: *radius error* is first for scikit-learn, *compactness
error* for PyTorch. This is expected. Many of the 30 features are almost copies of each other (radius, perimeter
and area all measure size), so when one is shuffled the model still finds the same information in the others,
and which copy a network happens to rely on depends on its random start. **Single-feature importances are
therefore unstable; the feature-group ablation is not.** Removing a whole group gives the same ranking in both
frameworks: 'worst' matters most.

---

## 3. Task 1: remove the first hidden layer instead of the second

```bash
python scripts/02_task1_remove_first_layer.py
```
The full model has two hidden layers, 32 → 16. The handout removes the second one (leaving 32); the task is to
remove the first one instead (leaving 16) and compare.

A single 5-fold run cannot answer this: the fold standard deviation is ~1 pp, and the handout's own numbers show
the PyTorch run saying −1.06 pp where scikit-learn says 0.00. So every variant is trained with **10 seeds on the
same 5 folds (50 fits)**, in both frameworks, and compared fit by fit with a Wilcoxon signed-rank test.

| Framework | Variant | Hidden layers | Parameters | Test acc (%) | Std | Train acc (%) | Change (pp) | Wilcoxon p | Epochs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch | Full model | 32 → 16 | 1,537 | **97.75** | 1.50 | 99.96 | – | – | 253 |
| PyTorch | − first hidden layer | 16 | 513 | 97.61 | 1.64 | 99.24 | −0.14 | 0.41 | 388 |
| PyTorch | − second hidden layer | 32 | 1,025 | 97.75 | 1.58 | 99.37 | 0.00 | 0.82 | 356 |
| scikit-learn | Full model | 32 → 16 | 1,537 | 97.64 | 1.40 | 99.96 | – | – | 265 |
| scikit-learn | − first hidden layer | 16 | 513 | 97.82 | 1.45 | 99.23 | +0.18 | 0.04 | 394 |
| scikit-learn | − second hidden layer | 32 | 1,025 | 97.57 | 1.36 | 99.44 | −0.07 | 0.69 | 363 |

![Task 1](results/figures/02_task1_remove_first_layer.png)

**Comparison**
- **Test accuracy:** the three networks are equivalent. The largest difference is 0.18 pp, about one tenth of the
  spread. The one p-value below 0.05 (scikit-learn, removing the first layer *improves* by 0.18 pp) is not
  confirmed by PyTorch, where the same change goes the other way, so it is noise, not an effect.
- **Removing the first layer removes more:** the network keeps only 16 neurons and loses two thirds of its
  parameters (1,537 → 513). Removing the second keeps 32 neurons (1,025 parameters). Neither matters, because the
  two classes are almost **linearly separable** after scaling: a single layer of 16 ReLU units already has more
  capacity than the problem needs.
- **What does change is training:** the two-layer network fits the training folds almost perfectly (99.96 %) and
  converges in ~250 epochs. Either one-layer network stops at ~99.3 % training accuracy and needs 40–55 % more epochs.
  The extra layer helps the optimiser, not the test score.
- **Lesson for ablation studies:** "removing X changes nothing" is a valid and useful result, but only once
  the noise has been measured. With one run, both answers to Task 1 ("−1 pp" and "0 pp") could have been reported.

---

## 4. Task 2: sensitivity to the number of neurons

```bash
python scripts/03_task2_neuron_sensitivity.py
```
Three one-at-a-time sweeps with n ∈ {8, 16, 32, 64, 128}. Each changes one width and keeps everything else at
the baseline. Each point is 5 seeds × the same 5 folds (25 fits).

| n | first layer (n, 16) | second layer (32, n) | one layer (n,) | Parameters of (n, 16) |
|---:|---:|---:|---:|---:|
| 8 | 97.26 ± 1.65 | 97.68 ± 1.38 | 97.68 ± 1.59 | 409 |
| 16 | 97.68 ± 1.43 | **97.96 ± 1.33** | 97.50 ± 1.75 | 785 |
| 32 | **97.96 ± 1.33** | 97.50 ± 1.66 | 97.75 ± 1.69 | 1,537 |
| 64 | 97.61 ± 1.39 | 97.61 ± 1.39 | 97.54 ± 1.39 | 3,041 |
| 128 | 97.79 ± 1.17 | 97.50 ± 1.40 | 97.75 ± 1.39 | 6,049 |

![Task 2](results/figures/03_task2_neuron_sensitivity.png)

**Observations**
- **The model is insensitive to the width.** Over a 16× range of neurons (and 15× range of parameters), every mean
  stays between 97.3 % and 98.0 %, inside each other's error bars. The baseline (32, 16) happens to be the best
  point, but only by 0.2–0.5 pp.
- **8 neurons in the first layer** is the only point that drifts lower (97.26 %). It is the narrowest bottleneck
  directly after the 30 inputs, and its spread is the largest.
- **More neurons fit the training data better but not the test data.** Training accuracy rises to 100 % with 64–128
  neurons, so the train-test gap (right panel) widens a little. The L2 penalty and early stopping keep it at only
  ~2–2.5 pp, so the wide networks do not overfit badly.
- **One hidden layer** has the smallest gap (1.4–2.2 pp) for the same test accuracy, the simplest adequate model
  for this dataset.

---

## 5. Task 3: my case study, the Blue Marker U-Net

```bash
python scripts/04_task3_blue_marker_unet.py      # needs my private photos in data/my_dataset
```
My case study is the **U-Net from Tutorial 10**, trained from scratch to segment a blue marker in photos I took and
labelled myself in LabelMe. The photos show the marker on keyboards, chairs, paper, a mirror, next to a robot kit
and in my hand.

<p align="center">
<img src="results/figures/blue_marker_samples.jpg" width="760" alt="Sample photos from my blue marker dataset with LabelMe outlines">
</p>
<p align="center"><i>Sample photos with my LabelMe annotations in orange.</i></p>

> **The dataset is private.** The photos, masks and trained weights are not in this repository (`data/` and
> `outputs/` are git-ignored). Only the sample gallery and the result figures are published.

**Setup.** Full model = Tutorial 10's: U-Net depth 3, 32 base filters, BatchNorm, skip connections, BCE + Dice loss,
flips and brightness augmentation, RGB input at 128×128, Adam lr 1e-3, 40 epochs, batch 8. Tutorial 10's
train / validation / test split is reused: the epoch with the best **validation** IoU is kept, and the score is
the IoU on the **test** photos, which are never used for training or model selection. The metric is IoU because
the marker covers only a small part of each photo (pixel accuracy is always above 90 %).

### 5.1 Ablation: one component removed at a time

Each variant is trained with **3 seeds** (same split). The seed-to-seed standard deviation of the full model is
1.8 pp, so changes larger than ~4 pp are real.

| Variant | Test IoU (%) | Std (3 seeds) | Change (pp) | Test Dice (%) | Precision (%) | Recall (%) | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full model** | **74.9** | 1.8 | – | 85.7 | 90.7 | 81.2 | 1.95 M |
| − skip connections | 69.9 | 3.5 | **−5.0** | 82.3 | 86.3 | 78.8 | 1.75 M |
| − BatchNorm | 62.5 | 2.3 | **−12.4** | 76.9 | 91.4 | 66.6 | 1.95 M |
| − Dice loss (BCE only) | 76.4 | 2.8 | +1.4 | 86.6 | 93.4 | 80.8 | 1.95 M |
| − data augmentation | 72.7 | 3.5 | −2.3 | 84.1 | 87.1 | 81.5 | 1.95 M |
| − colour (grayscale input) | 54.5 | 2.0 | **−20.5** | 70.5 | 76.9 | 65.5 | 1.95 M |

![Task 3 ablation](results/figures/04_task3_ablation.png)
![Learning curves](results/figures/04_task3_curves.png)

**What the ablation shows**
- **Colour is the most important input (−20.5 pp).** The marker is the only strongly *blue* object in most photos.
  In grayscale it looks like any other dark, elongated object (keyboard keys, chair edges, shadows): precision
  drops from 91 % to 77 % and the validation curve keeps jumping.
- **BatchNorm is the most important architectural component (−12.4 pp).** Without it, the network learns
  much more slowly (the yellow curve stays at zero for 7 epochs) and is still far behind after 40 epochs. Precision
  stays high but recall falls to 67 %: it finds only the most obvious part of each marker.
- **Skip connections matter (−5.0 pp),** as U-Net's design promises: without them the decoder sees only the 16×16
  bottleneck and has to guess the marker's edges. Some seeds suffer much more than others (std 3.5).
- **Augmentation helps a little (−2.3 pp, about 1 std).** The trend is in the expected direction but too small to
  be sure with 3 seeds.
- **The Dice term is not needed here (+1.4 pp, within noise).** I added it in Tutorial 10 because Dice helps with
  small objects; this experiment shows that plain BCE works just as well for my marker. A clean ablation result
  that simplifies the model.

### 5.2 Sensitivity: base filters and image size (one at a time)

| Base filters | 8 | 16 | **32** | 64 | | Image size | 64 | 96 | **128** | 160 |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| Test IoU (%) | 73.1 | 77.1 | **77.1** | 79.1 | | Test IoU (%) | 77.6 | 74.7 | **77.1** | 73.7 |
| Parameters | 0.12 M | 0.49 M | 1.95 M | 7.79 M | | Train time | 41 s | 83 s | 178 s | 235 s |
| Train time | 32 s | 63 s | 178 s | 632 s | | | | | | |

![Task 3 sensitivity](results/figures/04_task3_sensitivity.png)

Seed 0 for every point; the grey band is the baseline ± one seed standard deviation.
- **Base filters** are the "neurons" of a CNN, so this is Task 2's question asked of my model. From 16 to 64 filters,
  IoU stays within about 2 pp while the parameters grow **16×** and the training time **10×**. Only 8 filters
  drops by 4 pp (about two seed standard deviations). **16 filters gives the same IoU as 32 with a quarter of the parameters.**
- **Image size** from 64 to 160 px stays within about ±2 seed standard deviations, with no trend. 64×64 is as good
  as 128×128 at a quarter of the cost. The marker is large enough in most photos to survive the downscaling.

### 5.3 Robustness and input sensitivity (trained model, no retraining)

![Task 3 robustness](results/figures/04_task3_robustness.png)

| Perturbation of the test photos | Test IoU (%) |
|---|---|
| none (threshold 0.5) | 77.1 |
| threshold 0.1 … 0.7 | 75.2 – 78.4 |
| Gaussian noise σ = 0.05 / 0.10 / 0.20 | 72.3 / **56.2** / **19.0** |
| brightness ×0.85 / ×1.15 | 76.9 / 74.9 |
| brightness ×0.5 / ×1.5 | 61.6 / 63.8 |

| Colour channel shuffled between photos | Drop in IoU (pp) |
|---|---:|
| green | **65.3** |
| blue | 49.7 |
| red | 27.5 |

- **The threshold barely matters** between 0.1 and 0.7: the model's probabilities are confident (near 0 or 1).
- **Pixel noise is the model's weak point.** At σ = 0.10 (10 % of the brightness range) IoU falls by 21 pp, and
  at 0.20 the masks almost disappear. The training photos are clean phone pictures, so the network has learned
  fine colour texture that noise destroys. Training with noise augmentation would fix it.
- **Brightness changes inside the augmented range (×0.8–1.2) are harmless;** outside it, IoU drops by ~15 pp.
  A direct confirmation of what the augmentation buys.
- **Input sensitivity:** shuffling any one colour channel breaks the model, confirming the colour ablation. The
  surprise is that **green matters more than blue.** The marker is not just "blue"; it is "blue *and not* green".
  White paper, grey chairs and keyboards are bright in all three channels, while the marker is bright in blue but
  dark in green, so the green channel is what separates the marker from the white and grey backgrounds.

### 5.4 What the case study teaches me

| Component / setting | Verdict |
|---|---|
| RGB colour input | **essential** |
| BatchNorm | **essential** |
| Skip connections | **important** |
| Data augmentation | helpful (small effect) |
| Dice term in the loss | not needed for this object |
| 32 vs 16 base filters | 16 is enough |
| 128 vs 64 px input | 64 is enough |
| Robustness to noise | **weak point**: add noise augmentation next |

---

## 6. Getting started

### Installation
Requires **Python 3.10–3.13**; everything runs on a CPU.
```bash
git clone https://github.com/Shoaib-Ahmad13/tutorial-ablation-sensitivity-pytorch.git
cd tutorial-ablation-sensitivity-pytorch
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

### Reproduce
```bash
python scripts/00_handout_sklearn.py              # ~40 s
python scripts/01_handout_pytorch.py              # ~1.5 min
python scripts/02_task1_remove_first_layer.py     # ~5 min (300 fits)
python scripts/03_task2_neuron_sensitivity.py     # ~7 min (375 fits)
python scripts/04_task3_blue_marker_unet.py       # ~70 min on 2 CPU cores (needs data/my_dataset)
python -m pytest -q                               # 8 fast tests, no private data needed
```
Scripts 02–04 save every result as they go and reuse it on the next run (pass `--rerun` to 02/03, or delete
`results/metrics/task3_runs/` for 04). Task 3 expects the same folder layout as Tutorial 10:
`data/my_dataset/images/*.jpg` and `data/my_dataset/masks/*.png`.

---

## 7. Project structure

```
tutorial-ablation-sensitivity-pytorch/
├── abl/
│   ├── mlp.py                 # TorchMLPClassifier: PyTorch MLP with a scikit-learn interface (+ drop_layer)
│   ├── breast_cancer.py       # data, feature groups, fixed folds, build() and evaluate() as in the handout
│   ├── segmentation.py        # Tutorial 10's U-Net with ablation switches, training and test scoring
│   └── plots.py               # shared figure style
├── scripts/
│   ├── 00_handout_sklearn.py           # handout code (reference)
│   ├── 01_handout_pytorch.py           # handout in PyTorch
│   ├── 02_task1_remove_first_layer.py  # Task 1
│   ├── 03_task2_neuron_sensitivity.py  # Task 2
│   └── 04_task3_blue_marker_unet.py    # Task 3 (my case study)
├── notebooks/ablation_sensitivity.ipynb   # executed walkthrough
├── results/
│   ├── figures/               # every figure in this README
│   └── metrics/               # every number in this README (JSON / CSV)
├── tests/test_abl.py
├── tools/build_notebook.py
├── data/   outputs/           # private photos and trained weights (git-ignored)
├── requirements.txt
└── .gitignore
```

---

## 8. Notes and limitations

- **One-at-a-time analysis cannot see interactions.** For example, removing BatchNorm might hurt less at a lower
  learning rate. A full factorial design or a global method (e.g. Sobol indices) would be needed for that.
- **Task 3 uses 3 seeds per ablation variant and one seed per sensitivity point,** because each U-Net run takes ~3
  minutes on a CPU. Differences below about 4 pp (2 seed standard deviations) should be read as "no clear effect".
- **The test set of my own data is small,** so all Task 3 numbers carry more uncertainty than the Breast Cancer
  results, which use 5-fold cross-validation.
- **The PyTorch and scikit-learn MLPs are not bit-identical** (different random number generators and floating-point
  order), so individual numbers differ by up to ~1 pp. Their conclusions agree everywhere.
- **Permutation importance underestimates correlated features** (Section 2). Group ablation is the more reliable way
  to rank inputs when features are correlated.

## 9. References
- R. Meyes, M. Lu, C. W. de Puiseau, T. Meisen (2019). *Ablation Studies in Artificial Neural Networks.* arXiv:1901.08644.
- A. Saltelli et al. (2008). *Global Sensitivity Analysis: The Primer.* Wiley.
- L. Breiman (2001). *Random Forests.* Machine Learning 45 (permutation importance).
- O. Ronneberger, P. Fischer, T. Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI.
- S. Ioffe, C. Szegedy (2015). *Batch Normalization.* ICML.
- [scikit-learn: MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) · [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) · [PyTorch documentation](https://pytorch.org/docs/stable/)
