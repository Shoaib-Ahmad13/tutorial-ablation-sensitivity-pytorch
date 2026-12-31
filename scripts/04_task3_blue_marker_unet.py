"""Task 3: ablation and sensitivity analysis on my case study, the Blue Marker U-Net from Tutorial 10.

1. Ablation      - remove ONE component at a time: skip connections, BatchNorm, Dice loss, augmentation, colour.
                   Every variant is trained with 3 seeds (same data split), so the effect can be compared with
                   the seed-to-seed spread, just as the handout compares with the fold standard deviation.
2. Sensitivity   - one-at-a-time sweeps around the full model: base filters (the "neurons" of a CNN) and
                   input image size.
3. Robustness    - the trained full model on test photos with added noise, brightness changes, and with
                   different decision thresholds (no retraining).
4. Input sensitivity - permutation importance of the R, G and B channels: one channel is swapped between test
                   photos and the drop in IoU is measured.

Every run is saved as soon as it finishes (results/metrics/task3_runs/), so the script can be stopped and
restarted without losing work. Needs the private dataset in data/my_dataset (images/ + masks/, as in Tutorial 10).

    python scripts/04_task3_blue_marker_unet.py
"""
import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from abl.plots import GREY, LIGHT, NAVY, RED, ablation_bars, plt
from abl.segmentation import Config, predict_probs, scores, train_eval

FIG, MET = ROOT / "results" / "figures", ROOT / "results" / "metrics"
RUNS = MET / "task3_runs"
OUT = ROOT / "outputs"
for d in (FIG, MET, RUNS, OUT):
    d.mkdir(parents=True, exist_ok=True)

BASE = Config()
ABLATION = {
    "Full model": {},
    "- skip connections": {"skip": False},
    "- BatchNorm": {"batch_norm": False},
    "- Dice loss (BCE only)": {"loss": "bce"},
    "- data augmentation": {"augment": False},
    "- colour (grayscale input)": {"colour": False},
}
FILTERS = [8, 16, 32, 64]
SIZES = [64, 96, 128, 160]


def key(cfg: Config) -> str:
    return hashlib.md5(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:12]


def run(cfg: Config, data_dir, cache, label):
    f = RUNS / f"{key(cfg)}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.perf_counter()
    keep = cfg == BASE
    res = train_eval(cfg, data_dir, cache, keep_model=keep)
    if keep:
        res, model, _ = res
        torch.save(model.state_dict(), OUT / "unet_full_seed0.pt")
    res["label"] = label
    f.write_text(json.dumps(res))
    print(f"  {label:32s} seed {cfg.seed} | test IoU {res['test_iou']:.3f} Dice {res['test_dice']:.3f} "
          f"| best epoch {res['best_epoch']:2d} | {time.perf_counter() - t0:.0f} s", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(ROOT / "data" / "my_dataset"))
    p.add_argument("--seeds", type=int, default=3, help="training seeds per ablation variant")
    a = p.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cache = {}
    t_start = time.perf_counter()

    # ------------------------------------------------------------------ 1. ablation (3 seeds each)
    print("1) Ablation", flush=True)
    rows = []
    for seed in range(a.seeds):
        for label, change in ABLATION.items():
            r = run(replace(BASE, seed=seed, **change), a.data_dir, cache, label)
            rows.append({"Variant": label, "seed": seed, "iou": r["test_iou"] * 100, "dice": r["test_dice"] * 100,
                         "precision": r["test_precision"] * 100, "recall": r["test_recall"] * 100,
                         "params": r["params"], "epoch": r["best_epoch"], "time": r["train_s"]})
    runs = pd.DataFrame(rows)
    g = runs.groupby("Variant", sort=False)
    abl = pd.DataFrame({"Variant": list(ABLATION),
                        "Test IoU (%)": g["iou"].mean().values, "Std": g["iou"].std(ddof=0).values,
                        "Test Dice (%)": g["dice"].mean().values,
                        "Precision (%)": g["precision"].mean().values, "Recall (%)": g["recall"].mean().values,
                        "Parameters": g["params"].first().values, "Train time (s)": g["time"].mean().values})
    base_iou = abl["Test IoU (%)"].iloc[0]
    abl["Change vs full (pp)"] = abl["Test IoU (%)"] - base_iou
    print(abl.round(2).to_string(index=False))
    abl.to_csv(MET / "task3_ablation.csv", index=False)
    runs.to_csv(MET / "task3_ablation_runs.csv", index=False)
    ablation_bars(abl, base_iou, f"Ablation on my Blue Marker photos (U-Net, {a.seeds} seeds each)",
                  FIG / "04_task3_ablation.png", xlabel="Test IoU (%)", value="Test IoU (%)",
                  xlim=(0, 100))

    # ------------------------------------------------------------------ 2. one-at-a-time sensitivity
    print("2) Sensitivity", flush=True)
    sens = []
    for name, field, values in [("Base filters", "base_filters", FILTERS), ("Image size (px)", "img_size", SIZES)]:
        for v in values:
            r = run(replace(BASE, **{field: v}), a.data_dir, cache, f"{field}={v}")
            sens.append({"Sweep": name, "Value": v, "Test IoU (%)": r["test_iou"] * 100,
                         "Test Dice (%)": r["test_dice"] * 100, "Parameters": r["params"],
                         "Train time (s)": r["train_s"], "Best epoch": r["best_epoch"]})
    sens = pd.DataFrame(sens)
    print(sens.round(2).to_string(index=False))
    sens.to_csv(MET / "task3_sensitivity.csv", index=False)
    seed_iou = runs[runs.Variant == "Full model"]["iou"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for axis, (name, grp), c, m in zip(ax, sens.groupby("Sweep", sort=False), [NAVY, RED], ["o", "s"]):
        ref = grp.loc[grp["Value"] == (BASE.base_filters if name == "Base filters" else BASE.img_size),
                      "Test IoU (%)"].iloc[0]       # the baseline point (seed 0)
        axis.axhspan(ref - seed_iou.std(ddof=0), ref + seed_iou.std(ddof=0),
                     color=GREY, alpha=0.18, lw=0, label="baseline ± 1 std of seeds")
        axis.plot(grp["Value"], grp["Test IoU (%)"], marker=m, color=c)
        for x_, y_, pr in zip(grp["Value"], grp["Test IoU (%)"], grp["Parameters"]):
            if name == "Base filters":
                axis.annotate(f"{pr / 1e6:.2f} M", (x_, y_), textcoords="offset points", xytext=(0, 7),
                              ha="center", fontsize=8)
        axis.set_xscale("log", base=2); axis.set_xticks(grp["Value"]); axis.set_xticklabels(grp["Value"])
        axis.set_xlabel(name); axis.set_ylim(40, 100); axis.set_title(f"Sensitivity to {name.lower()}")
    ax[0].set_ylabel("Test IoU (%)"); ax[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "04_task3_sensitivity.png"); plt.close(fig)

    # ------------------------------------------------------------------ 3 + 4. trained full model, no retraining
    print("3) Robustness and input sensitivity", flush=True)
    from abl.segmentation import UNet, load_folder, split_3way
    if not (OUT / "unet_full_seed0.pt").exists():      # the full seed-0 run saves it; re-train only if missing
        _, model, _ = train_eval(BASE, a.data_dir, cache, keep_model=True)
        torch.save(model.state_dict(), OUT / "unet_full_seed0.pt")
    model = UNet(BASE.base_filters, BASE.depth, BASE.batch_norm, BASE.skip)
    model.load_state_dict(torch.load(OUT / "unet_full_seed0.pt"))
    X, Y = cache[128] if 128 in cache else load_folder(a.data_dir, 128)
    te = split_3way(len(X))[2]
    Xte, Yte = X[te], Y[te]
    base_probs = predict_probs(model, Xte)
    robust = {"threshold": {}, "noise": {}, "brightness": {}}
    for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        robust["threshold"][t] = scores(base_probs, Yte, t)["iou"] * 100
    gen = torch.Generator().manual_seed(0)
    for s in [0.0, 0.05, 0.10, 0.20, 0.30]:
        noisy = (Xte + s * torch.randn(Xte.shape, generator=gen)).clamp(0, 1)
        robust["noise"][s] = scores(predict_probs(model, noisy), Yte)["iou"] * 100
    for b in [0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5]:
        robust["brightness"][b] = scores(predict_probs(model, (Xte * b).clamp(0, 1)), Yte)["iou"] * 100
    print({k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in robust.items()})

    base_iou0 = scores(base_probs, Yte)["iou"] * 100
    rng = np.random.default_rng(0)
    perm_imp = {}
    for c, cname in enumerate(["red", "green", "blue"]):
        drops = []
        for _ in range(20):
            Xp = Xte.clone()
            Xp[:, c] = Xte[rng.permutation(len(Xte)), c]     # this channel now comes from another photo
            drops.append(base_iou0 - scores(predict_probs(model, Xp), Yte)["iou"] * 100)
        perm_imp[cname] = (float(np.mean(drops)), float(np.std(drops)))
    print("channel permutation importance (pp):", {k: round(v[0], 1) for k, v in perm_imp.items()})

    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for axis, (k, d), xl, c in zip(ax[:3], robust.items(),
                                   ["Decision threshold", "Gaussian noise (σ, pixel values 0-1)", "Brightness factor"],
                                   [NAVY, RED, LIGHT]):
        axis.plot(list(d), list(d.values()), marker="o", color=c)
        axis.set_xlabel(xl); axis.set_ylim(0, 100)
    ax[0].axvline(0.5, ls="--", color=GREY, lw=1); ax[2].axvline(1.0, ls="--", color=GREY, lw=1)
    ax[1].axvline(0.0, ls="--", color=GREY, lw=1)
    ax[0].set_ylabel("Test IoU (%)")
    ax[0].set_title("Threshold"); ax[1].set_title("Input noise"); ax[2].set_title("Brightness")
    names = list(perm_imp)
    ax[3].barh(names[::-1], [perm_imp[n][0] for n in names][::-1], xerr=[perm_imp[n][1] for n in names][::-1],
               color=["#C0392B", "#2E8B57", "#2B59C3"][::-1],
               error_kw={"elinewidth": 1})
    ax[3].set_xlabel("Drop in test IoU when shuffled (pp)"); ax[3].set_title("Input sensitivity: colour channels")
    ax[3].grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(FIG / "04_task3_robustness.png"); plt.close(fig)

    # validation curves of the ablation variants (seed 0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for (label, change), c in zip(ABLATION.items(), [NAVY, RED, "#E69F00", "#009E73", LIGHT, GREY]):
        r = json.loads((RUNS / f"{key(replace(BASE, seed=0, **change))}.json").read_text())
        ax.plot(range(1, len(r["val_curve"]) + 1), np.array(r["val_curve"]) * 100, color=c, label=label,
                lw=2 if label == "Full model" else 1.2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation IoU (%)"); ax.set_ylim(0, 100)
    ax.set_title("Learning curves of the ablation variants (seed 0)"); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "04_task3_curves.png"); plt.close(fig)

    json.dump({"base_config": asdict(BASE), "ablation": abl.to_dict(orient="records"),
               "sensitivity": sens.to_dict(orient="records"),
               "robustness": {k: {str(kk): vv for kk, vv in v.items()} for k, v in robust.items()},
               "channel_permutation_pp": perm_imp, "seed0_test_iou": base_iou0},
              open(MET / "task3_blue_marker.json", "w"), indent=2)
    print(f"done in {(time.perf_counter() - t_start) / 60:.0f} min")


if __name__ == "__main__":
    main()
