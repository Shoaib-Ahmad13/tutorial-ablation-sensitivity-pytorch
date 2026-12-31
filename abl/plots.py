"""Shared plotting style (the handout's navy / light-blue palette)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAVY, LIGHT, RED, GREY = "#002060", "#6FA8DC", "#C00000", "#8C8C8C"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.3, "figure.dpi": 110, "savefig.bbox": "tight"})


def ablation_bars(df, base, title, path, xlabel="5-fold CV accuracy (%)", xlim=None, value="Accuracy (%)",
                  std="Std", highlight=("Full model",), ref=None, ref_label="scikit-learn"):
    """Horizontal bars with error bars and a dashed baseline line, like the handout's figure."""
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(df) + 1.2))
    colors = [NAVY if v in highlight else LIGHT for v in df["Variant"]]
    ax.barh(df["Variant"][::-1], df[value][::-1], xerr=df[std][::-1], color=colors[::-1],
            error_kw={"elinewidth": 1})
    ax.axvline(base, ls="--", color=NAVY, lw=1)
    x0 = xlim[0] if xlim else 0
    for i, v in enumerate(df[value][::-1]):
        ax.text(x0 + 0.01 * (ax.get_xlim()[1] - x0) if xlim is None else x0 + 0.01 * (xlim[1] - x0), i,
                f"{v:.2f}", va="center", ha="left", fontsize=8, color="white", fontweight="bold")
    if ref is not None:
        ax.plot(df[ref][::-1], range(len(df)), "D", color="#E69F00", ms=6, mec="black", mew=0.6,
                label=ref_label, zorder=3)
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, -0.13), fontsize=8, frameon=False)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel); ax.set_title(title); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
