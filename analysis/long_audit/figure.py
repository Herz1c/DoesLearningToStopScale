"""Recreate the summary figure from the audit tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

folder = Path(__file__).parent
fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
fig.subplots_adjust(left=0.11, right=0.973, bottom=0.18, top=0.74, wspace=0.41)
fig.text(
    0.035,
    0.91,
    "Where the supervision loses long reasoning",
    size=19,
    weight="bold",
    color="#182d40",
)
fig.text(
    0.035,
    0.844,
    "Math calibration rollouts  /  4B and 27B pilots  /  exploratory analysis",
    size=11,
    color="#536475",
)
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#e4eaee")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelcolor="#334859")
    ax.set_ylim(-0.6, 1.65)
    ax.set_yticks([1, 0], ["4B", "27B"])
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
for i, (file, cols, title, legend) in enumerate(
    [
        (
            "weights",
            ["short", "short_weight"],
            "Cuts below 2,000 tokens",
            ["Share of rows", "Share of close-token weight"],
        ),
        (
            "fresh",
            ["any_right", "strict"],
            "Cuts on traces at least 8,000 tokens long",
            ["Any of four correct", "Mean single-draw accuracy"],
        ),
    ]
):
    g = pd.read_csv(folder / (file + ".csv")).query("d=='math_boxed'")
    if i:
        g = g[g.group == "long"]
    g = g.set_index("size").loc[["4b", "27b"]]
    ax = axes[i]
    ax.set_title(title, loc="left", size=12, color="#182d40", weight="bold", pad=10)
    for k, col in enumerate(cols):
        x = g[col].to_numpy() * 100
        y = np.array([1, 0]) + 0.17 - 0.34 * k
        ax.barh(y, x, height=0.29, color=["#366888", "#d3673b"][k], label=legend[k])
        for a, b in zip(x, y):
            ax.text(a + 1, b, f"{a:.1f}", va="center", fontsize=10, color="#182d40")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.12),
        frameon=False,
        ncol=2,
        fontsize=9,
        handlelength=1,
    )
fig.savefig(folder / "supervision.png", dpi=180)
