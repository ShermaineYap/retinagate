"""One chart for the whole story: AUROC for referable DR on every evaluation set.

Usage: python scripts/summary_figure.py -> results/figures/summary_auroc.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
m1 = json.loads((ROOT / "results" / "metrics.json").read_text())
m2 = json.loads((ROOT / "results" / "metrics_v2.json").read_text())
s1 = json.loads((ROOT / "results" / "selection.json").read_text())
s2 = json.loads((ROOT / "results" / "selection_v2.json").read_text())

V1, V2 = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
rows = [  # label, v1 (value, lo, hi) or None, v2 or None
    ("DDR validation\n(used to choose and tune)", (s1["candidates"]["convnext_tiny_384"]["disease_val_auroc"], None, None),
     (s2["val_auroc"], None, None)),
    ("DDR test\nChina, held out", tuple([m1["tests"]["ddr_test"]["auroc"]["value"], *m1["tests"]["ddr_test"]["auroc"]["ci"]]), None),
    ("APTOS 2019\nIndia, external", tuple([m1["tests"]["aptos"]["auroc"]["value"], *m1["tests"]["aptos"]["auroc"]["ci"]]), None),
    ("IDRiD\nIndia, external", tuple([m1["tests"]["idrid"]["auroc"]["value"], *m1["tests"]["idrid"]["auroc"]["ci"]]), None),
    ("EyePACS\nUSA, untouched", tuple([m2["v1"]["auroc"]["value"], *m2["v1"]["auroc"]["ci"]]),
     tuple([m2["v2"]["auroc"]["value"], *m2["v2"]["auroc"]["ci"]])),
]

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=170)
fig.patch.set_facecolor("white")
for i, (label, a, b) in enumerate(rows):
    y = len(rows) - 1 - i
    for val, color, marker, dy, name in [(a, V1, "o", 0.13, "v1"), (b, V2, "D", -0.13, "v2")]:
        if val is None:
            continue
        v, lo, hi = val
        if lo is not None:
            ax.plot([lo, hi], [y + dy] * 2, color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([v], [y + dy], s=80, color=color, marker=marker, edgecolor="white",
                   linewidth=2, zorder=3)
        ax.text((hi if lo is not None else v) + 0.006, y + dy, f"{name} {v:.3f}", va="center",
                fontsize=10, color=TEXT)
    if b is None and i in (1, 2, 3):
        ax.text(0.705, y - 0.13, "v2 trained on this set: no fair test", va="center",
                fontsize=8.5, color=MUTED, style="italic")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=10, color=TEXT)
ax.set_xlim(0.70, 1.0)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("AUROC, referable diabetic retinopathy (95% bootstrap CI)", color=MUTED, fontsize=10)
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=MUTED, length=0)
ax.scatter([], [], color=V1, marker="o", label="v1: trained on DDR only (shortcut)")
ax.scatter([], [], color=V2, marker="D", label="v2: shortcut removed, multi-source")
ax.legend(loc="lower left", frameon=False, fontsize=9.5, bbox_to_anchor=(0, 1.0), ncol=2)
ax.set_title("Validation said 0.97. An untouched test set said 0.80.", loc="left",
             fontsize=14, fontweight="bold", color=TEXT, pad=30)
fig.tight_layout()
out = ROOT / "results" / "figures" / "summary_auroc.png"
fig.savefig(out, facecolor="white")
print(out)
