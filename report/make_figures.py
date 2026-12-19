"""Figures and tables for the project report that are not produced by train.py.

Run with:  uv run report/make_figures.py
"""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
NAVY = "#0b3d7a"
LIGHT = "#e3edf9"


def box(ax, x, y, w, h, text, fill=LIGHT):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=fill, edgecolor=NAVY, linewidth=1.4,
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=10.5, color="#111827", wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=NAVY, lw=1.4))


def methodology_flow(path: Path) -> None:
    fig = Figure(figsize=(7.2, 8.6), layout="constrained")
    ax = fig.subplots()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    steps = [
        "Record motor sound\n(lab two-wheeler, open-source standalone motor)",
        "Two conditions per recording:\nwithout and with background noise",
        "Cut each recording into 1000 windows",
        "Psychoacoustic features per window\n(loudness, sharpness, roughness)",
        "Labelled dataset, 1000 windows per class\nlog10(roughness), z-score scaling",
        "Stratified split 70 / 15 / 15\n(train / validation / test)",
        "Train SVM, 1D-CNN and LSTM\nseparately on each case",
        "Evaluate on the test set:\naccuracy, precision, recall, F1, confusion matrix",
    ]
    ys = np.linspace(11.2, 0.8, len(steps))
    for i, (y, s) in enumerate(zip(ys, steps, strict=True)):
        box(ax, 5, y, 7.6, 1.05, s, fill="#ffffff" if i % 2 else LIGHT)
        if i:
            arrow(ax, (5, ys[i - 1] - 0.55), (5, y + 0.55))
    fig.savefig(path, dpi=200)


def feature_stats() -> str:
    rows = []
    for case, rel in train.CASES.items():
        data, classes = train.load_case(train.DATA_DIR / rel)
        for cls in classes:
            d = data[data["class_name"] == cls]
            cells = [f"{d[f].mean():.{p}f} ({d[f].std():.{p}f})" for f, p in
                     (("Loudness", 1), ("Sharpness", 2), ("Roughness", 3))]
            rows.append(f"| {case} | {cls} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    methodology_flow(OUT / "methodology_flow.png")
    print(feature_stats())
