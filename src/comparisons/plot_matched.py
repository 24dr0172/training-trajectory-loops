"""Recreate Figure 2 from the archived distances, including the peak labels.

    python -B comparisons/plot_matched.py PATH_TO_EXTRACTED_PACKAGE [OUTPUT_PDF] [--png OUTPUT_PNG]

The argument is the trajectory_returns directory, not its parent.
No other analysis scripts or precomputed tables are required.
"""
from pathlib import Path
import argparse
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial.distance import pdist, squareform
from gudhi._ripser_ext import _full

INK, GRAY, GRID = "#182e40", "#596877", "#d7e0e4"
TEAL, ORANGE = "#007269", "#bb471a"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.6, "pdf.fonttype": 42,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.edgecolor": "#93a7b1", "axes.linewidth": 0.75,
    "axes.titleweight": "bold", "axes.titlesize": 10.3, "axes.labelsize": 9.4,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4, "xtick.major.size": 3, "ytick.major.size": 3,
}


def records(package):
    with np.load(package / "followup/records/plain_221401/input-100.npz",
                 allow_pickle=False) as data:
        yield data["D"]
    with np.load(package / "momentum/records/221401/windows.npz",
                 allow_pickle=False) as data:
        index, = np.flatnonzero(data["epochs"] == 100)
        yield squareform(data["distances"][index])


def choose_segment(distances):
    """Maximize projected drawdown over Q for the strongest PC2–PC3 bar."""
    assert distances.shape == (99, 99)
    square = distances ** 2
    mean = square.mean(axis=1)
    gram = (np.add.outer(mean, mean) - square - mean.mean()) / 2
    eigenvalues, vectors = np.linalg.eigh(gram)
    assert min(np.diff(eigenvalues[-4:])) > 1e-12 * eigenvalues[-1]
    scores = vectors[:, -2:-4:-1] * np.sqrt(eigenvalues[-2:-4:-1])
    # Fix the arbitrary signs to match the orientation in the archive.
    scores *= np.where(scores[0] > 0, -1, 1)
    plot = squareform(pdist(scores))
    bars = [(b, d) for b, d in _full(plot, 1, np.inf, 2)[1]
            if d - b > 1e-9 and 1 - b / d > 1e-6]
    b, d = min(bars, key=lambda bar: (bar[0] / bar[1], bar[0]))
    peak = np.maximum.accumulate(np.triu(plot), axis=1)
    i, k = np.where(np.triu((plot <= b + 1e-12) & (peak >= d - 1e-12), 1))
    best = np.argmax(1 - plot[i, k] / peak[i, k])
    start, end = i[best], k[best]
    steps = np.arange(start, end + 1)
    projected = plot[start, steps]
    weights = distances[start, steps]
    high = steps[projected >= d - 1e-12]
    assert np.all(np.diff(high) == 1)
    return scores, steps, projected, weights, high


def draw_panel(fig, column, distances):
    scores, steps, projected, weights, high = choose_segment(distances)
    i, k = steps[0], steps[-1]
    jp, jw = steps[np.argmax(projected)], steps[np.argmax(weights)]
    drop = 100 * (1 - weights[-1] / weights.max())
    plot_drop = 100 * (1 - projected[-1] / projected.max())
    expected = [(18, 80, 45, 79, 32, 65), (16, 82, 51, 82, 30, 69)]
    assert (i, k, jp, jw, high[0], high[-1]) == expected[column]
    assert (round(drop, 2), round(plot_drop, 2)) == [(2.59, 95.10), (0., 98.41)][column]
    change = 100 * (weights[-1] / weights[jp - i] - 1)
    if column == 0:
        assert round(change, 2) == 26.96
        assert round(100 * (weights[-1] / max(weights[high - i]) - 1), 2) == 1.72
    print(f"Updates {i}–{k}, plot peak {jp}, weight peak {jw}, "
          f"at or above d from {high[0]} to {high[-1]}. "
          f"Drawdowns {plot_drop:.2f}% in plot and {drop:.2f}% in weights. "
          f"Weight distance at end versus plotted peak {change:+.2f}%.")

    left = .101 + .49 * column
    color = [TEAL, ORANGE][column]
    title = ["Plain SGD", "SGD with momentum 0.90"][column]
    ax = fig.add_axes([left, .572, .375, .345])
    # Rounding here only stabilizes plotted coordinates across BLAS implementations.
    x, y = scores.round(12).T
    ax.plot(x, y, color="#bdcbd3", lw=1.8)
    ax.plot(x[steps], y[steps], color=color, marker=".", ms=3.2, lw=1.5)
    ax.scatter(x[i], y[i], facecolors="white", edgecolors=INK, marker="o",
               s=46, lw=1.5, zorder=5)
    ax.scatter(x[k], y[k], c=INK, marker="x", s=46, lw=1.7, zorder=6)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("PC2", labelpad=1)
    ax.set_ylabel("PC3", labelpad=2)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.margins(.07)
    ax.set_title("AB"[column] + "   " + title, loc="left", pad=7)

    bx = fig.add_axes([left, .097, .375, .254])
    bx.set_axisbelow(True)
    bx.axvspan(high[0] - .5, high[-1] + .5, facecolor="#e8eff3", ec="none", zorder=-1)
    bx.grid(axis="y", color=GRID, lw=.65)
    bx.plot(steps, weights / weights.max(), color=color, lw=1.75, label="Weights")
    bx.plot(steps, projected / projected.max(), color=GRAY, ls="--", lw=1.75, label="Plot")
    bx.set_ylim(-.03, 1.05)
    bx.set_xlim(i, k)
    bx.set_yticks([0, .5, 1])
    bx.set_xticks([i, 30, 45, 60, k])
    bx.set_ylabel("Distance / peak", labelpad=2)
    bx.set_xlabel("Update", labelpad=1)
    bx.set_title("CD"[column] + f"   Weight drawdown  {drop:.2f}%",
                 loc="left", fontsize=9.7, pad=19)
    bx.legend(loc="lower center", bbox_to_anchor=(.49, .04), frameon=False, ncol=2,
              fontsize=8.1, handlelength=1.65, handletextpad=.42, columnspacing=1.25,
              borderpad=0)
    for peak, label, shade, align in [(jp, "Plot peak", GRAY, "center"),
                                      (jw, "Weight peak", color, "right")]:
        bx.scatter(peak, 1., color=shade, s=18, ec="white", lw=.65, zorder=5,
                   clip_on=False)
        bx.annotate(f"{label} {peak}", (peak, 1.), xytext=(-12 if peak == jp else 0, 6),
                    textcoords="offset points", color=shade, fontsize=8,
                    weight="bold", ha=align, va="bottom")


def render(package, output, png=None):
    with mpl.rc_context(STYLE):
        fig = plt.figure(figsize=(8., 4.95))
        for column, distances in enumerate(records(package)):
            draw_panel(fig, column, distances)
        fig.savefig(output, format="pdf", bbox_inches="tight", pad_inches=.035,
                    metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib"})
        if png is not None:
            fig.savefig(png, format="png", dpi=300, bbox_inches="tight", pad_inches=.035)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path, nargs="?",
                        default=Path("matched.pdf"))
    parser.add_argument("--png", type=Path, help="optional PNG copy")
    args = parser.parse_args()
    render(args.package, args.output, args.png)
