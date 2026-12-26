"""How the drawings of the tutorials look: white circles are data qubits with purple numbers, red
squares X checks, blue squares Z checks.

A script in this folder draws the figures of one chapter or more, for example `python
tutorials/figures/basics.py`, and writes SVG files next to it.
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).parent
X, Z, NUMBER = "#d92d38", "#257de0", "#8e24d0"  # X checks, Z checks, the numbers of the qubits
INK, GREY, LINE, PALE = "#191919", "#666666", "#c2c2c2", "#f3f3f3"
ORANGE, GREEN = "#f47230", "#00a884"
# fillings behind text
SOFT = {X: "#fbe3e5", Z: "#e1edfb", GREEN: "#dcf5ef", ORANGE: "#fdeadf", GREY: PALE}
plt.rcParams.update(
    {
        "svg.fonttype": "path",
        "svg.hashsalt": "scalerqec",
        "font.size": 11,
        "text.color": INK,
        "mathtext.fontset": "cm",
    }
)


def canvas(width, height, xlim, ylim):
    """An empty drawing with equal units in both directions."""
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set(xlim=xlim, ylim=ylim, aspect="equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def save(fig, name):
    text = io.StringIO()
    fig.savefig(text, format="svg", facecolor="white", metadata={"Date": None})
    (HERE / f"{name}.svg").write_text(text.getvalue(), encoding="utf-8", newline="\n")
    plt.close(fig)


def qubit(ax, x, y, number=None, *, r=0.13, fill="white", side=(-0.24, 0.24), size=11):
    ax.add_patch(Circle((x, y), r, fc=fill, ec=INK, lw=1.8, zorder=5))
    if number is not None:
        ax.text(
            x + side[0],
            y + side[1],
            str(number),
            color=NUMBER,
            ha="center",
            va="center",
            fontsize=size,
            zorder=6,
        )


def check(ax, x, y, kind, *, s=0.32, label=None, size=11):
    ax.add_patch(
        Rectangle((x - s / 2, y - s / 2), s, s, fc={"X": X, "Z": Z}[kind], ec="none", zorder=5)
    )
    ax.text(
        x,
        y - 0.01,
        kind if label is None else label,
        color="white",
        ha="center",
        va="center",
        fontsize=size,
        weight="bold",
        zorder=6,
    )


def face(ax, corners, kind, alpha=0.18):
    ax.add_patch(
        Polygon(
            corners,
            closed=True,
            fc={"X": X, "Z": Z}.get(kind, kind),
            ec="none",
            alpha=alpha,
            zorder=1,
        )
    )


def box(ax, x, y, w, h, text, color=GREY, *, size=11, weight="normal"):
    """A rounded box with its centre at (x, y)."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc=SOFT[color],
            ec=color,
            lw=1.4,
            zorder=3,
        )
    )
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        weight=weight,
        zorder=4,
        linespacing=1.35,
    )


def arrow(
    ax,
    start,
    end,
    text="",
    color=INK,
    *,
    style="-|>",
    bend=0.0,
    size=9.5,
    shift=(0, 0.16),
    lw=1.5,
    ls="-",
):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            lw=lw,
            color=color,
            connectionstyle=f"arc3,rad={bend}",
            shrinkA=0,
            shrinkB=0,
            zorder=4,
            ls=ls,
        )
    )
    if text:
        ax.text(
            (start[0] + end[0]) / 2 + shift[0],
            (start[1] + end[1]) / 2 + shift[1],
            text,
            ha="center",
            va="center",
            fontsize=size,
            color=color,
            zorder=6,
        )


def error(ax, x, y, text="", *, size=0.12, color=ORANGE, shift=(0.0, 0.3)):
    """A lightning-like mark where a fault happens."""
    ax.plot([x], [y], marker=(8, 1, 0), ms=15, color=color, zorder=7, mec="white", mew=0.8)
    if text:
        ax.text(
            x + shift[0],
            y + shift[1],
            text,
            color=color,
            ha="center",
            va="center",
            fontsize=9.5,
            zorder=8,
        )
