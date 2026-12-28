"""How far an extrapolated S-curve is from the truth: the table and the figure in docs/scurve.md.

usage: python benchmark/scurve_extrapolation.py reference CASE [CASE ...] [--seconds 60] [--folder results]         (two minutes per case)
       python benchmark/scurve_extrapolation.py fits CASE [CASE ...] [--seconds 4] [--repeat 5] [--folder results]    (a minute per case)
       python benchmark/scurve_extrapolation.py table [--folder results]
       python benchmark/scurve_extrapolation.py figure CASE [--folder results]                                (writes docs/scurve.png)
       python benchmark/scurve_extrapolation.py list

The curve is fitted to those numbers of faults for which failures are frequent enough to be counted
in `seconds`, and to the smallest ones if f(n) can be computed there. The logical error rates that
follow from it at p = 1e-3, 1e-4 and 1e-5 are divided by a reference, which is measured down to the
smallest number of faults that can fail, by two methods that must agree. The last column is what
`logical_error_rate` answers in the same time.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, SurfaceCode, logical_error_rate
from scalerqec.auto import experiment
from scalerqec.rare import Experiment, ansatz, ladder, min_weight, splitting
from scalerqec.rare.cross_check import _distance
from scalerqec.rare.estimate import poisson_top, poisson_weights

ROOT = Path(__file__).parent.parent
SCALES = (1.0, 0.1, 0.01)  # of the noise with p = 1e-3
BUNDLED = [
    "surface/surface5",
    "surface/surface7",
    "surface/surface9",
    "square/square5",
    "square/square7",
    "hexagon/hexagon5",
    "hexagon/hexagon7",
    "toric/toric5",
    "toric/toric7",
    "repetition/repetition5",
    "repetition/repetition9",
    "color/color5",
]


def cases() -> dict[str, Callable[[], Experiment]]:
    """Bundled circuits with uniform depolarizing noise, and surface codes with the noise models SD6
    and SI1000. The repetition codes of distance 11 and 15 come from Stim. Codes of distance 3 are
    left out: every number of faults that matters can be measured directly there.
    """
    found = {
        name.split("/")[1]: lambda name=name: experiment(ROOT / "stimprograms" / name, p=1e-3)
        for name in BUNDLED
    }
    for distance in (11, 15):
        found[f"repetition{distance}"] = lambda d=distance: experiment(
            stim.Circuit.generated("repetition_code:memory", distance=d, rounds=d), p=1e-3
        )
    for distance in (5, 7):
        found[f"SD6-{distance}"] = lambda d=distance: experiment(
            SurfaceCode(d), noise=SD6NoiseModel(1e-3)
        )
        found[f"SI1000-{distance}"] = lambda d=distance: experiment(
            SurfaceCode(d), noise=SI1000NoiseModel(1e-3)
        )
    return found


def reference(e: Experiment, seconds: float) -> dict[str, Any]:
    """The more precise one of two independent measurements, and at every scale its value, its error
    and how well both agree.
    """
    results = [ladder(e, seconds=seconds, rel_err=0.01, scales=SCALES, seed=1000)]
    try:
        results.append(min_weight(e, seconds=seconds, rel_err=0.003, scales=SCALES, seed=1001))
    except ValueError:  # some faults of this circuit are no edges of the matching graph
        results.append(splitting(e, seconds=seconds, rel_err=0.02, scales=SCALES, seed=1002))
    best = min(results, key=lambda r: max(r.at(s).rel_err for s in SCALES))
    rows = []
    for scale in SCALES:
        z = _distance(*(r.at(scale) for r in results))
        rows.append(
            {
                "ler": best.at(scale).ler,
                "error": best.at(scale).rel_err,
                "methods": [r.method for r in results],
                "best": best.method,
                "z": z,
            }
        )
    strata = [[s.n, s.f, s.low, s.high] for s in best.strata if s.high < 1]
    return {"decoder": e.decoder.name, "rate": e.total_rate, "reference": rows, "strata": strata}


def fits(e: Experiment, seconds: float, repeat: int) -> dict[str, Any]:
    """The curve, and the answer of `logical_error_rate`, `repeat` times with fresh random numbers."""
    runs = []
    for seed in range(repeat):
        fitted = ansatz(e, seconds=seconds, scales=SCALES, seed=seed)
        n = [s.n for s in fitted.strata if s.f > 0]
        every = np.arange(min(2 * max(n), poisson_top(e.total_rate, 1e-30) + 1))
        answer = logical_error_rate(e, scales=SCALES, seconds=seconds, rel_err=None, seed=seed)
        runs.append(
            {
                "strata": n,
                "onset": fitted.details["onset"],
                "fitted": [[fitted.at(s).ler, fitted.at(s).low, fitted.at(s).high] for s in SCALES],
                "answer": [[answer.at(s).ler, answer.at(s).low, answer.at(s).high] for s in SCALES],
                "curve": fitted.details["curve"].predict(every).tolist(),
            }
        )
    return {"runs": runs}


def load(folder: Path, name: str) -> dict[str, Any]:
    return {
        key: value
        for part in ("reference", "fits")
        for key, value in json.loads((folder / f"{name}.{part}.json").read_text()).items()
    }


def table(folder: Path) -> str:
    """Markdown: for every case and p the reference, and the smallest, middle and largest ratio of
    the repeated runs.
    """
    lines = [
        "| circuit | p | logical error rate | from the curve | `logical_error_rate` |",
        "|---|---|---|---|---|",
    ]
    inside: dict[str, list[bool]] = {"fitted": [], "answer": []}
    for name in cases():
        if not all((folder / f"{name}.{part}.json").exists() for part in ("reference", "fits")):
            print(f"{name}: not measured yet", file=sys.stderr)
            continue
        result = load(folder, name)
        for j, scale in enumerate(SCALES):
            truth = result["reference"][j]
            if abs(truth["z"]) > 4:
                raise SystemExit(
                    f"{name}: the two reference methods disagree at scale {scale} (z = "
                    f"{truth['z']:.1f})"
                )
            slack = 1 + 2 * truth["error"]
            for key, found in inside.items():
                found += [
                    low / slack <= truth["ler"] <= high * slack
                    for _, low, high in (run[key][j] for run in result["runs"])
                ]
            fitted, answers = (
                np.array([run[key][j] for run in result["runs"]]) / truth["ler"] for key in inside
            )
            lines.append(
                f"| {name if j == 0 else ''} | {1e-3 * scale:.0e} | {truth['ler']:.3g} ± "
                f"{100 * truth['error']:.1g} % | {_ratios(fitted[:, 0].tolist())} | "
                f"{_answers(answers)} |"
            )
    lines.append("")
    lines.append(
        "The reference lies in the 95 % interval of the fitted curves in {} of {} cases, and in that of `logical_error_rate` in {} of {}.".format(
            *(number for found in inside.values() for number in (sum(found), len(found)))
        )
    )
    return "\n".join(lines)


def figure(folder: Path, name: str, to: Path) -> None:
    """Left: P(failure | n faults), measured and fitted.

    Right: what the fits mean for the logical error rate.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grey, grid = "#191919", "#666666", "#e4e4e4"
    color = "#257de0"
    result = load(folder, name)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9,
            "text.color": ink,
            "axes.labelcolor": grey,
            "xtick.color": grey,
            "ytick.color": grey,
            "axes.edgecolor": grid,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200, layout="constrained")
    for axis in (left, right):
        axis.set_yscale("log")
        axis.grid(color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(which="both", length=0)
        axis.spines[["top", "right"]].set_visible(False)

    n, f, low, high = np.array([s for s in result["strata"] if s[1] > 0]).T
    lowest, highest = (
        int(np.median([edge(run["strata"]) for run in result["runs"]])) for edge in (min, max)
    )
    left.axvspan(lowest - 0.5, highest + 0.5, color="#f3f3f3", zorder=0)
    left.text(
        (lowest + highest) / 2,
        1e-5,
        "the curve was fitted\nto failures counted here",
        ha="center",
        va="center",
        color=grey,
    )
    for unseen in n[n < min(run["onset"] for run in result["runs"])]:
        left.annotate(
            "no fit has seen these",
            (unseen + 0.4, f[n == unseen][0]),
            (unseen + 2.3, f[n == unseen][0] / 12),
            ha="left",
            va="center",
            color=grey,
            arrowprops={
                "arrowstyle": "-",
                "color": grey,
                "linewidth": 0.8,
                "shrinkA": 1,
                "shrinkB": 0,
            },
        )
    scales = np.geomspace(0.01, 1, 25)
    weights = np.array([poisson_weights(s * result["rate"], 10_000) for s in scales])
    known = np.zeros(10_001)
    known[n.astype(int)] = f
    truth = weights @ known
    for run in result["runs"]:
        curve = np.array(run["curve"])
        shown = np.flatnonzero(curve)
        left.plot(shown, curve[shown], color=color, linewidth=1.3, solid_capstyle="round")
        right.plot(
            1e-3 * scales,
            weights[:, : len(curve)] @ curve / truth,
            color=color,
            linewidth=1.3,
            solid_capstyle="round",
        )
    left.errorbar(
        n,
        f,
        [f - low, high - f],
        fmt="o",
        color=ink,
        markersize=4,
        elinewidth=1,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=3,
    )
    left.set(
        xlim=(0, min(highest * 1.5, *(len(run["curve"]) for run in result["runs"]))),
        ylim=(1e-9, 1),
        xlabel="number of faults n",
        title="Probability that a shot with n faults fails",
    )
    right.axhline(1, color=grey, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    right.set_xscale("log")
    right.set(
        xlabel="physical error rate p", title="Logical error rate from the curve / measured one"
    )
    right.set_ylim(0.1, 10)
    right.text(1e-5, 1.15, "1 = right", ha="left", va="bottom", color=grey)
    fits = plt.Line2D(
        [], [], color=color, linewidth=2, label=f"S-curve, {len(result['runs'])} fits"
    )
    left.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                color=ink,
                marker="o",
                markersize=5,
                linestyle="none",
                label="measured, 95 % interval",
            ),
            fits,
        ],
        frameon=False,
        loc="lower right",
    )
    for axis in (left, right):
        axis.title.set(fontsize=10, color=ink)
    fig.savefig(to)
    print(f"{to} written")


def _ratios(x: list[float]) -> str:
    low, middle, high = (
        f"{v:.2f}" if v >= 0.095 else f"{v:.1g}" for v in (min(x), float(np.median(x)), max(x))
    )
    return f"{middle} ({low} to {high})"


def _answers(x: np.ndarray) -> str:
    """The same for rows with value, low and high.

    If a run says hardly more than what the rate is probably below, its value means nothing.
    """
    known = x[:, 2] < 100 * x[:, 1]
    if 2 * sum(known) > len(x):
        return _ratios(x[known, 0].tolist()) + (
            f', {sum(~known)} of {len(x)} only "probably below"' if not all(known) else ""
        )
    high = float(f"{np.median(x[~known, 2]):.2g}")
    return f"probably below {high:,g}" + (
        f" in {sum(~known)} of {len(x)} runs" if any(known) else ""
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=("reference", "fits", "table", "figure", "list"))
    parser.add_argument("case", nargs="*")
    parser.add_argument(
        "--seconds",
        type=float,
        help="for each method of a reference (default 60), or for the strata of one fit and for one answer (default 4)",
    )
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--folder", type=Path, default=Path("results"))
    a = parser.parse_args()
    if a.what == "list":
        print("\n".join(cases()))
    if a.what == "table":
        print(table(a.folder))
    if a.what == "figure":
        figure(a.folder, a.case[0], ROOT / "docs" / "scurve.png")
    if a.what in ("reference", "fits"):
        a.folder.mkdir(parents=True, exist_ok=True)
        for name in a.case:
            e = cases()[name]()
            result = (
                reference(e, a.seconds or 60)
                if a.what == "reference"
                else fits(e, a.seconds or 4, a.repeat)
            )
            (a.folder / f"{name}.{a.what}.json").write_text(json.dumps(result))
            print(f"{name}: {a.what} done", flush=True)


if __name__ == "__main__":
    main()
