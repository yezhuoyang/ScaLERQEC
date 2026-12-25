"""How far an extrapolated S-curve is from the truth: the table and the figure in docs/scurve.md.

usage: python benchmark/scurve_bias.py reference CASE [CASE ...] [--seconds 60] [--folder results]         (two minutes per case)
       python benchmark/scurve_bias.py fits CASE [CASE ...] [--seconds 4] [--repeat 5] [--folder results]    (a minute per case)
       python benchmark/scurve_bias.py table [--folder results]
       python benchmark/scurve_bias.py figure CASE [--folder results]                                (writes docs/scurve.png)
       python benchmark/scurve_bias.py list

Both curves are fitted to the same strata: those numbers of faults for which failures are frequent enough to be counted in
`seconds`, and the smallest ones if f(n) can be computed there. The logical error rates that follow from them at p = 1e-3, 1e-4
and 1e-5 are divided by a reference, which is measured down to the smallest number of faults that can fail, by two methods that
must agree. The third column is what `logical_error_rate` answers in the same time.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from scalerqec import SD6NoiseModel, SI1000NoiseModel, SurfaceCode, logical_error_rate
from scalerqec.auto import experiment
from scalerqec.rare import Experiment, ansatz, ladder, min_weight, splitting
from scalerqec.rare.cross_check import _distance
from scalerqec.rare.estimate import poisson_top, poisson_weights

ROOT = Path(__file__).parent.parent
SCALES = (1.0, 0.1, 0.01)  # of the noise with p = 1e-3
BUNDLED = ["surface/surface5", "surface/surface7", "surface/surface9", "square/square5", "square/square7", "hexagon/hexagon5", "hexagon/hexagon7",
           "toric/toric5", "toric/toric7", "repetition/repetition5", "repetition/repetition9", "color/color5"]  # fmt: skip


def cases() -> dict[str, Callable[[], Experiment]]:
    """Bundled circuits with the uniform noise of the ScaLER paper, and surface codes with the noise models SD6 and SI1000.
    Codes of distance 3 are left out: every number of faults that matters can be measured directly there."""
    found = {name.split("/")[1]: lambda name=name: experiment(ROOT / "stimprograms" / name, p=1e-3) for name in BUNDLED}
    for distance in (5, 7):
        found[f"SD6-{distance}"] = lambda d=distance: experiment(SurfaceCode(d), noise=SD6NoiseModel(1e-3))
        found[f"SI1000-{distance}"] = lambda d=distance: experiment(SurfaceCode(d), noise=SI1000NoiseModel(1e-3))
    return found


def published_form(n: np.ndarray, shots: np.ndarray, failures: np.ndarray, t: int) -> Callable[[np.ndarray], np.ndarray]:
    """The S-curve of the ScaLER paper, P(n) = 0.5 / (1 + exp(a n + b + c / sqrt(n - t))) with a < 0 < c and P(n) = 0 up to t.

    a, b and c maximize the likelihood of the counts, so what is wrong with the result is due to the form and to the
    noise of the counts, not to the way of fitting.
    """

    def design(n: np.ndarray) -> np.ndarray:
        return np.stack([n, np.ones(len(n)), 1 / np.sqrt(n - t)], axis=1)

    n, shots, failures = (np.asarray(x, float)[np.asarray(n) > t] for x in (n, shots, failures))
    columns = design(n)
    size = np.abs(columns).max(axis=0)

    def loss(q: np.ndarray) -> tuple[float, np.ndarray]:
        y = np.clip(columns / size @ q, -700, 700)
        log_p = np.log(0.5) - np.logaddexp(0, y)
        p = np.exp(log_p)
        slope = -(failures - (shots - failures) * p / (1 - p)) * -1 / (1 + np.exp(-y))
        return -(failures * log_p + (shots - failures) * np.log1p(-p)).sum(), (columns / size).T @ slope

    seen = np.clip((failures + 0.5) / (shots + 1), 1e-300, 0.49)
    weight = np.sqrt(np.maximum(failures, 1))
    q = np.linalg.lstsq(columns / size * weight[:, None], np.log(0.5 / seen - 1) * weight, rcond=None)[0]
    for _ in range(5):  # started again from where it stopped, it gets to the end
        q = minimize(loss, q, jac=True, method="L-BFGS-B", bounds=[(None, 0), (None, None), (0, None)], options={"maxiter": 5000, "ftol": 1e-15, "gtol": 1e-10}).x

    def curve(n: np.ndarray) -> np.ndarray:
        f = np.zeros(len(n))
        f[n > t] = 0.5 / (1 + np.exp(np.clip(design(n[n > t].astype(float)) / size @ q, -700, 700)))
        return f

    return curve


def misfit(f: np.ndarray, shots: np.ndarray, failures: np.ndarray, parameters: int) -> float:
    """Chi-square per degree of freedom: about 1 if the curve describes the counts as well as one can ask for."""
    good = (0 < f) & (f < 1)
    return float(((failures - shots * f)[good] ** 2 / (shots * f * (1 - f))[good]).sum() / max(1, good.sum() - parameters))


def reference(e: Experiment, seconds: float) -> dict[str, Any]:
    """The more precise one of two independent measurements, and at every scale its value, its error and how well both agree."""
    results = [ladder(e, seconds=seconds, rel_err=0.01, scales=SCALES, seed=1000)]
    try:
        results.append(min_weight(e, seconds=seconds, rel_err=0.003, scales=SCALES, seed=1001))
    except ValueError:  # some faults of this circuit are no edges of the matching graph
        results.append(splitting(e, seconds=seconds, rel_err=0.02, scales=SCALES, seed=1002))
    best = min(results, key=lambda r: max(r.at(s).rel_err for s in SCALES))
    rows = []
    for scale in SCALES:
        z = _distance(*(r.at(scale) for r in results))
        rows.append({"ler": best.at(scale).ler, "error": best.at(scale).rel_err, "methods": [r.method for r in results], "best": best.method, "z": z})
    strata = [[s.n, s.f, s.low, s.high] for s in best.strata if s.high < 1]
    return {"decoder": e.decoder.name, "rate": e.total_rate, "reference": rows, "strata": strata}


def fits(e: Experiment, seconds: float, repeat: int) -> dict[str, Any]:
    """Both curves, from the same strata, and the answer of `logical_error_rate`, `repeat` times with fresh random numbers."""
    runs = []
    for seed in range(repeat):
        fitted = ansatz(e, seconds=seconds, scales=SCALES, seed=seed)
        # What was computed exactly is worth a billion shots.
        n, shots, failures = np.array([(s.n, s.shots, s.failures) if s.shots else (s.n, 1e9, 1e9 * s.f) for s in fitted.strata if s.f > 0]).T
        onset, curve = fitted.details["onset"], fitted.details["curve"]
        every = np.arange(poisson_top(e.total_rate, 1e-30) + 1)
        weights = np.array([poisson_weights(s * e.total_rate, len(every) - 1) for s in SCALES])
        old = published_form(n, shots, failures, onset - 1)
        answer = logical_error_rate(e, scales=SCALES, seconds=seconds, rel_err=None, seed=seed)
        runs.append(
            {
                "strata": [n.tolist(), shots.tolist(), failures.tolist()],
                "onset": onset,
                "old": (weights @ old(every)).tolist(),
                "new": [fitted.at(s).ler for s in SCALES],
                "misfit": {"old": misfit(old(n), shots, failures, 3), "new": misfit(curve.predict(n), shots, failures, 2)},
                "interval": [[fitted.at(s).low, fitted.at(s).high] for s in SCALES],
                "default": [[answer.at(s).ler, answer.at(s).low, answer.at(s).high] for s in SCALES],
                "method": answer.method,
                "consistent": all(check.passed for check in answer.checks),
                "curves": {"n": every[: 2 * int(n.max())].tolist(), "old": old(every)[: 2 * int(n.max())].tolist(), "new": curve.predict(every)[: 2 * int(n.max())].tolist()},
            }
        )
    return {"runs": runs}


def load(folder: Path, name: str) -> dict[str, Any]:
    return {key: value for part in ("reference", "fits") for key, value in json.loads((folder / f"{name}.{part}.json").read_text()).items()}


def table(folder: Path) -> str:
    """Markdown: for every case and p the reference, and the smallest, middle and largest ratio of the repeated runs."""
    lines = ["| circuit | p | logical error rate | published curve | onset curve | `logical_error_rate` |", "|---|---|---|---|---|---|"]
    inside: dict[str, list[bool]] = {"interval": [], "default": []}
    misfits: dict[str, list[float]] = {"old": [], "new": []}
    for name in cases():
        if not all((folder / f"{name}.{part}.json").exists() for part in ("reference", "fits")):
            print(f"{name}: not measured yet", file=sys.stderr)
            continue
        result = load(folder, name)
        for j, scale in enumerate(SCALES):
            truth = result["reference"][j]
            if abs(truth["z"]) > 4:
                raise SystemExit(f"{name}: the two reference methods disagree at scale {scale} (z = {truth['z']:.1f})")
            cells = [_ratios([run[key][j] / truth["ler"] for run in result["runs"]]) for key in ("old", "new")]
            cells.append(_answers(np.array([run["default"][j] for run in result["runs"]]) / truth["ler"]))
            lines.append(f"| {name if j == 0 else ''} | {1e-3 * scale:.0e} | {truth['ler']:.3g} ± {100 * truth['error']:.1g} % | " + " | ".join(cells) + " |")
            for run in result["runs"]:
                slack = 1 + 2 * truth["error"]
                inside["interval"].append(run["interval"][j][0] / slack <= truth["ler"] <= run["interval"][j][1] * slack)
                inside["default"].append(run["default"][j][1] / slack <= truth["ler"] <= run["default"][j][2] * slack)
        for key, found in misfits.items():
            found.append(float(np.median([run["misfit"][key] for run in result["runs"]])))
    lines.append("")
    lines.append("Chi-square per degree of freedom, median of the runs: {:.1f} to {:.1f} for the published curve, {:.1f} to {:.1f} for the onset curve.".format(
        *(edge(misfits[key]) for key in ("old", "new") for edge in (min, max))))  # fmt: skip
    lines.append("The reference lies in the 95 % interval of the fitted curves in {} of {} cases, and in that of `logical_error_rate` in {} of {}.".format(
        sum(inside["interval"]), len(inside["interval"]), sum(inside["default"]), len(inside["default"])))  # fmt: skip
    return "\n".join(lines)


def figure(folder: Path, name: str, to: Path) -> None:
    """Left: P(failure | n faults), measured and fitted. Right: what the fits mean for the logical error rate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, grey, grid = "#191919", "#666666", "#e4e4e4"
    colors = {"new": "#257de0", "old": "#f47230"}
    names = {"new": "onset curve, 5 fits", "old": "published curve, 5 fits"}
    result = load(folder, name)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": ink, "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey, "axes.edgecolor": grid})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200, layout="constrained")
    for axis in (left, right):
        axis.set_yscale("log")
        axis.grid(color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(which="both", length=0)
        axis.spines[["top", "right"]].set_visible(False)

    n, f, low, high = np.array([s for s in result["strata"] if s[1] > 0]).T
    lowest, highest = (int(np.median([edge(run["strata"][0]) for run in result["runs"]])) for edge in (min, max))
    left.axvspan(lowest - 0.5, highest + 0.5, color="#f3f3f3", zorder=0)
    left.text((lowest + highest) / 2, 1e-5, "both curves were fitted\nto failures counted here", ha="center", va="center", color=grey)
    for unseen in n[n < min(run["onset"] for run in result["runs"])]:
        left.annotate("no fit has seen these", (unseen + 0.4, f[n == unseen][0]), (unseen + 2.3, f[n == unseen][0] / 12), ha="left", va="center", color=grey,
                      arrowprops={"arrowstyle": "-", "color": grey, "linewidth": 0.8, "shrinkA": 1, "shrinkB": 0})  # fmt: skip
    scales = np.geomspace(0.01, 1, 25)
    every = np.arange(len(result["runs"][0]["curves"]["n"]))
    weights = np.array([poisson_weights(s * result["rate"], 10_000) for s in scales])
    known = np.zeros(10_001)
    known[n.astype(int)] = f
    truth = weights @ known
    for run in result["runs"]:
        for key, color in colors.items():
            curve = np.array(run["curves"][key])
            shown = curve > 0
            left.plot(np.array(run["curves"]["n"])[shown], curve[shown], color=color, linewidth=1.3, solid_capstyle="round")
            right.plot(1e-3 * scales, weights[:, : len(curve)] @ curve / truth, color=color, linewidth=1.3, solid_capstyle="round")
    left.errorbar(n, f, [f - low, high - f], fmt="o", color=ink, markersize=4, elinewidth=1, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    left.set(xlim=(0, min(highest * 1.5, len(every))), ylim=(1e-9, 1), xlabel="number of faults n", title="Probability that a shot with n faults fails")
    right.axhline(1, color=grey, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    right.set_xscale("log")
    right.set(xlabel="physical error rate p", title="Logical error rate from the curve / measured one")
    right.set_ylim(top=10)
    right.text(1e-5, 1.4, "1 = right", ha="left", va="bottom", color=grey)
    handles = [plt.Line2D([], [], color=color, linewidth=2, label=names[key]) for key, color in colors.items()]
    left.legend(handles=[plt.Line2D([], [], color=ink, marker="o", markersize=5, linestyle="none", label="measured, 95 % interval"), *handles], frameon=False, loc="lower right")
    right.legend(handles=handles, frameon=False, loc="lower right")
    for axis in (left, right):
        axis.title.set(fontsize=10, color=ink)
    fig.savefig(to)
    print(f"{to} written")


def _ratios(x: list[float]) -> str:
    low, middle, high = (f"{v:.2f}" if v >= 0.095 else f"{v:.1g}" for v in (min(x), float(np.median(x)), max(x)))
    return f"{middle} ({low} to {high})"


def _answers(x: np.ndarray) -> str:
    """The same for rows with value, low and high. If a run says hardly more than an upper limit, its value means nothing."""
    known = x[:, 2] < 100 * x[:, 1]
    if 2 * sum(known) > len(x):
        return _ratios(x[known, 0].tolist()) + (f", {sum(~known)} of {len(x)} only upper limits" if not all(known) else "")
    limit = float(f"{np.median(x[~known, 2]):.2g}")
    return f"at most {limit:,g}" + (f" in {sum(~known)} of {len(x)} runs" if any(known) else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("reference", "fits", "table", "figure", "list"))
    parser.add_argument("case", nargs="*")
    parser.add_argument("--seconds", type=float, help="for each method of a reference (default 60), or for the strata of one fit and for one answer (default 4)")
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
            result = reference(e, a.seconds or 60) if a.what == "reference" else fits(e, a.seconds or 4, a.repeat)
            (a.folder / f"{name}.{a.what}.json").write_text(json.dumps(result))
            print(f"{name}: {a.what} done", flush=True)


if __name__ == "__main__":
    main()
