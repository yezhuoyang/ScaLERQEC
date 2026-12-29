"""The theorems of `scalerqec.certify.surface_memory` in one picture, and what each method of sampling finds.

    python verified/rates/picture.py sample 3 5 7 9 11   # one or two minutes for each distance
    python verified/rates/picture.py draw                # docs/images/surface_memory-{light,dark}.svg

The circuits, the noise and the weights of the decoder are those of the theorems: d rounds, SD6. No end comes from a sample: the
picture compares two independent ways to the same rate.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scalerqec.certify import surface_memory
from scalerqec.certify._curves import RECORDS
from scalerqec.summary import _legend, check_mark

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = Path(__file__).with_name("samples.json")
SCALES = (1.0, 0.3, 0.1, 0.03, 0.01)
COLORS = {
    "light": dict(ink="#191919", quiet="#666666", grid="#e6e6e6", back="white", band="#257de0"),
    "dark": dict(ink="#efefef", quiet="#9c9c9c", grid="#3a3a3a", back="#0d1117", band="#338ced"),
}


class Matching:
    """The matching problem of the theorem, solved by PyMatching: the weights 5, 6 and 4 on the graph of the Z checks."""

    def __init__(self, distance: int, rounds: int) -> None:
        import pymatching

        sys.path.insert(0, str(ROOT / "tests" / "test_certify"))
        from test_every_count import NEAR, graph

        _, weights, _ = graph(distance, rounds)
        self.reads = sorted(u for u in weights if u >= 0)
        self.matching = pymatching.Matching()
        for u in self.reads:
            for v, weight in weights[u].items():
                if v > u:
                    self.matching.add_edge(u, v, weight=weight, fault_ids=set())
                elif v < 0:
                    flips = {0} if v == NEAR else set()
                    self.matching.add_boundary_edge(u, weight=weight, fault_ids=flips)

    def decode_batch(self, detectors: np.ndarray) -> np.ndarray:
        seen = np.zeros((len(detectors), self.matching.num_detectors), np.uint8)
        seen[:, self.reads] = np.asarray(detectors)[:, self.reads]
        return self.matching.decode_batch(seen)


def sample(distance: int, seconds: float) -> list[dict]:
    """The rates that all methods find for this distance, with their 95 % intervals."""
    from scalerqec import SD6NoiseModel, codes, rare

    memory = codes.surface_code(distance).memory(distance, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(0.001).apply(memory)
    experiment = rare.Experiment(circuit, Matching(distance, distance))
    report = rare.cross_check(experiment, seconds=seconds, scales=SCALES)
    print(report, flush=True)
    found = []
    for method, estimate in report.estimates.items():
        for scale in SCALES:
            try:
                one = estimate.at(scale)
            except ValueError:  # this method says nothing so far from its own p
                continue
            if one.ler > 0:
                ends = [float(f"{x:.4g}") for x in (one.ler, one.low, one.high)]
                found.append(
                    dict(method=method, p=0.001 * scale, ler=ends[0], low=ends[1], high=ends[2])
                )
    return found


def outside() -> list[str]:
    """The samples whose 95 % interval does not meet the proved ends."""
    found = []
    for d, rows in json.loads(SAMPLES.read_text("utf-8")).items():
        for x in rows:
            low, high = surface_memory(int(d)).at(x["p"])
            if x["high"] < low or x["low"] > high:
                found.append(f"d = {d}, p = {x['p']:g}, {x['method']}: {x['ler']:g}")
    return found


def draw(mode: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = COLORS[mode]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.hashsalt": "scalerqec"})
    fig, ax = plt.subplots(figsize=(8.6, 5.6), layout="constrained")
    samples = json.loads(SAMPLES.read_text("utf-8"))
    distances = sorted(map(int, json.loads(RECORDS.read_text("utf-8"))["surface_memory"]))
    p = np.geomspace(1e-5, 1e-3, 121)
    for i, d in enumerate(distances):
        curve = surface_memory(d)
        low, high = np.array([[float(x) for x in curve.at(f"{q:.12f}")] for q in p]).T
        ax.fill_between(p, low, high, color=c["band"], alpha=0.35, lw=0)
        ax.plot(p, low, color=c["band"], lw=1)
        ax.plot(p, high, color=c["band"], lw=1)
        for j in (15, 45):
            check_mark(ax, [p[j]] * 2, [low[j], high[j]], 9.5)
        rare = [x for x in samples[str(d)] if x["method"] == "ladder"]
        look = dict(ls="", marker="o", ms=5.5, mfc=c["back"], mec=c["ink"], mew=1.2, zorder=5)
        ax.plot(
            [x["p"] for x in rare],
            [x["ler"] for x in rare],
            **look,
            label="_" if i else "samples of the ladder",
        )
        many = [
            x for x in samples[str(d)] if x["method"] == "monte_carlo" and x["high"] < 2 * x["low"]
        ]
        look = dict(ls="", marker="s", ms=6.5, mfc="#f47230", mec=c["back"], zorder=6)
        ax.plot(
            [x["p"] for x in many],
            [x["ler"] for x in many],
            **look,
            label="_" if i else "ordinary Monte Carlo",
        )
        ax.annotate(
            f"d = {d}", (p[0], float(np.sqrt(low[0] * high[0]))), (-10, 0),
            textcoords="offset points", ha="right", va="center", color=c["ink"],
        )  # fmt: skip
    ax.set(xscale="log", yscale="log", xlim=(5e-6, 1.25e-3), ylim=(1e-21, 1e-2))
    ax.set_xlabel("physical error rate p, noise SD6", color=c["quiet"])
    ax.set_ylabel("logical error rate, d rounds", color=c["quiet"])
    ax.set_yticks([10.0**k for k in range(-21, -1, 3)])
    ax.minorticks_off()
    ax.grid(color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=c["quiet"], length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    known = [h for h in ax.get_legend_handles_labels()[0] if h.get_label()[0] != "_"]
    ends = _legend(set(), ends=True)
    ends["handles"] += known
    ends["labels"] = ["proved by Lean, for every p up to 1/1000", *(h.get_label() for h in known)]
    ax.legend(**ends, loc="lower right", frameon=False, labelcolor=c["ink"])
    folder = ROOT / "docs" / "images"
    fig.savefig(folder / f"surface_memory-{mode}.svg", transparent=True, metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("what", choices=["sample", "draw"])
    parser.add_argument("distances", type=int, nargs="*")
    parser.add_argument("--seconds", type=float, default=60)
    asked = parser.parse_args()
    if asked.what == "sample":
        known = json.loads(SAMPLES.read_text("utf-8")) if SAMPLES.exists() else {}
        for d in asked.distances:
            known[str(d)] = sample(d, asked.seconds)
            text = json.dumps(dict(sorted(known.items(), key=lambda x: int(x[0]))), indent=1)
            SAMPLES.write_text(text + "\n", encoding="utf-8", newline="\n")
        return
    if far := outside():
        raise SystemExit("not between the proved ends: " + "; ".join(far))
    for mode in COLORS:
        draw(mode)


if __name__ == "__main__":
    main()
