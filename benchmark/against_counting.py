"""How long does a logical error rate take, compared with counting failures?

    python benchmark/against_counting.py measure     # about 15 minutes with four processes
    python benchmark/against_counting.py draw        # docs/images/against_counting-{light,dark}.svg

Memory experiments of the rotated surface code with d rounds and all rates of Stim's generator equal
to 0.001. `measure` asks `logical_error_rate` for a standard error of 5 % and takes its time. For
plain Monte Carlo it measures how many shots are drawn and decoded in a second, with as many
processes, and calculates the time to the same standard error.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
NUMBERS = Path(__file__).with_suffix(".json")
WORKERS = 4
YEAR = 365.25 * 24 * 3600
TIMES = {
    "1 second": 1,
    "1 minute": 60,
    "1 day": 86400,
    "1 year": YEAR,
    "1000 years": 1e3 * YEAR,
    "1 million years": 1e6 * YEAR,
    "1 billion years": 1e9 * YEAR,
}
COLORS = {
    "light": dict(ink="#191919", quiet="#666666", grid="#e6e6e6", us="#257de0", them="#f47230"),
    "dark": dict(ink="#efefef", quiet="#9c9c9c", grid="#3a3a3a", us="#338ced", them="#e76624"),
}


def measure(distances: list[int]) -> None:
    import stim

    from scalerqec import logical_error_rate, rare

    rows = []
    for d in distances:
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=d,
            rounds=d,
            after_clifford_depolarization=0.001,
            before_round_data_depolarization=0.001,
            before_measure_flip_probability=0.001,
            after_reset_flip_probability=0.001,
        )
        answer = logical_error_rate(circuit, seconds=300, workers=WORKERS, seed=1)
        counted = rare.monte_carlo(rare.Experiment(circuit, workers=WORKERS), seconds=8, seed=2)
        shots = (1 - answer.ler) / answer.ler / (answer.rel_err or 0.05) ** 2
        rows.append(
            {
                "d": d,
                "ler": answer.ler,
                "low": answer.low,
                "high": answer.high,
                "rel_err": answer.rel_err,
                "method": answer.method,
                "seconds": answer.seconds,
                "counting": shots * counted.seconds / counted.shots,
            }
        )
        print(rows[-1], flush=True)
        NUMBERS.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def draw(mode: str) -> None:
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    rows, c = json.loads(NUMBERS.read_text(encoding="utf-8")), COLORS[mode]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.hashsalt": "scalerqec"})
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    x = [r["ler"] for r in rows]
    for name, seconds in TIMES.items():
        ax.axhline(seconds, color=c["grid"], lw=1, zorder=0)
        ax.annotate(
            name,
            (1, seconds),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=c["quiet"],
            fontsize=10,
        )
    lines = (("counting", "them", "counting failures"), ("seconds", "us", "ScaLERQEC"))
    for key, color, label in lines:
        y = [r[key] for r in rows]
        ax.plot(x, y, color=c[color], lw=2, marker="o", ms=6, label=label, clip_on=False)
    for r in rows:
        if r["d"] in (3, 7, 11, 17, 25, 31):
            ax.annotate(
                f"d = {r['d']}",
                (r["ler"], r["seconds"]),
                xytext=(0, 9 if r["d"] == 3 else -9),
                textcoords="offset points",
                ha="center",
                va="bottom" if r["d"] == 3 else "top",
                color=c["quiet"],
                fontsize=10,
            )
    middle = rows[len(rows) // 2]
    for key, _, label in lines:
        ax.annotate(
            label,
            (middle["ler"], middle[key]),
            xytext=(-10, 8) if key == "counting" else (0, 10),
            textcoords="offset points",
            ha="right" if key == "counting" else "center",
            color=c["ink"],
            fontsize=12,
            fontweight="bold",
        )
    last = rows[-1]
    values = (
        ("counting", f"{last['counting'] / YEAR / 1e6:.0f} million years", (-14, 0)),
        ("seconds", f"{last['seconds'] / 60:.1f} minutes", (8, 16)),
    )
    for key, text, offset in values:
        ax.annotate(
            text,
            (last["ler"], last[key]),
            xytext=offset,
            textcoords="offset points",
            ha="right",
            va="center",
            color=c["ink"],
        )
    ax.set(xscale="log", yscale="log", xlabel="logical error rate", ylabel="time to a 5 % error")
    ax.set_ylim(1e-3, 1e18)
    ax.invert_xaxis()
    ax.set_yticks([])
    ax.minorticks_off()
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.tick_params(colors=c["quiet"])
    ax.xaxis.label.set_color(c["quiet"])
    ax.yaxis.label.set_color(c["quiet"])
    folder = ROOT / "docs" / "images"
    folder.mkdir(exist_ok=True)
    path = folder / f"against_counting-{mode}.svg"
    fig.savefig(path, transparent=True, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("measure", "draw"))
    parser.add_argument("--distances", type=int, nargs="+", default=[*range(3, 22, 2), 25, 31])
    options = parser.parse_args()
    if options.what == "measure":
        measure(options.distances)
    else:
        for name in COLORS:
            draw(name)
