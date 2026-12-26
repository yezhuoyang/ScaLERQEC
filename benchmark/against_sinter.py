"""How fast is ScaLERQEC compared with Stim and sinter?

    python benchmark/against_sinter.py measure     # about 40 minutes with four processes
    python benchmark/against_sinter.py measure --native ./stim_native.so   # also Stim compiled for AVX2
    python benchmark/against_sinter.py draw        # docs/images/{speed,against_sinter}-{light,dark}.svg

Memory experiments of the rotated surface code with d rounds and all rates of Stim's generator equal
to 0.001. All programs get the same circuits, and sinter and ScaLERQEC use the same decoder,
PyMatching. Run it on an otherwise idle machine.

    draw      Shots per second on one core, without decoding: Stim against the sampler of ScaLERQEC,
              with the best batch size of each. See sampling_vs_stim.py.
    count     Shots per second that are drawn, decoded and counted: `sinter.collect` against
              `rare.monte_carlo`. The time to start the processes is not included. For sinter it is
              the time that its workers report, which leaves out all other work of sinter. Both run
              three times, in turns, and the fastest run of each counts.
    rates     Both count failures, so both logical error rates must agree within their errors.
    5 %       The time that `logical_error_rate` takes for a standard error of 5 %, and the time that
              Stim and sinter need for as many shots as this error takes. The second time is
              calculated from the measured speed, because nobody can wait for it.
"""

import argparse
import json
import math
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
    "light": dict(
        ink="#191919", quiet="#666666", grid="#e6e6e6", us="#257de0", them="#f47230", avx="#1baf7a"
    ),
    "dark": dict(
        ink="#efefef", quiet="#9c9c9c", grid="#3a3a3a", us="#338ced", them="#e76624", avx="#199e70"
    ),
}


def counted_by_sinter(circuit, workers, seconds, speeds={}):  # noqa: B006, it remembers them
    """Shots per second, failures and shots of sinter with PyMatching."""
    import sinter

    def run(shots):
        (result,) = sinter.collect(
            num_workers=workers,
            tasks=[sinter.Task(circuit=circuit)],
            decoders=["pymatching"],
            max_shots=max(shots, 1),
        )
        return result

    known = str(circuit), workers
    if known not in speeds:
        pilot = run(1000 * workers)
        while pilot.seconds < 0.2 * workers:
            pilot = run(pilot.shots * 5)
        speeds[known] = pilot.shots / pilot.seconds * workers
    result = run(int(speeds[known] * seconds))
    return result.shots / result.seconds * workers, result.errors, result.shots


def counted_by_us(circuit, workers, seconds):
    """The same for ScaLERQEC."""
    from scalerqec import rare

    experiment = rare.Experiment(circuit, decoder="pymatching", workers=workers)
    rare.monte_carlo(experiment, seconds=1, seed=1)  # starts the processes
    counted_by_us.seed += 1  # other shots in every run
    result = rare.monte_carlo(experiment, seconds=seconds, seed=counted_by_us.seed)
    return result.shots / result.seconds, result.details["failures"], result.shots


counted_by_us.seed = 1


def measure(distances, native, seconds, cpus):
    import sampling_vs_stim as sampling

    from scalerqec import logical_error_rate

    if cpus:
        sampling.bind(cpus)  # and all processes that this one starts
    kinds = {"us": sampling.Ours, "stim": sampling.PipStim}
    if native:
        sampling.NativeStim.library = str(Path(native).resolve())
        kinds["avx"] = sampling.NativeStim
    rows = []
    for d in distances:
        circuit = sampling.generated("surface_code:rotated_memory_x", d, 0.001)
        size = sampling.row_bytes(circuit)
        row = {"d": d}
        row["draw"] = {
            name: 1 / sampling.small_batches(kind(str(circuit)), size, seconds / 2)[0]
            for name, kind in kinds.items()
        }
        row["count"] = {}
        for workers in (1, WORKERS):
            runs = {"sinter": [], "us": []}
            for _ in range(3):  # in turns: other programs on this computer disturb both
                for name, count in (("sinter", counted_by_sinter), ("us", counted_by_us)):
                    runs[name].append(count(circuit, workers, seconds / 2))
            for name, found in runs.items():
                speeds, failures, shots = zip(*found)
                row["count"][f"{name} {workers}"] = [max(speeds), sum(failures), sum(shots)]
                row["count"][f"slowest {name} {workers}"] = min(speeds)
        answer = logical_error_rate(circuit, seconds=300, workers=WORKERS, seed=1)
        shots = (1 - answer.ler) / answer.ler / (answer.rel_err or 0.05) ** 2
        row |= {
            "ler": answer.ler,
            "low": answer.low,
            "high": answer.high,
            "rel_err": answer.rel_err,
            "method": answer.method,
            "seconds": answer.seconds,
            "counting": shots / row["count"][f"sinter {WORKERS}"][0],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        NUMBERS.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def rates(rows):
    """The two counted rates of all rows with failures, and how far they are apart in standard errors."""
    for row in rows:
        a, b = (
            [sum(row["count"][f"{who} {w}"][i] for w in (1, WORKERS)) for i in (1, 2)]
            for who in ("sinter", "us")
        )
        if min(a[0], b[0]) >= 10:
            pa, pb = a[0] / a[1], b[0] / b[1]
            yield row["d"], pa, pb, (pb - pa) / math.sqrt(pa / a[1] + pb / b[1])


def _figure(width, height, columns, c):
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "svg.hashsalt": "scalerqec"})
    fig, axes = plt.subplots(
        1, columns, figsize=(width, height), layout="constrained", squeeze=False
    )
    for ax in axes[0]:
        ax.minorticks_off()
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(c["grid"])
        ax.tick_params(colors=c["quiet"], length=0)
        ax.xaxis.label.set_color(c["quiet"])
        ax.yaxis.label.set_color(c["quiet"])
    return fig, axes[0]


def _save(fig, name):
    folder = ROOT / "docs" / "images"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f"{name}.svg", transparent=True, metadata={"Date": None})


def _count(value):
    """1234567 -> '1.2 million'"""
    for size, name in ((1e9, " billion"), (1e6, " million"), (1e3, ",000")):
        if value >= size:
            return f"{value / size:.0f}{name}"
    return f"{value:.0f}"


def draw_speed(rows, mode):
    """Two charts: shots per second without and with decoding."""
    c = COLORS[mode]
    fig, axes = _figure(9, 4.1, 2, c)
    rows = [r for r in rows if r["d"] <= 25]
    x = [r["d"] for r in rows]
    one = [
        ("us", "ScaLERQEC", [r["draw"]["us"] for r in rows]),
        ("avx", "Stim, compiled for AVX2", [r["draw"].get("avx", math.nan) for r in rows]),
        ("them", "Stim from PyPI", [r["draw"]["stim"] for r in rows]),
    ]
    two = [
        ("us", "ScaLERQEC", [r["count"]["us 1"][0] for r in rows]),
        ("them", "Stim + sinter", [r["count"]["sinter 1"][0] for r in rows]),
    ]
    titles = "Drawing shots", "Drawing and decoding"
    for ax, lines, title in zip(axes, (one, two), titles):
        for color, label, y in lines:
            if not all(map(math.isnan, y)):
                ax.plot(x, y, color=c[color], lw=2, marker="o", ms=6, label=label, clip_on=False)
        top, bottom = lines[0][2], lines[-1][2]
        for i in (0, len(x) // 2, len(x) - 1):
            ax.annotate(
                f"× {top[i] / bottom[i]:.2g}",
                (x[i], top[i]),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=c["ink"],
                fontweight="bold",
            )
        ax.set(yscale="log", xlabel="distance of the surface code")
        ax.set_xticks(x)
        ax.set_title(title, loc="left", color=c["ink"], fontsize=12, fontweight="bold", pad=14)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high * 2)
        ticks = [
            10.0**k for k in range(math.ceil(math.log10(low)), math.ceil(math.log10(high * 2)))
        ]
        ax.set_yticks(ticks, [_count(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="y", color=c["grid"], lw=1)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, labelcolor=c["ink"], loc="upper right", fontsize=10)
    axes[0].set_ylabel("shots per second on one core")
    _save(fig, f"speed-{mode}")


def draw_time(rows, mode):
    """The time to a standard error of 5 % against the logical error rate."""
    c = COLORS[mode]
    fig, (ax,) = _figure(9, 4.3, 1, c)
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
    lines = (("counting", "them", "Stim + sinter"), ("seconds", "us", "ScaLERQEC"))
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
            xytext=(-10, 8) if key == "counting" else (-10, 22),
            textcoords="offset points",
            ha="right" if key == "counting" else "center",
            color=c["ink"],
            fontsize=12,
            fontweight="bold",
        )
    last = rows[-1]
    values = (
        ("counting", f"{last['counting'] / YEAR / 1e6:.0f} million years", (-14, 0)),
        (
            "seconds",
            f"{last['seconds'] / 60:.2g} minutes".replace("1 minutes", "1 minute"),
            (8, 16),
        ),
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
    _save(fig, f"against_sinter-{mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("measure", "draw"))
    parser.add_argument("--distances", type=int, nargs="+", default=[*range(3, 22, 2), 25, 31])
    parser.add_argument("--native", help="Stim compiled for this processor, see stim_native.cpp")
    parser.add_argument("--cpus", type=int, nargs="+", help="use only these processors")
    parser.add_argument("--seconds", type=float, default=8, help="time for one number")
    options = parser.parse_args()
    if options.what == "measure":
        measure(options.distances, options.native, options.seconds, options.cpus)
    found = json.loads(NUMBERS.read_text(encoding="utf-8"))
    for distance, sinter, ours, apart in rates(found):
        print(
            f"d = {distance}: sinter {sinter:.3g}, ScaLERQEC {ours:.3g}, {apart:+.1f} standard errors"
        )
    for name in COLORS:
        draw_speed(found, name)
        draw_time(found, name)
