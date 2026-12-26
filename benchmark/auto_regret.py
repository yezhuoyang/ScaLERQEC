"""Is the automatic choice a good one?

Every method alone, and `logical_error_rate`, with the same time.

The error of a result is half the width of its 95 % interval on the logarithmic scale, divided by
1.96 (`auto._width`): this is the relative standard error, but it also counts what a method says it
may have missed. The last columns of the table are
    regret     error of the automatic answer / smallest error of a method that had all the time for itself
    deciding   share of the time that went into the pilots
Below it, z is the distance of an automatic answer from the mean of all methods alone, in standard
errors: most of these circuits are too large for an exact value, so the methods are each other's
referees. Every run goes to a file, one line of JSON for each, and is not repeated if it is there
already.

usage: python benchmark/auto_regret.py FILE [--seconds 10] [--problems surface,[[72] [--methods
       auto,ladder] [--seeds 3] [--first 0] (--problems chooses all problems whose name contains one
       of the words; "none": only the table)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from functools import partial

import auto_clock
import numpy as np
import stim
from scale import cell_experiment

from scalerqec import SD6NoiseModel, SI1000NoiseModel, auto
from scalerqec.rare.cross_check import METHODS

sys.path.append(str(pathlib.Path(__file__).parents[1]))
from examples.leakage_factory import factory

ALONE = ("monte_carlo", "stratified", "ladder", "min_weight", "splitting", "importance")


def memory(task: str, distance: int, noise, p: float, rounds: int = 0) -> stim.Circuit:
    """As many rounds as the distance, if `rounds` does not say otherwise.

    Without a noise model: the same p for gates, idle data, resets and measurements.
    """
    rounds = rounds or distance
    task = {
        "surface": "surface_code:rotated_memory_z",
        "repetition": "repetition_code:memory",
        "color": "color_code:memory_xyz",
    }[task]
    if noise is not None:
        return noise(p).apply(stim.Circuit.generated(task, distance=distance, rounds=rounds))
    return stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def with_burst(circuit: stim.Circuit, p: float) -> stim.Circuit:
    """One more fault, which flips the logical observable and nothing else: X on a whole column of
    data qubits after the resets.
    """
    distance = round(np.sqrt(circuit.num_qubits / 2))
    lines = str(circuit.flattened()).split("\n")
    data = [int(line.split()[-1]) for line in lines if line.startswith("QUBIT_COORDS(1, ")]
    first = next(i for i, line in enumerate(lines) if line.startswith("TICK"))
    lines.insert(first, f"E({p}) " + " ".join(f"X{q}" for q in data[:distance]))
    return stim.Circuit("\n".join(lines))


def quiet_start(circuit: stim.Circuit):
    """Only shots in which no detector of the first two rounds fires count."""
    return auto.experiment(
        circuit,
        postselect=[k for k, place in circuit.get_detector_coordinates().items() if place[-1] < 2],
    )


def one_after_the_other(first: stim.Circuit, second: stim.Circuit) -> stim.Circuit:
    """Two memories with an observable for each: a shot fails if either of them does."""
    return stim.Circuit(
        f"{first}\n{str(second).replace('OBSERVABLE_INCLUDE(0)', 'OBSERVABLE_INCLUDE(1)')}"
    )


UNIFORM, SD6, SI1000 = None, SD6NoiseModel, SI1000NoiseModel
PROBLEMS = {
    f"{task} {d}, {name}, {p:g}": lambda task=task, d=d, noise=noise, p=p: auto.experiment(
        memory(task, d, noise, p)
    )
    for task, d, noise, name, rates in [
        ("surface", 3, UNIFORM, "uniform", (1e-3,)),
        ("surface", 5, UNIFORM, "uniform", (1e-2, 3e-3, 1e-3, 1e-4)),
        ("surface", 5, SI1000, "SI1000", (1e-3,)),
        ("surface", 7, SD6, "SD6", (3e-3, 1e-3)),
        ("surface", 7, UNIFORM, "uniform", (1e-3, 1e-4)),
        ("surface", 9, SI1000, "SI1000", (3e-3, 1e-3)),
        ("surface", 9, UNIFORM, "uniform", (1e-2, 1e-3)),
        ("surface", 11, SD6, "SD6", (3e-3, 1e-3)),
        ("surface", 13, UNIFORM, "uniform", (3e-3, 1e-3)),
        ("repetition", 9, UNIFORM, "uniform", (1e-2, 1e-3)),
        ("color", 5, UNIFORM, "uniform", (3e-3, 1e-3)),
        ("surface", 17, UNIFORM, "uniform", (3e-3, 1e-3)),
        ("surface", 17, SD6, "SD6", (1e-3,)),
        ("surface", 17, SI1000, "SI1000", (1e-3,)),
    ]
    for p in rates
}
# long chains: a failure needs 20 or 26 faults, all of them in the right places
PROBLEMS |= {
    f"repetition {d} for 5 rounds, uniform, 0.01": lambda d=d: auto.experiment(
        memory("repetition", d, UNIFORM, 1e-2, rounds=5)
    )
    for d in (39, 51)
}
CELLS = ["toric 6, uniform, 0.003", "toric 8, SD6, 0.001"]
CELLS += [
    f"{code}, {noise}, {p:g}"
    for code, p in (("[[72,12,6]]", 3e-3), ("[[72,12,6]]", 1e-3), ("[[144,12,12]]", 3e-3))
    for noise in ("uniform", "SD6", "SI1000")
]
CELLS += [
    "surface 7, SD6, 0.002, correlated matching",
    "surface 7, erasure, 0.02",
    "surface 7, crosstalk, 0.001",
    "surface 7, leakage, 0.001",
]
# with the usual schedule of gates; benchmark/scale.py says what the noise is
PROBLEMS |= {name: partial(cell_experiment, name) for name in CELLS}
PROBLEMS |= {
    "surface 5, uniform, 0.001, burst 1e-06": lambda: auto.experiment(
        with_burst(memory("surface", 5, UNIFORM, 1e-3), 1e-6)
    ),
    "surface 5, uniform, 0.003, post-selected": lambda: quiet_start(
        memory("surface", 5, UNIFORM, 3e-3)
    ),
    "surface 7 and 5, uniform, 0.001": lambda: auto.experiment(
        one_after_the_other(
            memory("surface", 7, UNIFORM, 1e-3), memory("surface", 5, UNIFORM, 1e-3)
        )
    ),
    "factory of T states, 0.001": lambda: auto.experiment(
        factory(after_t="Z_ERROR(0.001) {q}"), postselect=range(14)
    ),
}


def run(name: str, method: str, seconds: float, seed: int) -> dict:
    e = PROBLEMS[name]()
    start = auto_clock.time.perf_counter()
    line = {"problem": name, "method": method, "limit": seconds, "seed": seed}
    try:
        if method == "auto":
            result = auto.logical_error_rate(e, seconds=seconds, rel_err=None, seed=seed)
            promised = {c.method: c.rel_err for c in result.plan}.get(result.method)
            line |= {
                "chosen": result.method,
                "pilots": result.details["seconds"]["pilots"],
                "promised": promised,
                "main": result.details["seconds"]["main run"],
                "z": [c.z for c in result.checks],
            }
        elif method == "monte_carlo":
            result = auto.monte_carlo(e, seconds=seconds, seed=seed)
        else:
            result = METHODS[method](e, seconds=seconds, seed=seed)
    except (ValueError, MemoryError) as error:
        return line | {"refused": str(error), "used": auto_clock.time.perf_counter() - start}
    error = auto._width(result.ler, result.low, result.high)
    return line | {
        "ler": result.ler,
        "low": result.low,
        "high": result.high,
        "error": error,
        "used": auto_clock.time.perf_counter() - start,
        "warnings": result.warnings,
    }


def table(lines: list[dict]) -> None:
    """In Markdown. If there are several seeds, the errors are medians."""
    percent = lambda x: "-" if x is None or not np.isfinite(x) else auto._percent(x)
    methods = [m for m in ALONE if any(x["method"] == m for x in lines)]
    print(
        "| problem | LER | " + " | ".join(methods) + " | automatic | chosen | regret | deciding |"
    )
    print("|---|---|" + "---|" * (len(methods) + 4))
    regrets = []
    for name in PROBLEMS:
        mine = [x for x in lines if x["problem"] == name]
        if not any("error" in x for x in mine):
            continue
        error = {
            m: float(
                np.median([x.get("error", np.inf) for x in mine if x["method"] == m] or [np.inf])
            )
            for m in (*methods, "auto")
        }
        automatic = [x for x in mine if x["method"] == "auto" and "error" in x]
        best = min((error[m] for m in methods), default=np.inf)
        regret = error["auto"] / best if np.isfinite(best) and best > 0 else np.nan
        regrets.append(regret)
        chosen = ", ".join(dict.fromkeys(x["chosen"] for x in automatic))
        ler = min((x for x in mine if "error" in x), key=lambda x: x["error"])["ler"]
        deciding = np.median([x["pilots"] / x["limit"] for x in automatic]) if automatic else np.nan
        print(
            f"| {name} | {ler:.2e} | "
            + " | ".join(percent(error[m]) for m in methods)
            + f" | {percent(error['auto'])} | {chosen} | {regret:.2f} | {percent(deciding)} |"
        )
    known = np.array([r for r in regrets if np.isfinite(r)])
    if len(known):
        print(
            f"\nregret: largest {known.max():.2f}, geometric mean "
            f"{np.exp(np.log(known[known > 0]).mean()):.2f}, over {len(known)} problems"
        )
    distances = []
    for name in PROBLEMS:
        mine = [
            x for x in lines if x["problem"] == name and 0 < (x.get("error") or np.inf) < np.inf
        ]
        alone = [x for x in mine if x["method"] != "auto" and x["error"] < 0.3]
        if alone:
            weights = np.array([x["error"] ** -2 for x in alone])
            mean, error = (
                weights @ np.log([x["ler"] for x in alone]) / weights.sum(),
                weights.sum() ** -0.5,
            )
            distances += [
                (np.log(x["ler"]) - mean) / np.hypot(x["error"], error)
                for x in mine
                if x["method"] == "auto"
            ]
    if len(distances) > 1:
        z = np.array(distances)
        print(
            f"z of {len(z)} automatic answers: mean {z.mean():+.2f} ± "
            f"{z.std(ddof=1) / np.sqrt(len(z)):.2f}, standard deviation {z.std(ddof=1):.2f}, "
            f"between -1.96 and 1.96 in {np.mean(abs(z) < 1.96):.0%}"
        )
    kept = np.array(
        [
            x["error"] / x["promised"]
            for x in lines
            if x.get("promised") and np.isfinite(x.get("error", np.inf))
        ]
    )
    if len(kept):
        print(
            "error of the main run / error that the pilots promised: median "
            f"{np.median(kept):.2f}, from {kept.min():.2f} to {kept.max():.2f}, between 1/1.3 and "
            f"1.3 in {np.mean(np.abs(np.log(kept)) < np.log(1.3)):.0%} of {len(kept)} runs"
        )
    late = [x for x in lines if x["used"] > x["limit"] + max(2, 0.1 * x["limit"])]
    print(
        "late by more than 10 % and 2 s:",
        ", ".join(
            f"{x['method']} on {x['problem']} ({x['used']:.0f} s of {x['limit']:g})" for x in late
        )
        or "none",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=pathlib.Path)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--problems", default="")
    parser.add_argument("--methods", default=",".join(("auto", *ALONE)))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--first", type=int, default=0, help="the first seed")
    args = parser.parse_args()
    read = lambda: (
        [json.loads(line) for line in args.file.read_text().splitlines()]
        if args.file.exists()
        else []
    )
    done = {(x["problem"], x["method"], x["limit"], x["seed"]) for x in read()}
    for name in PROBLEMS:
        for method in args.methods.split(","):
            for seed in range(args.first, args.first + args.seeds):
                if (
                    any(word in name for word in args.problems.split(","))
                    and (name, method, args.seconds, seed) not in done
                ):
                    line = run(name, method, args.seconds, seed)
                    with args.file.open("a") as file:
                        print(json.dumps(line), file=file)
    table([x for x in read() if x["limit"] == args.seconds])
