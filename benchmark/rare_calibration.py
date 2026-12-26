"""Do the error bars of scalerqec.rare mean what they say?

Every method runs many times, with different seeds, on circuits that are small enough for the exact
answer. For each pair the table shows
    mean/exact   the average estimate divided by the true logical error rate, with its standard error
    z            average and standard deviation of (estimate - exact) / (claimed standard error)
    covered      how often the 95 % interval contains the true value
    error        the claimed relative standard error (median)
and "ok" if the mean of z is within 3 standard errors of 0, its standard deviation is at most 1.25,
and at least 90 % of the intervals contain the truth. "ok, cautious" means that the claimed errors
are larger than the true ones: the standard deviation of z is below 0.8. Runs that ended with a
ValueError ("refused") do not count.

usage: python benchmark/rare_calibration.py METHODS [CIRCUITS] [--seeds 100] [--first 0] [--shots
       60000] METHODS and CIRCUITS are names separated by commas, or "all"
"""

from __future__ import annotations

import argparse
import sys
import time
from unittest.mock import patch

import numpy as np
import stim

from scalerqec.rare import (
    Estimate,
    Exact,
    Experiment,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)


class MostLikely:
    """The most likely set of errors for every syndrome, from a table: for codes that matching
    cannot decode.
    """

    def __init__(self, dem: stim.DetectorErrorModel):
        self.place = 1 << np.arange(dem.num_detectors)
        errors = [e for e in dem.flattened() if e.type == "error"]
        weight = [np.log((1 - e.args_copy()[0]) / e.args_copy()[0]) for e in errors]
        det = [
            sum(1 << t.val for t in e.targets_copy() if t.is_relative_detector_id()) for e in errors
        ]
        obs = [
            sum(1 << t.val for t in e.targets_copy() if t.is_logical_observable_id())
            for e in errors
        ]
        x = np.arange(1 << dem.num_detectors)
        cost, answer = np.where(x == 0, 0.0, np.inf), np.zeros(len(x), np.int64)
        changed = True
        while changed:
            changed = False
            for w, d, o in zip(weight, det, obs):
                better = cost[x ^ d] + w < cost - 1e-9
                if better.any():
                    cost, answer, changed = (
                        np.where(better, cost[x ^ d] + w, cost),
                        np.where(better, answer[x ^ d] ^ o, answer),
                        True,
                    )
        self.answer = (answer[:, None] >> np.arange(dem.num_observables)) & 1

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        return self.answer[det.astype(np.int64) @ self.place].astype(np.uint8)


def generated(task: str, distance: int, rounds: int, p: float) -> stim.Circuit:
    return stim.Circuit.generated(
        task,
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def toric(width: int, height: int, p: float) -> stim.Circuit:
    """Bit flips on a torus with perfect syndrome: short logical operators in one direction, long
    ones in the other.
    """
    n = width * height
    edge = lambda x, y, k: x % width + width * (y % height) + k * n  # k = 0 to the right, 1 upwards
    checks = [
        [edge(x, y, 0), edge(x - 1, y, 0), edge(x, y, 1), edge(x, y - 1, 1)]
        for y in range(height)
        for x in range(width)
    ]
    # A closed loop of flips around the torus crosses one of these two cuts an odd number of times.
    logicals = [[edge(0, y, 0) for y in range(height)], [edge(x, 0, 1) for x in range(width)]]
    every = " ".join(map(str, range(2 * n)))
    text = [f"R {every}", f"X_ERROR({p}) {every}", f"M {every}"]
    text += ["DETECTOR " + " ".join(f"rec[{q - 2 * n}]" for q in check) for check in checks]
    text += [
        f"OBSERVABLE_INCLUDE({i}) " + " ".join(f"rec[{q - 2 * n}]" for q in cut)
        for i, cut in enumerate(logicals)
    ]
    return stim.Circuit("\n".join(text))


def steane(p: float) -> stim.Circuit:
    """Bit flips on the Steane code, two rounds of syndrome with measurement errors: a fault may
    flip four detectors.
    """
    checks = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]]
    text = ["R 0 1 2 3 4 5 6"]
    for r in range(2):
        text += [f"X_ERROR({p}) 0 1 2 3 4 5 6"]
        text += [f"MPP({p}) " + " ".join("*".join(f"Z{q}" for q in check) for check in checks)]
        text += [f"DETECTOR rec[{i - 3}]" + (f" rec[{i - 6}]" if r else "") for i in range(3)]
    text += [f"X_ERROR({p}) 0 1 2 3 4 5 6", "M 0 1 2 3 4 5 6"]
    text += [
        f"DETECTOR rec[{i - 10}] " + " ".join(f"rec[{q - 7}]" for q in check)
        for i, check in enumerate(checks)
    ]
    return stim.Circuit(
        "\n".join([*text, "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{q - 7}]" for q in range(7))])
    )


def exclusive(p: float) -> stim.Circuit:
    """A repetition code whose two-qubit gates cause IX or XI, but never both: no independent faults
    can do that.
    """
    text = str(generated("repetition_code:memory", 5, 3, p).flattened())
    q = p / 2
    return stim.Circuit(
        text.replace(f"DEPOLARIZE2({p:g})", f"PAULI_CHANNEL_2({q},0,0,{q},0,0,0,0,0,0,0,0,0,0,0)")
    )


def random_detector(p: float) -> stim.Circuit:
    """A repetition code in which one measurement is a coin toss."""
    text = str(generated("repetition_code:memory", 5, 3, p).flattened()).split("\n")
    first = next(i for i, line in enumerate(text) if line.startswith("MR"))
    text.insert(first, "X_ERROR(0.5) 3")
    return stim.Circuit("\n".join(text))


def bursts(p: float) -> stim.Circuit:
    """A repetition code with three rare bursts: two of them are fatal only together, and the third
    one is a logical error.
    """
    text = str(generated("repetition_code:memory", 9, 1, p).flattened()).split("\n")
    first = next(i for i, line in enumerate(text) if line.startswith("TICK"))
    text[first:first] = [
        "E(1e-5) X0 X2 X4",
        "E(1e-5) X6 X8 X10",
        "E(1e-10) " + " ".join(f"X{q}" for q in range(0, 17, 2)),
    ]
    return stim.Circuit("\n".join(text))


CIRCUITS = {  # name: (circuit, decoder, post-selected detectors, second noise scale)
    "repetition 5": (generated("repetition_code:memory", 5, 2, 2e-2), None, (), 0.3),
    "surface 3": (generated("surface_code:rotated_memory_z", 3, 3, 1e-3), None, (), 0.1),
    "repetition 7": (generated("repetition_code:memory", 7, 2, 2e-3), None, (), 0.1),
    "repetition 9": (generated("repetition_code:memory", 9, 1, 1e-3), None, (), 0.3),
    "toric 3x5": (toric(3, 5, 1e-2), None, (), 0.1),
    "steane": (steane(1e-3), MostLikely, (), 0.1),
    "exclusive": (exclusive(5e-3), None, (), 0.1),
    "coin toss": (random_detector(3e-3), None, (), 0.1),
    "post-selected": (
        generated("surface_code:rotated_memory_z", 3, 3, 3e-3),
        None,
        (0, 1, 2, 3),
        0.1,
    ),
    "rare bursts": (bursts(1e-3), None, (), 0.1),
}


def chains(experiment: Experiment, **options):
    """min_weight without the strata that it can compute exactly: a test of the shots built around
    chains.
    """
    module, strata = sys.modules["scalerqec.rare.min_weight"], sys.modules["scalerqec.rare.strata"]
    enumerate_strata = strata.enumerate_strata
    with (
        patch.object(module, "SEARCH", 0),
        patch.object(strata, "enumerate_strata", lambda e, budget: enumerate_strata(e, 1)),
    ):
        return min_weight(experiment, **options)


METHODS = {
    "monte_carlo": lambda e, shots, scales, seed: monte_carlo(e, failures=100, seed=seed),
    "stratified": lambda e, shots, scales, seed: stratified(
        e, shots=shots, scales=scales, seed=seed
    ),
    "splitting": lambda e, shots, scales, seed: splitting(
        e, shots=3 * shots, scales=scales, seed=seed
    ),
    "importance": lambda e, shots, scales, seed: importance(
        e, shots=shots, scales=scales, seed=seed
    ),
    "min_weight": lambda e, shots, scales, seed: min_weight(
        e, shots=shots, scales=scales, seed=seed
    ),
    "chains": lambda e, shots, scales, seed: chains(e, shots=shots // 4, scales=scales, seed=seed),
    "ladder": lambda e, shots, scales, seed: ladder(e, shots=shots, scales=scales, seed=seed),
}


def at(run: Estimate, scale: float) -> list[Estimate]:
    """The result at this scale, if there is one: `monte_carlo` knows only scale 1, and `importance`
    may lose a scale.
    """
    try:
        return [run.at(scale)]
    except ValueError:
        return []


def calibrate(name: str, method: str, seeds: range, shots: int) -> None:
    circuit, decoder, postselect, second = CIRCUITS[name]
    experiment = Experiment(circuit, decoder, postselect=postselect)
    referee = Exact(experiment)
    if (
        method == "monte_carlo"
        and referee.ler() < 1e-5
        or (method, name)
        in (("chains", "steane"), ("chains", "coin toss"), ("min_weight", "coin toss"))
    ):
        # too rare, or refused: there are no chains without matching, and no smallest failing set
        # with a coin toss
        return
    start, runs, refusals = time.process_time(), [], []
    for seed in seeds:
        try:
            runs.append(METHODS[method](experiment, shots, (1.0, second), seed))
        except ValueError as error:
            refusals.append(str(error))
    seconds = (time.process_time() - start) / len(seeds)
    if refusals:
        print(
            f"{method:12s} {name:14s} refused {len(refusals)} of {len(seeds)} runs: {refusals[0]}",
            flush=True,
        )
    for scale in (1.0, second):
        results = [result for run in runs for result in at(run, scale)]
        if len(results) < 2:
            continue
        exact, n = referee.ler(scale), np.sqrt(len(results))
        value, error = np.array([r.ler for r in results]), np.array([r.std_err for r in results])
        z = (value - exact) / error
        covered = np.mean([r.low <= exact <= r.high for r in results])
        mean, spread = value.mean() / exact, value.std(ddof=1) / exact / n
        good = abs(z.mean()) < 3 * z.std(ddof=1) / n and z.std(ddof=1) < 1.25 and covered >= 0.9
        verdict = "NOT OK" if not good else "ok" if z.std(ddof=1) > 0.8 else "ok, cautious"
        print(
            f"{method:12s} {name:14s} {scale:4g} {exact:9.2e}  {mean:7.4f} +- {spread:6.4f}  "
            f"{z.mean():+5.2f} +- {z.std(ddof=1) / n:4.2f}  {z.std(ddof=1):4.2f}  "
            f"{covered:7.3f}  {100 * np.median(error / value):5.1f} %  {seconds:5.2f} s  {verdict}"
            + "".join(f"  ({w})" for w in {w for r in results for w in r.warnings}),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("methods")
    parser.add_argument("circuits", nargs="?", default="all")
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--shots", type=int, default=60_000)
    args = parser.parse_args()
    print(
        "method       circuit       scale     exact       mean/exact          mean z      sd z  "
        "covered   error    CPU/run"
    )
    for name in CIRCUITS if args.circuits == "all" else args.circuits.split(","):
        for method in METHODS if args.methods == "all" else args.methods.split(","):
            calibrate(name, method, range(args.first, args.first + args.seeds), args.shots)
