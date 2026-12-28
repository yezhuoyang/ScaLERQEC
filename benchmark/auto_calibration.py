"""Is `logical_error_rate` right?

Random problems with exact answers: circuits, codes, noise, decoders, budgets.

Every problem is small enough for the exact method, which is the referee here. So it is switched off
in the front door: the methods with statistical errors must do the work. Every result goes to a
file, one line of JSON for each problem, and the summary says
    covered      how often the 95 % interval contains the exact value
    z            mean and standard deviation of (estimate - exact) / (standard error that belongs to the exact value)
    alarms       how often a check said NOT consistent, although nothing is wrong with these problems
    time         how far the answers were over their time limits
for all problems together and for each method that was chosen.

usage: python benchmark/auto_calibration.py FILE [--problems 200] [--first 0]     (problems that are in the file are not solved again)
       python benchmark/auto_calibration.py FILE --uneven                         (every place in the circuit has a rate of its own)
       python benchmark/auto_calibration.py FILE --problems 0                     (only the summary)
"""

from __future__ import annotations

import argparse
import json
import pathlib

import auto_clock
import numpy as np
import stim
from rare_calibration import (
    MostLikely,
    bursts,
    exclusive,
    generated,
    random_detector,
    steane,
    toric,
)

from scalerqec import NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel, auto
from scalerqec.rare import Exact

SMALLEST = 1e-13  # problems with less are drawn again


class Lookup:
    """An arbitrary answer to every syndrome."""

    def __init__(self, dem: stim.DetectorErrorModel):
        size = (1 << dem.num_detectors, dem.num_observables)
        self.answer = np.random.default_rng(dem.num_errors).integers(0, 2, size).astype(np.uint8)

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        return self.answer[det.astype(np.int64) @ (1 << np.arange(det.shape[1]))]


def code(rng: np.random.Generator, noisy: float) -> stim.Circuit:
    """A memory experiment with at most 16 detectors that matter."""
    if rng.random() < 0.5:
        d = int(rng.choice([3, 5, 7, 9]))
        return generated("repetition_code:memory", d, int(rng.integers(1, 16 // (d - 1))), noisy)
    return generated(
        "surface_code:rotated_memory_" + str(rng.choice(["x", "z"])),
        3,
        int(rng.integers(1, 4)),
        noisy,
    )


def majority(rng: np.random.Generator, p: float) -> stim.Circuit:
    """Bit flips on n qubits, whose parities are measured without error: the exact answer is a sum
    of binomials.
    """
    n = int(rng.choice([3, 5, 9, 13, 17]))
    text = [f"X_ERROR({p}) " + " ".join(map(str, range(n))), "M " + " ".join(map(str, range(n)))]
    return stim.Circuit(
        "\n".join(
            text
            + [f"DETECTOR rec[{-i}] rec[{-i - 1}]" for i in range(1, n)]
            + ["OBSERVABLE_INCLUDE(0) rec[-1]"]
        )
    )


def erasures(rng: np.random.Generator, p: float) -> stim.Circuit:
    """A repetition code.

    In every round each data qubit is lost with probability p, and a detector of its own says so.
    All other noise is ten times weaker.
    """
    d, rounds = [(3, 1), (3, 2), (3, 3), (5, 1)][rng.integers(4)]
    data, ancillas = (" ".join(map(str, qubits)) for qubits in (range(d), range(d, 2 * d - 1)))
    text = [f"R {data} {ancillas}"]
    for r in range(rounds):
        text += [
            f"HERALDED_ERASE({p}) {data}",
            *(f"DETECTOR rec[{i - d}]" for i in range(d)),
            *(f"CX {i + k} {d + i}" for k in range(2) for i in range(d - 1)),
        ]
        text += [f"DEPOLARIZE1({p / 10}) {data} {ancillas}", f"MR({p / 10}) {ancillas}"]
        text += [
            f"DETECTOR rec[{i - d + 1}]" + f" rec[{i - 3 * d + 2}]" * (r > 0) for i in range(d - 1)
        ]
    text += [
        f"M {data}",
        *(f"DETECTOR rec[{i - d}] rec[{i - d + 1}] rec[{i - 2 * d + 1}]" for i in range(d - 1)),
        "OBSERVABLE_INCLUDE(0) rec[-1]",
    ]
    return stim.Circuit("\n".join(text))


def error_model(rng: np.random.Generator, p: float, largest: int) -> stim.DetectorErrorModel:
    """Random errors of very different probabilities, which flip up to `largest` detectors."""
    detectors, observables = int(rng.integers(2, 12)), int(rng.integers(1, 4))
    dem = stim.DetectorErrorModel()
    for _i in range(int(rng.integers(detectors, 4 * detectors))):
        flipped = rng.choice(
            detectors, int(rng.integers(1, min(largest, detectors) + 1)), replace=False
        )
        targets = [stim.target_relative_detector_id(int(d)) for d in flipped] + [
            stim.target_logical_observable_id(k) for k in range(observables) if rng.random() < 0.2
        ]
        dem.append("error", min(1.0, float(p * rng.lognormal(0, 1.5))), targets)
    dem.append("detector", [], [stim.target_relative_detector_id(detectors - 1)])
    dem.append("logical_observable", [], [stim.target_logical_observable_id(observables - 1)])
    return dem


def draw(rng: np.random.Generator) -> tuple[str, object, dict]:
    """A problem: its name, the source and the options for `experiment`."""
    p, kind = float(10 ** rng.uniform(-4, -0.7)), int(rng.integers(13))
    if kind <= 1:
        return "code", code(rng, p), {}
    if kind == 2:
        model = [NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel][rng.integers(4)]
        return model.__name__, code(rng, 0.0), {"noise": model(min(p, 0.1))}
    if kind == 3:
        return "majority vote", majority(rng, p), {}
    if kind == 4:
        return "torus", toric(3, int(rng.integers(3, 6)), p), {}
    if kind == 5:
        return "Steane code", steane(p), {"decoder": MostLikely if rng.random() < 0.5 else "bposd"}
    if kind == 6:
        return "exclusive errors", exclusive(min(p, 0.1)), {}
    if kind == 7:
        return "random measurement", random_detector(p), {}
    if kind == 8:
        return "rare bursts", bursts(p), {}
    if kind == 9:
        return "error model, matching", error_model(rng, p, 2), {}
    if kind == 10:
        return (
            "error model, any decoder",
            error_model(rng, p, 4),
            {"decoder": [MostLikely, "bposd", Lookup][rng.integers(3)]},
        )
    if kind == 11:
        return "erasures", erasures(rng, p), {}
    circuit = code(rng, p)
    return (
        "post-selection",
        circuit,
        {
            "postselect": rng.choice(
                circuit.num_detectors, int(rng.integers(1, 5)), replace=False
            ).tolist()
        },
    )


def uneven(circuit: stim.Circuit, rng: np.random.Generator) -> stim.Circuit:
    """Every kind of noise is up to 30 times weaker or 10 times stronger than the others, and every
    place has a rate of its own.
    """
    out, factors, before = stim.Circuit(), {}, ""
    for op in circuit.flattened():
        if op.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            # after a reset, after a gate, before a measurement
            factor = factors.setdefault((op.name, before), 10 ** rng.uniform(-1.5, 1))
            for targets in op.target_groups():
                out.append(
                    op.name,
                    targets,
                    min(0.3, op.gate_args_copy()[0] * factor * rng.lognormal(0, 0.7)),
                )
        else:
            out.append(op)
            before = op.name
    return out


def solve(i: int, own_rates: bool = False) -> dict:
    rng = np.random.default_rng([i, 0xCA1, *[1] * own_rates])
    while True:
        name, source, options = draw(rng)
        if own_rates and isinstance(source, stim.Circuit):
            if "noise" in options:
                source = options.pop("noise").apply(source)
            source = uneven(source, rng)
        experiment = auto.experiment(source, **options)
        scales = (1.0,) if rng.random() < 0.7 else (1.0, 0.3)
        exact = [Exact(experiment).ler(s) for s in scales]
        if min(exact) > SMALLEST:
            break
    seconds, rel_err = float(rng.choice([0.5, 1, 2])), [None, 0.05, 0.2][rng.integers(3)]
    line = {
        "i": i,
        "name": name,
        "decoder": experiment.decoder.name,
        "seconds": seconds,
        "rel_err": rel_err,
        "scales": scales,
        "exact": exact,
    }
    start = auto_clock.time.perf_counter()
    try:
        answer = auto.logical_error_rate(
            experiment, seconds=seconds, rel_err=rel_err, scales=scales, seed=i
        )
    except Exception as error:
        return line | {"error": f"{type(error).__name__}: {error}"}
    results = [answer.at(s) for s in scales]
    return line | {
        "used": auto_clock.time.perf_counter() - start,
        "method": answer.method,
        "checks": len(answer.checks),
        "alarm": any(not c.passed for c in answer.checks),
        "ler": [r.ler for r in results],
        "low": [r.low for r in results],
        "high": [r.high for r in results],
        "std_err": [r.std_err for r in results],
        "warnings": answer.warnings,
    }


def z(exact: float, ler: float, low: float, high: float, error: float) -> float:
    """The distance in units of the standard error that the method would have had if it had found
    the exact value.
    """
    if abs(ler - exact) < 1e-6 * exact:  # some methods can be exact, too
        return 0.0
    # nothing was found where `exact` / one count were expected; `high` is 3.69 counts
    if ler == 0:
        return -np.sqrt(3.69 * exact / high)
    if ler == 1:  # all n shots of Monte Carlo failed; `low` is 0.025^(1 / n)
        return np.sqrt(np.log(0.025) / np.log(low) * (1 - exact) / exact)
    return (ler - exact) / (error * np.sqrt(exact / ler))


def summary(lines: list[dict]) -> None:
    """In Markdown."""
    errors, lines = [x for x in lines if "error" in x], [x for x in lines if "error" not in x]
    for x in errors:
        print(f"problem {x['i']} ({x['name']}): {x['error']}")
    exact = np.array([x["exact"][0] for x in lines])
    vague = sum(any("probably below `high`" in w for w in x["warnings"]) for x in lines)
    print(
        f"{len(lines)} answers ({vague} of them say only what the rate is probably below), {len(errors)} exceptions, "
        f"exact values from {exact.min():.1e} to {exact.max():.2g}"
    )
    over = np.array([x["used"] - x["seconds"] for x in lines])
    print(
        f"time over the limit: at most {over.max():.2f} s, and more than 0.2 s in "
        f"{np.mean(over > 0.2):.1%} of the runs"
    )
    print(
        "\n| chosen method | answers | interval contains the exact value | mean of z | standard "
        "deviation of z | false alarms |\n|---|---|---|---|---|---|"
    )
    for method in ["", *sorted({x["method"] for x in lines})]:
        some = [x for x in lines if method in ("", x["method"])]
        rows = [
            (e, *v)
            for x in some
            for e, *v in zip(x["exact"], x["ler"], x["low"], x["high"], x["std_err"])
        ]
        distance = np.array([z(*row) for row in rows])
        covered = np.mean(
            [low * (1 - 1e-8) <= e <= high * (1 + 1e-8) for e, ler, low, high, error in rows]
        )
        spread = distance.std(ddof=1) if len(rows) > 1 else np.nan
        print(
            f"| {method or 'all'} | {len(some)} | {covered:.1%} | {distance.mean():+.2f} ± "
            f"{spread / np.sqrt(len(rows)):.2f} | {spread:.2f} | {sum(x['alarm'] for x in some)} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=pathlib.Path)
    parser.add_argument("--problems", type=int, default=200)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--uneven", action="store_true")
    args = parser.parse_args()
    auto._Decision.free = lambda decision, wanted: None  # no exact answers
    read = lambda: (
        [json.loads(line) for line in args.file.read_text().splitlines()]
        if args.file.exists()
        else []
    )
    done = {line["i"] for line in read()}
    for number in range(args.first, args.first + args.problems):
        if number not in done:
            line = json.dumps(solve(number, args.uneven))
            with args.file.open("a") as file:
                print(line, file=file)
    summary(read())
