"""Large codes, qLDPC codes with their decoders, and all kinds of noise: does the front door give
the right answer, and in which time?

A cell of this matrix is "CODE, NOISE, P" or "CODE, NOISE, P, DECODER", for example "[[72,12,6]],
SI1000, 0.001, BP+LSD". A code with a slash, such as "ldpc/bbcode_72_12_6_rounds18", is a circuit in
the folder stimprograms. A cell has three runs:
    auto    `logical_error_rate`, which chooses the method itself
    check   `cross_check` of two methods that the front door did not use, with the same time for each of them, or a third of it if
            the front door did not need its time
    mc      Monte Carlo with the sampler of Stim, if it can expect ten failures; it stops after 2,500. All other methods draw their
            faults from a table that this package makes of the circuit. This one shares only the
            decoder with them
Every run goes to FILE, one line of JSON for each, and is not repeated if it is there already. With
one worker all times are CPU times, so other programs on the machine do not matter. The memory is
the peak of all processes together. What they share is counted once (only Windows can tell it
apart).

usage: python benchmark/scale.py FILE [--cells "surface 9,SI1000"] [--runs auto,check,mc] [--seconds 60] [--workers 1] [--seed 0]
       python benchmark/scale.py FILE --table       (the results in Markdown)
       python benchmark/scale.py --list             (all cells)
       (--cells takes all cells of the list that contain one of the words, separated by semicolons; "=" and a full name takes this one,
       which may also be a combination that is not in the list. --methods ladder,splitting names the methods of the check)
"""

from __future__ import annotations

import sys

if __name__ == "__main__" and "--workers" not in sys.argv:
    import auto_clock  # noqa: F401  (first: all times are CPU times)

import argparse
import itertools
import json
import os
import pathlib
import re
import time
import zlib
from collections.abc import Callable, Sequence

import numpy as np
import stim

from scalerqec import (
    EM3NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
    decoding,
)
from scalerqec.auto import experiment, logical_error_rate
from scalerqec.QEC import CheckMatrices, bicycle_code, hypergraph_product
from scalerqec.rare import Estimate, Experiment, cross_check, monte_carlo
from scalerqec.rare.cross_check import _distance, _width
from scalerqec.rare.estimate import binomial_interval

# Codes. "[[98,18,4]]" and "[[450,32,8]]" are products of two rings of checks x_i + x_{i+1} + x_{i+3
# or 4}: these classical codes have the parameters [7,3,4] and [15,4,8], so the distances 4 and 8 of
# the quantum codes are proven. "[[18,4,4]]" is a small bicycle code.
RINGS = {"[[98,18,4]]": (7, (0, 1, 3)), "[[450,32,8]]": (15, (0, 1, 4))}
SMALL = {"[[18,4,4]]": (3, 3, "1 + x + y", "1 + x^2 + y^2")}


def ring(size: int, terms: tuple[int, ...] = (0, 1)) -> np.ndarray:
    return sum(np.roll(np.eye(size, dtype=int), k, axis=1) for k in terms)


def matrices(name: str) -> CheckMatrices:
    kind, *size = name.split()
    if kind == "toric":
        return hypergraph_product(ring(int(size[0])), ring(int(size[0])))
    if name in RINGS:
        return hypergraph_product(ring(*RINGS[name]), ring(*RINGS[name]))
    return bicycle_code(*SMALL.get(name, (name,)))


def clean(name: str, *, pipelined: bool = False, rounds: int | None = None) -> stim.Circuit:
    """A memory experiment with as many rounds as the distance.

    The decoder sees the checks that detect the errors of this basis, or all checks if the name of
    the code ends with XZ.
    """
    if "/" in name:
        return stim.Circuit.from_file(pathlib.Path(__file__).parents[1] / "stimprograms" / name)
    name, both = name.removesuffix(" XZ"), name.endswith(" XZ")
    task = {"surface": "surface_code:rotated_memory_x", "color": "color_code:memory_xyz"}.get(
        name.split()[0]
    )
    if task:
        return stim.Circuit.generated(
            task, distance=int(name.split()[1]), rounds=rounds or int(name.split()[1])
        )
    if name.startswith("pairs"):
        return repetition_by_pairs(int(name.split()[1]))
    distance = (
        int(name.split()[1]) if name.startswith("toric") else int(name.strip("[]").split(",")[2])
    )
    return matrices(name).memory(
        rounds or distance, "X", detectors="XZ" if both else "X", common_readout=not pipelined
    )


def data_qubits(name: str, circuit: stim.Circuit) -> list[int]:
    """The qubits of the code `name` in its circuit.

    `css_memory` numbers them first, all others measure them last.
    """
    if "/" in name or name.split(maxsplit=1)[0] in ("surface", "color", "pairs"):
        return [
            t.value
            for t in next(
                op for op in reversed(circuit.flattened()) if op.name in ("M", "MX", "MY")
            ).targets_copy()
        ]
    return list(range(matrices(name.removesuffix(" XZ")).hx.shape[1]))


def repetition_by_pairs(distance: int) -> stim.Circuit:
    """A repetition code whose checks are single measurements of pairs of qubits, for hardware that
    measures parities.
    """
    even, odd = ([q for i in range(start, distance - 1, 2) for q in (i, i + 1)] for start in (0, 1))
    circuit = stim.Circuit(f"R {' '.join(map(str, range(distance)))}\nTICK")
    for r in range(distance):
        circuit.append("MZZ", even)
        circuit.append("TICK")
        circuit.append("MZZ", odd)
        circuit.append("TICK")
        order = [*range(0, distance - 1, 2), *range(1, distance - 1, 2)]
        for k in range(distance - 1):
            circuit.append(
                "DETECTOR",
                [
                    stim.target_rec(k - distance + 1 - j * (distance - 1))
                    for j in range(2 if r else 1)
                ],
                (order[k], r),
            )
    circuit.append("M", range(distance))
    for k, i in enumerate(order):
        circuit.append(
            "DETECTOR",
            [stim.target_rec(q) for q in (i - distance, i + 1 - distance, k + 1 - 2 * distance)],
            (i, distance),
        )
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
    return circuit


# Noise. `with_noise` walks over a clean circuit and writes lines of noise next to the operations;
# the rest of the models are its arguments. `qubits` are the data qubits. The circuit does not tell
# which these are: with one round, an ancilla is reset and measured once, too.


def with_noise(
    circuit: stim.Circuit,
    qubits: Sequence[int],
    *,
    data: str = "",
    gate: str = "",
    pair: Callable[[list[int]], list[str]] = lambda targets: [],
    measure: float = 0,
    reset: float = 0,
) -> str:
    """`data` comes on the data `qubits` once in every round, in the time step that resets the first
    ancilla (the others may follow later). `gate` comes after one-qubit gates, `pair` after
    two-qubit gates. `measure` and `reset` are the probabilities of flips before a measurement and
    after a reset.
    """
    operations, resets = list(circuit.flattened()), ("R", "RX", "RY", "MR", "MRX", "MRY")
    first = next(
        (
            t.value
            for op in operations
            if op.name in resets
            for t in op.targets_copy()
            if t.value not in qubits
        ),
        None,
    )
    lines, begins, rounds = [], False, 0
    # where[i] is the new number of measurement i: heralds of erasures come in between
    where, records = [], 0
    for op in operations:
        targets = [t.value for t in op.targets_copy()]
        words = " ".join(map(str, targets))
        flip = "Z_ERROR" if op.name.endswith("X") else "X_ERROR"
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            place = ", ".join(f"{a:g}" for a in op.gate_args_copy())
            lines.append(
                f"{op.name}({place}) " + " ".join(f"rec[{where[t] - records}]" for t in targets)
            )
            continue
        if op.name == "TICK" and begins and data:
            lines.append(f"{data} {' '.join(map(str, qubits))}")
            if data.startswith("HERALDED"):
                records += len(qubits)
                lines += [f"DETECTOR rec[{i}]" for i in range(-len(qubits), 0)]
            begins, rounds = False, rounds + 1
        if op.name[0] == "M" and measure:
            lines.append(f"{flip}({measure}) {words}")
        lines.append(str(op))
        where += range(records, records + op.num_measurements)
        records += op.num_measurements
        if op.name in resets:
            begins |= first in targets
            if reset:
                lines.append(f"{flip}({reset}) {words}")
        elif stim.gate_data(op.name).is_two_qubit_gate:
            lines += pair(targets)
        elif stim.gate_data(op.name).is_unitary and gate:
            lines.append(f"{gate} {words}")
    if data and not rounds:
        raise ValueError(
            "nothing tells where a round begins: no TICK follows the reset of a qubit that is not "
            "a data qubit"
        )
    return "\n".join(lines)


def uniform(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """The noise of Stim's generator with its four rates equal to p."""
    return with_noise(
        circuit,
        qubits,
        data=f"DEPOLARIZE1({p})",
        gate=f"DEPOLARIZE1({p})",
        pair=lambda targets: [f"DEPOLARIZE2({p}) {' '.join(map(str, targets))}"],
        measure=p,
        reset=p,
    )


def code_capacity(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Errors on the data qubits before the first round, and nowhere else."""
    before, channel, after = with_noise(circuit, qubits, data=f"DEPOLARIZE1({p})").partition(
        "DEPOLARIZE1"
    )
    return before + channel + re.sub(r"\nDEPOLARIZE1.*", "", after)


def biased(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Phase flips are 99 % of all errors of the qubits: Z after one qubit, ZI, IZ and ZZ after two."""
    one = f"PAULI_CHANNEL_1({p / 200}, {p / 200}, {0.99 * p})"
    two = [0.33 * p if i in (2, 11, 14) else 0.01 / 12 * p for i in range(15)]
    return with_noise(
        circuit,
        qubits,
        data=one,
        gate=one,
        pair=lambda targets: [
            f"PAULI_CHANNEL_2({', '.join(map(str, two))}) {' '.join(map(str, targets))}"
        ],
        measure=p,
        reset=p,
    )


def own_rates(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Every place has a rate of its own, p exp(0.8 g) with a normal number g: usually between p / 5
    and 5 p.
    """
    rng, lines = np.random.default_rng(5), []
    for line in uniform(circuit, p, qubits).split("\n"):
        name, _, targets = line.partition(") ")
        if name.split("(")[0] in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Z_ERROR"):
            targets, size = targets.split(), 2 if name.startswith("DEPOLARIZE2") else 1
            lines += [
                f"{name.split('(')[0]}({p * np.exp(0.8 * rng.normal())}) "
                f"{' '.join(targets[i : i + size])}"
                for i in range(0, len(targets), size)
            ]
        else:
            lines.append(line)
    return "\n".join(lines)


def crosstalk(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Uniform noise, and two gates that are neighbours in a layer have a common error with
    probability p / 5: XXXX or, half as often, ZZZZ.
    """

    def pair(targets: list[int]) -> list[str]:
        lines = [f"DEPOLARIZE2({p}) {' '.join(map(str, targets))}"]
        for i in range(0, len(targets) - 3, 4):
            x, z = (" ".join(f"{pauli}{q}" for q in targets[i : i + 4]) for pauli in "XZ")
            lines += [f"E({p / 7.5}) {x}", f"ELSE_CORRELATED_ERROR({p / 15}) {z}"]
        return lines

    return with_noise(
        circuit,
        qubits,
        data=f"DEPOLARIZE1({p})",
        gate=f"DEPOLARIZE1({p})",
        pair=pair,
        measure=p,
        reset=p,
    )


def erasure(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Data qubits are lost with probability p in every round.

    The loss is noticed: it has a detector of its own. All other noise is uniform with p / 10.
    """
    q = p / 10
    return with_noise(
        circuit,
        qubits,
        data=f"HERALDED_ERASE({p})",
        gate=f"DEPOLARIZE1({q})",
        pair=lambda targets: [f"DEPOLARIZE2({q}) {' '.join(map(str, targets))}"],
        measure=q,
        reset=q,
    )


def leakage(circuit: stim.Circuit, p: float, qubits: Sequence[int]) -> str:
    """Uniform noise, and both qubits of every two-qubit gate leak with probability p / 10.

    The partner of a leaked qubit becomes random. Data qubits stay leaked.
    """

    def pair(targets: list[int]) -> list[str]:
        both_ways = " ".join(f"{a} {b} {b} {a}" for a, b in zip(targets[::2], targets[1::2]))
        words = " ".join(map(str, targets))
        return [
            f"DEPOLARIZE2({p}) {words}",
            f"LEAKAGE_INTERACTION(0.25, 0.25, 0.25, 0) {both_ways}",
            f"LEAKAGE({p / 10}) {words}",
        ]

    return with_noise(
        circuit,
        qubits,
        data=f"DEPOLARIZE1({p})",
        gate=f"DEPOLARIZE1({p})",
        pair=pair,
        measure=p,
        reset=p,
    )


NOISE: dict[str, Callable[[stim.Circuit, float, Sequence[int]], str]] = {
    "uniform": uniform,
    "SD6": lambda circuit, p, _: str(SD6NoiseModel(p).apply(circuit)),
    "SI1000": lambda circuit, p, _: str(SI1000NoiseModel(p).apply(circuit)),
    "SID": lambda circuit, p, _: str(SIDNoiseModel(p).apply(circuit)),
    "EM3": lambda circuit, p, _: str(EM3NoiseModel(p).apply(circuit)),
    "phenomenological": lambda circuit, p, qubits: with_noise(
        circuit, qubits, data=f"DEPOLARIZE1({p})", measure=p
    ),
    "code capacity": code_capacity,
    "biased": biased,
    "own rates": own_rates,
    "crosstalk": crosstalk,
    "erasure": erasure,
    "leakage": leakage,
}


# Decoders


class Greedy:
    """A decoder in Python, not a good one: again and again it takes the error that explains most of
    what is left of the syndrome.
    """

    def __init__(self, model: stim.DetectorErrorModel):
        errors = {}
        for error in model.flattened():
            if error.type == "error":
                flipped: set[tuple[bool, int]] = set()
                for t in error.targets_copy():
                    if not t.is_separator():
                        flipped ^= {(t.is_logical_observable_id(), t.val)}
                key = tuple(sorted(d for logical, d in flipped if not logical))
                errors[key] = max(
                    errors.get(key, (0, ())),
                    (error.args_copy()[0], tuple(k for logical, k in flipped if logical)),
                )
        errors.pop((), None)
        self.symptoms, self.flips = (
            np.zeros((len(errors), model.num_detectors), np.float32),
            np.zeros((len(errors), model.num_observables), bool),
        )
        for i, (detectors, (_, observables)) in enumerate(errors.items()):
            self.symptoms[i, list(detectors)] = self.flips[i, list(observables)] = 1

    def decode_batch(self, shots: np.ndarray) -> np.ndarray:
        left, flips = shots.astype(np.float32), np.zeros((len(shots), self.flips.shape[1]), bool)
        size, active = self.symptoms.sum(axis=1), np.arange(len(shots))
        while len(active):
            # detectors that an error removes, minus those that it adds
            better = 2 * left[active] @ self.symptoms.T - size
            best = better.argmax(axis=1)
            helps = better[np.arange(len(active)), best] > 0
            active, best = active[helps], best[helps]
            left[active] = np.abs(left[active] - self.symptoms[best])
            flips[active] ^= self.flips[best]
        return flips


def from_ldpc(name: str, **options):
    """A decoder of the package ldpc through its interface for sinter: min-sum belief propagation
    with 30 iterations, and what follows it.
    """
    from ldpc import sinter_decoders

    return getattr(sinter_decoders, name)(max_iter=30, bp_method="ms", **options)


DECODERS = {
    "": lambda: None,  # PyMatching if it understands all errors, else BP+OSD
    "correlated matching": lambda: "correlated",
    "BP+OSD": lambda: "bposd",
    "stimbposd": lambda: decoding.bposd,
    "BP+OSD of ldpc": lambda: from_ldpc("SinterBpOsdDecoder", osd_method="osd_cs", osd_order=0),
    "BP+LSD": lambda: from_ldpc("SinterLsdDecoder"),
    "belief find": lambda: from_ldpc("SinterBeliefFindDecoder"),
    "greedy": lambda: Greedy,
}

# The matrix

GROUPS = {
    "Surface and toric codes": [
        f"surface {d}, {noise}, {p:g}"
        for d in (9, 13, 17)
        for noise in ("uniform", "SD6", "SI1000")
        for p in (3e-3, 1e-3)
    ]
    + [f"surface {d}, {noise}, 0.001" for d in (21, 25) for noise in ("uniform", "SI1000")]
    + [
        "surface 31, uniform, 0.001",
        "toric 8, uniform, 0.003",
        "toric 8, uniform, 0.001",
        "toric 8, SD6, 0.001",
    ],
    "Codes with BP+OSD": [
        *(f"color {d}, uniform, {p:g}" for d in (5, 7, 9, 11) for p in (3e-3, 1e-3)),
        "color 7, SI1000, 0.001",
        *(
            f"{code}, {noise}, 0.001"
            for code in ("[[72,12,6]]", "[[90,8,10]]", "[[108,8,10]]", "[[144,12,12]]")
            for noise in ("uniform", "SD6", "SI1000")
        ),
        *(f"[[144,12,12]], {noise}, 0.002" for noise in ("uniform", "SD6", "SI1000")),
        *(f"[[288,12,18]], uniform, {p:g}" for p in (5e-3, 4e-3, 3e-3)),
        *(f"{code}, uniform, {p:g}" for code in RINGS for p in (3e-3, 1e-3)),
        *(
            f"{code} XZ, {noise}, 0.001"
            for code in ("[[72,12,6]]", "[[144,12,12]]")
            for noise in ("SD6", "SI1000")
        ),
        "[[98,18,4]] XZ, uniform, 0.001",
    ],
    "Other kinds of noise": [
        f"{code}, {noise}, {p:g}"
        for noise, p in (
            ("phenomenological", 0.01),
            ("code capacity", 0.02),
            ("biased", 0.002),
            ("own rates", 0.001),
            ("crosstalk", 0.001),
            ("erasure", 0.02),
            ("leakage", 0.001),
        )
        for code in ("surface 7", "toric 6", "color 5", "[[72,12,6]]", "[[98,18,4]]")
    ]
    + ["pairs 7, EM3, 0.01", "pairs 7, EM3, 0.001"],
    "Other decoders": [
        *(f"surface 7, SD6, 0.002, {d}" for d in ("correlated matching", "BP+OSD", "greedy")),
        *(f"color 7, uniform, 0.002, {d}" for d in ("BP+LSD", "greedy")),
        *(
            f"[[72,12,6]], SD6, 0.002, {d}"
            for d in ("stimbposd", "BP+OSD of ldpc", "BP+LSD", "belief find", "greedy")
        ),
        "[[144,12,12]], SD6, 0.002, BP+LSD",
    ],
}
CELLS = [cell for group in GROUPS.values() for cell in group]


def cell_experiment(cell: str, workers: int = 1) -> Experiment:
    code, noise, p, *decoder = cell.rsplit(", ", 3 if cell.rsplit(", ", 1)[1] in DECODERS else 2)
    circuit = clean(code, pipelined=noise == "SD6", rounds=2 if noise == "code capacity" else None)
    return experiment(
        NOISE[noise](circuit, float(p), data_qubits(code, circuit)),
        decoder=DECODERS[decoder[0] if decoder else ""](),
        workers=workers,
    )


# Runs


def scales_of(cell: str) -> tuple[float, ...]:
    """The first group also asks for a tenth of the noise, from the same run.

    With BP+OSD this would cost much of the precision at p.
    """
    return (1.0, 0.1) if cell in GROUPS["Surface and toric codes"] else (1.0,)


def numbers(result: Estimate, scales: tuple[float, ...]) -> list[list[float]]:
    found = []
    for scale in scales:
        try:
            at = result.at(scale)
            found.append([scale, at.ler, at.low, at.high])
        except ValueError:  # Monte Carlo has one scale only
            pass
    return found


def in_the_language_of_stim(e: Experiment) -> bool:
    try:
        return bool(stim.Circuit(e.text).num_qubits)
    except (ValueError, AttributeError):  # leakage, or no circuit at all
        return False


def stim_shots(e: Experiment, shots: int, seed: int) -> int:
    """How many of these shots fail."""
    sampler = stim.Circuit(e.text).compile_detector_sampler(seed=seed)
    return int(
        e.decoder.failures(*sampler.sample(shots, separate_observables=True, bit_packed=True)).sum()
    )


def sampled_by_stim(e: Experiment, seconds: float, seed: int, ler: float) -> Estimate:
    """`ler` is about the rate that it should find: this is refused if it takes too long."""
    start, shots, failures = time.perf_counter(), 500, 0
    while True:  # how many shots take two seconds?
        t = time.perf_counter()
        stim_shots(e, shots, seed)
        if time.perf_counter() - t > 0.2 or shots > 1e6:
            break
        shots *= 4
    size = max(100, int(2 * shots / (time.perf_counter() - t)))
    expected = ler * size * seconds / 2 * e.workers
    if expected < 10:
        raise ValueError(f"Monte Carlo can expect {expected:.2g} failures in this time")
    jobs = ((size, seed + i) for i in itertools.count(1))
    for i, found in enumerate(e.map(stim_shots, jobs), 1):  # noqa: B007 (used below)
        failures += found
        if failures >= 2_500 or time.perf_counter() - start > seconds - 1:
            break
    low, high = binomial_interval(failures, i * size)
    return Estimate(
        failures / (i * size),
        low,
        high,
        "Stim",
        decodes=i * size,
        seconds=time.perf_counter() - start,
    )


def run(
    cell: str,
    kind: str,
    known: dict[str, dict],
    seconds: float,
    workers: int,
    seed: int,
    methods: list[str] | None = None,
) -> dict:
    """One run of a cell; `known` are the finished runs of the same cell, and `methods` those of the
    check.
    """
    start, auto = time.perf_counter(), known.get("auto", {})
    e = cell_experiment(cell, workers)
    scales = scales_of(cell)
    # another one for every cell, or their deviations would not be independent
    seed += zlib.crc32(cell.encode()) % 100_000
    line = {
        "cell": cell,
        "run": kind,
        "limit": seconds,
        "workers": workers,
        "seed": seed,
        "set-up": time.perf_counter() - start,
    }
    line |= {
        "detectors": e.decoder.num_detectors,
        "observables": e.decoder.num_observables,
        "faults": e.total_rate,
        "decoder": e.decoder.name,
    }
    with e:
        start = time.perf_counter()
        try:
            if kind == "auto":
                result = logical_error_rate(e, seconds=seconds, scales=scales, seed=seed)
                line |= {
                    "method": result.method,
                    "reason": result.reason,
                    "warnings": result.warnings,
                    "checks": [str(c) for c in result.checks],
                    "decodes": result.decodes,
                }
                line["results"] = {result.method: numbers(result, scales)}
            elif kind == "mc":
                if in_the_language_of_stim(e):
                    ler = max((r[0][1] for r in auto.get("results", {}).values()), default=1)
                    result = sampled_by_stim(e, seconds, 10_000 * (seed + 1), ler)
                else:
                    result = monte_carlo(e, seconds=seconds, failures=2_500, seed=seed + 1)
                line |= {
                    "results": {result.method: numbers(result, scales)},
                    "decodes": result.decodes,
                }
            else:
                methods = methods or [
                    m
                    for m in ("min_weight", "ladder", "splitting", "stratified")
                    if m != auto.get("method")
                    and (m != "min_weight" or e.decoder.name == "PyMatching")
                ]
                each = seconds / (3 if auto.get("seconds", seconds) < seconds / 3 else 1)
                line["limit"] = each * len(methods[:2])
                report = cross_check(
                    e, methods[:2], seconds=line["limit"], seed=seed + 2, scales=scales
                )
                # one method refused, which takes little time
                if (
                    methods[2:]
                    and len(report.estimates) < 2
                    and time.perf_counter() - start < 1.2 * each
                ):
                    instead = cross_check(
                        e, methods[2:3], seconds=each, seed=seed + 2, scales=scales
                    )
                    report.estimates |= instead.estimates
                    report.skipped |= instead.skipped
                else:  # the table compares all results of a cell
                    line |= {"verdict": report.verdict, "consistent": report.consistent}
                line |= {
                    "results": {m: numbers(r, scales) for m, r in report.estimates.items()},
                    "skipped": report.skipped,
                }
        except (ValueError, MemoryError) as error:
            line["refused"] = str(error)
        line["seconds"] = time.perf_counter() - start
        others = {
            process: own
            for process, _, own in (e.map(peak, [()] * 20 * workers) if workers > 1 else ())
        }
    return line | {"memory": peak(e)[1] + sum(others.values())}


def peak(_: Experiment) -> tuple[int, float, float]:
    """The number of this process, the most memory in MB that it has had so far, and the most that
    belonged to it alone.
    """
    # not ru_maxrss, which a new program inherits from the one that started it
    if sys.platform == "linux":
        status = pathlib.Path("/proc/self/status").read_text()
        most = int(status.split("VmHWM:")[1].split()[0]) * 1.024e-3
        return os.getpid(), most, most
    if sys.platform != "win32":
        import resource

        most = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1e6 if sys.platform == "darwin" else 1e3
        )
        return os.getpid(), most, most
    import ctypes

    # PROCESS_MEMORY_COUNTERS: its size, the peak of the working set, ..., that of the private
    # memory
    kernel, counters = ctypes.WinDLL("kernel32"), (ctypes.c_uint64 * 9)(72)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), counters, 72)
    return os.getpid(), counters[1] / 1e6, counters[8] / 1e6


# The table


def rows(lines: list[dict]) -> dict[str, dict[str, dict]]:
    cells: dict[str, dict[str, dict]] = {}
    for line in lines:  # a later run replaces an earlier one
        cells.setdefault(line["cell"], {})[line["run"]] = line
    return cells


def estimates(line: dict, scale: float) -> dict[str, Estimate]:
    return {
        name: Estimate(r[1], r[2], r[3], name, 0.0, scale=scale)
        for name, results in line.get("results", {}).items()
        for r in results
        if r[0] == scale
    }


def table(lines: list[dict]) -> None:
    """Every number of the front door, and how many standard errors the other results are below (+)
    or above (-) it. A comparison that would not notice a factor of two, because one of the results
    is too rough, is in brackets. It counts only if it finds a contradiction.
    """
    cells = rows(lines)
    lines = [line for runs in cells.values() for line in runs.values()]
    distances: list[tuple[float, str]] = []
    alone, rough = [], 0
    for title, members in [
        *GROUPS.items(),
        ("Others", [cell for cell in cells if cell not in CELLS]),
    ]:
        members = [cell for cell in members if "auto" in cells.get(cell, {})]
        if members:
            print(
                f"\n### {title}\n\n| circuit, noise, p | LER | 95 % interval | method | time | "
                "memory | other methods |\n|---|---|---|---|---|---|---|"
            )
        for cell in members:
            runs = cells[cell]
            auto = runs["auto"]
            for scale in scales_of(cell):
                name = cell if scale == 1 else f"the same at {scale:g} p"
                if "refused" in auto:
                    print(f"| {name} | | refused: {auto['refused']} | | | | |")
                    break
                [(method, a)] = estimates(auto, scale).items()
                others = {
                    m.replace("_", " "): (_distance(a, b), _width(a, b))
                    for kind in ("check", "mc")
                    for m, b in estimates(runs.get(kind, {}), scale).items()
                }
                counts = {
                    m: z for m, (z, width) in others.items() if width < np.log(2) or abs(z) > 1.96
                }
                full = cell if scale == 1 else f"{cell} at {scale:g} p"
                distances += [(z, f"{method} and {m} for {full}") for m, z in counts.items()]
                rough += len(others) - len(counts)
                alone += [] if counts else [full]
                time_, memory = (
                    (
                        f"{auto['seconds']:.0f} s"
                        + (f" x {auto['workers']}" if auto["workers"] > 1 else ""),
                        f"{auto['memory']:.0f} MB",
                    )
                    if scale == 1
                    else ("", "")
                )
                print(
                    f"| {name} | {a.ler:.3g} | {a.low:.2g} to {a.high:.2g} | "
                    f"{method.replace('_', ' ')} | {time_} | {memory} | "
                    f"{', '.join(f'{m} {z:+.1f}' if m in counts else f'{m} ({z:+.1f})' for m, (z, _) in others.items())} |"
                )
    print()
    if distances:
        z = np.array([z for z, _ in distances])
        print(
            f"{len(z)} comparisons: {np.mean(np.abs(z) < 1.96):.0%} within 1.96 standard errors, "
            f"mean {z.mean():+.2f}, largest {max(z, key=abs):+.1f}; {rough} more would not notice "
            "a factor of two"
        )
        print(
            "more than 3 standard errors:",
            "; ".join(f"{name} ({z:+.1f})" for z, name in distances if abs(z) > 3) or "none",
        )
    print("without a second result that would notice a factor of two:", "; ".join(alone) or "none")
    print(
        "late by more than 10 % and 3 s:",
        "; ".join(
            f"{x['run']} of {x['cell']} ({x['seconds']:.0f} s of {x['limit']:g})"
            for x in lines
            if x["seconds"] > 1.1 * x["limit"] + 3
        )
        or "none",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=pathlib.Path, nargs="?")
    parser.add_argument("--cells", default="")
    parser.add_argument("--runs", default="auto,check,mc")
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", default="")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--list", action="store_true")
    arguments = parser.parse_args()
    if arguments.list:
        print("\n".join(CELLS))
        return
    lines = (
        [json.loads(line) for line in arguments.file.read_text(encoding="utf-8").splitlines()]
        if arguments.file.exists()
        else []
    )
    if arguments.table:
        table(lines)
        return
    words = [word.strip() for word in arguments.cells.split(";") if word.strip()]
    chosen = [cell for cell in CELLS if not words or any(word in cell for word in words)] + [
        word[1:] for word in words if word[0] == "="
    ]
    for cell in chosen:
        for kind in arguments.runs.split(","):
            known = rows(lines).get(cell, {})
            if kind in known:
                continue
            lines.append(
                run(
                    cell,
                    kind,
                    known,
                    arguments.seconds,
                    arguments.workers,
                    arguments.seed,
                    arguments.methods.split(",") if arguments.methods else None,
                )
            )
            with arguments.file.open("a", encoding="utf-8") as file:
                file.write(json.dumps(lines[-1]) + "\n")
            shown = {
                k: v
                for k, v in lines[-1].items()
                if k in ("method", "results", "refused", "skipped", "warnings", "verdict")
            }
            print(f"{cell}: {kind}, {lines[-1]['seconds']:.0f} s, {shown}", flush=True)


if __name__ == "__main__":
    # Worker processes know the functions of a module, but not those of the script that was started.
    from scale import main

    main()
