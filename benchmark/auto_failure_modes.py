"""Circuits that are made to fool one method.

The answer must be right, or say that something is wrong.

usage: python benchmark/auto_failure_modes.py [--seconds 10] [--seeds 3] [--only WORDS]

Every circuit but the last two is small enough for the exact method, which is switched off in the
front door and used as the referee. The table shows, for every circuit and seed, the exact value,
the answer, and what each method says alone. All results are divided by the exact value.
"""

from __future__ import annotations

import argparse
import re
from functools import partial
from math import comb

import auto_clock  # noqa: F401  (first: all times are CPU times)
import numpy as np
import stim
from pymatching import Matching
from rare_calibration import generated

from scalerqec import auto
from scalerqec.decoding import Guesses
from scalerqec.rare import Exact
from scalerqec.rare.cross_check import METHODS


def flips(
    text: list[str], qubits: int, detectors: list[list[int]], observable: list[int]
) -> stim.Circuit:
    """Bit flips (`text`) on so many qubits, and parities of the measured bits."""
    record = lambda bits: " ".join(f"rec[{q - qubits}]" for q in bits)
    lines = [*text, "M " + " ".join(map(str, range(qubits)))] + [
        f"DETECTOR {record(bits)}" for bits in detectors
    ]
    return stim.Circuit("\n".join([*lines, f"OBSERVABLE_INCLUDE(0) {record(observable)}"]))


def burst(rate: float) -> stim.Circuit:
    """A repetition code of distance 9 and a rare fault that flips all its qubits: one fault in 10^9
    shots decides.
    """
    lines = str(generated("repetition_code:memory", 9, 1, 1e-3).flattened()).split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("TICK"))
    lines.insert(first, f"E({rate}) " + " ".join(f"X{q}" for q in range(0, 17, 2)))
    return stim.Circuit("\n".join(lines))


def two_codes(n: int, p: float, k: int, q: float) -> stim.Circuit:
    """Majority votes over n bits with error rate p and over k bits with error rate q; the
    observable is the sum of both. At more noise the long code fails far more often, at the target
    the short one decides.
    """
    every = lambda first, count: " ".join(map(str, range(first, first + count)))
    text = [f"X_ERROR({p}) {every(0, n)}", f"X_ERROR({q}) {every(n, k)}"]
    checks = [[i, i + 1] for i in range(n - 1)] + [[n + i, n + i + 1] for i in range(k - 1)]
    return flips(text, n + k, checks, [0, n])


class BlindSpot:
    """Matching that gives the wrong answer to one syndrome: that of a single fault, or of two or
    three faults. With any other fault next to them it is right again. `chance` is the probability
    of this syndrome.
    """

    def __init__(self, dem: stim.DetectorErrorModel, faults: int = 1):
        self.matching = Matching.from_detector_error_model(dem)
        rows, p = np.zeros((dem.num_errors, dem.num_detectors), np.uint8), np.zeros(dem.num_errors)
        for i, error in enumerate(e for e in dem.flattened() if e.type == "error"):
            p[i] = error.args_copy()[0]
            for target in error.targets_copy():
                if target.is_relative_detector_id():
                    rows[i, target.val] ^= 1
        chosen = [0, len(rows) // 2, len(rows) - 1][:faults]
        self.spot = np.bitwise_xor.reduce(rows[chosen])
        # as far as no other faults look the same
        self.chance = np.prod(1 - p) * np.prod(p[chosen] / (1 - p[chosen]))

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        return self.matching.decode_batch(det) ^ (det == self.spot).all(axis=1)[:, None]


class GivesUp:
    """Matching that gives up in 2 % of the cases and predicts no flip.

    Chance decides in which ones, so equal shots can get different answers.
    """

    def __init__(self, dem: stim.DetectorErrorModel, often: float = 0.02):
        self.matching, self.often, self.random = (
            Matching.from_detector_error_model(dem),
            often,
            np.random.default_rng(0),
        )

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        return self.matching.decode_batch(det) * (self.random.random((len(det), 1)) >= self.often)


class Rows:
    """45 rows of nine bits, and a detector for every bit.

    A shot fails if five bits of a row are flipped, or the first two of all. These two are flipped
    20 times more rarely. So hardly one of the failures at strong noise is their work, but at the
    target nearly every one.
    """

    rates = np.array([5e-5, 5e-5] + [1e-3] * 403)
    circuit = flips(
        [f"X_ERROR({p}) {q}" for q, p in enumerate(rates)], 406, [[q] for q in range(405)], [405]
    )

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        return (
            (det.reshape(len(det), 45, 9).sum(axis=2) >= 5).any(axis=1) | det[:, 0] & det[:, 1]
        ).astype(np.uint8)[:, None]

    @property
    def chance(self) -> float:
        q, p = self.rates[[0, -1]]
        # of n bits
        many = lambda least, n: sum(
            comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(least, n + 1)
        )
        first = q * q + 2 * q * (1 - q) * many(4, 7) + (1 - q) ** 2 * many(5, 7)
        return -np.expm1(44 * np.log1p(-many(5, 9)) + np.log1p(-first))


REPETITION = lambda p: generated("repetition_code:memory", 7, 1, p)
CASES = {
    "rare burst, 1e-9": (burst(1e-9), {}),
    "rare burst, 1e-13": (burst(1e-13), {}),
    "two codes, the short one decides": (two_codes(11, 0.02, 3, 1e-5), {}),
    "two codes, the long one decides": (two_codes(11, 0.02, 3, 1e-7), {}),
    "blind for one fault": (REPETITION(1e-4), {"decoder": BlindSpot}),
    "blind for two faults": (REPETITION(1e-4), {"decoder": partial(BlindSpot, faults=2)}),
    "blind for three faults": (
        generated("repetition_code:memory", 11, 1, 1e-3),
        {"decoder": partial(BlindSpot, faults=3)},
    ),
    "a decoder that guesses": (
        generated("repetition_code:memory", 5, 2, 1e-3),
        {"decoder": GivesUp},
    ),
    "post-selection of all detectors": (
        generated("surface_code:rotated_memory_z", 3, 2, 3e-3),
        {"postselect": range(16)},
    ),
    "post-selection of the first round": (
        generated("surface_code:rotated_memory_z", 3, 2, 1e-3),
        {"postselect": range(4)},
    ),
    "blind for one pair among millions": (
        generated("surface_code:rotated_memory_z", 7, 7, 1e-4),
        {"decoder": partial(BlindSpot, faults=2)},
    ),
    "two rare faults decide": (Rows.circuit, {"decoder": Rows()}),
}


def referee(e: auto.Experiment, circuit: stim.Circuit) -> float:
    """The exact value.

    For the last circuit from a formula, for the one before: that of matching (measured to 0.5 %)
    and the probability of the blind spot. For the decoder that guesses, the mean of the values for
    the two that never and that always give up.
    """
    if isinstance(e.decoder._decoder, GivesUp):
        never, always = (
            Exact(auto.experiment(circuit, decoder=partial(GivesUp, often=often))).ler()
            for often in (0, 1)
        )
        return 0.98 * never + 0.02 * always
    if e.model.num_detectors <= 20:
        return Exact(e).ler()
    if isinstance(e.decoder._decoder, Rows):
        return e.decoder._decoder.chance
    return (
        METHODS["min_weight"](auto.experiment(circuit), rel_err=0.005).ler
        + e.decoder._decoder.chance
    )


def outside(result: auto.Estimate, exact: float) -> str:
    """What is to be said if the interval does not contain the exact value.

    A warning can tell how much failures may add that nobody has met.
    """
    more = sum(
        float(x)
        for w in result.warnings
        for x in re.findall(r"^nothing excludes .* could add up to (\S+),", w)
    )
    # some results are exact, but for rounding
    low, high = result.low * (1 - 1e-8), result.high * (1 + 1e-8)
    return (
        ""
        if low <= exact <= high
        else "  outside, as a warning says"
        if low <= exact <= high + more
        else "  WRONG"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    auto._Decision.free = lambda decision, wanted: None  # no exact answers
    for name, (circuit, options) in CASES.items():
        if not any(word in name for word in args.only.split(",")):
            continue
        e = auto.experiment(circuit, **options)
        exact = referee(e, circuit)
        print(f"== {name}: exact {exact:.4g}", flush=True)
        relative = lambda r: (
            f"{r.ler / exact:.4g} [{r.low / exact:.4g}, {r.high / exact:.4g}]" + outside(r, exact)
        )
        for seed in range(args.seeds):
            answer = auto.logical_error_rate(e, seconds=args.seconds, rel_err=None, seed=seed)
            print(
                f"   automatic, seed {seed}: {relative(answer)}  by {answer.method}"
                + "".join(f"\n      warning: {w}" for w in answer.warnings),
                flush=True,
            )
        for method in ("monte_carlo", *METHODS):
            try:
                result = (
                    auto.monte_carlo(e, seconds=args.seconds)
                    if method == "monte_carlo"
                    else METHODS[method](e, seconds=args.seconds)
                )
                print(
                    f"   {method:12s} alone: {relative(result)}"
                    + "".join(f"\n      warning: {w}" for w in result.warnings),
                    flush=True,
                )
            except (ValueError, Guesses) as error:
                print(f"   {method:12s} alone: refused, {error}", flush=True)
