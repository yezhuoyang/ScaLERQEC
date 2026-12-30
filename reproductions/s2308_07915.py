"""Bivariate bicycle codes with circuit noise (Bravyi, Cross, Gambetta, Maslov, Rall and Yoder,
Nature 627, 778 (2024)).

Measured again: the logical error rate per syndrome cycle of the codes [[72,12,6]], [[90,8,10]],
    [[108,8,10]] and [[144,12,12]].

The experiment begins in the code space. After d noisy cycles, all checks are measured once more
without noise. A shot fails if any of the k logical X or k logical Z operators is wrong, so both
kinds of errors are followed at once: every logical qubit is entangled with a perfect reference
qubit. The cycle is a program in LogicalQ. Its specification says that the results are the checks of
the code, and that all logical operators stay as they are.

The decoder is BP+OSD with the settings in the authors' program: min-sum with the parallel schedule,
at most 10,000 iterations, the factor 1 - 2^-k in iteration k, and a combination sweep of order 7.
It corrects X and Z errors separately.
"""

from functools import lru_cache

import numpy as np
import stim
from compare import Item, Study
from noises import noise_of

from scalerqec import BpOsd
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import bicycle_round

PAPER = "2308.07915"

cycle = lru_cache(maxsize=4)(lambda code: bicycle_round(code, "Cycle", steps=8))


def memory(code, cycles) -> Trial:
    """The syndrome cycle of the paper with its eight time steps, repeated between two perfect measurements of all checks and
    logical operators.
    """
    return cycle(code).memory(cycles, unproved=True)


def circuit_noise(p):
    return noise_of(PAPER)(p=p)


def of_x_checks(model):
    """Which detectors belong to X checks, and which ones to Z checks. The first half of the results of a cycle are X checks.

    The last detectors say that the ancillas of the Z checks are still in the state |0>, and belong to neither.
    """
    number = np.array([place[0] for _, place in sorted(model.get_detector_coordinates().items())])
    n = 2 * int(number.max() + 1) // 3
    return number < n // 2, (n // 2 <= number) & (number < n)


class SeparateBpOsd:
    """One BP+OSD for the Z checks and one for the X checks.

    An error of the model counts for each with the detectors that it has there.
    """

    kinds = staticmethod(of_x_checks)

    def __init__(self, model):
        k = model.num_observables // 2
        x_checks, z_checks = self.kinds(model)
        self.parts = []
        # Z checks notice the errors that change the logical Z operators, and these come last
        for seen, first in (z_checks, k), (x_checks, 0):
            part = stim.DetectorErrorModel()
            for error in model.flattened():
                if error.type == "error":
                    kept = [
                        t
                        for t in error.targets_copy()
                        if (
                            seen[t.val]
                            if t.is_relative_detector_id()
                            else first <= t.val < first + k
                        )
                    ]
                    if kept:
                        part.append("error", error.args_copy(), kept)
            # keep the numbers of both
            part.append("detector", [], [stim.target_relative_detector_id(model.num_detectors - 1)])
            part.append("logical_observable", [], [stim.target_logical_observable_id(2 * k - 1)])
            self.parts.append(
                (seen, BpOsd(part, schedule="parallel", scale=0, iterations=10_000, order=7))
            )

    def decode_batch(self, shots):
        x, z = (
            decoder.decode_batch(np.asarray(shots, bool) & seen) for seen, decoder in self.parts
        )
        return x ^ z


def per_cycle(rate, cycles):
    return 1 - (1 - rate) ** (1 / cycles)


study = Study(
    paper=PAPER,
    title="High-threshold and low-overhead fault-tolerant quantum memory",
    authors="S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder",
    journal="Nature 627, 778 (2024)",
    items=[
        Item(
            "Four codes with 72 to 144 qubits",
            build=memory,
            noise=circuit_noise,
            decoder=SeparateBpOsd,
            convert=per_cycle,
            quick=dict(code="[[72,12,6]]", cycles=6, p=0.006),
        ),
    ],
)
