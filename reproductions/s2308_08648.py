"""Constant-overhead fault-tolerant quantum computation with reconfigurable atom arrays (Xu et al.
2023).

Measured again: the memories of the hypergraph product codes [[625,25,6]] and [[1225,49,8]], with errors
in two-qubit gates only.

The decoder sees three cycles at a time. Belief propagation guesses the errors in the gates of these
cycles, and its guess is corrected even if it does not explain all detectors. The errors that are
left are data errors for the next three cycles. After the last cycle, all checks are measured
without errors, and BP+OSD with data errors only brings the state back into the code.

Most of the time, belief propagation does not converge, so its number of iterations matters. The
paper has n/R iterations, with R = 5 for these codes, where "n is the size of the code that the
decoder decodes on". That can be the number of data qubits, or of all qubits of the code with the
ancillas. Here it is the number of data qubits, which was fixed before the first measurement.

Each code is a text in LogicalQ with its two classical matrices, and so is the cycle, gate by gate.
"""

from functools import lru_cache, partial

import numpy as np
import stim
from compare import Item, Study
from ldpc import BpDecoder, BpOsdDecoder
from noises import noise_of
from scipy.sparse import csr_matrix

from scalerqec import codes
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import product
from scalerqec.logicalq.rounds import checks_round

# The bits of each check of random classical codes in which every bit is in three checks and every
# check has four bits.
CLASSICAL = {
    "[[625,25,6]]": "1 7 8 10 | 5 6 11 19 | 0 7 13 18 | 0 2 14 15 | 12 16 17 19 | 4 8 15 19 | 5 13 "
    "15 17 | 2 3 7 11 | 5 9 10 14 | "
    "0 4 6 9 | 6 10 12 18 | 1 2 4 17 | 11 14 16 18 | 1 3 12 13 | 3 8 9 16",
    "[[1225,49,8]]": "12 14 15 27 | 13 17 22 27 | 0 5 8 26 | 2 10 18 21 | 5 7 16 23 | 8 16 19 22 | "
    "1 3 21 26 | 6 7 8 14 | 4 17 21 25 | "
    "9 10 13 14 | 2 9 24 26 | 12 17 19 20 | 4 10 11 12 | 3 6 20 24 | 0 2 13 23 | 1 4 9 19 | 0 6 11 "
    "25 | 16 18 24 27 | 20 22 23 25 | "
    "1 7 15 18 | 3 5 11 15",
}


PAPER = "2308.08648"
CYCLES = 3  # in a window of the decoder


@lru_cache(maxsize=2)
def cycle(code):
    """All checks once, with the schedule of the paper: the X checks and then the Z checks, first in the one direction and then in
    the other one.
    """
    rows = [list(map(int, bits.split())) for bits in CLASSICAL[code].split("|")]
    h = np.zeros((len(rows), 4 * len(rows) // 3), int)
    for row, bits in zip(h, rows):
        row[bits] = 1
    (one,) = codes.cyclic(1).generators
    base = [[one if bit else 0 for bit in row] for row in h]
    return checks_round(product(h, h), codes.lifted_product(base, base, "coloration").schedule)


def memory(code, cycles) -> Trial:
    """Only the Z checks are decoded, and the first state and the last measurements are perfect."""
    return cycle(code).memory(cycles, "Z", detectors="Z", unproved=True)


def noise(p):
    """Errors in two-qubit gates only."""
    return noise_of(PAPER)(p=p)


class Windows:
    """Belief propagation for three cycles with the factor `scale`.

    The data errors that it expects before these cycles have the probability `left` * p.
    """

    def __init__(self, dem, code, p, share, scale, left):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        sheet = cycle(code).library["Product"].sheet
        n, hz = sheet.n, [word.z for word in sheet.checks if word.z]
        self.checks = len(hz)
        # The model of a window: the errors before and in three cycles, and in the last rows of
        # detectors what they leave behind.
        window = memory(code, CYCLES).circuit(noise(p))
        first = next(
            i for i, step in enumerate(window) if step.name != "MPP"
        )  # after the perfect start
        window.insert(first, stim.CircuitInstruction("DEPOLARIZE1", range(n), [left * p]))
        errors = [e for e in window.detector_error_model().flattened() if e.type == "error"]
        flips = np.zeros((window.num_detectors + window.num_observables, len(errors)), np.uint8)
        for j, error in enumerate(errors):
            for target in error.targets_copy():
                flips[target.val + window.num_detectors * target.is_logical_observable_id(), j] = 1
        rounds = flips[: window.num_detectors].reshape(CYCLES + 1, self.checks, -1)
        self.logical = csr_matrix(flips[window.num_detectors :].astype(int))
        self.syndrome = csr_matrix(rounds.sum(0, dtype=int) % 2)
        self.guess = BpDecoder(
            csr_matrix(flips[: CYCLES * self.checks]),
            error_channel=[e.args_copy()[0] for e in errors],
            max_iter=n // share,
            bp_method="minimum_sum",
            ms_scaling_factor=scale,
            schedule="parallel",
            input_vector_type="syndrome",
        )
        self.last = BpOsdDecoder(
            csr_matrix(self.matrix(hz, n)),
            error_rate=p,
            max_iter=n,
            bp_method="minimum_sum",
            ms_scaling_factor=scale,
            schedule="parallel",
            osd_method="osd_cs",
            osd_order=10,
        )
        self.readout = self.matrix([word.z for word in sheet.Z], n)

    @staticmethod
    def matrix(words, n):
        return np.array([[word >> q & 1 for q in range(n)] for word in words], np.uint8)

    def decode(self, shot):
        rows = shot.reshape(-1, self.checks)
        left = np.zeros(self.checks, np.uint8)  # the syndrome after the correction
        flipped = np.zeros(self.num_observables, int)
        for start in range(0, len(rows) - 1, CYCLES):
            seen = rows[start : start + CYCLES].copy()
            seen[0] ^= left
            errors = self.guess.decode(seen.ravel())
            flipped += self.logical @ errors
            left = ((seen.sum(0) + self.syndrome @ errors) % 2).astype(np.uint8)
        return (flipped + self.readout @ self.last.decode(left ^ rows[-1])) % 2

    def decode_batch(self, shots, **_):
        return np.array([self.decode(shot) for shot in np.asarray(shots, np.uint8)], np.uint8)


def windows(code, p):
    """The decoder with n / 5 iterations."""
    return partial(Windows, code=code, p=p, share=5, scale=0.9, left=5)


def per_cycle(P, cycles):
    return 1 - (1 - P) ** (1 / cycles)


study = Study(
    paper="2308.08648",
    title="Constant-Overhead Fault-Tolerant Quantum Computation with Reconfigurable Atom Arrays",
    authors="Q. Xu, J. P. Bonilla Ataides, C. A. Pattison, N. Raveendran, D. Bluvstein, J. Wurtz, B. Vasic, M. D. Lukin, L. Jiang, H. Zhou",
    journal="Nat. Phys. 20, 1084 (2024)",
    others=1,
    differs="[[625,25,6]] at p = 0.004 does not agree: 0.047 in each cycle, published 0.029.\n"
    "We do not know why, and it may be our mistake. After we had seen this, we looked at three things. First, four other random codes of the same kind have 0.040 to "
    "0.047, so none of them explains it. Second, twice as many iterations do not explain it: they give 0.036 here, but at p = 0.00553, "
    "which agrees now, they give 0.099 and not 0.129. Third, 12 cycles in place of 42 give 0.031, the published value within the errors. "
    "The supplement says 42 cycles for p ≤ 0.004, the main text 42 below 0.004 and 12 above. In the figure of the main text this point is at "
    "0.0036, so both texts say 42 for it.",
    notes="All 8 rows were counted again on 27 December 2026. In the first counts, the decoder did not know the data errors before each "
    "window: our script put them in front of the preparation of the qubits, where they do nothing. The rates changed little by this. On "
    "the same shots, the repaired decoder fails 1.10 ± 0.05 times as often at p = 0.004 with 12 cycles, and 1.02 ± 0.03 times as often "
    "at p = 0.00553. Why one could think of twice as many iterations: the paper has n/R of them, with n for the size of the code. We take "
    "the 625 data qubits, and with the ancillas there are 1225.",
    items=[
        Item(
            "Hypergraph product codes",
            build=memory,
            noise=noise,
            decoder=windows,
            convert=per_cycle,
            agrees=False,
            tolerance=0.25,
            why="The matrices of the authors are not published. These are other random codes of the same kind with the same n, k and d. "
            "Four more of them were counted for [[625,25,6]] at p = 0.004 with 42 cycles: they have 0.040 to 0.047, and ours has 0.047.",
        ),
    ],
)
