"""Constant-overhead fault-tolerant quantum computation with reconfigurable atom arrays (Xu et al.
2023).

Reproduced: the memories of the hypergraph product codes [[625,25,6]] and [[1225,49,8]], with errors
in two-qubit gates only. The lifted product codes of the paper are not here, for the reason in the
last paragraph.

The decoder sees three cycles at a time. Belief propagation guesses the errors in the gates of these
cycles, and its guess is corrected even if it does not explain all detectors. The errors that are
left are data errors for the next three cycles. After the last cycle, all checks are measured
without errors, and BP+OSD with data errors only brings the state back into the code.

Most of the time, belief propagation does not converge, so its number of iterations matters. The
paper has n/R iterations, with R = 5 for these codes, where "n is the size of the code that the
decoder decodes on". That can be the number of data qubits, or of all qubits of the code with the
ancillas. Here it is the number of data qubits, which was fixed before the first measurement. For
the lifted product codes, the published rates lie between those of the two readings, so they do not
say which one is meant.
"""

from functools import partial

import numpy as np
import stim
from compare import Item, Study
from ldpc import BpDecoder, BpOsdDecoder
from scipy.sparse import csr_matrix

from scalerqec import CustomNoiseModel, codes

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


def noise(p):
    """Errors in two-qubit gates only."""
    return CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": ""}, before={"measurement": ""}
    )


def hypergraph_product(code):
    """With the schedule of the paper: the X checks and then the Z checks, first in the one
    direction and then in the other one.
    """
    (one,) = codes.cyclic(1).generators
    rows = [set(map(int, bits.split())) for bits in CLASSICAL[code].split("|")]
    base = [[one if bit in row else 0 for bit in range(4 * len(rows) // 3)] for row in rows]
    return codes.lifted_product(base, base, "coloration")


def memory(family):
    """The state 0 for several cycles.

    Only the Z checks are decoded, and the first state and the last measurements are perfect.
    """

    def build(code, cycles, p):
        return noise(p).apply(family(code).memory(cycles, "Z", detectors="Z", ideal="start end"))

    return build


class Windows:
    """Belief propagation for three cycles with the factor `scale`.

    The data errors that it expects before these cycles have the probability `left` * p.
    """

    CYCLES = 3

    def __init__(self, dem, code, p, iterations, scale, left):
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        self.checks, n = code.hz.shape
        # The model of a window: the errors before and in three cycles, and in the last rows of
        # detectors what they leave behind.
        window = noise(p).apply(code.memory(self.CYCLES, "Z", detectors="Z", ideal="start end"))
        window.insert(1, stim.CircuitInstruction("DEPOLARIZE1", range(n), [left * p]))
        errors = [e for e in window.detector_error_model().flattened() if e.type == "error"]
        flips = np.zeros((window.num_detectors + window.num_observables, len(errors)), np.uint8)
        for j, error in enumerate(errors):
            for target in error.targets_copy():
                flips[target.val + window.num_detectors * target.is_logical_observable_id(), j] = 1
        rounds = flips[: window.num_detectors].reshape(self.CYCLES + 1, self.checks, -1)
        self.logical = csr_matrix(flips[window.num_detectors :].astype(int))
        self.syndrome = csr_matrix(rounds.sum(0, dtype=int) % 2)
        self.guess = BpDecoder(
            csr_matrix(flips[: self.CYCLES * self.checks]),
            error_channel=[e.args_copy()[0] for e in errors],
            max_iter=iterations,
            bp_method="minimum_sum",
            ms_scaling_factor=scale,
            schedule="parallel",
            input_vector_type="syndrome",
        )
        self.last = BpOsdDecoder(
            csr_matrix(code.hz),
            error_rate=p,
            max_iter=n,
            bp_method="minimum_sum",
            ms_scaling_factor=scale,
            schedule="parallel",
            osd_method="osd_cs",
            osd_order=10,
        )
        self.readout = code.logicals[1].astype(int)

    def decode(self, shot):
        rows = shot.reshape(-1, self.checks)
        left = np.zeros(self.checks, np.uint8)  # the syndrome after the correction
        flipped = np.zeros(self.num_observables, int)
        for start in range(0, len(rows) - 1, self.CYCLES):
            seen = rows[start : start + self.CYCLES].copy()
            seen[0] ^= left
            errors = self.guess.decode(seen.ravel())
            flipped += self.logical @ errors
            left = ((seen.sum(0) + self.syndrome @ errors) % 2).astype(np.uint8)
        return (flipped + self.readout @ self.last.decode(left ^ rows[-1])) % 2

    def decode_batch(self, shots, **_):
        return np.array([self.decode(shot) for shot in np.asarray(shots, np.uint8)], np.uint8)


def data_qubits(code):
    return code.n


def windows(family, size, share, **settings):
    """The decoder with size / share iterations."""

    def decoder(code, p):
        built = family(code)
        return partial(Windows, code=built, p=p, iterations=size(built) // share, **settings)

    return decoder


def per_cycle(P, cycles):
    return 1 - (1 - P) ** (1 / cycles)


study = Study(
    paper="2308.08648",
    title="Constant-Overhead Fault-Tolerant Quantum Computation with Reconfigurable Atom Arrays",
    authors="Q. Xu, J. P. Bonilla Ataides, C. A. Pattison, N. Raveendran, D. Bluvstein, J. Wurtz, B. Vasic, M. D. Lukin, L. Jiang, H. Zhou",
    journal="Nat. Phys. 20, 1084 (2024)",
    items=[
        Item(
            "Hypergraph product codes",
            build=memory(hypergraph_product),
            decoder=windows(hypergraph_product, data_qubits, share=5, scale=0.9, left=5),
            convert=per_cycle,
            tolerance=0.25,
            why="The matrices of the authors are not published. These are other random codes of the same kind with the same n, k and d.",
        ),
    ],
)
