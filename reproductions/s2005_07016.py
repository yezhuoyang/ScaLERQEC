"""BP+OSD for hypergraph product codes: toric, random and "semi-topological" (Roffe, White, Burton
and Campbell 2020).

Code capacity: every data qubit has an X error with probability p, and the syndrome is perfect. A
failure is an error of any logical qubit. This is the paper that introduced the "combination sweep",
and its decoder became the package ldpc, which is used here with the settings of the paper: min-sum
with the parallel schedule and the factor 1 - 2^-k in iteration k, as many iterations as there are
qubits, and then OSD, which tries all single bits and all pairs of the first 60.

For belief propagation alone, a shot also counts as a failure if the iteration does not converge.

The codes are texts in LogicalQ with the matrices of the paper, and all checks are measured once.
"""

from functools import lru_cache

import numpy as np
from compare import Item, Study
from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices
from ldpc.sinter_decoders import SinterBpOsdDecoder
from noises import noise_of

from scalerqec import codes
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import Toric, product
from scalerqec.logicalq.rounds import direct_round

PAPER = "2005.07016"

# Check matrices of MacKay and Neal from the repository of the authors: 3 ones in a column, 4 in a
# row. The bits of a check.
RANDOM = {
    "[[400,16,6]]": "0 1 4 5|2 6 7 12|3 4 6 13|5 8 9 15|1 7 8 11|8 12 13 14|0 7 13 15|3 5 10 12|2 "
    "3 11 15|4 9 10 11|1 6 10 14|0 2 9 14",
    "[[625,25,8]]": "3 4 17 19|1 6 14 19|5 9 15 16|2 6 13 16|8 9 11 18|4 10 14 15|7 9 12 17|1 2 3 "
    "12|"
    "5 8 12 14|7 10 11 16|3 5 7 18|0 11 13 19|0 4 6 18|0 2 8 15|1 10 13 17",
    "[[900,36,10]]": "1 14 15 18|6 7 15 22|3 8 19 23|2 11 13 23|9 11 16 19|5 8 17 22|0 1 7 16|5 12 "
    "13 14|0 10 18 23|"
    "4 16 21 22|1 4 6 11|3 7 14 17|8 10 20 21|0 4 19 20|2 5 6 10|9 13 18 21|2 12 15 17|3 9 12 20",
}


def random_code(name):
    supports = [list(map(int, check.split())) for check in RANDOM[name].split("|")]
    h = np.zeros((len(supports), 1 + max(map(max, supports))), int)
    for row, bits in zip(h, supports):
        row[bits] = 1
    return product(h, h, "Random")


def semi_topological_code(g):
    """The product of the code with two checks on three bits.

    On each of its six edges are g more bits and g more checks.
    """
    h = np.zeros((2 + 6 * g, 3 + 6 * g), int)
    for edge, (check, bit) in enumerate((c, b) for c in range(2) for b in range(3)):
        for k in range(g):
            new = edge * g + k
            h[2 + new, [bit, 3 + new]] = 1
            bit = 3 + new
        h[check, bit] = 1
    return product(h, h, "SemiTopological")


@lru_cache(maxsize=2)
def checks_of(name):
    """All checks of a code, measured once. The name is a distance of the toric code, a name in RANDOM, or the g of a
    semi-topological code, such as "g=2".
    """
    if isinstance(name, int):
        return direct_round(Toric)(name)
    if name in RANDOM:
        return direct_round(random_code(name))
    return direct_round(semi_topological_code(int(name.removeprefix("g="))))


def checks(code) -> Trial:
    """Only the Z checks and the logical Z operators, which X errors flip."""
    return checks_of(code).trial(observables="Z", detectors="Z", unproved=True)


def x_errors(p):
    return noise_of(PAPER)(p=p, q=0)


# 0: the number of qubits; 1 - 2^-k
SETTINGS = {"max_iter": 0, "bp_method": "ms", "ms_scaling_factor": 0, "schedule": "parallel"}


class OnlyBP:
    """Belief propagation without OSD. If it does not converge, there is no answer, and the shot counts as a failure."""

    can_fail = True

    def __init__(self, dem):
        from ldpc import BpDecoder

        matrices = detector_error_model_to_check_matrices(dem, allow_undecomposed_hyperedges=True)
        self.logicals = matrices.observables_matrix
        self.bp = BpDecoder(
            matrices.check_matrix,
            error_channel=list(matrices.priors),
            input_vector_type="syndrome",
            **SETTINGS,
        )

    def decode_batch(self, shots):
        return self.answers(np.asarray(shots, np.uint8))[0]

    def attempt(self, packed):
        """The predictions, and which shots have no answer. All bits are packed into bytes."""
        checks = self.bp.check_count
        predicted, silent = self.answers(
            np.unpackbits(packed, axis=1, bitorder="little", count=checks)
        )
        return np.packbits(predicted, axis=1, bitorder="little"), silent

    def answers(self, shots):
        predicted = np.zeros((len(shots), self.logicals.shape[0]), np.uint8)
        silent = np.zeros(len(shots), bool)
        for i, shot in enumerate(shots):
            predicted[i] = self.logicals @ self.bp.decode(shot) % 2
            silent[i] = not self.bp.converge
        return predicted, silent


SWEEP = SinterBpOsdDecoder(**SETTINGS, osd_method="osd_cs", osd_order=60)
EXHAUSTIVE = SinterBpOsdDecoder(**SETTINGS, osd_method="osd_e", osd_order=12)

study = Study(
    paper=PAPER,
    title="Decoding across the quantum LDPC code landscape",
    authors="J. Roffe, D. R. White, S. Burton, E. T. Campbell",
    journal="Phys. Rev. Research 2, 043423 (2020)",
    drawn=("The toric code for L = 5", lambda: codes.toric_code(5)),
    items=[
        Item("Toric codes, BP+OSD-CS", build=checks, noise=x_errors, decoder=SWEEP),
        Item("Random codes, BP+OSD-CS", build=checks, noise=x_errors, decoder=SWEEP),
        Item("Semi-topological codes, BP+OSD-CS", build=checks, noise=x_errors, decoder=SWEEP),
        Item("Toric code, BP+OSD-E", build=checks, noise=x_errors, decoder=EXHAUSTIVE),
        Item("BP alone", build=checks, noise=x_errors, decoder=OnlyBP),
    ],
)
