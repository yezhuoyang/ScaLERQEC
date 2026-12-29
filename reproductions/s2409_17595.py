"""Magic state cultivation (Gidney, Shutty and Jones 2024): its first stages without the escape into
a large code.

A state is encoded into the color code of distance 3, all checks are measured once, and then the
logical operator that has the state as its eigenvector is measured by a tree of CX gates between two
layers of phase gates. A shot counts only if no detector fires. So there is nothing to decode, but
failures are rare: about 3e-7 of the shots that are kept at p = 0.001.

The state S|+> makes this a Clifford circuit. The state T|+>, which cultivation is for, needs T
gates in the same places, and Z|+> needs Z gates. At the end, the same logical operator and the
checks are measured without noise. For S and Z, this is a program with a specification, in
`p2409_17595`. The paper sampled the circuits with T gates with a state vector of 15 qubits.

The two other ways to bring the state in, with Bell pairs and with a teleportation, are programs
in the same file. The growth to the color code of distance 5 is not written here again: the circuits
of the authors are in stimprograms/cultivation. Failures are so rare there that the authors have used
10^12 shots for one of them. ScaLERQEC adds up all faults.

The last experiment is the surface code of distance d for 3d rounds between perfect measurements,
with the logical operator Y. Its round is a program in LogicalQ. The paper compares its own large code to it.

All operations fail with probability p: depolarizing noise after gates and on waiting qubits, flips
after resets, and wrong results of measurements, after which the measured qubit is depolarized.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import stim
from compare import Item, Study
from noises import noise_of
from p2409_17595 import Cultivation, CultivationBell, CultivationTeleport
from patches import SurfaceRoundY

from scalerqec import NoiseModel
from scalerqec.logicalq import Trial

PAPER = "2409.17595"

# Every line is a time step. The code has the qubits 0, 3, 7, 9, 10, 12 and 13. Noise models skip
# what has the tag "ideal".
CULTIVATION = """
RX 0 2 3 4 5 7 10 12 13 14   R 6 8 11
CX 7 11 10 6 12 8
CX 7 8 10 11
CX 7 6 12 11
CX 2 6 4 8 14 11
CX 6 2 8 4 11 14
CX 3 4 13 14
CX 3 2 14 13
CX 4 3
CX 2 3
S_DAG 3
CX 2 3
CX 4 3
CX 0 2 5 4
CX 2 0 4 5
RX 2 4 11   R 6 8 9 14
CX 2 6 4 8 5 9 11 14
CX 2 0 6 10 8 12 9 5 11 7
CX 2 3 6 7 8 9 11 12
CX 4 3 8 7 11 10 14 13
CX 3 4 7 8 10 11 13 14
CX 0 2 7 11 10 6 12 8
CX 3 2 7 6 9 8 12 11
CX 2 6 4 8 11 14
MX 2 4 11   M 5 6 8 14
RX 1 2 6 8 11 14
S_DAG 0 3 7 9 10 12 13
CX 1 0 2 3 6 7 8 9 11 10 14 13
CX 3 1 7 8 11 14
CX 7 3 11 12
CX 7 11
MX 7
RX 7
CX 7 11
CX 7 3 11 12
CX 3 1 7 8 11 14
CX 1 0 2 3 6 7 8 9 11 10 14 13
S 0 3 7 9 10 12 13
MX 1 2 6 8 11 14
S_DAG[ideal] 0 3 7 9 10 12 13
MPP[ideal] X0*X3*X7*X9*X10*X12*X13
S[ideal] 0 3 7 9 10 12 13
MPP[ideal] X0*X3*X7*X10
MPP[ideal] Z0*Z3*Z7*Z10
MPP[ideal] X3*X7*X9*X12
MPP[ideal] Z3*Z7*Z9*Z12
MPP[ideal] X7*X10*X12*X13
MPP[ideal] Z7*Z10*Z12*Z13
"""
# The results have the numbers 0 to 6 for the checks, 7 for the logical operator, 8 to 13 for the
# other qubits of its tree, and from 14 on for the end.
DETECTORS = (
    [[i] for i in range(7)]
    + [[1, 2, 7], [8], [9], [7, 10], [11], [12], [13]]
    + [[7, 15], [16], [7, 17], [18], [7, 19], [20]]
)
LOGICAL = [8, 11, 12, 13, 14]
CIRCUITS = Path(__file__).parents[1] / "stimprograms" / "cultivation"
GATES = {"S": ("S_DAG", "S"), "T": ("T_DAG", "T"), "Z": ("Z", "Z")}


class NoDecoder:
    """If no detector fires, there is nothing to correct."""

    def decode_batch(self, detectors):
        return np.zeros((len(detectors), 1), dtype=bool)


def uniform(p):
    return NoiseModel(p, p_idle=p, p_after_meas=p)


def cultivation(state, p):
    steps = [line.replace("   ", "\n") for line in CULTIVATION.strip().splitlines()]
    circuit = stim.Circuit("\nTICK\n".join(steps))
    count = circuit.num_measurements
    for results in DETECTORS:
        circuit.append("DETECTOR", [stim.target_rec(i - count) for i in results])
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - count) for i in LOGICAL], 0)
    before, after = GATES[state]
    text = str(uniform(p).apply(circuit))  # Stim has no T gates, so the noise model sees S gates
    return re.sub(r"\bS\b", after, re.sub(r"\bS_DAG\b", before, text))


def cultivated(state) -> Trial:
    """The state S|+⟩ or Z|+⟩ of the logical qubit of the Steane code. A shot fails if the operator that has this state as its
    eigenvector, Y or −X on all seven qubits, is −1 at the end.
    """
    of = Cultivation("SZ".index(state))
    return of.trial(observables=[True] + [False] * 14, unproved=True)


INJECTED = {"bell": (CultivationBell, 22), "teleport": (CultivationTeleport, 32)}
"""The program for each way to bring the state S|+⟩ in, and how many results have to be 0."""


def injected(injection) -> Trial:
    """The state S|+⟩ of the logical qubit of the Steane code. A shot fails if Y on all seven qubits is −1 at the end."""
    of, results = INJECTED[injection]
    return of().trial(observables=[True] + [False] * results, unproved=True)


def original(injection, d, p):
    return stim.Circuit.from_file(CIRCUITS / f"{injection}_d{d}_p{p}.stim")


one_round = lru_cache(maxsize=4)(SurfaceRoundY)


def idling(d) -> Trial:
    """The first and the last measurements are perfect. The proof is about every number of rounds."""
    return one_round(d).memory(3 * d, unproved=True)


def strength(p):
    return noise_of(PAPER)(p=p)


study = Study(
    paper=PAPER,
    title="Magic state cultivation: growing T states as cheap as CNOT gates",
    authors="C. Gidney, N. Shutty, C. Jones",
    journal="arXiv:2409.17595 (2024)",
    others=1,
    items=[
        Item(
            "Cultivation at distance 3, states S and Z",
            build=cultivated,
            noise=strength,
            options={"postselect": "detectors"},
        ),
        Item(
            "Cultivation at distance 3, state T",
            build=cultivation,
            decoder=NoDecoder(),
            options={"postselect": range(len(DETECTORS))},
        ),
        Item(
            "Bell pairs and teleportation at distance 3, state S",
            build=injected,
            noise=strength,
            options={"postselect": "detectors", "method": "exact"},
        ),
        Item(
            "The circuit of the authors, distance 5, state S",
            build=original,
            options={"postselect": "detectors", "method": "exact"},
            agrees=False,
        ),
        Item("Idling surface code", build=idling, noise=strength, decoder="pymatching"),
    ],
    differs="At distance 5 the paper counts 0, 50 and 263 failures. ScaLERQEC adds up all faults and expects 3.6, 44.3 and 220.5. "
    "Chance makes a difference as large in 0.4 % of all cases. The reason is not known.\n"
    "All papers together have about 200 such comparisons, and among so many chance alone gives about one like this. The share of shots without an "
    "alarm is the same as ours in six digits.\n",
    notes="The authors have two programs that take shots of the states S and Z, perfectionist and twirl_intercept. Both keep a shot if no "
    "detector fires, and nothing is corrected.",
)
