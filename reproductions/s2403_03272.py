"""Correlated decoding of logical algorithms with transversal gates (Cain et al. 2024).

Measured again: Figure 2(b), the example that explains the idea. Two surface codes are in the states +
and 0, all data qubits get errors, and a transversal CNOT makes a Bell pair. It copies the X errors
of the first block to the second one and the Z errors of the second block to the first one, so one
of the blocks has twice as many errors as if it stood alone. If each block is decoded by itself, the
threshold falls to one half. If both are decoded together, it stays that of a single block.

The published rate is the mean of the error rates of the logical XX and ZZ.

The CNOT is a program in LogicalQ. Two lines of its specification are about these operators: X̄ of the
first block becomes X̄X̄, and Z̄ of the second one becomes Z̄Z̄. Between perfect measurements, a shot fails
if one of the two lines is wrong. For this it does not matter in which states the blocks begin.
"""

import numpy as np
import pymatching
import stim
from compare import Item, Study
from noises import noise_of

from scalerqec import codes
from scalerqec.logicalq import Trial, program

PAPER = "2403.03272"
CNOT = program("""
    def CNOT (d : ℕ) (a b : Surface(d)) : (a b : Surface(d))
      ⊨ X̄(a) ↦ X̄(a)·X̄(b), Z̄(b) ↦ Z̄(a)·Z̄(b), X̄(b) ↦ X̄(b), Z̄(a) ↦ Z̄(a) ≔
      for i ∈ {0..d² − 1} { CX(a[i], b[i]) } ;
      return a, b
""")


def bell_pair(d) -> Trial:
    """A CNOT between all pairs of data qubits. Its first two lines are tested, those about XX and ZZ."""
    return CNOT(d).trial(observables=[0, 1], unproved=True)


def errors_before_the_gate(p):
    """X errors and Z errors on all data qubits. The checks after the gate are measured perfectly."""
    return noise_of(PAPER)(p=p, q=0)


class BothBlocks:
    """Matching for both blocks together.

    An error that is copied flips checks of both blocks, which matching cannot use. Here the block
    that receives the copies has the products of the same check of both blocks. In these the copied
    errors cancel, so every error flips the checks of one block only, and matching finds the most
    likely errors of both blocks.
    """

    def __init__(self, model):
        x_a, z_a, x_b, z_b = np.split(np.arange(model.num_detectors), 4)
        self.receives, self.sends = np.r_[x_a, z_b], np.r_[x_b, z_a]
        receiver = dict(zip(self.sends, self.receives))
        products = stim.DetectorErrorModel()
        for error in model.flattened():
            if error.type != "error":
                continue
            flipped = set()
            for target in error.targets_copy():
                if not target.is_separator():
                    flipped ^= {target}
                    if target.is_relative_detector_id() and target.val in receiver:
                        flipped ^= {stim.target_relative_detector_id(int(receiver[target.val]))}
            products.append("error", error.args_copy(), sorted(flipped, key=str))
        self.matching = pymatching.Matching(products)

    def decode_batch(self, shots):
        shots = np.array(shots, bool)
        shots[:, self.receives] ^= shots[:, self.sends]
        return self.matching.decode_batch(shots)


def mean(P):
    """The mean of the rates of XX and ZZ, from the probability P that one of the two is wrong."""
    return 1 - (1 - P) ** 0.5


study = Study(
    paper=PAPER,
    title="Correlated decoding of logical algorithms with transversal gates",
    authors="M. Cain, C. Zhao, H. Zhou, N. Meister, J. P. Bonilla Ataides, A. Jaffe, D. Bluvstein, M. D. Lukin",
    journal="Phys. Rev. Lett. 133, 240602 (2024)",
    drawn=("One of the two blocks, for d = 5", lambda: codes.surface_code(5)),
    items=[
        Item(
            "A CNOT, each block decoded by itself",
            build=bell_pair,
            noise=errors_before_the_gate,
            decoder="pymatching",
            convert=mean,
            tolerance=0.05,
            why="Matching sees the copied errors as Stim splits them, as in the paper. How Stim splits the copied errors depends on the order of the detectors, which is not published. "
            "Our rates fall by 2 % if the checks of the two blocks take turns.",
        ),
        Item(
            "A CNOT, the most likely errors of both blocks",
            build=bell_pair,
            noise=errors_before_the_gate,
            decoder=BothBlocks,
            convert=mean,
        ),
    ],
)
