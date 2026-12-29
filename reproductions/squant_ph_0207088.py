"""The threshold of the toric code with minimum-weight matching (Wang, Harrington and Preskill
2003).

Measured again: the failure probabilities behind the 10.31 % (perfect syndromes) and the 2.93 %
(syndromes as noisy as the data). A failure is a logical error of either of the two logical qubits,
and in the second case also an error chain around the time direction, which is periodic in this
paper: the experiment has neither a beginning nor an end.

Among several matchings of minimum weight the authors choose "at random". PyMatching has a rule of
its own, and this matters. If small random changes of the weights choose among them, it is the same
for L = 4, but 5 % fewer shots fail for L = 8 and 11 % fewer for L = 20 (perfect syndromes, p =
0.1), and 10 % fewer for L = 10 with noisy syndromes. The published rates are those of PyMatching.
"""

import stim
from compare import Item, Study
from noises import noise_of

from scalerqec import codes
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import ToricRound

PAPER = "quant-ph/0207088"


def perfect_syndromes(L) -> Trial:
    """One round between perfect measurements. Only the data qubits have errors, so all its results are right."""
    return ToricRound(L).memory(1, "Z", unproved=True)


def flips(p):
    return noise_of(PAPER)(p=p, q=0)


def periodic_time(L, p):
    """The cubic lattice L^3 with periodic boundaries: a flip of a data qubit in a time slice is an
    edge in space, and a wrong syndrome is an edge in time. The third observable counts the edges in
    time through one slice.
    """
    code = codes.toric_code(L)
    hz, logicals = code.hz.astype(int), code.logicals[1]
    checks, n = hz.shape
    model = stim.DetectorErrorModel()
    for t in range(L):
        for q in range(n):
            touched = [f"D{t * checks + c}" for c in hz[:, q].nonzero()[0]] + [
                f"L{i}" for i in logicals[:, q].nonzero()[0]
            ]
            model += stim.DetectorErrorModel(f"error({p}) {' '.join(touched)}")
        for c in range(checks):
            seam = " L2" if t == L - 1 else ""
            model += stim.DetectorErrorModel(
                f"error({p}) D{t * checks + c} D{(t + 1) % L * checks + c}{seam}"
            )
    return model


study = Study(
    paper=PAPER,
    title="Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory",
    authors="C. Wang, J. Harrington, J. Preskill",
    journal="Ann. Phys. 303, 31 (2003)",
    drawn=("The toric code for L = 5", lambda: codes.toric_code(5)),
    items=[
        Item("Perfect syndromes, even L", build=perfect_syndromes, noise=flips),
        Item("Perfect syndromes, odd L", build=perfect_syndromes, noise=flips),
        Item("Noisy syndromes, periodic time", build=periodic_time),
    ],
    notes="The authors choose at random among matchings of equal weight, and PyMatching by a rule of "
    "its own. The published rates agree with this rule. If small random changes of the weights "
    "choose instead, 5 % fewer shots fail for L = 8 and 11 % fewer for L = 20.",
)
