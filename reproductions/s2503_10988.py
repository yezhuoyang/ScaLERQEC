"""Tesseract (Aghababaie Beni, Higgott and Shutty, arXiv:2503.10988): the decoder that the authors
compare theirs with.

Measured again: the logical error rates of bivariate bicycle codes with BP+OSD. The noise is SI1000, so
the circuits have CZ gates and Hadamard gates. The paper shows rates per round, with two formulas in
two figures. So the rates are compared per shot.

The authors' decoder itself, a search for the most likely error, is not part of ScaLERQEC.
"""

from functools import lru_cache, partial

from compare import Choice, Item, Study
from ldpc import BpOsdDecoder
from noises import noise_of
from s2406_18655 import FromLdpc

from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import bicycle
from scalerqec.logicalq.rounds import bicycle_round, memory_program

PAPER = "2503.10988"


@lru_cache(maxsize=4)
def memory_of(code):
    """The seven steps of CZ gates are those of Bravyi et al. They depend on the order of the terms,
    which is another one for n = 90.
    """
    if code == "[[90,8,10]]":
        code = bicycle(15, 3, "x^9 + y + y^2", "x^7 + 1 + x^2", d=10)
    return memory_program(bicycle_round(code, gates="CZ"), "Z", detectors="Z", apart="start end")


def bicycle_memory(code, rounds) -> Trial:
    """Only the Z checks are detectors. The data qubits are prepared and measured in time steps of their own."""
    return memory_of(code)(rounds).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


def bp_osd():
    """BP+OSD of the package ldpc: product-sum, 30 iterations and a combination sweep of order 60.

    The paper does not state the settings. These are the defaults of stimbposd, a package of one of
    its authors, and they agree with the figure of the appendix, about [[72,12,6]] with uniform
    noise: 0.0262(30) and 0.0035(3) for the published 0.0233 and 0.0035. The defaults of ldpc itself
    (min-sum, OSD-0 and as many iterations as there are errors) do so too, with 0.0232(22) and
    0.0039(5), but take much longer. Other settings give 0.8 to 2.5 times the published rates.
    """
    options = {"bp_method": "product_sum", "max_iter": 30, "osd_method": "osd_cs", "osd_order": 60}
    return partial(FromLdpc, BpOsdDecoder, options)


study = Study(
    paper=PAPER,
    title="Tesseract: a search-based decoder for quantum error correction",
    authors="L. Aghababaie Beni, O. Higgott, N. Shutty",
    journal="arXiv:2503.10988 (2025)",
    others=1,
    choices=[
        Choice(
            "The settings of BP+OSD, which the paper does not state, are the defaults of the package stimbposd. They agree with "
            "another figure of the paper.",
            "Other settings give 0.8 to 2.5 times the rates of that figure.",
            looked=True,
        )
    ],
    items=[
        Item("Bicycle codes, BP+OSD", build=bicycle_memory, noise=noise, decoder=bp_osd),
    ],
)
