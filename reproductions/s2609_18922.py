"""Exact logical error rates of magic state cultivation with true T gates (Wan and Zapirain 2026).

The circuits are those of Gidney, Shutty and Jones (arXiv:2409.17595) up to the color code of
distance 3 or 5, with T gates where most other publications have S gates. A shot counts only if no
detector fires. No simulator for Clifford circuits can sample them. The authors follow all Pauli
operators through the circuit and add up everything, and so they have exact values. ScaLERQEC splits
the faults into those that act like X errors and can be changed by a T gate, and all others, and
adds up the second part for every set of the first one.

All operations fail with probability p. The circuits are in stimprograms/cultivation, where the
README says who made them.
"""

from pathlib import Path

import stim
from compare import Item, Study

CIRCUITS = Path(__file__).parents[1] / "stimprograms" / "cultivation"


def cultivation(d, p):
    text = (CIRCUITS / f"unitary_t_d{d}_p0.001.stim").read_text(encoding="utf-8")
    return text.replace("(0.001)", f"({p})")


study = Study(
    paper="2609.18922",
    title="Exact logical error rates for magic state cultivation",
    authors="K. H. Wan, A. Zapirain",
    journal="arXiv:2609.18922 (2026)",
    drawn=(
        "The circuit for d = 3, with S gates instead of T gates",
        lambda: stim.Circuit((CIRCUITS / "unitary_d3_p0.001.stim").read_text(encoding="utf-8")),
    ),
    items=[
        Item(
            f"Cultivation with T gates, distance {d}",
            build=cultivation,
            options={"postselect": "detectors", "method": "sectors"},
            quick={"p": 0.002},
        )
        for d in (3, 5)
    ],
    errors="The published values are exact, so the whole error is ours. No interval fits into an exact number: so each one alone "
    "stays OPEN, however close ours is.",
)
