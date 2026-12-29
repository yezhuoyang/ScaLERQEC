"""Inplace access to the surface code Y basis (Gidney 2024): preparing and measuring logical Y,
compared to logical X and Z.

The noise is SI1000. The round of the first two experiments is a program in LogicalQ, `patches.py`,
with CZ gates and four layers of H gates as in the paper: the usual memory for d rounds, and three
rounds between perfect measurements of the checks and of logical X, Y or Z.

The third experiment is the subject of the paper. A patch of the surface code is prepared in an
eigenstate of logical Y and measured in this basis after d rounds: in the new way, with boundaries
that change (Y), or by folding the patch (Y_folded). These circuits have several forms of the patch
and transitions between them. They are not built here: the script downloads the ones that the author
has published.
"""

import functools
import io
import urllib.request
import zipfile

import stim
from compare import Item, Study
from noises import noise_of
from patches import MirroredRoundCZ, MirroredRoundY

from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import memory_program

PAPER = "2302.07395"


one_round = functools.lru_cache(maxsize=8)(MirroredRoundCZ)
one_round_y = functools.lru_cache(maxsize=8)(MirroredRoundY)


@functools.lru_cache(maxsize=16)
def program_of(basis, d):
    """The proof is about every number of rounds."""
    return memory_program(MirroredRoundCZ, basis)(d, d)


def memory(basis, d) -> Trial:
    return program_of(basis, d).trial(unproved=True)


def three_rounds(basis, d) -> Trial:
    if basis == "Y":
        return one_round_y(d).memory(3, unproved=True)
    return one_round(d).memory(3, basis, unproved=True)


def strength(p):
    return noise_of(PAPER)(p=p)


@functools.cache
def published():
    with urllib.request.urlopen(
        "https://zenodo.org/records/7487893/files/circuits.zip", timeout=60
    ) as answer:
        return zipfile.ZipFile(io.BytesIO(answer.read()))


def logical_y(experiment, d, p):
    """Before and after the d rounds, the patch has changed boundaries for d // 2 more rounds."""
    start = (
        f"r={d},d={d},p={p},noise=SI1000,b={experiment},rb={d // 2 if experiment == 'Y' else 0},"
    )
    (name,) = [name for name in published().namelist() if name.split("/")[-1].startswith(start)]
    return stim.Circuit(published().read(name).decode())


matching = dict(
    decoder="correlated",
    tolerance=0.2,
    why="The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another "
    "implementation of this idea.",
)
study = Study(
    paper=PAPER,
    title="Inplace access to the surface code Y basis",
    authors="C. Gidney",
    journal="Quantum 8, 1310 (2024)",
    items=[
        Item("Memory of logical X and Z", build=memory, noise=strength, **matching),
        Item(
            "Three rounds between perfect measurements",
            build=three_rounds,
            noise=strength,
            decoder="correlated",
            tolerance=0.2,
            why=matching["why"]
            + " At d=3 and p=0.001 it fails 12 to 25 % more often than published, also when it decodes the published "
            "circuits without ScaLERQEC.",
        ),
        Item("Memory of logical Y, with the published circuits", build=logical_y, **matching),
    ],
)
