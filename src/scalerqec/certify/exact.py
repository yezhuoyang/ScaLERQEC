"""Exact logical error rates for models with few detectors.

Lean computes the joint distribution of everything a decoder sees and of the observable from the
noisy circuit, and adds up the entries where the decoder is wrong. This works for every decoder,
because its answers are a finite table.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .model import Edge, Program, effects

MOST_BITS = 17  # detectors that the decoder looks at, plus observables
_LANE_BITS, _SCALE_BITS, _FACTOR_BITS, _WEIGHT_BITS = 120, 60, 59, 32


def every_syndrome(n: int) -> np.ndarray:
    """All syndromes of ``n`` detectors; row ``s`` holds the bits of the number ``s``."""
    bits: np.ndarray = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    return bits.astype(np.uint8)


def explained(columns: Iterable[int], n: int) -> np.ndarray:
    """Which of the ``2**n`` syndromes are sums of the given columns. Column and syndrome are bit
    masks.
    """
    span = np.zeros(1, dtype=np.int64)
    known = np.zeros(2**n, dtype=bool)
    known[0] = True
    for column in columns:
        if not known[column]:
            span = np.r_[span, span ^ column]
            known[span] = True
    return known


def possible(program: Program, look: list[int]) -> np.ndarray:
    """Which syndromes on the detectors ``look`` can be caused by faults of the circuit."""
    names = [1 << look.index(d) if d in look else 0 for d in range(len(program.detectors))]
    return explained(
        {e for _, e in effects(program, names + [0] * len(program.observables))}, len(look)
    )


def table_text(answers: np.ndarray) -> str:
    """The answers for all syndromes, one row each: a line with a hexadecimal number for each
    observable.
    """
    columns = np.asarray(answers, dtype=np.uint8).T
    packed = (np.packbits(c, bitorder="little").tobytes() for c in columns)
    return "".join(f"{int.from_bytes(p, 'little'):x}\n" for p in packed)


def read_table(text: str, n: int) -> np.ndarray:
    """The answers for all syndromes of ``n`` detectors, from the text that :func:`table_text`
    wrote.
    """
    size = 2**n
    columns = []
    for line in text.split():
        packed = np.frombuffer(int(line, 16).to_bytes((size + 7) // 8, "little"), dtype=np.uint8)
        columns.append(np.unpackbits(packed, count=size, bitorder="little"))
    return np.array(columns, dtype=np.uint8).T


def layout_text(
    look: list[int],
    edges: list[Edge],
    rest: list[Edge],
    forest: list[int],
    weight_bits: int = _WEIGHT_BITS,
) -> str:
    """The file for ``exact_circuit``: the detectors to look at, the number format, and the matching
    graph.
    """
    lines = ["exact 2"]

    def put(*values: int) -> None:
        lines.append(" ".join(f"{x:x}" for x in values))

    put(*look)
    put(_LANE_BITS, _SCALE_BITS, _FACTOR_BITS, weight_bits)
    for part in (edges, rest):
        put(len(part))
        for e in part:
            put(e.weight, sum(1 << d for d in e.detectors), sum(1 << o for o in e.observables))
    put(*forest)
    return "\n".join(lines) + "\n"
