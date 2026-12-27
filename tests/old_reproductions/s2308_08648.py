"""The circuits of 2308.08648 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import CustomNoiseModel, codes

CLASSICAL = {
    "[[625,25,6]]": "1 7 8 10 | 5 6 11 19 | 0 7 13 18 | 0 2 14 15 | 12 16 17 19 | 4 8 15 19 | 5 13 "
    "15 17 | 2 3 7 11 | 5 9 10 14 | "
    "0 4 6 9 | 6 10 12 18 | 1 2 4 17 | 11 14 16 18 | 1 3 12 13 | 3 8 9 16",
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


def memory(code, cycles, p):
    """Only the Z checks are decoded, and the first state and the last measurements are perfect."""
    return noise(p).apply(
        hypergraph_product(code).memory(cycles, "Z", detectors="Z", ideal="start end")
    )
