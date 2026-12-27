"""Families of codes as they were written with NumPy before LogicalQ. Only for tests: a second way to the same matrices."""

import numpy as np

from scalerqec.codes import CheckMatrices, hypergraph_product


def patch(height, width, sides="X"):
    """A rectangle of the rotated surface code. Above and below it are Z checks, on its left and right those of type `sides`."""
    rows = {"X": [], "Z": []}
    # The gates to the corners of a face, at steps 1 to 4: lower right, and so on.
    order = {"X": ((1, 1), (0, 1), (1, 0), (0, 0)), "Z": ((1, 1), (1, 0), (0, 1), (0, 0))}
    faces = {"X": [], "Z": []}
    for r in range(-1, height):
        for c in range(-1, width):
            kind = ("ZX" if sides == "X" else "XZ")[(r + c) % 2]
            at_top_or_bottom, at_side = r in (-1, height - 1), c in (-1, width - 1)
            if (at_top_or_bottom and (kind == "X" or at_side)) or (at_side and kind != sides):
                continue
            row = [0] * (height * width)
            for step, (down, right) in enumerate(order[kind], 1):
                if 0 <= r + down < height and 0 <= c + right < width:
                    row[(r + down) * width + c + right] = step
            rows[kind].append(row)
            faces[kind].append((c + 0.5, r + 0.5))
    x, z = np.array(rows["X"]), np.array(rows["Z"])
    data = [(c, r) for r in range(height) for c in range(width)]
    where = np.array([*data, *faces["X"], *faces["Z"]])
    return CheckMatrices((x > 0).astype(np.uint8), (z > 0).astype(np.uint8), (x, z), where)


def surface(a, b):
    return patch(a, b)


def stability(a, b):
    return patch(a, b, "Z")


def planar(a, b):
    """The hypergraph product of two repetition codes."""
    chain = [np.eye(n, dtype=np.uint8)[:-1] + np.eye(n, k=1, dtype=np.uint8)[:-1] for n in (a, b)]
    return hypergraph_product(*chain)


def toric(a, b):
    """The hypergraph product of two rings."""
    ones = [np.eye(n, dtype=np.uint8) for n in (a, b)]
    return hypergraph_product(*((one + np.roll(one, 1, axis=1)) % 2 for one in ones))
