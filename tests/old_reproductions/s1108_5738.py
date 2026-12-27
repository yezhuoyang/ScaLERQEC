"""The circuits of 1108.5738 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np

from scalerqec import codes


def square_octagon_faces(d):
    """The faces as {step: qubit}, where step is the number of the corner, from the top to the
    bottom and from left to right.

    The qubits lie in rows, two and two next to each other. Rows 2 r and 2 r + 1 are the same and
    have r + 1 pairs, which are the sides of squares. The last row is single, and one qubit at its
    end is cut off.
    """
    half = (d - 1) // 2
    left = [2 * (half - r) for r in range(half + 1)]  # the column of the first pair
    rows = [(2 * r + s, r) for r in range(half + 1) for s in range(2 if r < half else 1)]
    places = [(row, left[r] + 4 * j + i) for row, r in rows for j in range(r + 1) for i in (0, 1)]
    places.remove((d - 1, 4 * half + 1) if half % 2 else (d - 1, 0))
    faces = [
        [(2 * r + s, left[r] + 4 * j + i) for s in (0, 1) for i in (0, 1)]
        for r in range(half)
        for j in range(r + 1)
    ]
    octagon = [(-1, 2), (-1, 3), (0, 1), (0, 4), (1, 1), (1, 4), (2, 2), (2, 3)]
    # an octagon between two pairs, and at every second row one more at the left or right end
    for r in range(half + 1):
        for j in range(r) if r == half else range(-1, r) if r % 2 == 0 else range(r + 1):
            faces.append([(2 * r + row, left[r] + 4 * j + column) for row, column in octagon])
    return [
        {step: places.index(place) for step, place in enumerate(face, 1) if place in places}
        for face in faces
    ]


def square_octagon_code(d):
    faces = square_octagon_faces(d)
    h = np.zeros((len(faces), (d + 1) ** 2 // 2 - 1), np.uint8)
    for row, face in zip(h, faces):
        row[list(face.values())] = 1
    return codes.CheckMatrices(h, h.copy())


def perfect_syndrome(d, p):
    return square_octagon_code(d).code_capacity(f"X_ERROR({p})", basis="Z")


def noisy_syndromes(d, p):
    return square_octagon_code(d).phenomenological(
        rounds=d, data=f"X_ERROR({p})", readout=p, basis="Z"
    )
