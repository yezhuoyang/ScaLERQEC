"""Floquet codes on hyperbolic surfaces (Higgott and Breuckmann 2024).

The smallest one lives on the Bolza surface, which has two holes: 16 qubits, 24 pairs, six faces
with eight corners. A finer tiling of the same surface has l^2 times as many qubits, the same 4
logical qubits and a larger distance. The result is the probability that any of the logical qubits
fails in the whole experiment, averaged over the two bases.
"""

import math

from compare import Item, Ours, Study
from s2108_10457 import with_cx

from scalerqec import EM3NoiseModel, NoiseModel, codes, logical_error_rate


def bolza():
    """The partner of every qubit by the colour of the pair: two rings of eight qubits, joined by
    spokes.
    """
    partner = [{}, {}, {}]
    for i in range(8):
        for a, b, colour in (
            (i, (i + 1) % 8, i % 2),
            (8 + i, 8 + (i + 3) % 8, 1 - i % 2),
            (i, 8 + i, 2),
        ):
            partner[colour][a], partner[colour][b] = b, a
    return partner


def finer(partner, size):
    """Every qubit is a triangle, and its corners are the three faces that meet there.

    Divide each triangle into size^2 smaller ones.

    A point of a triangle has three coordinates with the sum `size`. The one of the colour c is 0 on
    the side to the partner of colour c. The faces of the new code are all these points, and its
    pairs are the small triangles that share a side. A pair always has one qubit of each half, and
    with ancillas the first gate is the one of half 0.
    """
    sides = {}
    for q in partner[0]:
        for i in range(size):
            for j in range(size - i):
                k = size - 1 - i - j
                small = [[(i + 1, j, k), (i, j + 1, k), (i, j, k + 1)]]
                if k:
                    small.append([(i, j + 1, k), (i + 1, j, k), (i + 1, j + 1, k - 1)])
                for corners in small:
                    for x in corners:
                        a, b = sorted(set(corners) - {x})
                        outside = [c for c in range(3) if a[c] == b[c] == 0]
                        home = (outside[0], min(q, partner[outside[0]][q])) if outside else q
                        half = (q + q // 8 + (corners is not small[0])) % 2
                        sides.setdefault((home, a, b), []).append((q, corners[0], half))
    number = {x: n for n, x in enumerate(sorted({x for pair in sides.values() for x in pair}))}
    # the colours as in the files of the authors
    turn, shift = 2 if size % 3 == 2 else 1, 2 if size % 3 == 0 else 0
    layers = [[], [], []]
    for (_, a, b), pair in sides.items():
        colour = (shift - turn * (a[1] + 2 * a[2] + b[1] + 2 * b[2])) % 3
        layers[colour].append({number[x]: "XYZ"[colour] for x in pair})
    return codes.MeasurementCode(layers, coordinates={n: (x[2], 0) for x, n in number.items()})


def circuit(noise, size, rounds, basis, p):
    code, steps = finer(bolza(), size), 3 * rounds
    memory = code.memory(steps, basis, final=basis)
    if noise == "EM3":
        return EM3NoiseModel(p, p_reset=p / 2, p_meas=p / 2).apply(memory)
    # SD6, but waiting has no noise
    return NoiseModel(p).apply(with_cx(code, memory, steps, {"X": "H", "Z": "V"}[basis]))


def mean(circuits):
    """The average of the logical error rates, with its interval."""
    found = [
        logical_error_rate(c, decoder="pymatching", rel_err=0.04, seconds=60, workers=1)
        for c in circuits
    ]
    value = sum(x.ler for x in found) / len(found)
    down, up = (
        math.hypot(*errors) / len(found)
        for errors in ([x.ler - x.low for x in found], [x.high - x.ler for x in found])
    )
    return Ours(value, value - down, value + up, " and ".join(sorted({x.method for x in found})))


def both_bases(noise, size, rounds, p):
    return [circuit(noise, size, rounds, basis, p) for basis in "XZ"]


def of_both_bases(noise, size, rounds, p):
    return mean(both_bases(noise, size, rounds, p))


def one_patch(d, p):
    code = codes.planar_honeycomb_code(2 * d, 3 * d)
    noise = EM3NoiseModel(p, p_reset=p / 2, p_meas=p / 2)
    return [noise.apply(code.memory(192, basis, final=basis)) for basis in "XY"]


def patches(d, p):
    """The probability that any of 32 patches fails, from the average over the two logical operators
    of one patch.
    """
    one = mean(one_patch(d, p))
    return Ours(*(1 - (1 - x) ** 32 for x in (one.value, one.low, one.high)), one.how)


study = Study(
    paper="2308.03750",
    title="Constructions and performance of hyperbolic and semi-hyperbolic Floquet codes",
    authors="O. Higgott, N. P. Breuckmann",
    journal="PRX Quantum 5, 040327 (2024)",
    drawn=(
        "A patch of the planar honeycomb code, with direct measurements of pairs",
        lambda: one_patch(2, 0.001)[0],
    ),
    others=1,
    items=[
        Item("Bolza surface, EM3 and SD6, 16 rounds", measure=of_both_bases, counted=both_bases),
        Item("32 patches of the planar honeycomb code, EM3", measure=patches, counted=one_patch),
    ],
)
