"""Localized statistics decoding (Hillmann, Berent, Quintavalle, Eisert, Wille and Roffe, Nature
Communications 16 (2025)).

Reproduced: the logical error rates of BP+LSD and BP+OSD for bivariate bicycle codes and surface
codes with circuit noise, and for a generalized hypergraph product code with one layer of noise. The
authors have published the numbers of shots and failures.

The decoders are those of the authors, from their package ldpc. They get all errors of the circuit,
with the detectors of one basis for the bicycle codes, and of both for the surface code. The
settings are those in the data files or, where these have none (surface codes), in the text: 30
iterations and the factor 0.625.

The memory of the surface code is a program in LogicalQ. It has the errors of the circuit of Stim, which the
authors used, with the same probabilities.

Left out: LSD of higher orders for the bicycle codes, because BpLsdDecoder of ldpc 2.4.1 crashes
there for the orders 16 and 128.
"""

from functools import lru_cache, partial

import numpy as np
from compare import Choice, Item, Study
from ldpc import BpLsdDecoder, BpOsdDecoder
from noises import noise_of
from scipy.sparse import csc_matrix

from scalerqec import CustomNoiseModel, codes
from scalerqec.logicalq import Trial
from scalerqec.logicalq.rounds import SurfaceRoundH, memory_program

PAPER = "2406.18655"
memory_of = lru_cache(maxsize=8)(memory_program(SurfaceRoundH, tick=False))
BICYCLES = {
    72: "[[72,12,6]]",
    90: "[[90,8,10]]",
    108: "[[108,8,10]]",
    144: "[[144,12,12]]",
    288: "[[288,12,18]]",
}


def bicycle_memory(code, rounds, p):
    """The circuit of Gong et al. (arXiv:2403.18901): that of Bravyi et al., but a data qubit is
    idle only once in a round.
    """
    once = f"DEPOLARIZE1({p})"
    noise = CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": f"FLIP({p})"},
        before={"measurement": f"FLIP({p})"},
        idle={"two-qubit gate": once, "any": ""},  # none in the step in which no gates happen
    )
    circuit = (
        codes.bicycle_code(BICYCLES[code])
        .memory(rounds, "Z", detectors="Z", ideal="end")
        .flattened()
    )
    noisy = noise.apply(circuit)
    # The authors write the second half of the idle noise into the beginning of the next round, so
    # the last round has none.
    noisy.pop(max(i for i, operation in enumerate(noisy) if operation.name == "DEPOLARIZE1"))
    return noisy


def surface_memory(d) -> Trial:
    return memory_of(d, d).trial(unproved=True)


def surface_noise(p):
    return noise_of(PAPER, "surface codes")(p=p)


def product_code(p):
    """[[882,48,16]] with depolarizing noise, seen by the X checks alone.

    The code is a lifted product of a 7 x 7 matrix, of which every row is a shift of the first, and
    1 + x + x^6, with x^63 = 1.
    """
    (x,) = codes.cyclic(63).generators
    row = [x**27, 0, 0, 1, x**18, x**27, 1]
    matrix = [[row[(j - i) % 7] for j in range(7)] for i in range(7)]
    return codes.lifted_product(matrix, [[1 + x + x**6]]).code_capacity(
        f"DEPOLARIZE1({p})", basis="X"
    )


class FromLdpc:
    """A decoder of the package ldpc for all errors of a stim.DetectorErrorModel.

    Errors that flip the same detectors and observables are one error: the model can have them
    several times, divided into different parts, and belief propagation would suffer from it.
    """

    def __init__(self, kind, options, model):
        chances = {}
        for error in model.flattened():
            if error.type == "error":
                flipped = set()
                for target in error.targets_copy():
                    if not target.is_separator():
                        flipped ^= {str(target)}  # it can be in two parts of an error
                p, q = error.args_copy()[0], chances.get(frozenset(flipped), 0)
                chances[frozenset(flipped)] = p + q - 2 * p * q
        checks, logical = (
            np.zeros((model.num_detectors, len(chances)), np.uint8),
            np.zeros((model.num_observables, len(chances)), np.uint8),
        )
        for column, flipped in enumerate(chances):
            for target in flipped:
                (checks if target[0] == "D" else logical)[int(target[1:]), column] = 1
        self.checks, self.logical, self.chances = (
            csc_matrix(checks),
            csc_matrix(logical),
            np.array(list(chances.values())),
        )
        options = {"bp_method": "minimum_sum", "schedule": "parallel", **options}
        self.decoder = kind(self.checks, error_channel=list(self.chances), **options)

    def decode(self, shot):
        return self.logical @ self.decoder.decode(shot) % 2

    def decode_batch(self, shots):
        return np.array([self.decode(shot) for shot in np.asarray(shots, np.uint8)], np.uint8)


def lsd(iterations, scale, method="lsd_cs"):
    """BP+LSD: `iterations` of belief propagation with this scaling factor, then localized
    statistics of some order.
    """

    def decoder(order=0):
        options = {
            "max_iter": iterations,
            "ms_scaling_factor": scale,
            "lsd_method": method if order else "lsd_0",
            "lsd_order": order,
        }
        return partial(FromLdpc, BpLsdDecoder, options)

    return decoder


def osd(iterations, scale):
    """BP+OSD: `iterations` of belief propagation with this scaling factor, then OSD-0 or the
    exhaustive search of some order.

    This is not `BpOsd` of ScaLERQEC, which always tries whether one more error makes the solution
    more likely, also with order=0. OSD-0 does not, and has about twice as many failures here.
    """

    def decoder(order=0):
        options = {
            "max_iter": iterations,
            "ms_scaling_factor": scale,
            "osd_method": "osd_e" if order else "osd_0",
            "osd_order": order,
        }
        return partial(FromLdpc, BpOsdDecoder, options)

    return decoder


def either(kind, order):
    return {"bposd": osd(30, 0.625), "bplsd": lsd(30, 0.625, "lsd_e")}[kind](order)


study = Study(
    paper=PAPER,
    title="Localized statistics decoding for quantum low-density parity-check codes",
    authors="T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille, J. Roffe",
    journal="Nature Communications 16 (2025)",
    choices=[
        Choice(
            "The main figure is decoded with 30 iterations and the factor 1. The paper and its files name several settings. "
            "These are the ones of a second file of the authors, which has the same rates as the figure at all 21 points that are in both.",
            "With 4 iterations and the factor 0.625, our rates are 2.1 times the published ones.",
            looked=True,
            about=["numbers of the main figure"],
        )
    ],
    notes="For [[882,48,16]], p is the strength of depolarizing noise, as in the data file.",
    items=[
        Item(
            "Bicycle codes, BP+LSD, main figure",
            build=bicycle_memory,
            decoder=lsd(30, 1.0),
            quick={"code": 72, "rounds": 6, "p": 0.004},
        ),
        Item(
            "Bicycle codes, BP+LSD, 30 iterations",
            build=bicycle_memory,
            decoder=lsd(30, 1.0),
            quick={"code": 72, "rounds": 6, "order": 0, "p": 0.004},
        ),
        Item(
            "Surface code, BP+OSD",
            build=surface_memory,
            noise=surface_noise,
            decoder=osd(30, 0.625),
        ),
        Item(
            "Surface code, BP+LSD",
            build=surface_memory,
            noise=surface_noise,
            decoder=lsd(30, 0.625),
        ),
        Item("[[882,48,16]], one layer of noise", build=product_code, decoder=either),
    ],
)
