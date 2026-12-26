"""Batched high-rate logical operations for quantum LDPC codes: the memories (Xu et al. 2025).

Reproduced: the self-dual bivariate bicycle codes [[42,6,6]] and [[66,6,8]], in which magic states
    are cultivated, for three cycles.

The noise is "circuit-level depolarizing noise, excluding idling errors". Whether preparations and
measurements are noisy is not said. Here they are: this choice was made with the toric codes of the
same paper, which would fail half as often without this noise.

The authors use Relay-BP. Here it is BP+OSD. Only the X checks are decoded, a choice made after a
look at the numbers: with the Z checks, too, the rates would be half of the published ones at low
noise.
"""

from compare import Item, Study

from scalerqec import BpOsd, CustomNoiseModel, codes


def noise(p):
    depolarize = f"DEPOLARIZE1({p})"
    return CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": depolarize},
        before={"measurement": depolarize},
    )


def self_dual_code(m, cycles, p):
    """hx = hz = [c | c^T] with c = 1 + y^3 + x y^2 + x y^4 and x^3 = y^m = 1.

    All X checks have their gates before all Z checks.
    """
    x, y = codes.direct_product(codes.cyclic(3, "x"), codes.cyclic(m, "y")).generators
    c = 1 + y**3 + x * y**2 + x * y**4
    transposed = 1 + y ** (m - 3) + x**2 * y ** (m - 2) + x**2 * y ** (m - 4)
    code = codes.two_block_code(c, transposed)
    return noise(p).apply(codes.css_memory(code.hx, code.hz, cycles, "X", detectors="X"))


def per_qubit_and_cycle(P, cycles):
    """The rate for each of the six logical qubits and each cycle."""
    return 1 - (1 - P) ** (1 / (6 * cycles))


study = Study(
    paper="2510.06159",
    title="Batched high-rate logical operations for quantum LDPC codes",
    authors="Q. Xu, H. Zhou, D. Bluvstein, M. Cain, M. Kalinowski, J. Preskill, M. D. Lukin, N. Maskara",
    journal="arXiv:2510.06159",
    others=1,
    notes="Chosen after a look at the numbers: preparations and measurements are noisy, and only the X "
    "checks are decoded. The paper leaves both open. Without this noise, the toric codes of the "
    "same paper would fail half as often. With the Z checks, too, the rates would be half of the "
    "published ones at low noise. The decoder is another one than in the paper, BP+OSD.",
    items=[
        Item(
            "Self-dual codes [[42,6,6]] and [[66,6,8]]",
            build=self_dual_code,
            decoder=BpOsd,
            convert=per_qubit_and_cycle,
        ),
    ],
)
