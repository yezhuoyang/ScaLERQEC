"""Batched high-rate logical operations for quantum LDPC codes: the memories (Xu et al. 2025).

Measured again: the self-dual bivariate bicycle codes [[42,6,6]] and [[66,6,8]], in which magic states
    are cultivated, for three cycles.

The noise is "circuit-level depolarizing noise, excluding idling errors". Whether preparations and
measurements are noisy is not said. Here they are.

The authors use Relay-BP. Here it is BP+OSD, and only the X checks are decoded.
"""

from functools import lru_cache

from compare import Choice, Item, Study
from noises import noise_of

from scalerqec import BpOsd
from scalerqec.logicalq import Trial, code
from scalerqec.logicalq.rounds import checks_round, memory_program

PAPER = "2510.06159"
SELF_DUAL = code("""
    -- The X checks and the Z checks are on the same qubits, so a Hadamard gate on every qubit is a logical gate.

    code SelfDual (m d : ℕ) ⊨ ⟦6·m, 6, d⟧, weight ≤ 8, CSS ≔
      ⟨X: [cᵀ | c], Z: [cᵀ | c]⟩
      where x, y ∈ ℤ₃ × ℤ[m], c = 1 + y³ + x·y² + x·y⁴
""")
DISTANCE = {7: 6, 11: 8}


@lru_cache(maxsize=4)
def memory_of(m):
    """All X checks have their gates before all Z checks."""
    every_check = checks_round(SELF_DUAL(m, DISTANCE[m]), schedule=None)
    return memory_program(every_check, "X", detectors="X")


def self_dual_code(m, cycles) -> Trial:
    """Only the X checks are detectors."""
    return memory_of(m)(cycles).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


def per_qubit_and_cycle(P, cycles):
    """The rate for each of the six logical qubits and each cycle."""
    return 1 - (1 - P) ** (1 / (6 * cycles))


study = Study(
    paper=PAPER,
    title="Batched high-rate logical operations for quantum LDPC codes",
    authors="Q. Xu, H. Zhou, D. Bluvstein, M. Cain, M. Kalinowski, J. Preskill, M. D. Lukin, N. Maskara",
    journal="arXiv:2510.06159",
    others=1,
    choices=[
        Choice(
            "Preparations and measurements have noise.",
            "Without this noise, the toric codes of the same paper would fail half as often.",
            looked=True,
        ),
        Choice(
            "Only the X checks are decoded.",
            "With the Z checks, too, the rates would be half of the published ones at low noise.",
            looked=True,
        ),
    ],
    notes="The decoder is another one than in the paper, BP+OSD.",
    items=[
        Item(
            "Self-dual codes [[42,6,6]] and [[66,6,8]]",
            build=self_dual_code,
            noise=noise,
            decoder=BpOsd,
            convert=per_qubit_and_cycle,
        ),
    ],
)
