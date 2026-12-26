"""Magic state factories: distillation as a sequence of surgeries in a `Program`.

.. code-block:: python

    from scalerqec import Program, SD6NoiseModel, codes, diagnose, distill, logical_error_rate

    p = Program()
    distill(p, "15-to-1", codes.surface_code(3), rounds=3)
    answer = logical_error_rate(p, noise=SD6NoiseModel(0.0002))
    print(answer.ler, answer.kept)       # the error of the state that comes out, and how often the factory succeeds
    print(p.cost())                      # qubits and time steps

**The protocol** is a list of products of Z operators, such as "Z1ZZ1" on five blocks. For each of them, a block with a noisy magic state is joined to the
blocks of the product by lattice surgery and then measured in the X basis. This turns the product by the angle of the magic state (Litinski,
arXiv:1808.02892). In the end the checked blocks are measured in the X basis. A wrong outcome there, which only faults can cause, discards the state. A protocol that you write
down yourself works in the same way: `distill` does not know what it should do, and `Program.circuit` proves what it does.

**What is simulated.** The magic states are S|+> in place of T|+>, because the circuit must consist of Clifford gates. All parts of the factory are the same for both: the blocks,
the surgeries, the injection by a single physical qubit with all its errors, and the checks. Z errors of the magic states go the same way, too. One thing differs. A wrong outcome of a
surgery leads to a wrong correction, which is Z for S and S for T. The checks see Z always, and S only in half of the cases, but S also does half the harm. So the numbers are close
to those of a factory for T, and no bound for it. The leakage simulator (`scalerqec.leakage`) has true T gates for small circuits.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .logical import Block, Program
from .QEC.ldpc import CheckMatrices

__all__ = ["PROTOCOLS", "distill"]

# Every column is a product: a letter Z or 1 for each block, first the outputs, then the blocks that are checked.
PROTOCOLS: dict[str, tuple[int, str]] = {  # the number of outputs, and the products
    "7-to-1": (1, "1Z11 11Z1 111Z ZZZ1 ZZ1Z Z1ZZ 1ZZZ"),  # the Steane code. It is for S states only
    "15-to-1": (1, "1Z111 11Z11 111Z1 1111Z 1ZZZ1 1ZZ1Z 1Z1ZZ 11ZZZ ZZZ11 ZZ1Z1 ZZ11Z Z1ZZ1 Z1Z1Z Z11ZZ ZZZZZ"),  # Bravyi and Kitaev, quant-ph/0403025
    "20-to-4": (  # Bravyi and Haah, arXiv:1209.2426, in the form of Litinski, arXiv:1905.06903
        4,
        "1111Z11 11111Z1 111111Z 1111ZZZ Z111ZZ1 Z1111ZZ Z111Z1Z 1Z11ZZ1 1Z11Z1Z 1Z111ZZ 11Z1ZZ1 11Z1Z1Z 11Z11ZZ 111ZZZ1 111ZZ1Z 111Z1ZZ ZZZZZ11 ZZZZ1Z1 ZZZZ11Z ZZZZZZZ",
    ),
}


def distill(
    p: Program,
    protocol: str | tuple[int, str | Sequence[str]],
    code: CheckMatrices,
    *,
    rounds: int,
    output: CheckMatrices | None = None,
    magic: Callable[[], Block] | None = None,
    name: str = "",
    postselect: bool = True,
) -> list[Block]:
    """Adds a distillation to a program, and returns the blocks with the distilled states.

    Args:
        protocol: "7-to-1", "15-to-1", "20-to-4", or the number of outputs and the products, as in `PROTOCOLS`.
        code: The code of the checked blocks and of the magic states: any code with one logical qubit.
        rounds: So many rounds has every surgery. A wrong outcome of one is a fault in as many rounds.
        output: The code of the outputs, if it is another one. It should be larger: nothing checks the errors of the outputs themselves.
        magic: A function that makes a block with a magic state in `p` and returns it. By default a physical qubit brings the state
            (``p.block(code, "S")``). For a second level, it is a distillation: ``lambda: distill(p, "15-to-1", small, rounds=3)[0]``.
        name: Goes in front of the names of the blocks.
        postselect: Whether a shot is discarded if a check is wrong (`Program.postselect` with "outcomes"). The logical error rate is then that of the others.
    """
    outputs, products = PROTOCOLS[protocol] if isinstance(protocol, str) and protocol in PROTOCOLS else protocol if isinstance(protocol, tuple) else (0, "")
    products = products.split() if isinstance(products, str) else list(products)
    width = len(products[0]) if products else 0
    if not products or not 0 < outputs <= width or any(len(x) != width or {*x} - {*"1Z"} or "Z" not in x for x in products):
        raise ValueError(f"a protocol is one of {', '.join(PROTOCOLS)}, or a number of outputs and products such as (1, 'ZZ1 1ZZ'), not {protocol!r}")
    blocks: dict[int, Block] = {}
    names = [name + (f"out{i}" if outputs > 1 else "out") if i < outputs else f"{name}check{i - outputs}" for i in range(width)]

    def factors(product: str) -> list[int]:
        return [i for i, letter in enumerate(product) if letter == "Z"]

    def first(product: str) -> tuple[int, int]:
        """Products without an output come first, so that the outputs wait for a short time only. Those of a single block are no surgery if the state can be made there."""
        return sum(i < outputs for i in factors(product)), len(factors(product)) > 1

    for product in sorted(products, key=first):
        mine = factors(product)
        if len(mine) == 1 and mine[0] >= outputs and mine[0] not in blocks and magic is None:
            blocks[mine[0]] = p.block(code, "S", names[mine[0]])
            continue
        for i in mine:
            if i not in blocks:
                blocks[i] = p.block((output or code) if i < outputs else code, "+", names[i])
        state = magic() if magic else p.block(code, "S", f"{name}magic")
        p.surgery("Z" * (len(mine) + 1), *(blocks[i] for i in mine), state, rounds=rounds)
        p.measure(state, "X")
    for i in range(outputs, width):
        if i in blocks:
            p.measure(blocks[i], "X")
    if postselect:
        p.postselect("outcomes")
    return [blocks[i] for i in range(outputs) if i in blocks]
