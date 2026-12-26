"""Magic states: factories that distill them, as a sequence of surgeries in a `Program`, and
cultivation, which lets a single one grow.

.. code-block:: python

    from scalerqec import Program, SD6NoiseModel, codes, diagnose, distill, logical_error_rate

    p = Program()
    distill(p, "15-to-1", codes.surface_code(3), rounds=3)
    answer = logical_error_rate(p, noise=SD6NoiseModel(0.0002))
    print(answer.ler, answer.kept)       # the error of the state that comes out, and how often the factory succeeds
    print(p.cost())                      # qubits and time steps

**The protocol** is a list of products of Z operators, such as "Z1ZZ1" on five blocks. For each of
them, a block with a noisy magic state is joined to the blocks of the product by lattice surgery and
then measured in the X basis. This turns the product by the angle of the magic state (Litinski,
arXiv:1808.02892). In the end the checked blocks are measured in the X basis. A wrong outcome there,
which only faults can cause, discards the state. A protocol that you write down yourself works in
the same way: `distill` does not know what it should do, and `Program.circuit` proves what it does.

**What is simulated.** The magic states are S|+> in place of T|+>, because the circuit must consist
of Clifford gates. All parts of the factory are the same for both: the blocks, the surgeries, the
injection by a single physical qubit with all its errors, and the checks. Z errors of the magic
states go the same way, too. One thing differs. A wrong outcome of a surgery leads to a wrong
correction, which is Z for S and S for T. The checks see Z always, and S only in half of the cases,
but S also does half the harm. So the numbers are close to those of a factory for T, and no bound
for it. The leakage simulator (`scalerqec.leakage`) has true T gates for small circuits.

**Cultivation** (Gidney, Shutty and Jones, arXiv:2409.17595) needs no other magic states. One
physical qubit brings the state into a small color code, and the logical operator whose value it has
is measured by a cat state, twice. Then the code grows, and the larger one is checked in the same
way. Any detection event discards the shot:

.. code-block:: python

    p = Program()
    cultivate(p, (3, 5))                 # T|+> in the color code with d = 3, then d = 5
    print(logical_error_rate(p, noise=SD6NoiseModel(0.001)))

These are true T gates, and the sums over all faults that `logical_error_rate` uses for them
(`scalerqec.rare.sectors`) reach error rates that no sampling can reach.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any

from .logical import Block, Program
from .QEC.families import color_code
from .QEC.ldpc import CheckMatrices, css_code

__all__ = ["PROTOCOLS", "cultivate", "distill"]

# Every column is a product: a letter Z or 1 for each block, first the outputs, then the blocks that
# are checked.
PROTOCOLS: dict[str, tuple[int, str]] = {  # the number of outputs, and the products
    "7-to-1": (1, "1Z11 11Z1 111Z ZZZ1 ZZ1Z Z1ZZ 1ZZZ"),  # the Steane code. It is for S states only
    # Bravyi and Kitaev, quant-ph/0403025
    "15-to-1": (
        1,
        "1Z111 11Z11 111Z1 1111Z 1ZZZ1 1ZZ1Z 1Z1ZZ 11ZZZ ZZZ11 ZZ1Z1 ZZ11Z Z1ZZ1 Z1Z1Z Z11ZZ ZZZZZ",
    ),
    "20-to-4": (  # Bravyi and Haah, arXiv:1209.2426, in the form of Litinski, arXiv:1905.06903
        4,
        "1111Z11 11111Z1 111111Z 1111ZZZ Z111ZZ1 Z1111ZZ Z111Z1Z 1Z11ZZ1 1Z11Z1Z 1Z111ZZ 11Z1ZZ1 "
        "11Z1Z1Z 11Z11ZZ 111ZZZ1 111ZZ1Z 111Z1ZZ ZZZZZ11 ZZZZ1Z1 ZZZZ11Z ZZZZZZZ",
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
        protocol: "7-to-1", "15-to-1", "20-to-4", or the number of outputs and the products, as in
            `PROTOCOLS`.
        code: The code of the checked blocks and of the magic states: any code with one logical
            qubit.
        rounds: So many rounds has every surgery. A wrong outcome of one is a fault in as many
            rounds.
        output: The code of the outputs, if it is another one. It should be larger: nothing checks
            the errors of the outputs themselves.
        magic: A function that makes a block with a magic state in `p` and returns it. By default a
            physical qubit brings the state (``p.block(code, "S")``). For a second level, it is a
            distillation: ``lambda: distill(p, "15-to-1", small, rounds=3)[0]``.
        name: Goes in front of the names of the blocks. If one of them exists already, as in a
            factory of factories, a number follows.
        postselect: Whether a shot is discarded if a check is wrong (`Program.postselect` with
            "outcomes"). The logical error rate is then that of the others.

    Raises:
        ValueError: If the protocol or the number of rounds is wrong.
        TypeError: If `p` is no program, a code no CSS code, or `magic` no function.
    """
    _program(p)
    for one in (code,) if output is None else (code, output):
        css_code(one, "distill")
    if magic is not None and not callable(magic):
        raise TypeError(
            f"magic must be a function that makes a block and returns it, not {magic!r}"
        )
    given = PROTOCOLS.get(protocol) if isinstance(protocol, str) else protocol
    outputs, products = given if isinstance(given, tuple) and len(given) == 2 else (0, "")
    products = products.split() if isinstance(products, str) else products
    products = products if isinstance(products, (list, tuple)) else ()
    width = len(products[0]) if products and isinstance(products[0], str) else 0
    if (
        not isinstance(outputs, Integral)
        or not 0 < outputs <= width
        or not all(isinstance(x, str) for x in products)
        or any(len(x) != width or {*x} - {*"1Z"} or "Z" not in x for x in products)
    ):
        raise ValueError(
            f"a protocol is one of {', '.join(PROTOCOLS)}, or a number of outputs and products "
            f"such as (1, 'ZZ1 1ZZ'), not {protocol!r}"
        )
    blocks: dict[int, Block] = {}
    roles = [
        (f"out{i}" if outputs > 1 else "out") if i < outputs else f"check{i - outputs}"
        for i in range(width)
    ]
    # a factory in a factory gets the same names with a number
    taken = {block.name for block in p.blocks}
    name = next(
        some
        for some in itertools.chain([str(name)], (f"{name}{i} " for i in itertools.count(2)))
        if taken.isdisjoint(some + role for role in [*roles, "magic"])
    )
    names = [name + role for role in roles]

    def factors(product: str) -> list[int]:
        return [i for i, letter in enumerate(product) if letter == "Z"]

    def first(product: str) -> tuple[int, int]:
        """Products without an output come first, so that the outputs wait for a short time only.

        Those of a single block are no surgery if the state can be made there.
        """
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


def _program(p: Any) -> None:
    if not isinstance(p, Program):
        raise TypeError(f"the first argument is the Program that gets the operations, not {p!r}")


def cultivate(
    p: Program,
    distances: Sequence[int] = (3, 5),
    state: str = "T",
    *,
    rounds: int = 2,
    times: int = 2,
    scheme: Any = "superdense",
    check: Any = None,
    name: str | None = None,
    postselect: bool = True,
) -> Block:
    """Adds the cultivation of a magic state to a program, and returns the block that has it.

    It consists of four operations, with which other protocols can be written down as well:
    ``p.block(color_code(3), "T")`` injects the state, ``p.idle(rounds)`` measures the checks,
    ``p.check("T", block, times=2)`` measures the logical operator (X + Y) / sqrt(2), and
    ``p.grow(block, color_code(5))`` goes on with a larger code.

    Args:
        distances: Of the color codes, one after the other.
        state: "T", or "S" for the same circuit with S gates in the place of all T gates. It has
            Clifford gates only, so everything can simulate it, but it is no good substitute: faults
            do less harm in it. For a published circuit with d = 5, the error rate with T gates is
            ten times higher (arXiv:2609.18922).
        rounds: Of all checks before the logical operator is measured. The first one after an
            injection or a growth has random outcomes, so one round alone does not notice its own
            readout errors.
        times: So often the logical operator is measured in every code.
        scheme: How the checks of the code are measured, see `scalerqec.schemes`. With "standard", a
            single ancilla for each of them, one fault can make two errors on the data, and then two
            faults are enough for a logical error of the code with d = 3, not three.
        check: How the logical operator is measured, see `Program.check`. By default with a cat
            state that is verified: with one pair of its qubits up to d = 3, and with three pairs
            ("shor(3)") for larger codes. For d = 5 this halves the error rate and needs no more
            qubits, for d = 3 it changes nothing.
        name: The name of the block.
        postselect: Whether any detection event discards the shot, up to the perfect measurement at
            the end of the test.

    Raises:
        ValueError: If the distances, the state, the numbers or the schemes are wrong.
        TypeError: If `p` is no program.
    """
    _program(p)
    if state not in ("S", "T"):
        raise ValueError(f'the state must be "S" or "T", not {state!r}')
    codes = [color_code(d) for d in distances] if isinstance(distances, (list, tuple)) else []
    if not codes or any(a.n >= b.n for a, b in itertools.pairwise(codes)):
        raise ValueError(
            f"distances must be odd numbers that become larger, such as (3, 5), not {distances!r}"
        )
    block = p.block(codes[0], state, name)
    for distance, code in zip(distances, codes):
        if code is not codes[0]:
            p.grow(block, code)
        p.idle(rounds, block, scheme=scheme)
        p.check(
            "T" if state == "T" else "Y",
            block,
            times=times,
            scheme=check or ("shor" if distance < 5 else "shor(3)"),
        )
    if postselect:
        p.postselect("detectors", "end")
    return block
