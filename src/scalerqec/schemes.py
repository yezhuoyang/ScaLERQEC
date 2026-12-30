r"""How the checks of a code are measured: with one ancilla, with flags, with cat states, with whole
blocks as ancillas, or in a way of your own.

.. code-block:: python

    from scalerqec import SD6NoiseModel, codes, logical_error_rate, schemes

    circuit = codes.color_code(3).memory(rounds=3, scheme="flag")
    print(logical_error_rate(circuit, noise=SD6NoiseModel(0.001), postselect="flag"))      # discard a shot if a flag fires

A scheme works for every code of `scalerqec.codes`, and for all operations of a `Program`:

* ``scheme="standard"``: one ancilla for every check. A fault on it spreads to all data qubits that
  it meets after that.
* :func:`flag`: one or more other ancillas for every check, which notice such faults.
* :func:`shor`: a cat state for every check, in which every data qubit has an ancilla of its own.
  Other ancillas verify it.
* :func:`superdense`: two ancillas together for an X and a Z check on the same qubits, as in color
  codes.
* :func:`steane`: two blocks in encoded states, which take over the errors of the data and are
  measured then.
* :func:`knill`: the state is teleported into a new block.

**Your own.** A function of the weight w of a check, which returns the circuit that measures
X0*X1*... on the data qubits 0 ... w - 1 with the ancillas w, w + 1, ..., is a scheme, too:

.. code-block:: python

    def with_flag(w):                   # w is the ancilla, and w + 1 its flag
        data = " ".join(f"{w} {q}" for q in range(w))
        return f"RX {w}\nR {w + 1}\nCX {w} {w + 1} {data} {w} {w + 1}\nMX {w}\nM {w + 1}"

    circuit = codes.surface_code(3).memory(rounds=3, scheme=with_flag)

It is used only after a proof that it measures this product and does nothing else, see
`scalerqec.QEC.gadgets`. If a Pauli correction would be needed that depends on an outcome, as after
a cat state that was made by measurements, the proof finds it. It is not done, but the outcome is in
the detectors and observables that it concerns. For Z checks the mirror image of the circuit is
taken. `Gadgets` takes other functions for them, and for pairs of checks. A scheme on whole blocks
is a function that writes a round with the operations of a `Program`, see `OnBlocks`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from numbers import Integral
from typing import TYPE_CHECKING, Any

from ._drawn import Drawn
from .QEC.gadgets import BARE, Gadgets

if TYPE_CHECKING:
    import stim

    from .logical import Block, Program
    from .QEC.ldpc import CheckMatrices

__all__ = ["Gadgets", "OnBlocks", "flag", "knill", "shor", "steane", "superdense"]


def _number(name: str, value: Any, least: int) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be an integer, at least {least}, not {value!r}")


def flag(flags: int = 1) -> Gadgets:
    """One ancilla for every check, and flags that notice when it spreads errors (Chao and
    Reichardt, arXiv:1705.02329).

    A flag is coupled to the ancilla twice. A fault between these gates that spreads to the data
    qubits flips it. A flag begins after the gate of the first data qubit, or the second for the
    second flag, and so on, and they end in the same way before the last ones. Then no single fault
    makes two or more errors on the data without a flag, whatever the weight is, and with
    ``flags=2`` and up to 6 data qubits no two faults make three.

    Args:
        flags: How many flags a check has, at most. A check of weight 3 or less has none, for its
            ancilla cannot spread more than one error, up to the check itself, and one of weight w
            not more than (w - 1) / 2.
    """
    _number("flags", flags, 1)

    def gadget(weight: int) -> str:
        used = min(flags, (weight - 1) // 2) if weight > 3 else 0
        partners: list[int] = []
        for q in range(weight):
            partners.append(q)
            # the end of flag j
            partners += [weight + 1 + j for j in range(used) if q + 1 == weight - used + j]
            partners += [weight + 1 + j for j in range(used) if q == j]
        others = " ".join(str(weight + 1 + j) for j in range(used))
        return (
            f"RX {weight}\nR {others}\nCX {' '.join(f'{weight} {q}' for q in partners)}\nMX "
            f"{weight}\nM {others}"
        )

    return Gadgets(gadget, name="flag" if flags == 1 else f"flag({flags})")


def shor(verify: int = 1) -> Gadgets:
    """A cat state for every check, with one ancilla for each data qubit (Shor,
    arXiv:quant-ph/9605011). So a fault on an ancilla reaches one data qubit only.

    Faults in the preparation of the cat state can still spread. So `verify` pairs of its qubits are
    compared, each with one more ancilla: first those at both ends, where the preparation ends, then
    their neighbours, and so on. With one pair, no single fault makes two errors on the data without
    a detector, and with two pairs and up to 6 data qubits no two faults make three. In a
    laboratory, one would prepare a cat state again that did not pass. Here nothing waits for the
    outcome: it is a detector with the tag "flag", and with ``postselect="flag"`` the shot is
    discarded.

    Args:
        verify: The number of pairs, or 0. A check of weight 3 or less needs none, and one of weight
            w has not more than w / 2.
    """
    _number("verify", verify, 0)

    def gadget(weight: int) -> str:
        cat, middle = range(weight, 2 * weight), weight + weight // 2
        used = min(verify, weight // 2) if weight > 3 else 0
        lines = [f"RX {middle}", f"R {' '.join(str(a) for a in cat if a != middle)}"]
        lines += [f"CX {a} {a - 1}" for a in range(middle, weight, -1)] + [
            f"CX {a} {a + 1}" for a in range(middle, 2 * weight - 1)
        ]
        for j in range(used):
            check = 2 * weight + j
            lines += [f"R {check}", f"CX {cat[j]} {check} {cat[-1 - j]} {check}", f"M {check}"]
        return "\n".join(
            [*lines, *(f"CX {a} {q}" for q, a in enumerate(cat)), f"MX {' '.join(map(str, cat))}"]
        )

    return Gadgets(gadget, name="shor" if verify == 1 else f"shor({verify})")


def superdense() -> Gadgets:
    """Two ancillas in a Bell pair for an X and a Z check on the same qubits (Gidney and Jones,
    arXiv:2312.08813): one of them tells the X check, the other one the Z check, as in superdense
    coding. Each ancilla meets half of the data qubits for each check. So a fault spreads less, and
    an error of one ancilla changes the outcome of the other one. There are no more ancillas than in
    the standard scheme, and no flags.

    It is for codes in which the X and the Z checks act on the same qubits, such as
    `codes.color_code`. If the X check gives 1, then Z has hit every second data qubit. Detectors
    and observables allow for this.
    """

    def gadget(weight: int) -> str:
        a, b = weight, weight + 1
        spread = [(a, b)[q % 2] for q in range(weight)]
        into, back = (
            " ".join(f"{x} {q}" for q, x in enumerate(spread)),
            " ".join(f"{q} {x}" for q, x in enumerate(spread)),
        )
        return f"RX {a}\nR {b}\nCX {a} {b} {into} {back} {a} {b}\nMX {a}\nM {b}"

    return Gadgets(both=gadget, name="superdense")


@dataclass(frozen=True)
class OnBlocks(Drawn):
    """A way to correct whole blocks at once, written with the operations of a `Program`.

    All detectors are found, as in every program.

    This is a round in which a block in the encoded state 0 takes over the Z errors:

    .. code-block:: python

        def half(p, blocks):
            for a in blocks:
                zero = p.block(a.code, "0")
                p.idle(1, zero, checks="unknown")
                p.cx(zero, a)
                p.measure(zero, "X")

        p = Program(scheme=OnBlocks(half))

    Attributes:
        round: The function. It gets the program and the blocks to be corrected, and has to leave
            them in the program. Qubits that were measured in earlier rounds are used again.
        gadgets: The scheme for single checks: in such a round, and in lattice surgery.
        name: For messages.
    """

    round: Callable[[Program, Sequence[Block]], None]
    gadgets: Any = BARE
    name: str = "a scheme on blocks"

    def __post_init__(self) -> None:
        if not callable(self.round):
            raise TypeError(
                "OnBlocks takes a function of the program and the blocks that it corrects, not "
                f"{self.round!r}"
            )
        object.__setattr__(self, "gadgets", named(self.gadgets))
        if isinstance(self.gadgets, OnBlocks):
            raise ValueError(
                f"{self.name} needs a scheme with ancillas for its single checks, and "
                f"{self.gadgets.name} works on whole blocks, too"
            )

    def memory(
        self, code: CheckMatrices, rounds: int, basis: str = "Z", common_readout: bool | str = False
    ) -> stim.Circuit:
        """A memory experiment as `codes.css_memory` writes it for other schemes."""
        from .logical import Program

        if basis not in ("X", "Z", "XZ"):
            raise ValueError(f'basis must be "X", "Z" or "XZ", not {basis!r}')
        p = Program(common_readout=common_readout, scheme=self)
        block = p.block(code, {"X": "+", "Z": "0"}.get(basis))
        p.idle(rounds)
        if basis != "XZ":
            p.measure(block, basis)
        return p.circuit()


def steane(verify: int = 1, prepare: Any = "standard") -> OnBlocks:
    """Error correction with encoded ancillas (Steane, arXiv:quant-ph/9611027).

    A block in the state + is the target of CNOT gates from the data. So it gets the X errors of the
    data, and a measurement of all its qubits tells the Z checks of the data without telling
    anything about its logical qubits. A block in the state 0 does the same for the Z errors. The
    data wait while the ancillas are prepared.

    Args:
        verify: Each ancilla block is compared with so many others in the same state, which are
            measured after transversal CNOT gates. This finds the errors that would spread to the
            data. The detectors of these measurements have the tag "verify".
        prepare: The scheme for the checks that have no value in the product state with which an
            ancilla block begins. They are measured once.
    """
    _number("verify", verify, 0)

    def one_round(p: Program, blocks: Sequence[Block]) -> None:
        ancillas = _verified(p, [(a, state) for state in "+0" for a in blocks], verify)
        plus, zero = ancillas[: len(blocks)], ancillas[len(blocks) :]
        p.cx(*(b for pair in zip(blocks, plus) for b in pair))
        p.cx(*(b for pair in zip(zero, blocks) for b in pair))
        for basis, some in ("Z", plus), ("X", zero):
            for b in some:
                p.measure(b, basis)

    return OnBlocks(one_round, prepare, "steane" if verify == 1 else f"steane({verify})")


def knill(verify: int = 1, prepare: Any = "standard") -> OnBlocks:
    """Error correction by teleportation (Knill, arXiv:quant-ph/0410199).

    Two blocks are prepared in the states + and 0, and joined to an encoded Bell pair by transversal
    CNOT gates. A Bell measurement of the data with the first one teleports the logical state into
    the second one, and tells all checks on the way. The old errors stay behind. The Pauli
    corrections are not done: the outcomes on which they depend are in the observables.

    Args:
        verify, prepare: As for `steane`. Each block is compared with others before the two are
            joined.
    """
    _number("verify", verify, 0)

    def one_round(p: Program, blocks: Sequence[Block]) -> None:
        ancillas = _verified(p, [(a, state) for state in "+0" for a in blocks], verify)
        plus, zero = ancillas[: len(blocks)], ancillas[len(blocks) :]
        p.cx(*(b for pair in zip(plus, zero) for b in pair))
        p.cx(*(b for pair in zip(blocks, plus) for b in pair))
        for a, new in zip(blocks, zero):
            p.swap(a, new)  # from here on, `a` is the name of the qubits that have its state
        for basis, some in ("X", zero), ("Z", plus):
            for b in some:
                p.measure(b, basis)

    return OnBlocks(one_round, prepare, "knill" if verify == 1 else f"knill({verify})")


def _verified(p: Program, wanted: Sequence[tuple[Block, str]], verify: int) -> list[Block]:
    """New blocks with the codes of others, in the states "0" or "+", after a comparison with
    `verify` more of each. In a block that begins in 0, only X checks have to be measured. Their
    ancillas spread X errors, and so these are what the comparison looks for. For + it is the other
    way round.
    """
    copies = [[p.block(like.code, state) for _ in range(1 + verify)] for like, state in wanted]
    p.idle(1, *(b for some in copies for b in some), checks="unknown")
    with p.tagged("verify"):
        for i in range(1, 1 + verify):
            p.cx(
                *(
                    b
                    for some, (_, state) in zip(copies, wanted)
                    for b in ((some[0], some[i]) if state == "0" else (some[i], some[0]))
                )
            )
            for some, (_, state) in zip(copies, wanted):
                p.measure(some[i], "Z" if state == "0" else "X", detect=True)
    return [some[0] for some in copies]


NAMES: dict[str, Callable[..., Gadgets | OnBlocks]] = {
    "standard": lambda: BARE,
    "flag": flag,
    "shor": shor,
    "superdense": superdense,
    "steane": steane,
    "knill": knill,
}


@cache
def _by_name(name: str, *number: int) -> Gadgets | OnBlocks:
    return NAMES[name](*number)


def named(scheme: Any) -> Gadgets | OnBlocks:
    """The scheme that is meant: one of these names, also with a number as in "flag(2)" or
    "shor(3)", a `Gadgets` or an `OnBlocks`, or a function of the weight for the gadgets of X
    checks.
    """
    if isinstance(scheme, (Gadgets, OnBlocks)):
        return scheme
    if isinstance(scheme, str) and scheme in NAMES:
        return _by_name(scheme)
    if isinstance(scheme, str) and (
        parts := re.fullmatch(r"(flag|shor|steane|knill)\((\d+)\)", scheme)
    ):
        return _by_name(parts[1], int(parts[2]))
    if callable(scheme):
        return Gadgets(scheme, name=getattr(scheme, "__name__", "a scheme"))
    raise ValueError(
        f"unknown scheme {scheme!r}: give one of the names {', '.join(NAMES)}, or a function that "
        "makes the circuit for a check of weight w"
    )
