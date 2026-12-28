"""A circuit with independent flips that has less noise than a given one.

At most one of the faults of ``DEPOLARIZE2`` happens, so the marks that they flip are not
independent. But the noise is the same as independent flips of some products of Pauli operators and
then one more random product, if the flips are rare enough. A decoder for the circuit with only the
independent flips can add the other product itself, so the best decoder of that circuit is at least
as good, and a lower end for it is one for the given circuit. For decoders that read all detectors
the flips are only those that no detector outside the strip sees. The Lean files are ``Scatter`` and
``AsFlips``; the kernel checks the claim with a table of 16 numbers for each kind of operation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from math import gcd

import stim

from .._model import (
    TooStrong,
    Unsupported,
    circuit_text,
    denominator,
    effects,
    read_circuit,
)
from .._strip import Strip, edge_prices
from .marks import edge_masks

DIGITS = 12
"""The probabilities of the flips have so many decimal digits."""

# The products of Pauli operators on two qubits as numbers with a bit for X on the first and on the
# second qubit, and for Z on the first and on the second one, in the order of Stim's list of faults.
_TWO = (2, 10, 8, 1, 3, 11, 9, 5, 7, 15, 13, 4, 6, 14, 12)
_ONE = (1, 5, 4)


@dataclass
class Kind:
    """A kind of operation, as the Lean structure ``AsFlips`` has it."""

    rates: list[tuple[int, int]]
    """The products and the numerators of their probabilities."""
    flips: list[tuple[int, int]]
    """The products that are flipped independently, with their numerators."""
    left: list[int]
    """What is left for each of the 16 products, in any unit."""
    scale: int
    digits: int
    """The probability of each flip, without the point."""


@dataclass
class Independent:
    """The circuit with independent flips, and how it follows from the given one."""

    text: str
    kinds: list[Kind]
    hints: list[tuple[int, int, int]]
    """For each operation with several faults the number of its kind and its qubits."""
    price: list[Fraction]
    """For each edge of the strip a lower limit for the probability of an independent mark:
    ``S * (1 - S)``, where ``S`` is the sum of the probabilities of the flips."""


def _kind(
    codes: tuple[int, ...], p: int, den: int, chosen: tuple[int, ...], part: Fraction
) -> Kind:
    """The largest probability of the chosen flips that leaves no negative number, times ``part``."""
    whole = 15 * 10**DIGITS
    if not chosen:
        left = [p if i in codes else 0 for i in range(16)]
        return Kind([(c, p) for c in codes], [], [den - len(codes) * p, *left[1:]], 1, 0)

    def rest(digits: int) -> tuple[list[int], int]:
        left, scale, x = [0] * 16, 1, 15 * digits
        left[0] = den - len(codes) * p
        for c in codes:
            left[c] += p
        for c in chosen:
            left = [(whole - x) * left[i] - x * left[i ^ c] for i in range(16)]
            scale *= whole * (whole - 2 * x)
        return left, scale

    low, high = 0, 10**DIGITS // 2
    while high - low > 1:
        mid = (low + high) // 2
        if min(rest(mid)[0]) >= 0:
            low = mid
        else:
            high = mid
    low = int(low * part)
    left, scale = rest(low)
    common = gcd(scale, *left)
    return Kind(
        [(c, p) for c in codes],
        [(c, 15 * low) for c in chosen],
        [v // common for v in left],
        scale // common,
        low,
    )


def _word(code: int, a: int, b: int) -> str:
    """The product as the targets of Stim's instruction ``E``."""
    letters = ("IXZY"[(code >> i & 1) + 2 * (code >> i + 2 & 1)] for i in (0, 1))
    return " ".join(f"{x}{q}" for x, q in zip(letters, (a, b)) if x != "I")


def independent(
    circuit: stim.Circuit,
    strip: Strip,
    *,
    every: bool = False,
    shared: bool = False,
    most: float | None = None,
    within: Strip | None = None,
) -> Independent:
    """Replace each operation with several faults by some independent flips.

    The new circuit keeps the flips that no other detector of a reader sees. If the decoder reads
    only the strip, then these are all flips that change something there. With ``shared`` it also
    keeps those that other detectors see, if they can be partners, see :mod:`.marks`.

    Args:
        circuit: A circuit whose only noise with several faults for one operation is
            ``DEPOLARIZE1`` and ``DEPOLARIZE2``.
        strip: The part of the matching graph that the observable crosses.
        every: Whether the decoder may read all detectors. Otherwise it reads those of the strip,
            and the others are empty in the new circuit.
        shared: Whether flips that other detectors see are kept, too. This is of use only with
            ``every``.
        most: Use only so much of the noise of each operation: one with the probability ``p`` for
            all its faults together gets the flips that it would have with ``min(p, most)``, or a
            little less.
        within: Keep only the flips that are edges of this part of the strip.
    """
    den, inside = denominator(circuit), set(strip.detectors)
    limit = None if most is None else Fraction(int(most * 10**DIGITS), 10**DIGITS)
    kept = iter(_kept(circuit, strip, every, shared, within))
    out: list[str] = []
    number: dict[tuple[tuple[int, ...], Fraction, tuple[int, ...]], int] = {}
    kinds: list[Kind] = []
    hints = []
    detector = 0
    flat = circuit.flattened()
    for ins, line in zip(flat, circuit_text(flat).splitlines(), strict=True):
        name = ins.name
        if name == "DETECTOR":
            read = every or detector in inside
            out.append(re.sub(r"\(.*?\)", "", line) if read else name)
            detector += 1
        elif not stim.gate_data(name).is_noisy_gate or not any(ins.gate_args_copy()):
            out.append(line)
        elif name.startswith("PAULI_CHANNEL"):
            raise Unsupported("noise with Pauli channels has no form with independent flips yet")
        elif name.startswith("DEPOLARIZE"):
            codes = _TWO if name == "DEPOLARIZE2" else _ONE
            p = Fraction(line[line.index("(") + 1 : line.index(")")])
            part = Fraction(1) if limit is None else min(limit / p, Fraction(1))
            for group in ins.target_groups():
                a, b = group[0].value, group[-1].value
                chosen = tuple(c for c, keep in zip(codes, next(kept)) if keep)
                key = codes, p, chosen
                if key not in number:
                    number[key] = len(kinds)
                    kinds.append(_kind(codes, int(p * den / len(codes)), den, chosen, part))
                hints.append((number[key], a, b))
                digits = kinds[number[key]].digits
                out += [f"E(0.{digits:0{DIGITS}d}) {_word(c, a, b)}" for c in chosen]
        else:
            if limit is not None and Fraction(line[line.index("(") + 1 : line.index(")")]) > limit:
                line = (
                    f"{name}(0.{int(limit * 10**DIGITS):0{DIGITS}d}){line[line.index(')') + 1 :]}"
                )
            groups = [ins.targets_copy()] if name == "E" else ins.target_groups()
            noisy = [next(kept)[0] for _ in groups]
            out += [line] if all(noisy) else _without(ins, line, groups, noisy)
    text = "\n".join(out) + "\n"
    sums = edge_prices(within or strip, read_circuit(stim.Circuit(text)))
    if 2 * max(sums) >= 1:
        raise TooStrong(
            f"the probabilities of the faults on one edge add up to {float(max(sums)):.6g}; the walks "
            "need less than one half for each edge, so the noise is too strong for this lower end"
        )
    return Independent(text, kinds, hints, [s * (1 - s) for s in sums])


def _without(
    ins: stim.CircuitInstruction,
    line: str,
    groups: list[list[stim.GateTarget]],
    keep: list[bool],
) -> list[str]:
    """The instruction for each group of its targets, without noise where it is not kept."""
    start = line[: line.index(")") + 1]
    out = []
    for group, noisy in zip(groups, keep):
        if noisy or stim.gate_data(ins.name).produces_measurements:
            args = ins.gate_args_copy() if noisy else []
            targets = group
            if ins.name == "MPP":
                targets = [t for x in group for t in (x, stim.target_combiner())][:-1]
            text = str(stim.CircuitInstruction(ins.name, targets, args))
            out.append(start + text[text.index(")") + 1 :] if noisy else text)
    return out


def _kept(
    circuit: stim.Circuit,
    strip: Strip,
    every: bool,
    shared: bool,
    within: Strip | None = None,
) -> list[list[bool]]:
    """For each noisy operation and each of its faults, whether the new circuit keeps the flip."""
    program = read_circuit(circuit)
    sets = len(program.detectors)
    inside = sum(1 << d for d in strip.detectors) | 1 << sets
    names = [1 << d for d in range(sets)] + [1 << sets] * len(program.observables)
    found = effects(program, names)
    shown = [
        [e for _, (_, e) in zip(op[1], found)] for op in reversed(program.ops) if op[0] == "noise"
    ][::-1]
    edges = edge_masks(within or strip, sets)
    events = {e & ~inside for effects_ in shown for e in effects_ if e & inside in edges}

    def keep(effect: int) -> bool:
        if not every:
            return effect & inside in edges if within else bool(effect & inside)
        if shared:
            return effect & inside in edges or effect != 0 and effect in events
        return effect != 0 and not effect & ~inside

    return [[keep(e) for e in effects_] for effects_ in shown]
