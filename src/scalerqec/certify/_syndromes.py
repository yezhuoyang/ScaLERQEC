"""The logical error rate itself, for a circuit whose observable is connected with few detectors.

Where the kernel can go through all patterns of these detectors, no table of chains and no pairs of
errors are needed: it adds up how likely each pattern is. The decoder enters only with its promise, a
triple about its program: its answer belongs to a lightest correction. For each pattern the kernel
finds out what the lightest corrections flip. If two of them flip different observables, the promise
does not say which one the decoder takes. So the rate lies between two ends, which differ by the
probability of these patterns.

A circuit has hundreds of noisy operations, but they flip only some dozens of different sets. So the
operations are joined first: a depolarized pair of qubits is the same as three independent flips, and
flips of the same set are one flip.

The decoder is never run, neither here nor in Lean. This module computes the two ends with
floating-point numbers, and Lean checks slightly wider ones.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import stim

from . import _lean as lean
from . import _quantum as quantum
from ._decoders import Ours, proved_decoder
from ._model import (
    Edge,
    Program,
    Unsupported,
    circuit_text,
    denominator,
    error_model,
    noisy_operations,
    read_circuit,
)
from ._strip import Strip, find_strip
from ._unit import in_unit

MOST = 18
"""So many detectors are practical: each one more doubles the memory of Lean. 16 need 1.6 gigabytes and
18 need 4.5, and the kernel adds up all patterns within 10 seconds.
"""
_PROOF = """import LerProof.LoadSyndromes
import LerProof.Show

set_option Elab.async false
set_option maxRecDepth 100000

exact_rate run "circuit.stim" "sum.txt"
show_statement run "statement.txt"
"""
_CLAIM = """import Proof
{imports}import LerProof.LoadQuantum
import LerProof.ShowBorn
open DecoderProof LerProof

set_option Elab.async false
set_option maxHeartbeats 0
set_option maxRecDepth 100000

{before}

{last}
"""
_FAR = 1 << 40  # as `far` in LerProof.Syndromes
_CLOSE = 1e-7  # the ends for Lean are wider by this part of them
_CLOSER = 1e-9  # the same for `search_kept`: a rate is the quotient of two such numbers


@dataclass(frozen=True)
class Exact:
    """Both ends as whole numbers over ``unit``, and what Lean needs to find them."""

    low: int
    high: int
    unit: int
    detectors: list[int]  # in the order of time, as the tables have them
    sizes: tuple[int, int, int, int, int, int]
    hints: list[list[int]]  # how to split a depolarized pair of qubits into three flips
    ties: float  # probability of the patterns for which the promise does not decide
    near: int = 0  # how much more than a lightest correction the one of the answer may weigh

    @property
    def lower(self) -> Fraction:
        """The lower end."""
        return Fraction(self.low, self.unit)

    @property
    def upper(self) -> Fraction:
        """The upper end."""
        return Fraction(self.high, self.unit)


@dataclass(frozen=True)
class Flips:
    """The noisy operations of a circuit as independent flips, one for each set that they flip, and
    ``others`` that are none. All numbers have the denominator ``1 << r``, and ``loss`` over it is
    what Lean allows for rounding. ``hints`` say how to split an operation into three flips.
    """

    flips: dict[int, int]
    others: list[dict[int, int]]
    loss: int
    r: int
    hints: list[list[int]]


def _three_flips(shares: tuple[int, ...], den: int, r: int) -> list[int] | None:
    """The probabilities, over ``1 << r``, of independent flips of a, b and a ⊕ b that flip a, b and
    a ⊕ b with these ``shares`` over ``den``. The numbers are rounded down, and ``splits`` in Lean says
    how much this may change.
    """
    x, y, z = shares
    keep = [den - 2 * (x + z), den - 2 * (x + y), den - 2 * (y + z)]  # (1-2p)(1-2r), ...
    if min(keep) <= 0:
        return None
    one, places = 1 << r, 1 << 2 * (r + 20)
    root = [
        math.isqrt(places * keep[i] * keep[j] // (den * keep[k])) >> 20
        for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1))
    ]
    p, q, s = ((one - a - 1) // 2 for a in root)
    if min(p, q, s) < 0:
        return None
    np_, nq, ns = one - p, one - q, one - s
    both = one**4
    split = [
        (np_ * nq * ns + p * q * s, den - x - y - z),
        (p * nq * ns + np_ * q * s, x),
        (np_ * q * ns + p * nq * s, y),
        (np_ * nq * s + p * q * ns, z),
    ]
    return [p, q, s] if all((one - 8) * a * den <= both * b for a, b in split) else None


def _shorter(program: Program, names: list[int], den: int, r: int, exactly: bool = False) -> Flips:
    """The noisy operations of the program, joined. This is ``shorten`` in Lean, step by step.

    Lean first sorts the operations by the highest bit that they flip. With `exactly` this is done here, too. Without it, some flips can differ from those in
    Lean by a few units, because each step is rounded.
    """
    one = 1 << r
    flips: dict[int, int] = {}
    others: list[dict[int, int]] = []
    hints: dict[tuple[int, ...], list[int] | None] = {}
    loss = 0

    def join(q: int, e: int) -> None:
        p = flips.get(e)
        flips[e] = q if p is None else max(0, p + q - 2 * p * q // one - 1)

    operations = list(noisy_operations(program, names))
    if exactly:
        operations.sort(key=lambda faults: -max((e.bit_length() for _, e in faults), default=0))
    for faults in operations:
        shares: dict[int, int] = {}
        for p, e in reversed(faults):
            if e:
                shares[e] = shares.get(e, 0) + int(p * den)
        sets, parts = list(shares), tuple(shares.values())
        if 2 * sum(parts) > den:
            raise Unsupported(
                "the exact sum needs operations that flip something at most half the time"
            )
        if len(sets) == 1:
            join(parts[0] * one // den, sets[0])
            loss += 4
            continue
        if len(sets) == 3 and sets[2] == sets[0] ^ sets[1]:
            if parts not in hints:
                hints[parts] = _three_flips(parts, den, r)
            if split := hints[parts]:
                for q, e in zip(split, sets, strict=True):
                    join(q, e)
                loss += 14
                continue
        if sets:
            others.append({e: p * one // den for e, p in shares.items()})
            loss += 2 * len(sets)
    return Flips(flips, others, loss, r, [[*k, *v] for k, v in hints.items() if v])


def _tables(strip: Strip, names: list[int], flips: Flips) -> tuple[np.ndarray, np.ndarray]:
    """For each value of the observable (bit 0) and of the detectors: its probability, and the
    lightest weight of a set of edges that flips it.
    """
    values = np.arange(2 << strip.n)
    chance = np.zeros(len(values))
    chance[0] = 1
    for shares in [*({e: p} for e, p in flips.flips.items()), *flips.others]:
        parts = [(e, math.ldexp(p, -flips.r)) for e, p in shares.items()]
        chance = (1 - sum(p for _, p in parts)) * chance + sum(
            p * chance[values ^ e] for e, p in parts
        )
    weight = np.full(len(values), _FAR, np.int64)
    weight[0] = 0
    for edge in strip.edges:
        e = sum(names[d] for d in edge.detectors) + len(edge.observables) % 2
        weight = np.minimum(weight, weight[values ^ e] + edge.weight)
    return chance, weight


def search(strip: Strip, program: Program, den: int, near: int = 0) -> Exact:
    """The two ends, for a circuit whose probabilities have the denominator ``den``.

    With ``near``, they hold for every decoder whose answer belongs to a correction that weighs at most
    so much more than a lightest one.

    Raises:
        Unsupported: if the observable is connected with too many detectors, or if an edge is too
            heavy for the tables.
    """
    n = strip.n
    if n > MOST:
        raise Unsupported(
            f"the exact sum is over all patterns of the detectors, and {n} are too many ({MOST} at most)"
        )
    if len(program.observables) != 1:
        raise Unsupported("the exact sum needs one observable")
    if any(e.weight >= _FAR for e in strip.edges):
        raise Unsupported("the weights are too large for the exact sum")
    last = {d: max(program.detectors[d], default=0) for d in strip.detectors}
    order = sorted(strip.detectors, key=lambda d: (last[d], d))
    names = [0] * len(program.detectors) + [1]
    for j, d in enumerate(order):
        names[d] = 2 << j
    flips = _shorter(program, names, den, 64)
    chance, weight = _tables(strip, names, flips)
    other = weight[np.arange(len(weight)) ^ 1]
    low = float(chance[other + near < weight].sum())
    high = low + float(chance[abs(other - weight) <= near].sum())
    if low <= 0:
        raise Unsupported("a lightest correction never flips something else than the errors")
    unit = 10 ** (6 - math.floor(math.log10(low)))
    # what is lost by rounding: the loss of the shorter list, and one unit in the last place for each
    # entry and each operation
    small = _CLOSE * low / 10
    r = math.ceil(math.log2(flips.loss / small))
    flips = _shorter(program, names, den, r)
    s = math.ceil(math.log2((len(flips.flips) + len(flips.others)) * len(chance) / small))
    return Exact(
        math.floor(low * (1 - _CLOSE) * unit),
        math.ceil(high * (1 + _CLOSE) * unit),
        unit,
        order,
        (n + 1, max(43, s + r + 2), s, r, 1, 1 << r),
        flips.hints,
        high - low,
        near,
    )


@dataclass(frozen=True)
class ExactKept:
    """The same if a shot counts only when the first detectors are 0: how often this is, and how often it is and the answer is another one.

    Both are ends for all shots. The rate of the shots that count lies between ``low / many`` and ``high / few``.
    """

    few: int
    many: int
    low: int
    high: int
    unit: int
    detectors: list[int]  # those that are 0 come last, in their own order
    rest: int  # how many come before them
    sizes: tuple[int, int, int, int, int, int]
    hints: list[list[int]]
    near: int = 0


def search_kept(
    edges: list[Edge], program: Program, den: int, first: int, near: int = 0
) -> ExactKept:
    """The two sums over all patterns in which the first detectors are 0. The edges are those of all detectors.

    Raises:
        Unsupported: if there are too many detectors.
    """
    n = len(program.detectors)
    if n > MOST or len(program.observables) != 1:
        raise Unsupported(f"the sum is for one observable and {MOST} detectors at most, not {n}")
    order = [*range(first, n), *range(first)]
    names = [0] * n + [1]
    for j, d in enumerate(order):
        names[d] = 2 << j
    flips = _shorter(program, names, den, 64)
    chance, weight = _tables(Strip(order, edges, [], [], [], []), names, flips)
    kept = slice(0, 2 << n - first)
    chance_, weight_ = chance[kept], weight[kept]
    other = weight_[np.arange(len(weight_)) ^ 1]
    often = float(chance_.sum())
    low = float(chance_[other + near < weight_].sum())
    high = low + float(chance_[abs(other - weight_) <= near].sum())
    if low <= 0:
        raise Unsupported("a lightest correction never flips something else than the errors")
    unit = 10 ** (10 - math.floor(math.log10(low)))
    small = _CLOSER * low / 10
    r = math.ceil(math.log2(flips.loss / small))
    flips = _shorter(program, names, den, r)
    s = math.ceil(math.log2((len(flips.flips) + len(flips.others)) * len(chance) / small))
    few, below = (math.floor(x * (1 - _CLOSER) * unit) for x in (often, low))
    many, above = (math.ceil(x * (1 + _CLOSER) * unit) for x in (often, high))
    sizes = (n + 1, max(43, s + r + 2), s, r, 1, 1 << r)
    return ExactKept(few, many, below, above, unit, order, n - first, sizes, flips.hints, near)


def sum_text(exact: Exact, strip: Strip) -> str:
    """The file for the command ``exact_rate``. All numbers are hexadecimal."""
    edges = [
        [e.weight, sum(1 << o for o in e.observables), *e.detectors]
        for e in [*strip.edges, *strip.rest]
    ]
    ends = [exact.low, exact.high, exact.unit, *([exact.near] if exact.near else [])]
    rows = [
        [len(edges)],
        *edges,
        exact.detectors,
        exact.sizes,
        ends,
        [len(exact.hints)],
        *exact.hints,
    ]
    return "syndromes 2\n" + "".join(" ".join(f"{x:x}" for x in row) + "\n" for row in rows)


def _claim(circuit: stim.Circuit, ours: Ours, exact: Exact, mask: int) -> str:
    """The four theorems about the results: both ends, for all detectors and for those in the mask."""
    step = quantum.last_step(circuit)
    seen = {
        "": (f"({ours.answers})", "(Circuit.shows_all run.proper)", "(fun _ => rfl)"),
        "_one_basis": (
            f"(fun d => {ours.answers} (d &&& {mask}))",
            f"(Circuit.shows_only run.proper {mask})",
            "(Syndromes.select_mask (by decide +kernel))",
        ),
    }
    text = [step.head]
    for name, (decoder, shows, same) in seen.items():
        for end, bound, silent in (
            ("lower", f".ge ({exact.low} / {exact.unit})", True),
            ("upper", f".le ({exact.high} / {exact.unit})", ours.silent),
        ):
            premise = f"{ours.sums}_{end} {'(propose := propose) ' * bool(ours.names)}run.sum {shows} {same} {ours.given}"
            text.append(
                step.theorem(
                    end + name, premise, ours.binders, decoder, shows, bound, silent=silent
                )
            )
            text.append(f'#print axioms {end}{name}\nshow_born {end}{name} "{end}{name}.txt"\n')
    return _CLAIM.format(
        imports="import Decoder\nimport LerProof.SyndromesBlossom\n" * bool(ours.decoder),
        before=ours.before,
        last="\n".join(text),
    )


def prove_sum(
    folder: Path,
    circuit: stim.Circuit,
    decoder: str = "matching",
    *,
    unit: tuple[int, int] = (1, 1),
    tell: Callable[[str], None] = lean.say,
    compare: Callable[[Fraction, Fraction], None] = lambda low, high: None,
) -> dict[tuple[str, str], lean.Proved]:
    """Have Lean check both ends for ``matching`` or ``blossom`` from the sum over all syndromes, and
    both for the same decoder if it gets only the detectors on the side of the observable. The keys of
    the answer are the sign and this name.

    Args:
        folder: Where the files are written.
        circuit: A circuit with one observable whose faults flip at most two detectors each.
        decoder: ``"matching"`` or ``"blossom"``, whose two ends are about one event, or ``"blossom(most=256)"``.
        unit: The rounds and the copies of the formula in :mod:`._unit`, if the ends are to be about it.
        tell: Gets a message before Lean starts.
        compare: Gets both ends before Lean starts.

    Raises:
        Unsupported: if the observable is connected with more than :data:`MOST` detectors, for example.
        LeanError: if Lean is missing or refuses the proof, or if the theorem is about another
            circuit.
    """
    program, model = read_circuit(circuit), error_model(circuit)[0]
    own = proved_decoder(decoder, model)
    if own.few:
        raise Unsupported(f"`{decoder}` does not promise an answer for so many detectors")
    strip = find_strip(own.graph)
    exact = search(strip, program, denominator(circuit))
    compare(exact.lower, exact.upper)
    lean.require()
    start = time.time()
    tell(f"the sum over all syndromes gives {float(exact.lower):.6g}, and now Lean checks it")
    folder.mkdir(parents=True, exist_ok=True)
    mask = sum(1 << d for d in strip.detectors)
    files = {
        "circuit.stim": circuit_text(circuit),
        "sum.txt": sum_text(exact, strip),
        "Proof.lean": _PROOF,
        "Claim.lean": _claim(circuit, own, exact, mask),
    } | ({"Decoder.lean": own.decoder} if own.decoder else {})
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf8", newline="\n")
    lean.compile_file(folder, "Proof")
    lean.compare(folder / "statement.txt", program, own.graph)
    if own.decoder:
        lean.compile_file(folder, "Decoder")
    said = lean.compile_file(folder, "Claim")
    quantum.compare(folder, circuit)
    seconds = time.time() - start
    found = {
        (sign, name): (theorem, lean.proved(folder, theorem, said, seconds, own.name))
        for name, kind in ((decoder, ""), (f"{decoder} on one basis", "_one_basis"))
        for sign, theorem in (("≥", f"lower{kind}"), ("≤", f"upper{kind}"))
    }
    if unit != (1, 1):
        return in_unit(folder, found, *unit)
    return {key: proof for key, (_, proof) in found.items()}
