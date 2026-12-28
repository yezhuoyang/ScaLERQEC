"""Limits for a logical error rate from both sides, from draws of a certificate.

A certificate of the chain route bounds the rate by ``U``, the sum of the prices of the entries of a
long list: every pattern of faults on which a matching decoder can fail contains one of these sets
of edges. The bound is too large, because most such patterns contain several, and because other
patterns contain one, too. The same list can be used to *draw* patterns. Then the rate of the
possible failures is ``U`` times the probability that one of them is drawn and accepted, exactly,
and a few thousand draws tell this probability well, however small the rate is.

**The law of one draw.**

1. Choose an entry ``F`` of the list with the probability ``price(F) / U``, where the price is the
   product of the prices ``q`` of its edges. With the remaining probability the draw is void.
2. For each edge ``i`` in ``F`` choose a noisy operation and one of its faults that flips ``i``: a
   fault with the probability ``p`` is chosen with the probability ``p / q[i]``. With the remaining
   probability the draw is void, and it is void if an operation is chosen twice.
3. All other operations have one of their faults, or none, by their own law.
4. Let ``M`` be the number of ways to find an entry of the list in the pattern: ways to choose an
   entry, and for its edges different operations whose faults flip them. Accept the pattern with the
   probability ``1 / M``.

A pattern that the noise makes with the probability ``P`` leaves step 3 with the probability
``P * M / U``, since each of the ``M`` ways contributes ``P / U``. So it is accepted with the
probability ``P / U``. ``Drawn.draw_law`` in Lean proves this for the definition ``Drawn.draw``,
which has the same four steps.

**The verdict.** Whether a pattern is a failure is decided by the contract, and no decoder is asked.
Compare the lightest corrections in the right and in the wrong class. If the right one is heavier by
more than the tolerance, then every decoder that keeps the contract fails: the failure is *sure*. If
the wrong one is not heavier by more than the tolerance, then a failure is *possible*: some of these
decoders fail. The first condition implies the second. So if ``a`` of the patterns that ``n`` draws
accept are sure failures and ``b`` are possible ones, ``U * a / n`` and ``U * b / n`` estimate
limits for the rates of all these decoders at once. The binomial distribution turns them into limits
with a given confidence. Half of the probability that the confidence leaves goes to either side. The
best split is hardly better: with 650 accepted patterns among 10,000 draws it would make the
interval shorter by 0.03 %.

**How many draws.** The share of accepted draws is ``rate / U``. So ``n`` draws tell the rate up to
a relative standard error of ``sqrt((U / rate - 1) / n)``, and with the confidence 0.999 the limits
are 3.29 of them away on either side. For 5 % this means about ``4300 * (U / rate - 1)`` draws, and
for 2 % about ``27000 * (U / rate - 1)``, see :func:`draws_needed`.

**How the entries are drawn.** Nobody writes the list down. Its entries are the paths of the search,
and the potentials of the certificate say how much can follow at each stage of a path: ``V(stage)``
is at least the sum of ``price * V(next stage)`` over all steps, and it is one at the end. So if a
path takes each step with the probability ``price * V(next stage) / V(stage)``, and gives up with
the remaining probability, then it is drawn with the probability ``price(F) / U``, because all other
``V`` cancel. The end of a run is chosen first, with the price of all walks that lead there, and
then the run itself, backwards edge by edge.

**How step 4 is done.** ``M`` can be large, and it is hard to compute. But all ``M`` ways to a
pattern are equally likely. So a draw may be accepted if its way is the one that some rule selects.
This has the probability ``1 / M``, whatever the rule is, if it looks at the pattern only and not at
the way that was drawn. The rule is the proof of ``Rules.cover``: take a lightest correction in the
wrong class. Together with the faults it contains a trail from the near side to the far side, and
the search can follow this trail. This works for all possible failures. The others do not count, so
nobody needs to know whether they are accepted.

**Weaker noise.** The same certificate serves for the same circuit with weaker noise. If no fault is
more than ``r`` times as likely, then ``r`` times the prices are still large enough. And if every
entry of the list has at least ``t`` edges, which is proved along with the bound, then ``r**t * U``
is large enough for the new sum. So the tables stay as they are, and an entry is kept with the
probability ``r**(edges - t)``. In this way one certificate gives the limits for a whole curve. The
decoder keeps the weights of the first circuit.

**How exact this is.** The prices and potentials are those of the written certificate, and
floating-point numbers hold them without error. The probabilities are quotients and sums of them,
with relative errors around ``10^-15`` for each edge, and the random numbers are multiples of
``2^-53``. The clock for step 3 changes the probabilities of all operations together by
``5 * 10^-11`` for distance 21. So the probability that a draw is accepted is wrong by a part of
``10^-8`` at most, while even a million draws tell it only up to a part of ``10^-3``. Paths with
more than 4096 moves or edges count as void; in 60,000 draws for distance 13 the longest one had 30
moves. The verdicts are exact, since the weights are integers. But that the random numbers behave as
if they were random, and that this program does what it should, is not proved: Lean checks what
follows from the numbers ``n``, ``a`` and ``b``.

**The same certificate.** The program reads the prices and the potentials from ``certificate.txt``,
and the theorems are about those in the compiled proof. So Lean prints the ones that the theorems
use, together with the operations in the law. The program makes its tables once more from them, and
reports no limits if the sampler has used others (:func:`search_differences`,
:func:`noise_differences`).
"""

from __future__ import annotations

import itertools
import json
import re
import textwrap
import time
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple

import numba
import numpy as np
import stim
from scipy.sparse import csc_array, eye_array
from scipy.sparse.linalg import splu
from scipy.stats import beta

from . import chain, lean
from .certificate import (
    HEADER,
    NO_LIMIT,
    Certificate,
    Claim,
    contract_text,
    finish,
    new_files,
    write,
)
from .chain import Strip
from .decoders import ClassWeights, Predictor, compile_decoder
from .model import Edge, Program, Unsupported, circuit_text, effects, error_model, read_circuit

_LONGEST = 1 << 12  # room for the edges of a path, and for its moves
_BLOCK = 1000  # so many draws are made at once


# ---------------------------------------------------------------------------------------------- the
# written certificate


def read_tables(text: str) -> chain.Certificate:
    """Read what :func:`scalerqec.certify.chain.certificate_text` has written, without the
    thresholds.

    The prices and potentials are the rounded ones that the theorem is about.
    """
    lines = iter(text.split("\n"))
    if next(lines) != "chain 4":
        raise Unsupported("draws need a certificate from the chain route")

    def row() -> list[int]:
        return [int(x, 16) for x in next(lines).split()]

    def edges() -> list[Edge]:
        out = []
        for _ in range(row()[0]):
            weight, observables, *detectors = row()
            bits = tuple(i for i in range(observables.bit_length()) if observables >> i & 1)
            out.append(Edge(weight, tuple(detectors), bits))
        return out

    row()
    for _ in range(row()[0]):
        next(lines)
    part, rest = edges(), edges()
    _, gauge = row()
    row()
    forest = row()
    n, m, step, tolerance, price_bits, heaviest, reach, _, _, potential_bits, _, zero, lanes, _ = (
        row()
    )
    links, price = [], []
    for _ in range(m):
        u, v, w, q = row()
        links.append((u, v, w))
        price.append(Fraction(q, 1 << price_bits))
    nodes = np.array([row() for _ in range(n + 2)], dtype=np.int64)
    strip = Strip(
        nodes[:n, 0].tolist(), part, rest, links, [gauge >> i & 1 for i in range(n)], forest
    )
    c = _with_layout(strip, price, tolerance, step, (reach, heaviest, zero, lanes), nodes)
    c.price_bits, c.potential_bits = price_bits, potential_bits
    for a in range(n + 2):
        own = slice(zero - int(c.dip[a]), zero + int(c.cap[a]) + 1)
        for table, digits in zip((c.X, c.Y), next(lines).split()):
            code = (
                np.frombuffer(bytes.fromhex(digits), dtype=np.uint8)
                .reshape(-1, 3)[::-1]
                .astype(np.int64)
            )
            table[a, own] = np.ldexp(code[:, 1] * 256.0 + code[:, 2], code[:, 0] - potential_bits)
    return c


def _with_layout(
    strip: Strip,
    price: list[Fraction],
    tolerance: int,
    step: int,
    layout: tuple[int, int, int, int],
    nodes: np.ndarray,
) -> chain.Certificate:
    """A certificate without its potentials. ``layout`` has the radius, the heaviest weight, the
    lane for slack zero and the number of lanes, and ``nodes`` has for each node its detector, its
    distances and the lane where a path ends.
    """
    reach, heaviest, _, lanes = layout
    c = chain._neighbourhoods(strip, price, (reach - 0.5) / heaviest, tolerance)
    c.stop = nodes[:, 3]
    chain._mesh(c, step)
    if (c.radius, c.heaviest, c.zero, c.lanes) != layout or (c.height != nodes[:, 1]).any():
        raise ValueError("the numbers in the certificate do not fit its links")
    c.X, c.Y = np.zeros((strip.n + 2, lanes)), np.zeros((strip.n + 2, lanes))
    return c


_DIVISOR = 2**521 - 1  # of the remainders in the file that ``show_search`` writes


def read_search(text: Path, own: chain.Certificate) -> tuple[chain.Certificate, list[str]]:
    """The certificate that a theorem is about, from what the Lean command ``show_search`` has
    printed, and in what ``own`` differs where the file does not have everything.

    The detectors and the observables of the edges are missing there; :func:`noise_differences`
    compares them. From the potentials, which have gigabits for a large circuit, the file has
    remainders. So those of ``own`` are divided as well, and where the remainders are equal, the
    result has the potentials of ``own``.
    """
    lines = iter(text.read_text(encoding="utf8").splitlines())

    def row(kind: str) -> list[str]:
        first, *numbers = next(lines, "").split()
        if first != kind:
            raise lean.LeanError(f"a line {kind!r} is missing in {text.name}")
        return numbers

    n, m, step, tolerance, price_bits = map(int, row("shape"))
    heaviest, reach, potential_bits, width, zero, lanes, spare = map(int, row("search"))
    gauge = int(row("gauge")[0], 16)
    links = [tuple(map(int, row("link"))) for _ in range(m)]
    nodes = [row("node") for _ in range(n + 2)]
    table = np.array([list(map(int, x[:4])) for x in nodes], dtype=np.int64)
    sides = [gauge >> i & 1 for i in range(n)]
    strip = Strip(
        table[:n, 0].tolist(), own.strip.edges, [], [(u, v, w) for u, v, w, _ in links], sides, []
    )
    price = [Fraction(q, 1 << price_bits) for *_, q in links]
    c = _with_layout(strip, price, tolerance, step, (reach, heaviest, zero, lanes), table)
    c.price_bits, c.potential_bits = price_bits, potential_bits
    if own.X.shape != c.X.shape or own.Y.shape != c.Y.shape:
        return c, [f"the potentials of {own.X.shape} nodes and lanes instead of {c.X.shape}"]
    out = []
    known: dict[bytes, int] = {}
    for a, (*_, x, y) in enumerate(nodes):
        lo, hi = zero - int(c.dip[a]), zero + int(c.cap[a])
        for name, mine, new, remainder in (
            ("after", own.X, c.X, int(x)),
            ("before", own.Y, c.Y, int(y)),
        ):
            new[a, lo : hi + 1] = mine[a, lo : hi + 1]
            if _remainder(new[a], hi, width, lanes + spare, potential_bits, known) != remainder:
                out.append(f"the potentials of node {a} {name} a run")
    return c, out


def _remainder(
    row: np.ndarray, last: int, width: int, lanes: int, bits: int, known: dict[bytes, int]
) -> int:
    """The potentials of a node as Lean has them, divided by ``_DIVISOR``: one number with ``width``
    bits for each lane, scaled by ``2**bits``, where all lanes after ``last`` have its value.
    Results are kept in ``known``, since many nodes are alike. The result is -1 if the potentials
    are no multiples of ``2**-bits``.
    """
    key = last.to_bytes(8, "little") + row.tobytes()
    if key not in known:
        scaled = np.ldexp(np.r_[row[: last + 1], np.full(lanes - last - 1, row[last])], bits)
        if (
            not np.isfinite(scaled).all()
            or (scaled != np.floor(scaled)).any()
            or (scaled < 0).any()
            or bits + 1 > width
        ):
            known[key] = -1
        else:
            digits = np.zeros((lanes, width), dtype=np.uint8)
            # 30 bits at a time: a bound below 2**-62 needs more bits than a machine word has
            for start in range(0, bits + 1, 30):
                size = min(30, bits + 1 - start)
                part = np.fmod(np.floor(np.ldexp(scaled, -start)), float(1 << size)).astype(
                    np.int64
                )
                digits[:, start : start + size] = part[:, None] >> np.arange(size) & 1
            known[key] = (
                int.from_bytes(np.packbits(digits, bitorder="little").tobytes(), "little")
                % _DIVISOR
            )
    return known[key]


def channels(program: Program, strip: Strip) -> list[list[tuple[Fraction, int]]]:
    """For each noisy operation its faults, each with its probability and the edge that it flips, or
    -1 if there is none.
    """
    detectors, sets = set(strip.detectors), len(program.detectors)
    names = [1 << d if d in detectors else 0 for d in range(sets)] + [1 << sets] * len(
        program.observables
    )
    index = {
        sum(1 << d for d in e.detectors) | (len(e.observables) << sets): i
        for i, e in enumerate(strip.edges)
    }
    faults = effects(program, names)
    out = []
    for op in reversed(program.ops):
        if op[0] == "noise":
            own = list(itertools.islice(faults, len(op[1])))
            if any(effect and effect not in index for _, effect in own):
                raise Unsupported("a fault that does not flip a single edge of the matching graph")
            out.append([(p, index[effect] if effect else -1) for p, effect in own])
    return out[::-1]


def strength(program: Program, base: Program) -> Fraction:
    """The least ``r`` such that no fault in ``program`` is more than ``r`` times as likely as in
    ``base``.

    Both have to be the same circuit, up to these probabilities, and faults with the probability
    zero are left out. The Lean command ``circuit_weaker`` finds the same number.
    """
    ratio, rest = Fraction(0), program.ops[::-1]
    for op in base.ops:
        if op[0] == "noise":
            own = {f[1:]: f.p for f in op[1]}
            if rest and rest[-1][0] == "noise" and all(f[1:] in own for f in rest[-1][1]):
                ratio = max(ratio, *(f.p / own[f[1:]] for f in rest.pop()[1]))
        elif not rest or rest.pop() != op:
            raise Unsupported("the circuits differ in more than the strength of the noise")
    if rest or (program.detectors, program.observables) != (base.detectors, base.observables):
        raise Unsupported("the circuits differ in more than the strength of the noise")
    return ratio


# --------------------------------------------------------------------------------------------------
# tables for numba


class Moves(NamedTuple):
    """The gaps, or the runs, that can begin at each node ``h``: the entries ``start[h]`` to
    ``start[h + 1] - 1``.
    """

    start: np.ndarray
    end: np.ndarray  # where the move ends, in increasing order for each node
    units: np.ndarray  # how many lanes the slack rises; negative for a gap
    # whether it can also be cut there, so that another one of the same kind follows
    cut: np.ndarray
    price: np.ndarray  # one for a gap; for a run the price of all walks that lead there


class Tables(NamedTuple):
    """The search of a certificate, and the noise of a circuit."""

    near: int
    far: int
    zero: int  # the lane for slack 0
    gaps: Moves
    runs: Moves
    # after[h, s]: the potential after a run that ended at h, with the slack in lane s
    after: np.ndarray
    before: np.ndarray  # before[a, s]: before a run from a
    low: np.ndarray  # the slack may not fall below this lane
    top: np.ndarray  # and higher slack counts as this lane
    stop: np.ndarray  # after a run, a path ends from this lane on
    home: np.ndarray  # the price of all walks from each node back to it, with the empty one
    # single steps by the node where they end: entries into[a] to into[a + 1] - 1 of the next two
    into: np.ndarray
    step_from: np.ndarray
    step_edge: np.ndarray
    price: np.ndarray  # the price of each edge
    u: np.ndarray  # its ends
    v: np.ndarray
    # the operations behind each edge: entries source[i] to source[i + 1] - 1 of the next two
    source: np.ndarray
    source_op: np.ndarray
    # the probability that this operation flips the edge, divided by the price
    source_share: np.ndarray
    # the edges that each operation can flip: entries op[k] to op[k + 1] - 1 of the next two
    op: np.ndarray
    op_edge: np.ndarray
    op_chance: np.ndarray
    # clock[k + 1] - clock[k] is -log(1 - p) for the probability p that operation k flips an edge
    clock: np.ndarray
    ratio: float  # the noise is weaker by this factor
    # so many edges an entry has at least; one with more edges is kept with the probability
    # ratio**(edges - least)
    least: int


def _grouped(keys: np.ndarray, groups: int) -> tuple[np.ndarray, np.ndarray]:
    """The order that sorts ``keys``, and where each group begins."""
    order = np.argsort(keys, kind="stable")
    return order, np.searchsorted(keys[order], np.arange(groups + 1))


def _operations(
    noise: list[list[tuple[Fraction, int]]], prices: Sequence[Fraction], ratio: Fraction
) -> dict[str, Any]:
    """The entries of :class:`Tables` that describe the noise."""
    # The operations, without the faults that flip no edge. An operation that always flips one has
    # the probability 1 - 2**-53: its interval on the clock would have no end otherwise, and those
    # after it would never have a fault.
    flips: list[dict[int, Fraction]] = []
    for faults in noise:
        flips.append({})
        for p, i in faults:
            if i >= 0:
                flips[-1][i] = flips[-1].get(i, Fraction(0)) + p
    flips = [x for x in flips if x]
    flat = [(k, i, p) for k, x in enumerate(flips) for i, p in x.items()]
    if not flat:
        raise Unsupported("there is no noise that can flip an edge")
    ops, op_edge = np.array([(k, i) for k, i, _ in flat], dtype=np.int64).T.copy()
    by_edge, source = _grouped(op_edge, len(prices))
    share = np.array([float(p / prices[i] / ratio) for _, i, p in flat])
    if np.max(np.bincount(op_edge, share, len(prices))) > 1 + 1e-9:
        raise ValueError("the faults behind an edge are more likely than its price")
    return dict(
        source=source,
        source_op=ops[by_edge],
        source_share=share[by_edge],
        op=np.searchsorted(ops, np.arange(len(flips) + 1)),
        op_edge=op_edge,
        op_chance=np.array([float(p) for _, _, p in flat]),
        clock=np.r_[
            0.0,
            np.cumsum(
                -np.log1p(-np.array([min(float(sum(x.values())), 1 - 2.0**-53) for x in flips]))
            ),
        ],
    )


def _tables(
    c: chain.Certificate, noise: list[list[tuple[Fraction, int]]], ratio: Fraction, least: int
) -> Tables:
    """``noise`` has the operations as :func:`channels` lists them. No edge is more likely than
    ``ratio`` times its price.
    """
    return Tables(**_search(c, ratio, least), **_operations(noise, c.price, ratio))


def _search(c: chain.Certificate, ratio: Fraction, least: int) -> dict[str, Any]:
    """The entries of :class:`Tables` that describe the list of the draws."""
    strip = c.strip
    size, far, near = strip.n + 2, strip.far, strip.near
    price = np.array([float(q) for q in c.price])
    u, v = np.array(strip.links, dtype=np.int64)[:, :2].T.copy()

    # single steps of a run: they do not leave far and do not enter near
    edge, first, last = np.r_[: len(u), : len(u)], np.r_[u, v], np.r_[v, u]
    inside = (first != far) & (last != near)
    edge, first, last = edge[inside], first[inside], last[inside]
    order, into = _grouped(last, size)
    factors = splu(
        (eye_array(size) - csc_array((price[edge], (first, last)), (size, size))).tocsc()
    )
    if factors.solve(np.ones(size)).min() < 0:
        raise Unsupported(
            "the noise is too strong: the prices of the runs do not add up to a finite number"
        )
    owner = c.runs.owner
    walks, home = np.zeros(len(owner)), np.zeros(size)
    for lo in range(0, size, 256):
        hi = min(size, lo + 256)
        ahead = factors.solve(np.eye(size, hi - lo, -lo), trans="T")
        part = slice(c.runs.start[lo], c.runs.start[hi])
        walks[part] = ahead[c.runs.other[part], owner[part] - lo]
        home[lo:hi] = ahead[np.arange(lo, hi), np.arange(hi - lo)]

    return dict(
        near=near,
        far=far,
        zero=c.zero,
        gaps=Moves(
            np.array(c.gaps.start),
            c.gaps.other,
            -c.gap_units,
            c.gaps.rim,
            np.ones(len(c.gaps.other)),
        ),
        runs=Moves(np.array(c.runs.start), c.runs.other, c.gain_units, c.runs.rim, walks),
        after=c.X,
        before=c.Y,
        low=c.zero - c.dip,
        top=c.zero + c.cap,
        stop=c.stop,
        home=home,
        into=into,
        step_from=first[order],
        step_edge=edge[order],
        price=price,
        u=u,
        v=v,
        ratio=float(ratio),
        least=least,
    )


# --------------------------------------------------------------------------------------------------
# the draws


@numba.njit(cache=True)
def _entry(moves: Moves, a: int, b: int) -> int:
    """The move from ``a`` to ``b``, or -1."""
    first, last = moves.start[a], moves.start[a + 1]
    while first < last:
        middle = (first + last) // 2
        if moves.end[middle] < b:
            first = middle + 1
        else:
            last = middle
    return first if first < moves.start[a + 1] and moves.end[first] == b else -1


@numba.njit(cache=True)
def _move(
    t: Tables, rng: np.random.Generator, begun: bool, h: int, s: int
) -> tuple[int, int, bool]:
    """Choose a move from node ``h`` with the slack in lane ``s``, before a run (``begun``) or after
    one: with its price times the potential of the next stage, divided by the potential here.
    Returns the end, the lane there and whether the move was cut, or the end -1 if the draw is void.
    """
    moves, here, turn, stay = (
        (t.runs, t.before, t.after, t.before) if begun else (t.gaps, t.after, t.before, t.after)
    )
    x = rng.random() * here[h, s]
    for j in range(moves.start[h], moves.start[h + 1]):
        a = moves.end[j]
        lane = min(s + moves.units[j], t.top[a])
        if lane < t.low[a]:
            continue
        x -= moves.price[j] * turn[a, lane]
        if x < 0:
            return a, lane, False
        if moves.cut[j]:
            x -= moves.price[j] * stay[a, lane]
            if x < 0:
                return a, lane, True
    return -1, 0, False


@numba.njit(cache=True)
def _run(t: Tables, rng: np.random.Generator, a: int, b: int, way: np.ndarray, size: int) -> int:
    """Choose a run from ``a`` to ``b`` that stays in the neighbourhood of ``a`` and does not come
    back to ``a``: with its price, divided by the price of all walks. Adds its edges to ``way``.
    Returns the new length, or -1 if the draw is void.
    """
    y, first = b, size
    while size < len(way) and size - first < len(t.price):
        x, found = rng.random() * t.runs.price[_entry(t.runs, a, y)], -1
        for j in range(t.into[y], t.into[y + 1]):
            z = t.step_from[j]
            e = _entry(t.runs, a, z)
            if z == a or e >= 0:
                x -= t.price[t.step_edge[j]] * (t.home[a] if z == a else t.runs.price[e])
                if x < 0:
                    found = j
                    break
        if found < 0:
            break
        way[size] = t.step_edge[found]
        size += 1
        y = t.step_from[found]
        if y == a:
            if rng.random() * t.home[a] >= 1:
                break
            way[first:size] = way[first:size][::-1].copy()
            return size
    return -1


@numba.njit(cache=True)
def _path(
    t: Tables, rng: np.random.Generator, way: np.ndarray, moves: np.ndarray
) -> tuple[int, int]:
    """Step 1: choose an entry of the list. Writes its edges and its moves, each as one number: the
    end, whether it was cut there, and the number of edges so far. Returns how many edges and moves
    there are, or -1 if the draw is void.
    """
    h, s, begun, size = t.near, t.zero, False, 0
    for count in range(min(len(t.price) + 1, _LONGEST) + 1):
        if not begun and s >= t.stop[h]:
            return size, count
        if count == min(len(t.price) + 1, _LONGEST):
            break
        a, s, cut = _move(t, rng, begun, h, s)
        if a >= 0 and begun:
            size = _run(t, rng, h, a, way, size)
        if a < 0 or size < 0:
            break
        moves[count] = (2 * a + cut) * _LONGEST + size
        h, begun = a, begun == cut
    return -1, -1


@numba.njit(cache=True)
def _faults(t: Tables, rng: np.random.Generator, way: np.ndarray, ops: np.ndarray) -> bool:
    """Step 2: choose an operation for each edge of the way. Returns whether the draw goes on."""
    for r in range(len(way)):
        x, k = rng.random(), -1
        for j in range(t.source[way[r]], t.source[way[r] + 1]):
            x -= t.source_share[j]
            if x < 0:
                k = t.source_op[j]
                break
        if k < 0 or (ops[:r] == k).any():
            return False
        ops[r] = k
    return True


@numba.njit(cache=True)
def _noise(t: Tables, rng: np.random.Generator, on: np.ndarray, ops: np.ndarray, size: int) -> int:
    """Step 3: the faults of all other operations than the first ``size`` ones. Adds them to
    ``ops``, and the edges that they flip to ``on``. Returns the new length.

    Between two faults the clock goes on by a random time with the exponential distribution. So each
    operation has a fault with the right probability, and those without a fault cost no time.
    """
    now, chosen = 0.0, ops[:size].copy()
    while True:
        now += rng.standard_exponential()
        k = np.searchsorted(t.clock, now, side="right") - 1
        if k >= len(t.op) - 1:
            return size
        now = float(t.clock[k + 1])
        if (chosen == k).any():
            continue
        own = t.op_chance[t.op[k] : t.op[k + 1]]
        x, j = rng.random() * own.sum(), 0
        while x >= own[j] and j + 1 < len(own):
            x -= own[j]
            j += 1
        on[size], ops[size] = t.op_edge[t.op[k] + j], k
        size += 1


class Drawn(NamedTuple):
    """The draws that are not void. Each list holds one part for each draw, one after the other:
    part ``k`` has the entries ``at[k]`` to ``at[k + 1] - 1``.
    """

    way_at: np.ndarray
    way: np.ndarray  # the edges of the way that was drawn
    moves_at: np.ndarray
    moves: np.ndarray  # its moves, as ``_path`` writes them
    pattern_at: np.ndarray
    # the edges that all faults of the pattern flip; an edge can appear more than once
    pattern: np.ndarray
    # whether each edge of the way took the first operation that flips it in the pattern
    lowest: np.ndarray


@numba.njit(cache=True)
def _draws(t: Tables, rng: np.random.Generator, count: int) -> Drawn:
    """Steps 1 to 3 for ``count`` draws."""
    way, moves = np.zeros(_LONGEST, np.int64), np.zeros(_LONGEST, np.int64)
    ops = np.zeros(len(t.op) + _LONGEST, np.int64)
    on = np.zeros_like(ops)
    # the first entry gives the type of a list, and is left out in the end
    ways, all_moves, patterns, lowest = [0], [0], [0], [True]
    way_at, moves_at, pattern_at = [0], [0], [0]
    for _ in range(count):
        length, last = _path(t, rng, way, moves)
        if length < 0 or (t.ratio < 1 and rng.random() >= t.ratio ** (length - t.least)):
            continue
        if not _faults(t, rng, way[:length], ops):
            continue
        on[:length] = way[:length]
        size = _noise(t, rng, on, ops, length)
        first = True
        for r in range(length):
            for j in range(size):
                first = first and not (on[j] == on[r] and ops[j] < ops[r])
        lowest.append(first)
        ways.extend(way[:length])
        all_moves.extend(moves[:last])
        patterns.extend(on[:size])
        way_at.append(len(ways) - 1)
        moves_at.append(len(all_moves) - 1)
        pattern_at.append(len(patterns) - 1)
    return Drawn(
        np.array(way_at),
        np.array(ways)[1:],
        np.array(moves_at),
        np.array(all_moves)[1:],
        np.array(pattern_at),
        np.array(patterns)[1:],
        np.array(lowest)[1:],
    )


# -----------------------------------------------------------------------------------------------
# which way is accepted


@numba.njit(cache=True)
def _trail(t: Tables, faults: np.ndarray, correction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A path from the near side to the far side whose edges lie in ``faults`` or in ``correction``,
    but not in both. Returns its edges and the nodes where they end.
    """
    head, tail = np.full(len(t.low), -1), np.full(2 * len(t.price), -1)
    twice = np.zeros(len(t.price), np.bool_)
    for i in faults:
        twice[i] = True
    for i in correction:
        twice[i] = not twice[i]
    for i in np.concatenate((faults, correction)):
        if twice[i]:  # now this means: it lies in one of them
            twice[i] = False
            for half, a in ((2 * i, t.u[i]), (2 * i + 1, t.v[i])):
                tail[half], head[a] = head[a], half
    came, queue = np.full(len(t.low), -1), [t.near]
    came[t.near] = 0
    while queue and came[t.far] < 0:
        a = queue.pop(0)
        half = head[a]
        while half >= 0:
            b = t.u[half // 2] if half % 2 else t.v[half // 2]
            if came[b] < 0:
                came[b] = half
                queue.append(b)
            half = tail[half]
    edges, nodes, b = [0], [t.far], t.far
    while b != t.near:
        if came[b] < 0:
            raise ValueError("the correction does not lie in the wrong class")
        half = came[b]
        nodes.append(b)
        edges.append(half // 2)
        b = t.v[half // 2] if half % 2 else t.u[half // 2]
    return np.array(edges[1:][::-1]), np.array(nodes[1:][::-1])


@numba.njit(cache=True)
def _follow(t: Tables, faults: np.ndarray, correction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The way on which the proof finds an entry of the list in a possible failure.

    ``faults`` are the edges that occur an odd number of times, and ``correction`` is a correction
    in the wrong class that is lightest up to the tolerance. Together they contain a trail from the
    near side to the far side, and the search follows it. A gap goes on until a fault comes, and a
    run as long as there are faults. Either is cut before the trail leaves the neighbourhood of the
    node where it began. Returns the edges and the moves in the form that ``_path`` uses.
    """
    trail, nodes = _trail(t, faults, correction)
    occurs = np.zeros(len(t.price), np.bool_)
    occurs[faults] = True
    # a gap or a run begins at h, after r steps on the trail
    h, s, begun, r = t.near, t.zero, False, 0
    way, moves = [0], [0]
    while begun or s < t.stop[h]:
        kind = t.runs if begun else t.gaps
        while r < len(trail) and occurs[trail[r]] == begun:
            if _entry(kind, h, nodes[r]) < 0 and (begun or nodes[r] != t.far):
                break
            if begun:
                way.append(trail[r])
            r += 1
        cut = r < len(trail) and occurs[trail[r]] == begun
        h, before = nodes[r - 1] if r else t.near, h
        j = _entry(kind, before, h)
        if j < 0 or (cut and not kind.cut[j]) or s + kind.units[j] < t.low[h]:
            raise ValueError("the search does not follow the trail")
        s, begun = min(s + kind.units[j], t.top[h]), begun == cut
        moves.append((2 * h + cut) * _LONGEST + len(way) - 1)
    return np.array(way[1:]), np.array(moves[1:])


@dataclass
class Sample:
    """What some draws say."""

    draws: int = 0
    sure: int = 0
    """How many accepted patterns are failures of every decoder that keeps the contract."""
    possible: int = 0
    """How many accepted patterns are failures of some decoder that keeps the contract."""
    void: int = 0
    """How many draws gave no pattern."""
    harmless: int = 0
    """How many patterns are no possible failures. They do not count."""
    wrong: int = 0
    """On how many accepted patterns the decoder is wrong, if one was run."""
    least: int = 0
    """On how many accepted patterns ``Graph.least`` is wrong, the decoder that answers with the
    least observable of a lightest correction: with no flip if the lightest corrections of both
    classes weigh the same.
    """

    @property
    def refused(self) -> int:
        """How many possible failures were not accepted, because a draw can find them in several
        ways.
        """
        return self.draws - self.void - self.harmless - self.possible

    def __add__(self, other: Sample) -> Sample:
        return Sample(*(getattr(self, k) + getattr(other, k) for k in self.__dataclass_fields__))


def _first_potential(c: chain.Certificate) -> Fraction:
    """The potential where every path begins: the bound of the certificate, as an exact number."""
    return Fraction(int(c.X[c.strip.near, c.zero] * 2.0**c.potential_bits), 1 << c.potential_bits)


class Sampler:
    """Draws patterns of faults with a certificate.

    ``program`` is the circuit that the certificate is about. Or it is the same circuit with weaker
    noise, where no fault is more than ``ratio`` times as likely. Then ``least`` says how many edges
    each entry of the list has at least.
    """

    def __init__(
        self, c: chain.Certificate, program: Program, ratio: Fraction = Fraction(1), least: int = 0
    ):
        if not 0 < ratio <= 1:
            raise ValueError("the noise of the certificate is not weaker, and there is some noise")
        self.c = c
        self.noise, self.ratio = channels(program, c.strip), ratio
        self.tables = _tables(c, self.noise, ratio, least)
        self.bound = ratio**least * _first_potential(c)
        """``U``, as an exact number."""
        # its last node is the near side, and its boundary is the far side
        self.matching = ClassWeights(c.strip).matching
        self.weight = np.array([w for *_, w in c.strip.links], dtype=np.int64)
        self.detectors = len(program.detectors)
        name = {c.strip.far: -1, c.strip.near: c.strip.n}
        self._edge = {
            frozenset((u, name.get(v, v))): i for i, (u, v, _) in enumerate(c.strip.links)
        }
        if len(self._edge) < len(self.weight):
            raise Unsupported("two edges of the matching graph join the same nodes")

    def draw(
        self, draws: int, rng: np.random.Generator, predict: Predictor | None = None
    ) -> Sample:
        """Make so many independent draws. If there is a decoder, count the accepted patterns on
        which it is wrong.
        """
        out = Sample()
        for lo in range(0, draws, _BLOCK):
            count = min(_BLOCK, draws - lo)
            drawn = _draws(self.tables, rng, count)
            right, wrong = self._weights(drawn)
            sure, possible = right > wrong + self.c.tolerance, wrong <= right + self.c.tolerance
            taken = self._accept(drawn, possible, wrong)
            mistakes = self._mistakes(drawn, taken, predict) if predict is not None else 0
            least = np.where(
                self._flipped(self._syndromes(drawn)) == 1, wrong <= right, wrong < right
            )
            out += Sample(
                count,
                sure=int((sure & taken).sum()),
                possible=int(taken.sum()),
                void=count - len(sure),
                harmless=int((~possible).sum()),
                wrong=mistakes,
                least=int((least & taken).sum()),
            )
        return out

    def _mistakes(self, drawn: Drawn, taken: np.ndarray, predict: Predictor) -> int:
        """On how many of the accepted patterns a decoder is wrong. It gets the syndrome of the
        pattern, which lies at the detectors of the part: the theorem is about a decoder that reads
        only these.
        """
        strip = self.c.strip
        z = self._syndromes(drawn)[taken]
        if not len(z):
            return 0
        events = np.zeros((len(z), self.detectors), dtype=np.uint8)
        events[:, strip.detectors] = z[:, : strip.n]
        flipped = self._flipped(z)
        answers = np.asarray(predict(events))
        if answers.size != len(z):
            raise ValueError(
                f"the contract is about one observable, but the answers have the shape {answers.shape}"
            )
        return int((answers.reshape(len(z)) != flipped).sum())

    def _flipped(self, z: np.ndarray) -> np.ndarray:
        """Whether the pattern flips the observable, from a row of :meth:`_syndromes`."""
        n = self.c.strip.n
        flipped: np.ndarray = (
            z[:, :n].astype(np.int64) @ np.array(self.c.strip.side, dtype=np.int64) + z[:, n]
        ) % 2
        return flipped

    def _odd(self, drawn: Drawn) -> tuple[np.ndarray, np.ndarray]:
        """For all patterns the edges that occur an odd number of times, each with the number of the
        pattern.
        """
        number = np.repeat(np.arange(len(drawn.pattern_at) - 1), np.diff(drawn.pattern_at))
        key, times = np.unique(number * len(self.weight) + drawn.pattern, return_counts=True)
        return np.divmod(key[times % 2 == 1], len(self.weight))

    def _syndromes(self, drawn: Drawn) -> np.ndarray:
        """One row for each pattern: the detection events, and whether an odd number of its edges
        touches the near side.
        """
        n, (number, edge) = self.c.strip.n, self._odd(drawn)
        out = np.zeros((len(drawn.pattern_at) - 1, n + 2), dtype=np.uint8)
        for a in (self.tables.u, self.tables.v):
            np.bitwise_xor.at(out, (number, a[edge]), 1)
        out[:, n] = out[:, n + 1]
        return out[:, : n + 1]

    def _weights(self, drawn: Drawn) -> tuple[np.ndarray, np.ndarray]:
        """For each pattern the weights of the lightest corrections in the right and in the wrong
        class.
        """
        z = self._syndromes(drawn)
        right = self.matching.decode_batch(z, return_weights=True)[1]
        z[:, -1] ^= 1
        wrong = self.matching.decode_batch(z, return_weights=True)[1]
        return np.rint(right).astype(np.int64), np.rint(wrong).astype(np.int64)

    def _accept(self, drawn: Drawn, possible: np.ndarray, wrong: np.ndarray) -> np.ndarray:
        """Step 4 for the possible failures: whether the way that was drawn is the one that the
        proof finds.
        """
        out = np.zeros(len(possible), dtype=bool)
        z = self._syndromes(drawn)
        z[:, -1] ^= 1
        number, edge = self._odd(drawn)
        odd_at = np.searchsorted(number, np.arange(len(possible) + 1))
        for k in np.nonzero(possible & drawn.lowest)[0].tolist():
            ends = self.matching.decode_to_edges_array(z[k])
            correction = np.array([self._edge[frozenset(e)] for e in ends.tolist()], dtype=np.int64)
            if self.weight[correction].sum() != wrong[k]:
                raise ArithmeticError(
                    "the correction does not have the weight that was found before"
                )
            way, moves = _follow(self.tables, edge[odd_at[k] : odd_at[k + 1]], correction)
            out[k] = np.array_equal(
                way, drawn.way[drawn.way_at[k] : drawn.way_at[k + 1]]
            ) and np.array_equal(moves, drawn.moves[drawn.moves_at[k] : drawn.moves_at[k + 1]])
        return out


def noise_differences(text: Path, sampler: Sampler) -> list[str]:
    """Compare the list of operations in the theorems, which Lean has printed to a file, with what
    the sampler draws from: with its list of operations, and with the tables that are made from it.
    """
    out = lean.operation_differences(
        text, [(e.detectors, e.observables) for e in sampler.c.strip.edges], sampler.noise
    )
    if not out:
        again = _operations(lean.read_operations(text)[1], sampler.c.price, sampler.ratio)
        for name, table in again.items():
            if not np.array_equal(getattr(sampler.tables, name), table):
                out.append(f"the table {name!r} of the sampler does not belong to its operations")
    return out


def search_differences(
    text: Path, sampler: Sampler, ratio: Fraction = Fraction(1), least: int = 0
) -> list[str]:
    """Compare the search in the theorems, which Lean has printed to a file, with the one that the
    sampler draws from: the edges with their weights and prices, the detectors, the tolerance, the
    potentials, the bound, and all tables that are made from them. The theorems are about ``ratio``
    times these prices, and ``ratio**least`` times this bound.
    """
    own = sampler.c
    c, potentials = read_search(text, own)
    out = [
        f"the price of edge {i}: {b} instead of {a}"
        for i, (a, b) in enumerate(zip(c.price, own.price))
        if a != b
    ]
    for what, a, b in (
        ("the edges and their weights", c.strip.links, own.strip.links),
        (
            "the weights of the edges",
            [w for *_, w in c.strip.links],
            [e.weight for e in own.strip.edges],
        ),
        ("the detectors", c.strip.detectors, own.strip.detectors),
        ("the sides of the observable", c.strip.side, own.strip.side),
        ("the tolerance", c.tolerance, own.tolerance),
        ("the weight of one step of the slack", c.step, own.step),
        ("the radius", c.radius, own.radius),
        ("the weights in the sampler", [w for *_, w in c.strip.links], sampler.weight.tolist()),
        ("the factor of the prices", ratio, sampler.ratio),
        ("the bound", ratio**least * _first_potential(c), sampler.bound),
    ):
        if a != b:
            out.append(f"{what}: {str(b)[:80]} instead of {str(a)[:80]}")
    out += potentials
    if not out:
        for name, table in _search(c, ratio, least).items():
            mine = getattr(sampler.tables, name)
            pairs = zip(mine, table) if isinstance(table, Moves) else [(mine, table)]
            if not all(np.array_equal(x, y) for x, y in pairs):
                out.append(f"the table {name!r} of the sampler does not belong to the search")
    return out


# --------------------------------------------------------------------------------------------------
# the limits


def _shares(n: int, a: float, b: float, confidence: float | str) -> tuple[float, float]:
    """The limits of Clopper and Pearson for the probabilities of two events, of which ``n`` draws
    have seen ``a`` and ``b``.
    """
    risk = 1 - Fraction(str(confidence))
    if not 0 < risk < 1:
        raise ValueError(f"a confidence between zero and one is expected instead of {confidence}")
    side = float(risk / 2)
    return float(beta.ppf(side, a, n - a + 1)) if a > 0 else 0.0, float(
        beta.isf(side, b + 1, n - b)
    ) if b < n else 1.0


def limits(
    sample: Sample, bound: Fraction | float, confidence: float | str = "0.999"
) -> tuple[float, float]:
    """Limits for the logical error rates of all decoders that keep the contract.

    The Lean command ``drawn_certificate`` finds and proves the same ones, rounded to five digits.
    An upper limit is at most one, like every rate.
    """
    if not 0 <= sample.sure <= sample.possible <= sample.draws:
        raise ValueError(f"these numbers do not fit together: {sample}")
    low, high = _shares(sample.draws, sample.sure, sample.possible, confidence)
    return low * float(bound), min(1.0, high * float(bound))


def draws_needed(ratio: float, width: float, confidence: float | str = "0.999") -> int:
    """How many draws bring both limits within the share ``width`` of the rate, if the bound is
    ``ratio`` times as large.
    """
    if ratio <= 1 or width <= 0:
        raise ValueError("the bound is larger than the rate, and the limits cannot be equal")

    def enough(n: int) -> bool:
        low, high = _shares(n, n / ratio, n / ratio, confidence)
        return low * ratio >= 1 - width and high * ratio <= 1 + width

    few, many = 0, 1
    while not enough(many):
        few, many = many, 2 * many
    while many - few > max(1, many // 1000):
        middle = (few + many) // 2
        few, many = (few, middle) if enough(middle) else (middle, many)
    return many


# --------------------------------------------------------------------------------------------------
# the proof


def limits_from_draws(
    base: Certificate,
    draws: int,
    confidence: float | str,
    seed: int | None,
    circuit: stim.Circuit | None,
    second_kernel: bool,
    decoder: Any = None,
) -> Certificate:
    """What :meth:`scalerqec.certify.Certificate.drawn` does for a certificate of the chain
    route.
    """
    if base.route == "fewest":
        base = _along_all_chains(base)
    if base.route != "chain":
        raise Unsupported("draws need a certificate from the chain route")
    risk = 1 - Decimal(str(confidence))
    if not 0 < risk < 1:
        raise ValueError("the confidence lies between zero and one")
    if draws < 1:
        raise ValueError("at least one draw is needed")
    with new_files(base.directory, "Drawn") as name:
        return _limits_from_draws(base, name, draws, risk, seed, circuit, second_kernel, decoder)


def _along_all_chains(base: Certificate) -> Certificate:
    """A certificate of the chain route for the same circuit and the same weights, in the folder
    ``chain``. The draws need all chains, and that of the route ``"fewest"`` leaves most of them out.
    """
    from .routes import certify  # which imports the module of the certificates

    folder = base.directory / "chain"

    def text(directory: Path, name: str) -> bytes:
        path = directory / name
        return path.read_bytes() if path.exists() else b""

    names = ["circuit.stim", "weights.stim"]
    if (folder / "summary.json").exists():
        there = Certificate.load(folder)
        same = all(text(folder, name) == text(base.directory, name) for name in names)
        if same and there.tolerance == base.tolerance:
            return there
    circuit, weights = (base.directory / name for name in names)
    return certify(
        stim.Circuit.from_file(str(circuit)),
        route="chain",
        shots=0,
        tolerance=base.tolerance,
        weights_from=stim.Circuit.from_file(str(weights)) if weights.exists() else None,
        directory=folder,
    )


def _limits_from_draws(
    base: Certificate,
    name: str,
    draws: int,
    risk: Decimal,
    seed: int | None,
    circuit: stim.Circuit | None,
    second_kernel: bool,
    decoder: Any,
) -> Certificate:
    """The same, with files whose names begin with ``name``. The limits are wrong with the
    probability ``risk`` at most.
    """
    folder, about, noisy = base.directory, "run", "circuit.stim"
    commands = f'drawn_certificate draws from run "{name}.txt"'
    program, ratio, least = read_circuit(stim.Circuit.from_file(folder / noisy)), Fraction(1), 0
    if circuit is not None:
        weaker = read_circuit(circuit)
        ratio, least = strength(weaker, program), base.faults or 0
        if ratio > 1:
            raise Unsupported(
                f"a fault is {float(ratio):.4g} times as likely as in the certified circuit"
            )
        if ratio == 0:
            raise Unsupported("there is no noise that can flip an edge")
        program, about, noisy = weaker, "weaker", f"{name}.stim"
        write(folder, noisy, circuit_text(circuit))
        commands = (
            f'{NO_LIMIT}circuit_weaker weaker "{noisy}" run "circuit.stim"\n{commands} for weaker'
        )

    # the draws
    start = time.time()
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0])
    sampler = Sampler(
        read_tables((folder / "certificate.txt").read_text(encoding="utf8")), program, ratio, least
    )
    predict = None
    if decoder is not None:  # the decoder is made for the noise that the certified one was made for
        weights = folder / (
            "weights.stim" if (folder / "weights.stim").exists() else "circuit.stim"
        )
        predict = compile_decoder(decoder, error_model(stim.Circuit.from_file(weights))[0])
    found = sampler.draw(draws, np.random.default_rng(seed), predict)
    out = Certificate("drawn", [], folder, faults=base.faults, tolerance=base.tolerance)
    out.circuit = noisy
    out.seconds["draws"] = time.time() - start
    out.size = {
        x: getattr(found, x)
        for x in ("draws", "sure", "possible", "refused", "harmless", "void", "least")
    }
    U = sampler.bound
    numbers = (
        f"draws {draws}\nsure {found.sure}\npossible {found.possible}\nconfidence {1 - risk:f}\n"
    )
    numbers += f"bound {U.numerator} {U.denominator}\nleast {found.least}\n"
    if predict is not None:
        numbers += f"wrong {found.wrong}\n"
    write(folder, f"{name}.txt", numbers)

    # the proof
    imports = "import Proof\nimport LerProof.LoadDrawn\nimport LerProof.LoadWeaker\nimport LerProof.ShowOperations\n"
    commands += f'\n{NO_LIMIT}show_statement {about} "{name}statement.txt"\n'
    commands += f'{NO_LIMIT}show_part_operations {about}.circuit run.part "{name}operations.txt"\n'
    commands += f'{NO_LIMIT}show_search run "{name}search.txt"\n'
    write(folder, f"{name}Proof.lean", imports + HEADER + commands)
    result = lean.compile_file(folder, f"{name}Proof")
    out.seconds["proof"] = result.seconds
    ends = re.compile(r"logical error rate at least (\d+)/(\d+) and at most (\d+)/(\d+)")
    message, first = next((x, m) for x in result.messages if (m := ends.match(x)))
    a, b, c, d = map(int, first.groups())
    smaller = re.search(r"prices times (\d+)/(\d+), bound times \(\d+/\d+\)\^(\d+); ", message)
    if (smaller is None) != (circuit is None):
        raise lean.LeanError("the theorems are about another circuit")
    power = (
        (Fraction(int(smaller[1]), int(smaller[2])), int(smaller[3]))
        if smaller
        else (Fraction(1), 0)
    )
    if wrong := search_differences(folder / f"{name}search.txt", sampler, *power):
        raise lean.LeanError(
            f"the draws do not come from the search in the theorems: {'; '.join(wrong[:3])}"
        )
    if wrong := noise_differences(folder / f"{name}operations.txt", sampler):
        raise lean.LeanError(
            f"the draws do not come from the operations in the theorems: {'; '.join(wrong[:3])}"
        )
    out.lower_limit, out.limit, out.confidence = Fraction(a, b), Fraction(c, d), f"{1 - risk:f}"

    # the claims
    other = (folder / "weights.stim").exists()
    words, spec = contract_text(base.tolerance, other, "circuit.stim" if about == "weaker" else "")
    side = Fraction(risk) / 2
    made = f"The draws were made with the bound U = {U.numerator}/{U.denominator}, about {float(U):.6g}"
    said = (
        f"{words} has{' on ' + noisy if about == 'weaker' else ''} a logical error rate of at least {a / b:.5g} and at most "
        f"{c / d:.5g}, or so many sure failures or so few possible ones among {draws} draws have a probability of at most "
        f"{float(side):g}.  {made}"
    )
    concrete = (
        f"The decoder `lightest`, a program in Lean that is proved to keep this contract, has{' on ' + noisy if about == 'weaker' else ''} "
        f"a logical error rate of at least {a / b:.5g} and at most {c / d:.5g}, or so many sure failures or so few possible "
        f"ones among {draws} draws have a probability of at most {float(side):g}"
    )
    rare = (
        f"One of two events has a probability of at most {float(side):g}: that among {draws} independent draws at least "
        f"{found.sure} are accepted on which all these decoders fail, or that at most {found.possible} are accepted on which "
        "one of them may fail"
    )
    worth = f"Limits that are found in this way from {draws} draws are wrong with a probability of at most {float(risk):g}"
    rule = (
        f"{worth}.  Here `guess₁` and `guess₂` stand for any way to guess the limits for all numbers of failures: a guess that "
        "does not pass the check of the proof is replaced by a trivial limit"
    )

    def lean_number(x: Fraction) -> str:
        return f"({x.numerator} : Rat) / {x.denominator}"

    prices = (
        "those of the certificate" if about == "run" else f"{ratio} times those of the certificate"
    )
    law = (
        "The law of one draw, with the four steps in `Drawn.draw`.  The sets of edges are those that the search of the "
        f"certificate finds, the prices are {prices}, and the sum of their products is at most the number after them, U, about {float(U):.6g}.  "
        f"The noise is that of the operations `{about}.circuit.channels run.part`, a list that is computed from the circuit"
    )

    def wrapped(text: str) -> str:
        return "\n".join(textwrap.wrap(f"{text}.", 120))

    text = _CLAIMS.format(
        law=wrapped(law),
        rare=wrapped(rare),
        said=wrapped(said),
        concrete=wrapped(concrete),
        rule=wrapped(rule),
        spec=spec,
        about=about,
        low=f"({a} : Rat) / {b}",
        high=f"({c} : Rat) / {d}",
        n=draws,
        sure=f"Chance.number (Drawn.Sure run.part {base.tolerance}) l",
        possible=f"Chance.number (Drawn.Maybe run.part {base.tolerance}) l",
        a=found.sure,
        b=found.possible,
        side=lean_number(side),
        risk=lean_number(2 * side),
        ratio="1" if about == "run" else f"({lean_number(ratio)})",
        bound=f"({lean_number(sampler.bound)})",
        given=f"{draws} {side.numerator} {side.denominator}",
    )
    law_is_one = "The law of one draw in these theorems is a law: none of its probabilities is negative, and they add up to one"
    out.claims = [
        Claim("drawn_limits", said, out.lower_limit, out.limit),
        Claim("lightest_limits", concrete, out.lower_limit, out.limit),
        Claim("drawn_confidence", worth),
        Claim("oneDraw_proper", law_is_one),
    ]
    out.notes.append(
        f"{found.sure} of {draws} draws were accepted and are failures of all these decoders, {found.possible} were accepted "
        "and are failures of some; Lean cannot check this, nor that the draws were independent and had the law in the theorem"
    )
    one = re.compile(
        r".*the decoder Graph\.least that is wrong on \d+ draws: at least (\d+)/(\d+) and at most (\d+)/(\d+)"
    )
    a, b, c, d = next(map(int, m.groups()) for x in result.messages if (m := one.match(x)))
    out.decoder_limits["Graph.least"] = Fraction(a, b), Fraction(c, d)
    which = "the decoder that answers each syndrome with the least observable of its lightest explanations"
    said_least = (
        f"For {which}, a definition in Lean, the logical error rate{' on ' + noisy if about == 'weaker' else ''} is at least "
        f"{a / b:.5g} and at most {c / d:.5g}, or the number of accepted draws on which this decoder is wrong has a "
        f"probability of at most {float(side):g}.  Nothing is assumed about a decoder.  The program counted {found.least} such "
        f"draws among {draws}.  {made}.  Lean does not check that the draws were independent and had this law, nor that the "
        "program computes this decoder"
    )
    rare_least = (
        f"One of two events has a probability of at most {float(side):g}: that among {draws} independent draws at least "
        f"{found.least} are accepted on which {which} is wrong, or that at most {found.least} are.  It is applied to the "
        "syndrome of the pattern, which lies in the part, so it needs only the edges of the part"
    )
    worth_least = f"For this decoder: {worth[0].lower()}{worth[1:]}"
    text += _LEAST.format(
        rare=wrapped(rare_least),
        said=wrapped(said_least),
        worth=wrapped(worth_least),
        about=about,
        low="(0 : Rat)" if a == 0 else f"({a} : Rat) / {b}",
        high=f"({c} : Rat) / {d}",
        n=draws,
        k=found.least,
        wrong="Chance.number (Drawn.Wrong run.part run.part.least) l",
        side=lean_number(side),
        risk=lean_number(2 * side),
        bound=f"({lean_number(sampler.bound)})",
        given=f"{draws} {side.numerator} {side.denominator}",
    )
    out.claims += [
        Claim("least_limits", said_least, Fraction(a, b), Fraction(c, d)),
        Claim("least_confidence", worth_least),
    ]
    out.notes.append(
        f"{found.least} accepted draws are failures of {which}; Lean cannot check that the program computes this decoder"
    )
    if predict is not None:
        one = re.compile(
            r".*the decoder that is wrong on \d+ draws: at least (\d+)/(\d+) and at most (\d+)/(\d+)"
        )
        a, b, c, d = next(map(int, m.groups()) for x in result.messages if (m := one.match(x)))
        given = (
            decoder
            if isinstance(decoder, str)
            else getattr(decoder, "__name__", type(decoder).__name__)
        )
        out.decoder_limits[given] = Fraction(a, b), Fraction(c, d)
        reads = "that reads only the detectors of the part of the certificate"
        counted = (
            f"The program counted {found.wrong} accepted draws on which the given decoder is wrong, where it saw the syndrome "
            f"of the pattern.  {made}.  Lean does not check that the draws were independent and had this law, nor that the program ran "
            "the decoder `D` of the theorem, nor that this decoder keeps the contract and reads only these detectors"
        )
        said_one = (
            f"A decoder within the contract {reads} has{' on ' + noisy if about == 'weaker' else ''} a logical error rate of "
            f"at least {a / b:.5g} and at most {c / d:.5g}, or the numbers of accepted draws on which this very decoder is "
            f"wrong have a probability of at most {float(side):g}.  This rests on an identity: its rate is the bound times "
            f"the probability that a draw is accepted and the decoder is wrong.  {counted}"
        )
        lower_one = (
            f"Any decoder {reads}, with or without a contract, has a logical error rate of at least {a / b:.5g}, or so many "
            f"accepted draws on which it is wrong have a probability of at most {float(side):g}"
        )
        rare_one = (
            f"One of two events has a probability of at most {float(side):g}: that among {draws} independent draws at least "
            f"{found.wrong} are accepted on which the decoder `D` is wrong, or that at most {found.wrong} are"
        )
        worth_one = f"For one such decoder: {worth[0].lower()}{worth[1:]}"
        text += _ONE.format(
            rare=wrapped(rare_one),
            said=wrapped(said_one),
            lower=wrapped(lower_one),
            worth=wrapped(worth_one),
            spec=spec,
            about=about,
            low="(0 : Rat)" if a == 0 else f"({a} : Rat) / {b}",
            high=f"({c} : Rat) / {d}",
            n=draws,
            k=found.wrong,
            wrong="Chance.number (Drawn.Wrong run.part D) l",
            side=lean_number(side),
            risk=lean_number(2 * side),
            bound=f"({lean_number(sampler.bound)})",
            given=f"{draws} {side.numerator} {side.denominator}",
        )
        out.claims += [
            Claim("decoder_limits", said_one, Fraction(a, b), Fraction(c, d)),
            Claim("decoder_lower", lower_one, Fraction(a, b)),
            Claim("decoder_confidence", worth_one),
        ]
        out.size["wrong"] = found.wrong
        out.notes.append(
            f"the given decoder is wrong on {found.wrong} accepted draws; Lean cannot check this, nor that it is the decoder of "
            "the theorem"
        )
    if out.limit == 1:
        out.notes.append("so few draws give no better upper limit than one for all these decoders")
    out.notes.append(
        "the program drew from the search in the theorems: its edges, weights, prices, potentials and bound are those that Lean "
        "has printed from the compiled proof (of the potentials the remainders modulo 2^521 - 1), and all its tables belong to them"
    )
    out.notes.append(lean.same_operations(sampler.noise, f"{about}.circuit.channels run.part"))
    out.notes.append(f"the seed of the draws is {seed}")
    if circuit is not None:
        out.notes.append(
            f"no fault is more than {float(ratio):.4g} times as likely as in circuit.stim"
        )
    strip = sampler.c.strip
    # `circuit_weaker` keeps the graph
    graph = [*strip.edges, *strip.rest] if about == "run" else None
    finish(folder, out, text, program, graph, None, second_kernel, name)
    write(folder, f"{name}summary.json", json.dumps(out.summary(), indent=1) + "\n")
    return out


_CLAIMS = """/-- {law} -/
noncomputable def oneDraw : Chance (Option Drawn.Tally) :=
  run.search.draw run.part {ratio} {bound} {about}.circuit

/-- This is a law: none of its probabilities is negative, and they add up to one. -/
theorem oneDraw_proper : oneDraw.Proper :=
  draws.proper

/-- {rare} -/
def unlikelyDraws : Prop :=
  Chance.Pr (shots oneDraw {n}) (fun l => {a} ≤ {sure}) ≤ {side} ∨
    Chance.Pr (shots oneDraw {n}) (fun l => {possible} ≤ {b}) ≤ {side}

/-- {said} -/
theorem drawn_limits {{D : Nat → Nat}} (h : {spec}) : ({low} ≤ {about}.circuit.ler D ∧
    {about}.circuit.ler D ≤ {high}) ∨ unlikelyDraws :=
  draws.drawn h

/-- {concrete} -/
theorem lightest_limits : ({low} ≤ {about}.circuit.ler (lightest run.graph) ∧
    {about}.circuit.ler (lightest run.graph) ≤ {high}) ∨ unlikelyDraws :=
  drawn_limits ((lightest_minWeight _).mono (Nat.zero_le _))

/-- {rule} -/
theorem drawn_confidence (guess₁ guess₂ : Nat → Chance.Guess) :
    Chance.Pr (shots oneDraw {n}) (fun l => ∃ D : Nat → Nat, {spec} ∧
      ¬ (Chance.lowerOf {bound} {given} guess₁
            ({sure}) ≤ {about}.circuit.ler D ∧
          {about}.circuit.ler D ≤ Chance.upperOf {bound} {given} guess₂
            ({possible}))) ≤ {risk} :=
  draws.confidence guess₁ guess₂
"""

_LEAST = """
/-- {rare} -/
def unlikelyLeast : Prop :=
  Chance.Pr (shots oneDraw {n}) (fun l => {k} ≤ {wrong}) ≤ {side} ∨
    Chance.Pr (shots oneDraw {n}) (fun l => {wrong} ≤ {k}) ≤ {side}

/-- {said} -/
theorem least_limits : ({low} ≤ {about}.circuit.ler run.graph.least ∧
    {about}.circuit.ler run.graph.least ≤ {high}) ∨ unlikelyLeast :=
  draws.least

/-- {worth} -/
theorem least_confidence (guess₁ guess₂ : Nat → Chance.Guess) :
    Chance.Pr (shots oneDraw {n}) (fun l =>
      ¬ (Chance.lowerOf {bound} {given} guess₁
            ({wrong}) ≤ {about}.circuit.ler run.graph.least ∧
          {about}.circuit.ler run.graph.least ≤ Chance.upperOf {bound} {given} guess₂
            ({wrong}))) ≤ {risk} :=
  draws.least_confidence guess₁ guess₂
"""

_ONE = """
/-- {rare} -/
def unlikelyMistakes (D : Nat → Nat) : Prop :=
  Chance.Pr (shots oneDraw {n}) (fun l => {k} ≤ {wrong}) ≤ {side} ∨
    Chance.Pr (shots oneDraw {n}) (fun l => {wrong} ≤ {k}) ≤ {side}

/-- {said} -/
theorem decoder_limits {{D : Nat → Nat}} (reads : ∀ s, D s = D (s &&& run.part.touched)) (h : {spec}) :
    ({low} ≤ {about}.circuit.ler D ∧
    {about}.circuit.ler D ≤ {high}) ∨ unlikelyMistakes D :=
  draws.decoder reads h

/-- {lower} -/
theorem decoder_lower {{D : Nat → Nat}} (reads : ∀ s, D s = D (s &&& run.part.touched)) :
    {low} ≤ {about}.circuit.ler D ∨
    Chance.Pr (shots oneDraw {n}) (fun l => {k} ≤ {wrong}) ≤ {side} :=
  draws.decoder_lower reads

/-- {worth} -/
theorem decoder_confidence (guess₁ guess₂ : Nat → Chance.Guess) {{D : Nat → Nat}}
    (reads : ∀ s, D s = D (s &&& run.part.touched)) (h : {spec}) :
    Chance.Pr (shots oneDraw {n}) (fun l =>
      ¬ (Chance.lowerOf {bound} {given} guess₁
            ({wrong}) ≤ {about}.circuit.ler D ∧
          {about}.circuit.ler D ≤ Chance.upperOf {bound} {given} guess₂
            ({wrong}))) ≤ {risk} :=
  draws.decoder_confidence guess₁ guess₂ reads h
"""
