"""The lower end for the decoder `matching` that allows other errors, and the tables that Lean needs for it.

The lower end in `RateCurve.sets` adds up sets of ``h = (d + 1) / 2`` errors after which every lightest correction has another
logical value, and lets no other error happen. At p = 1/1000 this costs a factor of 26 for the distance 9. Here other errors may
happen. The decoder still gives another logical value, if two things are true for the curve through the errors of the set:

* No other error is close to it. The kernel adds up what the edges cost that are: `Others.near`.
* No arc of other errors is as good. An arc goes away from the curve and comes back to it, or goes to a side, and it has errors with
  lightest corrections between them. The kernel needs a bound for all arcs between two places together. These are the tables that
  this module makes.

A table is the solution of ``Z = base + gaps * errors * Z``: an arc is only its last gap, or it has one more error. Python solves it
with floating-point numbers, and proves nothing. Lean solves it again with whole numbers, and checks that every number of the table
is large enough (`Plan.run` in Lean).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cache
from math import ceil, floor
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2

from ..language.reader import RAISED
from ._exact import power, shown, text, times

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from ._lean import Step

ERRORS = {
    (1, 0, 0): (5, 42),
    (1, 1, 1): (5, 19),
    (1, 1, 0): (5, 22),
    (1, 0, 1): (5, 8),
    (0, 0, 1): (4, 58),
    (0, 1, 0): (6, 8),
}
"""The errors between two checks: how many levels, columns and rounds each one goes, its weight for `matching` with the weights
"uneven", and its largest probability in units of p/15."""
FEES = [fee for _, fee in ERRORS.values()]
SIDE, ACROSS, TIME, TOP = 4, 5, 4, 6
"""The weight of an error at a side, to another level and in time, and the largest one."""
BANK = 99
"""All errors from one check to a side, in units of p/15."""
CLOSE = 7
"""An edge is close to the curve if a correction from one to the other has a smaller weight."""
SLOPES = Fraction(2), Fraction(3, 2)
"""How much less likely an arc is for each unit that it wins, and how much more for each unit that it may lose. Only outside of the
window of losses that a table has."""
KEPT = 20
"""The kernel adds up in units of 1 / 2^20."""
LEAST = 13
"""The rows of the tables begin with arcs that win so many units."""
RING = {9: (1800, 954, 12), 11: (1950, 1033, 13)}
"""Places are numbers on a circle: its length, and how far one level and one column are. A round is one step. For smaller distances the
one for 7 is enough."""


class Digits(NamedTuple):
    """How exact the tables are. These numbers change the size of the numbers in Lean, and the end only a little.

    Attributes:
        low, size: A table has the losses from ``-low`` on, and so many of them.
        unit: Its numbers are multiples of 1 / 2^unit.
        turns: How many errors an arc has at most in the first calculation. The check is about all arcs.
        slack: Each turn adds one part of 2^slack, so that few turns are enough.
        middle, side: The binary digits for each number, for the arcs between two places and for those to a side.
        word: The binary digits for each number of the smaller tables, which the sum over all sets uses.
        likely, lossy: The units of the two numbers in the smaller tables.
        parts: The sum over all sets is in so many theorems. The kernel keeps what it has calculated until a theorem ends, so
            this makes its memory smaller. It is a power of two.
    """

    low: int = 32
    size: int = 80
    unit: int = 40
    turns: int = 24
    slack: int = 7
    middle: int = 110
    side: int = 112
    word: int = 32
    likely: int = 22
    lossy: int = 28
    parts: int = 1


DIGITS = {
    (9, 1000): Digits(side=114, word=38),
    (9, 2000): Digits(side=114),
    (11, 2000): Digits(low=30, size=88, middle=113, side=116, word=44, parts=8),
}
"""For a distance and 1/p. The usual ones are enough for the others."""


@dataclass(frozen=True)
class Others:
    """One lower end for `matching` that allows other errors, for every ``p`` up to a limit and from d rounds on.

    ``F · pʰ · ((1 − ways (r + 1) p) · (S (r + 1) − M) − (r + 1) · (spoiled p + lost))``, with S and M from `RateCurve.sets`.

    Attributes:
        limit: The theorem is about every ``p`` up to this one.
        near: The edges close to the curve cost at most so many times p/15 together.
        ways: ``ways (r + 1) p`` is a bound for all ways of other errors from side to side.
        spoiled: ``spoiled p`` is a bound for the sets in one layer that an arc spoils, each with the probability of its errors.
        lost: The same for the sets for which the bound for the arcs is too large to be of use.
        digits: How exact the tables are.
        pieces: If the sum over all sets is in several theorems, the two whole numbers of each one: at most so much is spoiled, and
            lost. ``spoiled`` and ``lost`` have the sums of them.
        steps: The derivation, as Lean has printed it from the proof.
        seconds: How long Lean needed.
        memory: How much memory it needed, in GB, if this was measured.
        day: The day of the proof.
        lean: The version of Lean.
    """

    limit: Fraction
    near: int
    ways: Fraction
    spoiled: Fraction
    lost: Fraction
    digits: Digits = field(default=Digits(), repr=False)
    pieces: tuple[tuple[int, int], ...] = field(default=(), repr=False)
    steps: tuple[Step, ...] = field(default=(), repr=False)
    seconds: float | None = None
    memory: float | None = None
    day: str = ""
    lean: str = ""

    def at(self, d: int, sets: tuple[Fraction, Fraction], p: Fraction, r: int) -> Fraction:
        """The end for one ``p`` and ``r`` rounds, rounded down after 30 digits. It can be below 0, and then it says nothing."""
        h = (d + 1) // 2
        each, less = sets
        rest = (1 - self.ways * (r + 1) * p) * (each * (r + 1) - less)
        rest -= (r + 1) * (self.spoiled * p + self.lost)
        if rest <= 0:
            return Fraction(0)
        for x, n in hush(d, r, self.near, p):
            rest *= times(x, n, up=False)
        return rest * p**h

    def formula(self, d: int, sets: tuple[Fraction, Fraction]) -> str:
        """The end as text. `quiet` says what F is."""
        each, less = map(shown, sets)
        return (
            f"F · {power('p', (d + 1) // 2)} · ((1 − {shown(self.ways)} (r + 1) p) · ({each} (r + 1) − {less}) "
            f"− (r + 1) · ({shown(self.spoiled)} p + {shown(self.lost)}))"
        )

    def quiet(self, d: int) -> str:
        """The factor F: how likely it is at least that no other error is close."""
        up = f"{4 * d * (d - 1)}".translate(RAISED) + "ʳ"
        return (
            f"(1 − (8p/15)²){up} · {power('(1 − 2p²/3)', 2 * d * d)} · {power('(1 − p/(15 − 58p))', self.near)} · "
            f"{power('(1 − 58p/15)', (d + 1) // 2)}"
        )


def hush(d: int, r: int, near: int, p: Fraction) -> list[tuple[Fraction, int]]:
    """The factors of F, and how often each one is there: `hush` in Lean."""
    return [
        (1 - (8 * p / 15) ** 2, 4 * d * (d - 1) * r),
        (1 - 2 * p**2 / 3, 2 * d * d),
        (1 - p / (15 - 58 * p), near),
        (1 - 58 * p / 15, (d + 1) // 2),
    ]


# the tables


def gap(x: NDArray[np.int64], y: NDArray[np.int64], z: NDArray[np.int64]) -> NDArray[np.int64]:
    """The weight of a lightest correction that goes so many levels, columns and rounds, with the weights "uneven"."""

    def most(slopes: list[tuple[int, int]], s: int) -> NDArray[np.int64]:
        return np.max([0 * x, *(s * (a * x + b * y) for a, b in slopes)], axis=0)

    main, flat = [(1, -6), (1, 0), (-5, 6), (-5, 0)], [(1, -6), (5, -6)]
    up, down = most(main, 1) + TIME * z, most(main, -1) - TIME * z
    return np.max([ACROSS * abs(x), up, down, most(flat, 1), most(flat, -1)], axis=0)


def short(x: Fraction, digits: int = 24) -> Fraction:
    """A little more than ``x``, with few binary digits."""
    e = max(0, digits - (x.numerator.bit_length() - x.denominator.bit_length()))
    return Fraction(floor(x * 2**e) + 1, 2**e)


def _above(x: float, digits: int = 18) -> int:
    """A whole number that is a little larger, with so many binary digits and zeros after them."""
    n = ceil(x)
    e = max(0, n.bit_length() - digits)
    return -(-n >> e) << e


class Table:
    """The arcs to one goal, for one distance and the largest ``p``: `Plan` in Lean says what its numbers are.

    ``Z[k, i]`` is a bound for all arcs from the place with the number ``k`` that lose at most ``i - cut - low`` units: so much
    more than its errors its corrections weigh at most.

    Args:
        d: The distance.
        den: An error with the fee 1 has a probability of 1 / den.
        digits: How exact the table is.
        side: The goal is a side, and only the level counts. Else it is a place, the same for all arcs.
    """

    def __init__(self, d: int, den: int, digits: Digits, side: bool) -> None:
        self.den, self.digits, self.side = den, digits, side
        self.ring = (d + 1, 1, 0, 0) if side else (*RING.get(d, (950, 81, 11)), 1)
        self.bits = digits.side if side else digits.middle
        self.turns, self.slack = (60, 12) if side else (digits.turns, digits.slack)
        self.cut = digits.size + TOP
        self.layers = self.cut // TIME
        self.len = self.cut + digits.size + TOP + 1
        far = d - 2
        self.offsets = np.stack(
            np.meshgrid(
                np.arange(-far, far + 1),
                np.arange(-far, far + 1),
                np.arange(-self.layers, self.layers + 1),
                indexing="ij",
            )
        ).reshape(3, -1)
        self.gaps = gap(*self.offsets)
        self._bounds((2 * far + 1) ** 2)
        self._solve(d)

    def _bounds(self, area: int) -> None:
        """The numbers for arcs with long gaps, and outside of the window."""
        sums, every, rest, steps = [], [], [], []
        values, counts = np.unique(self.gaps[self.gaps <= self.cut], return_counts=True)
        for s in SLOPES:
            up, down = s.numerator, s.denominator
            sums.append(
                sum(
                    int(c) * down ** int(g) * up ** (self.cut - int(g))
                    for g, c in zip(values, counts, strict=True)
                )
            )
            beyond = s ** (-TIME * (self.layers + 1)) / (1 - s**-TIME)
            rest.append(area * (s ** -(self.cut + 1) * (2 * self.layers + 1) + 2 * beyond))
            every.append(Fraction(sums[-1], up**self.cut) + rest[-1])
            steps.append(sum(2 * fee * s**w for w, fee in ERRORS.values()))
        self.lower, self.upper = sums
        self.bank = max(
            Fraction(BANK, self.den) * s**SIDE * e * self.side
            for s, e in zip(SLOPES, every, strict=True)
        )
        self.first = short(1 + self.bank)
        fade = max(e * s / self.den for e, s in zip(every, steps, strict=True))
        if fade >= 1:
            raise ValueError(f"the sum over all arcs has no end at p = {15 / self.den}")
        unit = 2**self.digits.unit
        self.start = short(self.first / (1 - fade) * unit, 16)
        self.tail = short(max(r * s for r, s in zip(rest, steps, strict=True)) * self.start)
        self.num = floor(Fraction(2**30, self.den) * (1 + Fraction(1, 2**self.slack))) + 1

    def _cap(self, x: Fraction, i: int) -> int:
        z = self.cut + self.digits.low
        steep, rise = SLOPES
        return floor(x * steep ** (i - z) if i < z else x * rise ** (i - z))

    def place(self, x, y, z):
        m, a, b, c = self.ring
        return (a * x + b * y + c * z) % m

    def _solve(self, d: int) -> None:
        cut, low, size = self.cut, self.digits.low, self.digits.size
        n, m, unit = self.len, self.ring[0], 2.0**self.digits.unit
        wide = next_fast_len(2 * n)
        near = self.gaps <= cut
        gaps, places = self.gaps[near], self.place(*self.offsets[:, near])
        far = gaps >= CLOSE
        # weights that make the digits of one row similar, so that the rounding of the transform does no harm
        lean = 0.75 ** np.arange(wide)

        def one_more(which: NDArray[np.bool_]) -> NDArray[np.complex128]:
            """One more gap and one more error, in the transform."""
            some, more = np.zeros((2, m, wide))
            np.add.at(some, (places[which], gaps[which] + 1), 1.0)
            for step, (w, fee) in ERRORS.items():
                for sign in (1, -1):
                    more[self.place(*(sign * v for v in step)), TOP - w] += fee
            return rfft2(some * lean) * rfft2(more * lean)

        def beach(which: NDArray[np.bool_], w: int, worth: float, row: int) -> NDArray[np.float64]:
            """All arcs that are only a gap, and an error of the weight ``w`` at its end."""
            some = np.zeros((m, wide))
            at = np.minimum(gaps[which] - w + cut + low, n - 1)
            np.add.at(some, ((places[which] + row) % m, at), 1.0)
            some[:, :n] = some[:, :n].cumsum(1) * worth
            return some

        if self.side:
            base = beach(np.ones_like(far), SIDE, BANK * unit, 1)
            base[0], base[d:] = 0, 0
            for level in range(1, d):
                loss = np.arange(n) - cut - low
                base[level, :n] += (loss >= SIDE + ACROSS * (level - 1)) * self.den * unit
            self.direct = beach(far, SIDE, BANK * unit, 1)
        else:
            base = beach(far, 0, self.den * unit, 0)
            self.direct = np.zeros((m, wide))
        index = np.arange(n)
        window = (cut <= index) & (index < cut + size)
        self.long = np.array([self._cap(self.tail, i) + 1 for i in range(n)], float)
        edge = np.array([self._cap(self.start, i) for i in range(n)], float) + ~window
        every, first = one_more(np.ones_like(far)), one_more(far)

        def turn(z: NDArray[np.float64], by: NDArray[np.complex128]) -> NDArray[np.float64]:
            found = np.maximum(irfft2(rfft2(z * lean) * by, (m, wide)), 0) / lean
            return found[:, TOP + 1 : TOP + 1 + n]

        z = np.zeros((m, wide))
        for _ in range(self.turns):
            sums = (base[:, :n] + turn(z, every)) * window + self.long
            z[:, :n] = np.where(window, np.floor(sums * self.num / 2**30) + 2, edge)
        sums = (base[:, :n] + turn(z, every)) * window + self.long
        if (sums > self.den * z[:, :n])[:, window].any() or (z[:, :n] > edge).any():
            raise ValueError("the table needs more turns, or more losses")
        # no digit may get too large in the product of all gaps, all errors and all arcs
        steps = 2 * len(gaps) * sum(fee for _, fee in ERRORS.values())
        if steps * z[:, :n].sum() * 1.001 > 2.0**self.bits:
            raise ValueError(f"the table needs more than {self.bits} binary digits")
        self.found = turn(z, first)

    @property
    def rows_from(self) -> int:
        return self.cut + self.digits.low - LEAST

    def between(self, levels: int, n: int) -> list[list[int]]:
        """For places that are 0, 1, … levels apart: a bound for the arcs between them that lose at most -13, -12, … units."""
        at = slice(self.rows_from, self.rows_from + n)
        rows = []
        for x in range(levels):
            around = [
                self.found[self.place(x, y, z), at]
                for y in range(-1, x + 2)
                for z in range(-1, x + 2)
                if 0 <= y <= x or 0 <= z <= x
            ]
            most = np.max(around, axis=0) * (1 + 1e-6) + self.long[at] + 2
            rows.append([_above(v) for v in most])
        return rows

    def ashore(self, levels: int, n: int) -> list[list[int]]:
        """The same from the levels 1, 2, … to the side."""
        at = slice(self.rows_from, self.rows_from + n)
        return [
            [
                _above(v)
                for v in self.found[k, at] * (1 + 1e-6) + self.direct[k, at] + self.long[at] + 2
            ]
            for k in range(1, levels)
        ]

    def lean(self) -> str:
        """The numbers of `Plan` in Lean."""
        m, a, b, c = self.ring
        given = {
            "den": self.den,
            "fine": self.digits.unit,
            "steep": SLOPES[0].numerator,
            "flat": SLOPES[0].denominator,
            "rise": SLOPES[1].numerator,
            "fall": SLOPES[1].denominator,
            "start": self.start.numerator,
            "starts": self.start.denominator,
            "tail": self.tail.numerator,
            "tails": self.tail.denominator,
            "lower": self.lower,
            "upper": self.upper,
            "turns": self.turns,
            "num": self.num,
            "shift": 30,
        }
        frame = f"bits := {self.bits}, m := {m}, α := {a}, β := {b}, γ := {c}, low := {self.digits.low}, size := {self.digits.size}, cut := {self.cut}, layers := {self.layers}"
        return f"{{ frame := {{ {frame} }}, {', '.join(f'{k} := {v}' for k, v in given.items())} }}"


def _packed(row: list[int], unit: int, digits: Digits) -> int:
    """One row for the sum over all sets, as one number: `Kit.stocked` in Lean says what its digits are."""
    last, left, more = len(row) - 1, [0] * len(row), 0
    for i in range(last - 1, -1, -1):
        w = 2 ** (last - i - 1)
        left[i] = w * row[i + 1] + more
        more += w * (row[i + 1] - row[i])
    found = 0
    for i, (x, g) in enumerate(zip(row, left, strict=True)):
        likely = -(-x * 2**digits.likely // unit)
        lossy = -(-g * 2 ** (LEAST + digits.lossy) // (unit * 2**last))
        if max(likely, lossy) >> digits.word:
            raise ValueError(f"a number of the tables needs more than {digits.word} binary digits")
        found += (likely + (lossy << digits.word)) << (2 * digits.word * i)
    return found


@cache
def tables(d: int, limit: Fraction, digits: Digits) -> str:
    """The definition ``store`` in Lean: all tables for one distance and the largest ``p``."""
    den = floor(15 / limit)
    middle, side = Table(d, den, digits, side=False), Table(d, den, digits, side=True)
    whole = 2 * SIDE + ACROSS * (d - 2)
    n, unit = whole + LEAST, 2**digits.unit * den
    mids, shores = middle.between(d - 1, n), side.ashore(d, n)
    rows = [mids[x][: ACROSS * x + LEAST] for x in range(d - 1)]
    rows += [row[: SIDE + ACROSS * level + LEAST] for level, row in enumerate(shores)]
    packed = ", ".join(str(_packed(row, unit, digits)) for row in rows)
    largest = 4 * 2**digits.word * (4 + 6 * d * 2 ** (4 * whole))
    wide = ((d + 1) ** 2 * largest).bit_length()

    def listed(rows: list[list[int]]) -> str:
        return "[" + ",\n    ".join(f"[{', '.join(map(str, row))}]" for row in rows) + "]"

    return f"""noncomputable def table : List Nat := [{packed}]

noncomputable def store : Store := {{
  mid := {middle.lean()}
  side := {side.lean()}
  n := {n}, bank := {BANK}, c₀ := {text(side.first)}, b := {text(side.bank)}, o := {whole}, bits := {digits.word}, wide := {wide}, Ut := 2 ^ {digits.likely}, Uh := 2 ^ {digits.lossy}
  R := fun e => table.getD (bif Nat.beq e.1 0 then {d - 2} + e.2 else bif Nat.beq e.2 {d} then {2 * d - 2} - e.1 else e.2 - e.1) 0
  mids := {listed(mids)}
  shores := {listed(shores)} }}
"""
