"""A lower end for every decoder, with noise at every operation: the search for the ways to lose, and their certificate for Lean.

A *way* is a set of three errors. All ways of a family flip the same detectors, and in each part of a family they flip other observables. Whatever a
decoder answers for a family, the event happens for all of its parts but one. `search` finds the families; nothing about it has to be trusted, because
the kernel of Lean checks all of them (LogicalQ/Ways.lean and the files after it).
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np

from scalerqec.claims.ends import Places, Polynomial, plus, power, times

Way = tuple[int, int, int]
SEED = 1
PARTS = 256
"""The search is made in so many parts, because all pairs with one more error do not fit in the memory."""
BLOCK = 1100
"""So many families are in one theorem."""
SMALL = 8
"""A number in the file has at most ``2^SMALL`` entries of a table: Lean takes long to read a large number."""


@dataclass
class Families:
    """What the search has found.

    Attributes:
        values: What each error flips: the lowest bits are the detectors. Errors that flip the same are one error here.
        shares: The probability of each error is ``shares[i]·p/parts``, but for terms with ``p²``.
        sites: The errors of each place, and the share of each of them.
        detectors: How many detectors there are.
        observables: How many observables there are.
        groups: The families, each with its parts. The syndromes ascend.
    """

    values: list[int]
    shares: list[int]
    sites: list[tuple[tuple[int, ...], int]]
    detectors: int
    observables: int
    groups: list[list[list[Way]]] = field(default_factory=list)

    def flips(self, way: Way) -> int:
        """What the three errors flip together."""
        a, b, c = way
        return self.values[a] ^ self.values[b] ^ self.values[c]

    def likely(self, way: Way) -> int:
        """The product of the three shares."""
        a, b, c = way
        return self.shares[a] * self.shares[b] * self.shares[c]

    def sums(self, groups: Sequence[list[list[Way]]]) -> tuple[int, int, int]:
        """The products of the shares, added: for all parts but the largest one, the same times the shares of all errors of the family, and for all ways."""
        lost = near = every = 0
        for group in groups:
            parts = [sum(map(self.likely, part)) for part in group]
            some = sum(parts) - max(parts)
            lost, every = lost + some, every + sum(parts)
            near += some * self.reach(group)
        return lost, near, every

    def reach(self, group: list[list[Way]]) -> int:
        """The shares of all errors of a family."""
        return sum(self.shares[i] for part in group for way in part for i in way)

    # The numbers of `Families` in LogicalQ/StepsWays.lean

    @cached_property
    def totals(self) -> tuple[int, int, int]:
        return self.sums(self.groups)

    @property
    def sets(self) -> int:
        """How many ways there are."""
        return sum(len(part) for group in self.groups for part in group)

    @cached_property
    def most_reach(self) -> int:
        return max(map(self.reach, self.groups))

    @cached_property
    def top(self) -> int:
        """The largest share of a place."""
        return max(share for _, share in self.sites)

    @cached_property
    def twice(self) -> int:
        """Four times the largest share of a place with three errors."""
        return max((4 * share for flips, share in self.sites if len(flips) > 1), default=0)

    @cached_property
    def pairs(self) -> dict[int, list[int]]:
        """The errors that make a way of two others. The key has these two, and then their shares."""
        found: dict[int, set[int]] = defaultdict(set)
        for way in (w for group in self.groups for part in group for w in part):
            for k in range(3):
                a, b = way[:k] + way[k + 1 :]
                found[a + (b << 12) + (self.shares[a] << 24) + (self.shares[b] << 32)].add(way[k])
        return {key: sorted(found[key]) for key in sorted(found)}

    @cached_property
    def most(self) -> int:
        """At most so much for all ways with one error, as the kernel finds it: errors with the same number modulo 256 are added."""
        lanes = [0] * 256
        for way in (w for group in self.groups for part in group for w in part):
            for i in way:
                lanes[i % 256] += self.likely(way) // self.shares[i]
        return max(lanes)

    @cached_property
    def two(self) -> int:
        """The products of the shares of all errors of two ways that have two errors in common, added."""
        found = 0
        for key, thirds in self.pairs.items():
            s = [self.shares[i] for i in thirds]
            found += (key >> 24) % 256 * (key >> 32) * (sum(s) ** 2 - sum(x * x for x in s))
        return found

    @cached_property
    def twice_least(self) -> Polynomial:
        """Twice the lower end, as a polynomial in ``u = p/parts``: `endOf` in LogicalQ/WaysRule.lean."""
        (lost, near, every), w = self.totals, self.twice
        found: Polynomial = power((0, 1), 3)
        found = tuple(2 * lost * x for x in found)
        for size, k, more in (
            (2 * near, 4, 1),
            (self.two, 4, 4),
            (3 * self.most * every, 5, 5),
            (every**2, 6, 6),
        ):
            found = plus(found, times(power((0, 1), k), power((1, w), more)), -size)
        return found


def begin(places: Places) -> Families:
    """The table of errors: what flips the same is one error."""
    shares: dict[int, int] = defaultdict(int)
    sites = [
        (flips, share)
        for flips, share in zip(places.flips, places.shares or (1,) * places.count, strict=True)
    ]
    for flips, share in sites:
        for x in flips:
            shares[x] += share
    values = sorted(shares)
    if len(values) > 4096 or max(shares.values()) > 255:
        raise ValueError(
            "the certificate has 12 bits for the number of an error, and 8 for its share"
        )
    return Families(
        values, [shares[x] for x in values], sites, places.detectors, places.observables
    )


def search(
    places: Places, keep: Path | None = None, say: Callable[[str], None] = print
) -> Families:
    """All families of ways. For 2232 errors this takes about 20 minutes and 0.8 GB.

    `keep` is a file with what has been found so far.
    """
    of = begin(places)
    n, low = len(of.values), (1 << of.detectors) - 1
    if any(not x & low for x in of.values):
        raise ValueError("one error flips observables and no detector: there is a better lower end")
    rng = np.random.default_rng(SEED)

    def names(values: list[int]) -> np.ndarray:
        """A random linear name with 62 bits. Two sets with different flips can have the same one, but then the kernel says so."""
        bit = [int(x) for x in rng.integers(1 << 62, size=of.detectors + of.observables)]
        found = []
        for x in values:
            name = 0
            while x:
                name ^= bit[(x & -x).bit_length() - 1]
                x &= x - 1
            found.append(name)
        return np.array(found, dtype=np.int64)

    seen, other = names([x & low for x in of.values]), names([x & ~low for x in of.values])
    i, j = (x.astype(np.int16) for x in np.triu_indices(n, 1))
    pair_seen, pair_other = seen[i] ^ seen[j], other[i] ^ other[j]
    order = np.argsort(pair_seen >> 54, kind="stable")
    i, j, pair_seen, pair_other = i[order], j[order], pair_seen[order], pair_other[order]
    cut = np.searchsorted(pair_seen >> 54, np.arange(PARTS + 1))
    found: list[list[list[Way]]] = []
    first = 0
    if keep and keep.exists():
        found, first = pickle.loads(keep.read_bytes())
    for part in range(first, PARTS):
        columns = []
        for f in range(n):
            at = part ^ int(seen[f] >> 54)
            a, b = cut[at], cut[at + 1]
            a += np.searchsorted(i[a:b], f, side="right")
            columns.append(
                (
                    pair_seen[a:b] ^ seen[f],
                    pair_other[a:b] ^ other[f],
                    np.full(b - a, f, np.int16),
                    i[a:b],
                    j[a:b],
                )
            )
        s, o, *way = (np.concatenate(x) for x in zip(*columns, strict=True))
        if not len(s):
            continue
        order = np.lexsort((o, s))
        s, o, way = s[order], o[order], [x[order] for x in way]
        starts = np.flatnonzero(np.append(True, s[1:] != s[:-1]))
        differ = np.minimum.reduceat(o, starts) != np.maximum.reduceat(o, starts)
        ends = np.append(starts[1:], len(s))
        for a, b in zip(starts[differ], ends[differ], strict=True):
            group: dict[int, list[Way]] = defaultdict(list)
            for k in range(a, b):
                x, y, z = (int(v[k]) for v in way)
                group[int(o[k])].append((x, y, z))
            found.append(list(group.values()))
        if part % 16 == 15:
            say(f"{part + 1} of {PARTS} parts, {len(found)} families")
            if keep:
                keep.write_bytes(pickle.dumps((found, part + 1)))
    of.groups = in_order(of, found)
    return of


def in_order(of: Families, groups: list[list[list[Way]]]) -> list[list[list[Way]]]:
    """The syndromes ascend, and in each family the observables."""
    ready = []
    for group in groups:
        parts = [sorted(part, key=lambda w: w[::-1]) for part in group]
        parts.sort(key=lambda part: of.flips(part[0]))
        ready.append(parts)
    low = (1 << of.detectors) - 1
    ready.sort(key=lambda group: of.flips(group[0][0]) & low)
    return ready


# The files for Lean


def packed(width: int, digits: Sequence[int]) -> str:
    """One number with these digits of `width` bits; the first one is the lowest."""
    if any(x >> width for x in digits):
        raise ValueError(f"a digit has more than {width} bits")
    return hex(int("".join(f"{x:0{width}b}" for x in reversed(digits)), 2))


def depth(many: int) -> int:
    """``2^depth`` is at least so many."""
    return max(0, (many - 1).bit_length())


def trees(
    low: int, high: int, leaf: Callable[[int, int, int], str], key: Callable[[int], int]
) -> str:
    """A tree of packed trees that are not too large: ``key`` is where the right half begins."""
    k = depth(high - low)
    if k <= SMALL:
        return leaf(low, high, k)
    middle = low + (1 << (k - 1))
    return f"(.two {key(middle)} {trees(low, middle, leaf, key)} {trees(middle, high, leaf, key)})"


def full(
    low: int, high: int, key: Callable[[int], int], leaf: Callable[[int, int, int], str]
) -> str:
    """The same with packed trees that are full."""
    k = (high - low).bit_length() - 1
    if high - low == 1 << k and k <= SMALL:
        return leaf(low, high, k)
    if high - low == 1 << k:
        k -= 1
    middle = low + (1 << k)
    return f"(.two {key(middle)} {full(low, middle, key, leaf)} {full(middle, high, key, leaf)})"


def blocks(of: Families) -> Iterator[tuple[int, int, list[list[list[Way]]]]]:
    """The families of one theorem, and between which syndromes they are."""
    low = (1 << of.detectors) - 1
    parts = [of.groups[i : i + BLOCK] for i in range(0, len(of.groups), BLOCK)]
    begins = [of.flips(part[0][0][0]) & low for part in parts]
    yield from zip([0, *begins[1:]], [*begins[1:], low + 1], parts, strict=True)


def digits_of(groups: list[list[list[Way]]]) -> list[int]:
    """Each way with three numbers, and what comes after it: 0 one of the same part, 1 another part, 2 another family."""
    found = []
    for group in groups:
        for i, part in enumerate(group):
            for j, (a, b, c) in enumerate(part):
                after = 0 if j + 1 < len(part) else 1 if i + 1 < len(group) else 2
                found.append(a + (b << 12) + (c << 24) + (after << 36))
    return found


HEAD = """set_option maxRecDepth 1000000
set_option linter.dupNamespace false
set_option Elab.async false
"""


def modules(of: Families, space: str, folder: str, by: str, about: str) -> dict[str, str]:
    """The text of each file: the table, the pairs, the families, and all together."""
    n, d, k = len(of.values), of.detectors, of.observables
    lost, near, every = of.totals
    head = f"{HEAD}namespace {space}\nopen Ways\n"
    end = f"end {space}\n"
    written = f"Written by `verified/prob/{by}`."
    index = {x: i for i, x in enumerate(of.values)}

    def table(low: int, high: int, size: int) -> str:
        digits = [
            256 * x + s for x, s in zip(of.values[low:high], of.shares[low:high], strict=True)
        ]
        return f"(tableOf {d + k + 8} {size} {low} {packed(d + k + 8, digits)})"

    sites = []
    for flips, share in of.sites:
        a, b, c = [index[x] + 1 for x in flips] + [0] * (3 - len(flips))
        sites.append(a + (b << 12) + (c << 24) + (share << 36))
    keys, thirds = list(of.pairs), list(of.pairs.values())
    wide = max(map(len, thirds))
    if wide > 16:
        raise ValueError("a pair has more than 16 thirds")

    def pairs(low: int, high: int, size: int) -> str:
        digits = [
            key % (1 << 24) + sum((x + 1) << 24 + 12 * i for i, x in enumerate(more))
            for key, more in zip(keys[low:high], thirds[low:high], strict=True)
        ]
        return f"(pairsOf table {24 + 12 * wide} {size} {packed(24 + 12 * wide, digits)})"

    files = {
        "Table": f"""import LogicalQ.StepsWays
/-!
# {about}: what each error flips

{written}  `table` has {n:,} different effects of errors, each with its share.  `places` are the {len(sites):,} places of the circuit where something can happen.
-/
{head}noncomputable def table : Table := {trees(0, n, table, lambda i: i)}
noncomputable def places : List (List Ways.Site) := sitesOf table {depth(-(-len(sites) // 64))} {packed(44, sites)}
theorem table_right : tableOk table {n} ({d} + {k}) places = true := by decide +kernel
theorem sites_right : sitesOk {of.top} {of.twice} places = true := by decide +kernel
{end}""",
        "Pairs": f"""import {folder}.Table
/-!
# {about}: which errors make three with two others

{written}  Two sets of three errors can have two errors in common.  `pairs` has all pairs of errors that are in such a set, each with the third ones.
-/
{head}noncomputable def pairs : Pairs := {full(0, len(keys), lambda i: keys[i], pairs)}
theorem pairs_right : pairs.sum ≤ {of.two} := Nat.le_of_ble_eq_true (by decide +kernel)
{end}""",
    }
    families = []
    many = 0
    for start, stop, groups in blocks(of):
        digits, sums = digits_of(groups), of.sums(groups)
        families.append(
            f"""noncomputable def g{many} : List (List (List ℕ)) := groupsOf table {depth(len(digits))} {packed(38, digits)}
theorem part{many} : partOk table {n} {d} pairs {of.most_reach} {start} {stop} g{many} {" ".join(map(str, sums))} = true := by decide +kernel
"""
        )
        many += 1
    chain = "Ways.Part.start"
    for i in reversed(range(many)):
        chain = f"(partOk_right part{i}).append ({chain})"
    lists = ", ".join(f"g{i}" for i in range(many))
    files["Groups"] = f"""import {folder}.Pairs
/-!
# {about}: the families

{written}  Each family has sets of three errors that flip the same detectors, and in each of its parts another set of observables.  A decoder has one answer for a family,
so the event happens for all of its parts but one.  `whole` puts the parts of the check together.
-/
{head}{"".join(families)}theorem tally : tallyOk [{lists}] {of.most} = true := by decide +kernel
theorem many : countOk [{lists}] {len(of.groups)} {of.sets} = true := by decide +kernel
/-- What the search has found. -/
noncomputable def data : Families.Data where
  table := table
  places := places
  groups := [{lists}]
  pairs := pairs
/-- Its numbers -/
def families : Families where
  count := {len(of.groups)}
  sets := {of.sets}
  size := {n}
  lost := {lost}
  near := {near}
  all := {every}
  reach := {of.most_reach}
  top := {of.top}
  twice := {of.twice}
  most := {of.most}
  two := {of.two}
theorem whole : Part table {n} {d} pairs {of.most_reach} 0 (2 ^ {d}) data.groups.flatten {lost} {near} {every} :=
  Part.cast ({chain})
    (by decide +kernel) (by simp only [data, List.flatten_cons, List.flatten_nil]) (by decide +kernel) (by decide +kernel) (by decide +kernel)
{end}"""
    return files
