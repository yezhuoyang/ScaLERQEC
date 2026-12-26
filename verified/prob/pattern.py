"""Does the compiled code compute the functions that the theorems are about?

`chunk_code` (Code.lean), `LongSampler.chunk_code` (Window.lean), `EventSampler.sample_code` and
`EventSampler.render_code` say that the output of the C++ classes `Sampler` and `EventSampler` is a
certain function of the words of the random generator. They assume that sampler.cpp arranges its
tables and calls as the structures in these files describe. This script tests that assumption. It
evaluates the functions in plain Python from their definitions in Lean, for a given fault table, and
compares the result bit for bit with what the compiled classes return. Rows are integers here, and
every column is XORed into a whole row. The alias tables come from the engine; `epsilon.py` measures
their errors.

usage: python pattern.py     (fault tables of all kinds; takes a few seconds; tests/test_engine/test_pattern.py runs them too)
"""

import itertools
from bisect import bisect_left

import numpy as np

from scalerqec import _engine

M = 2**64 - 1

TABLES = {  # arguments of `random_table`
    "small": dict(detectors=20, observables=1, columns=40),
    "no detectors": dict(detectors=0, observables=70, columns=40),
    "several words and blocks": dict(detectors=700, observables=3, columns=5000, rate=0.001),
    "groups": dict(detectors=130, observables=2, columns=300, groups=30),
    "coins": dict(detectors=90, observables=8, columns=30, coins=30, constant=9),
    "everything": dict(
        detectors=300, observables=2, columns=3000, groups=100, coins=5, constant=40
    ),
    "constant only": dict(detectors=5000, observables=1, columns=0, constant=3),
    "long, but with groups": dict(detectors=5000, observables=2, columns=300, groups=9),
    "long": dict(detectors=5005, observables=70, columns=3000),
    "long, with a short body": dict(detectors=300, observables=4000, columns=300),
    "long, period 3 words": dict(detectors=192 * 40, observables=3, columns=90, periods=40),
    "long, period 20 words": dict(detectors=1280 * 9, observables=3, columns=600, periods=9),
    "long, period 40 words": dict(detectors=2560 * 4, observables=1, columns=900, periods=4),
    "long, another rate": dict(
        detectors=192 * 40, observables=3, columns=90, periods=40, odd="rate"
    ),
    "long, another bit": dict(detectors=192 * 40, observables=3, columns=90, periods=40, odd="bit"),
    "long, another word": dict(
        detectors=192 * 40, observables=3, columns=90, periods=40, odd="word"
    ),
    "long, another observable": dict(
        detectors=192 * 40, observables=64, columns=90, periods=40, odd="observable"
    ),
}


def seed_state(seed, stream, chunk):
    """The state of a chunk's generator: `seed_state` in streams.hpp."""

    def mix(z):
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & M
        z = (z ^ z >> 27) * 0x94D049BB133111EB & M
        return z ^ z >> 31

    golden = 0x9E3779B97F4A7C15
    start = mix(mix(seed + golden & M) + stream * golden & M)
    return [mix(start + (4 * chunk + j) * golden & M) for j in (1, 2, 3, 4)]


def random_words(seed, stream, chunk):
    """The words of this generator: `Rng` in ScalerCore/Model.lean."""
    s0, s1, s2, s3 = seed_state(seed, stream, chunk)
    while True:
        x = s0 + s3 & M
        yield (x << 23 | x >> 41) + s0 & M
        s2 ^= s0
        s3 ^= s1
        s0, s1, s2, s3 = s0 ^ s3, s1 ^ s2, s2 ^ (s1 << 17 & M), (s3 << 45 | s3 >> 19) & M


class Table:
    """An alias table of the engine; `pick` is `Alias.pick` in Tables.lean."""

    def __init__(self, table):
        self.slots, self.shift, self.lo = table[0].tolist(), table[1], table[2]

    def pick(self, r):
        slot = r >> self.shift
        z = self.slots[slot]
        return self.lo + (slot if r & 0xFFFFFFFFFF < z >> 24 else z & 0xFFFFFF)


class Columns:
    """A fault table with its columns, coins and constant flips as integers that are XORed into
    rows.
    """

    def __init__(self, t, layout):
        self.words, self.body = layout.words, layout.det_bytes // 8

        def row(bits):
            x = 0
            for b in bits:
                x ^= 1 << (b if b < detectors else 8 * layout.det_bytes + b - detectors)
            return x

        def rows(start, bits):
            return [row(bits[a:b]) for a, b in itertools.pairwise(start)]

        detectors = t.detectors
        self.columns = rows(t.start.tolist(), t.bits.tolist())
        self.rate, self.group = t.rate.tolist(), t.group.tolist()
        self.constant = row(t.constant.tolist())
        basis = {}  # lowest bit -> vector
        for v in rows(t.coin_start.tolist(), t.coin_bits.tolist()):
            while v and v & -v in basis:
                v ^= basis[v & -v]
            if v:
                basis[v & -v] = v
        self.coins = [basis[p] for p in sorted(basis)]

    def steps(self):
        """The number of words from one step to the next, the width of the window (both without the
        words behind the body), and for every step its blocks: the numbers of their columns. The law
        does not depend on their arrangement, but the bits do. So this follows the constructor of
        `Sampler` in sampler.cpp.
        """
        single, span = [], 0  # first word, number of words, column
        inside = (1 << 64 * self.body) - 1
        for c, (x, rate, group) in enumerate(zip(self.columns, self.rate, self.group)):
            if rate and not group and x:
                y = x & inside
                first, last = (
                    ((y & -y).bit_length() - 1) // 64 if y else 0,
                    max(0, y.bit_length() - 1) // 64,
                )
                single.append(
                    (
                        first,
                        np.count_nonzero(
                            np.frombuffer(x.to_bytes(8 * self.words, "little"), np.uint64)
                        ),
                        c,
                    )
                )
                span = max(span, last - first)
        single.sort()

        def step(w, n):  # the columns that begin in the words w .. w+n-1
            return [
                (size, c)
                for _, size, c in single[bisect_left(single, (w,)) : bisect_left(single, (w + n,))]
            ]

        def moved(w, n):  # the same as far as another step can be equal
            return [
                (
                    size,
                    self.rate[c],
                    (self.columns[c] & inside) >> 64 * w,
                    self.columns[c] >> 64 * self.body,
                )
                for size, c in step(w, n)
            ]

        size = max(1, self.body)  # `step_`; 16 is `kStep`, 2048 is `kBlockColumns`
        grouped = any(r and g for r, g in zip(self.rate, self.group))
        # long rows
        if 3 * (16 + span) <= self.words and not (grouped or self.coins or self.constant):
            middle = moved(self.body // 2, 16)
            period = next((p for p in range(1, 33) if moved(self.body // 2 + p, 16) == middle), 1)
            size = -(-16 // period) * period
        steps = []
        for w in range(0, max(1, self.body), size):
            blocks, last = [], None
            for stride, c in sorted(step(w, size), key=lambda x: x[0]):
                if stride != last or len(blocks[-1]) == 2048:
                    blocks.append([])
                blocks[-1].append(c)
                last = stride
            steps.append(blocks)
        return size, size + span, steps

    def blocks(self):
        """All blocks: those of `Sampler` for whole rows, or of `LongSampler.whole` in Window.lean."""
        return sum(self.steps()[2], [])


def total(rates):
    return float(np.cumsum(rates)[-1])  # rounded after every step, as std::accumulate does


def keep_first(events, group):
    """`keepFirst` in Model.lean: the events without those that are not the first of their group."""
    seen, kept = set(), []
    for c in events:
        if not group[c] or group[c] not in seen:
            kept.append(c)
        seen.add(group[c])
    return kept


def background(rows, t, r):
    """`Background.flips` in Stages.lean"""
    for i in range(0, len(t.coins), 8):
        vectors = t.coins[i : i + 8]
        table = Table(_engine.alias_table([1.0] * 2 ** len(vectors)))
        for s in range(len(rows)):
            c = table.pick(next(r))
            for b, v in enumerate(vectors):
                rows[s] ^= v if c >> b & 1 else 0
    return [x ^ t.constant for x in rows]


def sampler_pattern(t, shots, r):
    """`Sampler.pattern` in Chunk.lean: the rows of a chunk as a function of the random words r."""
    rows = [0] * shots
    for block in t.blocks():
        rates = [t.rate[c] for c in block]
        count, event = (
            Table(_engine.poisson_table(total(rates) * shots)),
            Table(_engine.alias_table(rates)),
        )
        for _ in range(count.pick(next(r))):
            x = next(r)
            rows[x >> 40 & shots - 1] ^= t.columns[block[event.pick(x)]]
    grouped = [c for c in range(len(t.rate)) if t.rate[c] and t.group[c]]
    if grouped:
        rates = [t.rate[c] for c in grouped]
        count, event = Table(_engine.poisson_table(total(rates))), Table(_engine.alias_table(rates))
        counts = [count.pick(next(r)) for _ in rows]
        for s, n in enumerate(counts):
            for c in keep_first([grouped[event.pick(next(r))] for _ in range(n)], t.group):
                rows[s] ^= t.columns[c]
    return background(rows, t, r)


def render_pattern(t, events, r):
    """`EventSampler.render` in EventSampler.lean: the rows of a chunk with these events."""
    rows = [0] * len(events)
    for s, l in enumerate(events):
        for c in keep_first(l, t.group):
            rows[s] ^= t.columns[c]
    return background(rows, t, r)


def sample_pattern(t, counts, r):
    """`EventSampler.sample`, which draws the events first."""
    event = Table(_engine.alias_table(t.rate)) if any(counts) else None
    events = [[event.pick(next(r)) for _ in range(n)] for n in counts]
    return events, render_pattern(t, events, r)


def integers(rows):
    return [int.from_bytes(x.tobytes(), "little") for x in rows]


def check(table, seed=2**63 + 5):
    """Compares the chunks 3 and 4, which one thread computes one after the other.

    The last one is not used to its end.
    """
    sampler = _engine.Sampler(table)
    t, n = Columns(table, sampler.layout), sampler.chunk_shots
    want = [row for chunk in (3, 4) for row in sampler_pattern(t, n, random_words(seed, 1, chunk))]
    assert integers(sampler.rows(2 * n - 5, seed, first=3 * n, threads=1)) == want[:-5]
    return sampler


def check_events(table, seed=7):
    """The same for two chunks of `EventSampler`, whose events are drawn by `sample`, and then given
    to `render`.
    """
    sampler = _engine.EventSampler(table)
    t = Columns(table, sampler.layout)
    counts = _engine.poisson_counts(sampler.total_rate, 1500, seed)
    rows, events, _ = sampler.sample(counts, seed, threads=1)
    again = sampler.render(counts, events, seed, threads=1)
    drawn = []
    for chunk, part in enumerate((slice(0, 1024), slice(1024, 1500))):
        l, want = sample_pattern(t, counts[part].tolist(), random_words(seed, 2, chunk))
        assert integers(rows[part]) == want
        assert integers(again[part]) == render_pattern(t, l, random_words(seed, 3, chunk))
        drawn += l
    assert events.tolist() == sum(drawn, [])


def random_table(
    detectors,
    observables,
    columns,
    groups=0,
    coins=0,
    constant=0,
    periods=1,
    rate=0.01,
    odd=None,
    seed=1,
):
    """Columns with up to five detectors within 90, and sometimes an observable.

    They are repeated in every period, but one column, far from the middle, may have another rate or
    one bit more, or the bits of its last word are one word later, or they are observables.
    """
    rng = np.random.default_rng(seed)
    period = detectors // periods

    def sets(count):
        near = rng.integers(0, max(1, period), (count, 1)) + rng.integers(0, 90, (count, 5))
        return list(
            zip(
                near,
                rng.integers(0, 6, count),
                rng.integers(detectors, detectors + observables, count),
            )
        )

    def shifted(x, n, observable, by):
        return [b for b in (x[:n] + by).tolist() if b < detectors] + [observable] * (n // 4)

    def pack(s):
        return np.append(0, np.cumsum([len(x) for x in s])), np.array(sum(s, []), np.uint32)

    one, rates = sets(columns), rng.exponential(rate, columns) * (rng.random(columns) < 0.95)
    all_, rates = (
        [shifted(*x, p * period) for p in range(periods) for x in one],
        np.tile(rates, periods),
    )
    if odd:  # a column that touches two words of detectors and no observable
        last = [max(x, default=0) // 64 for x in all_]
        c = next(
            c
            for c in range(3 * len(all_) // 4, len(all_))
            if rates[c] and len({b // 64 for b in all_[c]}) == 2 and 64 * last[c] < detectors
        )
        last = last[c]
        if odd == "rate":
            rates[c] *= 2  # enough to change what a chunk draws
        elif odd == "bit":
            all_[c].append(next(b for b in range(64 * last, 64 * last + 64) if b not in all_[c]))
        else:
            by = 64 if odd == "word" else detectors - 64 * last
            all_[c] = [b + by * (b // 64 == last) for b in all_[c]]
    group = np.where(rng.random(len(all_)) < 0.3, rng.integers(0, groups + 1, len(all_)), 0)
    return _engine.FaultTable(
        detectors,
        observables,
        *pack(all_),
        rates,
        group,
        *pack([shifted(*x, 0) for x in sets(coins)]),
        rng.integers(0, detectors + observables, constant),
    )


def main():
    for name, shape in TABLES.items():
        table = random_table(**shape)
        sampler = check(table)
        check_events(table)
        print(
            f"{name}: equal ({sampler.blocks} blocks, {sampler.steps} steps, {sampler.chunk_shots} "
            "shots per chunk)"
        )


if __name__ == "__main__":
    main()
