"""The samplers against the exact law of a fault table.

A distribution of bit strings is determined by the mean signs E[(-1)^(x.s)] of the parities x.s, and
for a fault table these have a closed form. Many tests compare them, for random sets s of output
bits, with what the samplers produce. That looks at one shot at a time; other tests look for
dependence between shots, chunks, seeds and samplers.
"""

import numpy as np
import pytest
from scipy.sparse import csr_array
from scipy.stats import poisson

from scalerqec import _engine

SEED = 2026


class Table:
    """A random fault table, as arrays of booleans [sets, output bits] and as an _engine.FaultTable."""

    def __init__(
        self,
        rng,
        detectors,
        observables,
        columns,
        *,
        groups=0,
        coins=0,
        constant=False,
        rate=0.02,
        touched=3,
    ):
        bits = detectors + observables
        self.detectors, self.observables = detectors, observables
        self.columns = self.sets(rng, columns, bits, touched)
        self.rate = (
            rng.exponential(rate, columns)
            if rate
            else 10 ** rng.uniform(-15, 1.3, columns) * (rng.random(columns) < 0.9)
        )
        self.group = np.zeros(columns, np.uint32)
        if groups:
            self.group[: 4 * groups] = rng.permutation(np.repeat(np.arange(1, groups + 1), 4))
            self.rate[: 4 * groups] = rng.uniform(0.05, 0.5, 4 * groups)
        # Sums of half as many sets, so that they depend on each other.
        self.coins = (
            rng.integers(0, 2, (coins, (coins + 1) // 2))
            @ self.sets(rng, (coins + 1) // 2, bits, touched)
            % 2
            == 1
        )
        self.constant = rng.random(bits) < 0.5 if constant else np.zeros(bits, bool)
        self.engine = _engine.FaultTable(
            detectors,
            observables,
            *self.pack(self.columns),
            self.rate,
            self.group,
            *self.pack(self.coins),
            np.flatnonzero(self.constant),
        )

    @staticmethod
    def sets(rng, count, bits, touched):
        # often in neighbouring words
        near = rng.integers(0, bits, (count, 1)) + rng.integers(0, 90, (count, touched))
        out = np.zeros((count, bits), bool)
        # some sets stay empty
        out[np.arange(count)[:, None], near % bits] = rng.random((count, touched)) < 0.8
        return out

    @staticmethod
    def pack(sets):
        return np.append(0, np.cumsum(sets.sum(axis=1))), np.nonzero(sets)[1]

    def signs(self, s, events=None):
        """The mean sign of the parity over each row of s, in all shots or in those with a given
        number of events.
        """
        # [columns, sets]
        sign = 1 - 2 * ((self.columns.astype(np.float32) @ s.T.astype(np.float32)) % 2).astype(
            float
        )
        alone, groups = (
            self.group == 0,
            [self.group == g for g in range(1, self.group.max(initial=0) + 1)],
        )
        if events is None:
            value = np.exp(self.rate[alone] @ (sign[alone] - 1))
            # its first event is column c with a probability proportional to rate[c]
            for of in groups:
                value *= 1 - np.expm1(-self.rate[of].sum()) * (
                    self.rate[of] @ (sign[of] - 1) / self.rate[of].sum()
                )
        else:
            # A shot of n events has the mean sign E[n], and sum E[n] x^n / n! is the product of
            # exp(q x) over the columns without a group (q is the column's share of the rates, times
            # its sign) and of 1 + first * (exp(q x) - 1) over the groups (q is the group's share,
            # `first` the mean sign of its first event).
            share = self.rate / self.rate.sum()
            terms = [(1, share[alone] @ sign[alone])]  # the coefficients and the exponents of x
            for of in groups:
                q = share[of].sum()
                first = share[of] @ sign[of] / q
                terms = [(a * (1 - first), x) for a, x in terms] + [
                    (a * first, x + q) for a, x in terms
                ]
            value = sum(a * x**events for a, x in terms)
        value[((self.coins.astype(int) @ s.T.astype(int)) % 2).any(axis=0)] = 0
        return value * (1 - 2.0 * ((self.constant.astype(int) @ s.T.astype(int)) % 2))

    def parities(self, rng, count=150):
        """Random sets of output bits, of all sizes."""
        size = rng.choice([1, 2, 3, 8, 40], (count, 1))
        s = rng.random((count, self.detectors + self.observables)) < size / (
            self.detectors + self.observables
        )
        for coin in self.coins:  # most parities that touch coins have mean 0; keep some that do not
            odd = ((s & coin).sum(axis=1) % 2 == 1) & (rng.random(count) < 0.95)
            s[odd, np.argmax(coin)] ^= True
        return s[s.any(axis=1)]

    def bits(self, rows, layout):
        """The samplers' rows of words as booleans [shots, output bits]."""
        flat = np.unpackbits(
            np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), -1),
            axis=1,
            bitorder="little",
        )
        assert (
            not flat[:, self.detectors : 8 * layout.det_bytes].any()
            and not flat[:, 8 * layout.det_bytes + self.observables :].any()
        )
        return np.concatenate(
            [flat[:, : self.detectors], flat[:, 8 * layout.det_bytes :][:, : self.observables]],
            axis=1,
        )

    def render(self, counts, events):
        """The shots with the given events, if there are no coins: only the first event of a group
        counts.
        """
        shot, group = np.repeat(np.arange(len(counts)), counts), self.group[events]
        keep = group == 0
        keep[np.unique(shot * (group.max(initial=0) + 1) + group, return_index=True)[1]] = True
        chosen = csr_array(
            (np.ones(keep.sum(), np.uint8), (shot[keep], events[keep])),
            (len(counts), len(self.rate)),
        )
        return (chosen @ csr_array(self.columns.astype(np.uint8))).toarray() % 2 ^ self.constant


def check(table, rows, layout, rng, weights=None, events=None):
    s = table.parities(rng)
    want = table.signs(s, events)
    sign = 1 - 2 * ((table.bits(rows, layout).astype(np.float32) @ s.T.astype(np.float32)) % 2)
    if weights is not None:
        sign = sign * weights[:, None]
    error = np.maximum(sign.std(axis=0), np.sqrt(np.maximum(0, 1 - want**2))) / np.sqrt(len(rows))
    certain = np.abs(want) > 1 - 1e-12
    if weights is None:
        np.testing.assert_array_equal(
            sign[:, certain], np.broadcast_to(np.round(want[certain]), (len(rows), certain.sum()))
        )
    z = (sign.mean(axis=0) - want)[~certain] / error[~certain]
    assert np.abs(z).max(initial=0) < 5, z
    # then the parities are nearly independent of each other
    if weights is None and events is None and s.shape[1] >= 60:
        assert len(z) >= 30 and 0.4 < np.mean(z**2) < 1.8, z


TABLES = {
    "one column": dict(detectors=2, observables=1, columns=1, rate=0.2),
    "small": dict(detectors=5, observables=1, columns=12, rate=0.2),
    "many events": dict(detectors=20, observables=2, columns=40, rate=3.0),
    "rates from 1e-15 to 20, and 0": dict(detectors=90, observables=1, columns=60, rate=None),
    "0 + 63": dict(detectors=0, observables=63, columns=300),
    "63 + 1": dict(detectors=63, observables=1, columns=300),
    "64 + 1": dict(detectors=64, observables=1, columns=300),
    "65 + 9": dict(detectors=65, observables=9, columns=300, touched=5),
    "128 + 0": dict(detectors=128, observables=0, columns=300, touched=2),
    "several blocks": dict(detectors=700, observables=3, columns=6000, rate=0.0005, touched=7),
    "long": dict(detectors=5000, observables=70, columns=3000, rate=0.002),
    "long, with groups": dict(detectors=20_000, observables=1, columns=500, groups=20, rate=0.002),
    "long, with coins": dict(
        detectors=5000, observables=70, columns=300, coins=20, constant=True, rate=0.002
    ),
    "coins": dict(detectors=60, observables=8, columns=50, coins=30),
    "coins only": dict(detectors=9, observables=1, columns=0, coins=4, constant=True),
    "exclusive groups": dict(detectors=70, observables=2, columns=200, groups=40),
    "one group": dict(detectors=5, observables=1, columns=9, groups=1),
    "groups only": dict(detectors=6, observables=1, columns=8, groups=2),
    "everything": dict(
        detectors=130, observables=2, columns=3000, groups=100, coins=5, constant=True, rate=0.001
    ),
}


def shots(table):
    return min(100_000, 40_000_000 // (table.detectors + 1))


@pytest.mark.parametrize("name", TABLES)
def test_plain_shots_have_the_law_of_the_table(name):
    rng = np.random.default_rng(SEED)
    table = Table(rng, **TABLES[name])
    sampler = _engine.Sampler(table.engine)
    check(table, sampler.rows(shots(table), seed=1), sampler.layout, rng)


@pytest.mark.parametrize("name", TABLES)
def test_shots_with_poisson_numbers_of_events_have_the_same_law(name):
    rng = np.random.default_rng(SEED + 1)
    table = Table(rng, **TABLES[name])
    sampler = _engine.EventSampler(table.engine)
    assert (
        np.isclose(sampler.total_rate, table.rate.sum())
        and sampler.total_draw_rate == sampler.total_rate
    )
    counts = _engine.poisson_counts(sampler.total_rate, shots(table), seed=2)
    rows, events, log_ratio = sampler.sample(counts, seed=3)
    check(table, rows, sampler.layout, rng)
    assert not log_ratio.any() and len(events) == counts.sum()
    if not table.coins.any():  # then the events say everything
        np.testing.assert_array_equal(
            table.bits(rows, sampler.layout), table.render(counts, events)
        )
        np.testing.assert_array_equal(sampler.render(counts, events, seed=77), rows)


@pytest.mark.parametrize("tilted", [False, True])
@pytest.mark.parametrize(
    "name", ["small", "many events", "65 + 9", "one group", "groups only", "coins"]
)
def test_shots_with_prescribed_numbers_of_events(name, tilted):
    """Without and with other draw rates r' for the table's rates r, for which every event has the
    weight r / r', up to a constant.
    """
    rng = np.random.default_rng(SEED + 2)
    table = Table(rng, **TABLES[name])
    draw_rate = table.rate * rng.uniform(0.7, 1.4, len(table.rate)) if tilted else []
    sampler = _engine.EventSampler(table.engine, draw_rate)
    counts = rng.choice([0, 1, 2, 3, 20], 100_000)
    rows, _, log_ratio = sampler.sample(counts, seed=4)
    for n in (0, 1, 2, 3, 20):
        weights = (
            np.exp(log_ratio + n * np.log(sampler.total_draw_rate / sampler.total_rate))[
                counts == n
            ]
            if tilted
            else None
        )
        check(table, rows[counts == n], sampler.layout, rng, weights, n)


@pytest.mark.parametrize("name", ["small", "65 + 9", "groups only", "coins"])
def test_weights_correct_for_other_draw_rates(name):
    """Events drawn with rates r' instead of r, and shots weighted by exp(sum r' - sum r) * product
    of r / r'.
    """
    rng = np.random.default_rng(SEED + 2)
    table = Table(rng, **{**TABLES[name], "rate": 0.01})
    drawn = table.rate * rng.uniform(0.7, 2.5, len(table.rate))
    sampler = _engine.EventSampler(table.engine, drawn)
    counts = _engine.poisson_counts(sampler.total_draw_rate, 60_000, seed=4)
    rows, events, log_ratio = sampler.sample(counts, seed=5)
    each = np.log(table.rate / drawn)
    shot = np.repeat(np.arange(len(counts)), counts)
    np.testing.assert_allclose(log_ratio, np.bincount(shot, each[events], len(counts)), atol=1e-7)
    check(
        table,
        rows,
        sampler.layout,
        rng,
        np.exp(log_ratio + sampler.total_draw_rate - sampler.total_rate),
    )


@pytest.mark.parametrize("width, together", [(1, 1), (3, 1), (5, 1), (12, 1), (2, 4)])
def test_every_column_appears_with_its_rate_and_with_all_its_bits(width, together):
    """Only column c flips detectors c, c + n, c + 2n, ..., so a shot shows which columns it drew an
    odd number of times, or which one of a group of 4 columns it drew first.
    """
    n, shots = 5000, 24_000 // width  # more than two of the sampler's blocks of columns
    rate = np.random.default_rng(SEED).uniform(0.02, 0.5, n)
    group, p = np.zeros(n, int), -np.expm1(-2 * rate) / 2
    if together > 1:
        group, total = (
            np.arange(n) // together + 1,
            np.repeat(rate.reshape(-1, together).sum(axis=1), together),
        )
        p = -np.expm1(-total) * rate / total
    # the probability that a group shows one of its columns
    some = p.reshape(-1, together).sum(axis=1)
    bits = np.arange(n)[:, None] + n * np.arange(width)
    table = _engine.FaultTable(
        width * n, 0, width * np.arange(n + 1), bits.ravel(), rate, group, [0], [], []
    )
    events = _engine.EventSampler(table)
    for rows in (
        _engine.Sampler(table).rows(shots, seed=7),
        events.sample(_engine.poisson_counts(events.total_rate, shots, seed=8), seed=9)[0],
    ):
        odd = np.unpackbits(rows.view(np.uint8), axis=1, bitorder="little")[:, : width * n].reshape(
            shots, width, n
        )
        assert (odd == odd[:, :1]).all()
        seen = odd[:, 0].sum(axis=0)
        z = (seen - shots * p) / np.sqrt(shots * p * (1 - p))
        assert np.abs(z).max() < 5.5 and 0.9 < np.mean(z**2) < 1.1
        # All of them together, which shows an error of 0.3 % in all rates.
        assert abs(seen.sum() - shots * p.sum()) < 5 * np.sqrt(shots * (some * (1 - some)).sum())


def long_table(rng, periods, words, columns, reach, change):
    """`columns` random columns, repeated every `words` words.

    Each has a detector that only it flips, and up to three others at most `reach` words later.
    `change` alters the columns before they are packed.

    Returns booleans [column, output bit], the rates, the own detector of each column, and the fault
    table.
    """
    n, period, observables = periods * columns, 64 * words, 3
    detectors = period * periods - 5
    space = period // columns
    own = space * np.arange(columns)
    others = own[:, None] + rng.integers(1, 64 * reach + 2, (columns, 3))
    others += others % period % space == 0
    start = np.repeat(period * np.arange(periods), columns)
    flips = np.zeros((n, period * periods + 64 * reach + 4), bool)
    for bit in (own, *others.T):
        flips[np.arange(n), start + np.tile(bit, periods)] = True
    flips = np.concatenate(
        [flips[:, :detectors], np.tile(rng.random((columns, observables)) < 0.1, (periods, 1))],
        axis=1,
    )
    rate = np.tile(rng.uniform(0.02, 0.3, columns), periods)
    change(flips, rate)
    return (
        flips,
        rate,
        start + np.tile(own, periods),
        _engine.FaultTable(
            detectors, observables, *Table.pack(flips), rate, np.zeros(n, np.uint32), [0], [], []
        ),
    )


@pytest.mark.parametrize(
    "words, reach, odd",
    # it does not look for periods of more than 32 words
    [(1, 9, ""), (3, 24, ""), (11, 9, ""), (17, 0, ""), (40, 9, "")]
    + [
        (1, 9, "rate"),
        (1, 9, "word"),
        (3, 24, "detector"),
        (11, 9, "missing"),
        (17, 0, "observable"),
    ],
)
def test_long_rows_are_exact(words, reach, odd):
    """A long row is filled step by step, with the same tables wherever the circuit repeats itself."""
    periods, columns, shots = 129 // words, 20 * min(words, 3), 6000

    # one column of the second step is not repeated, or one of the first step
    def change(flips, rate):
        period = 24 // words
        c = period * columns  # its own detector is at the start of a word
        if odd == "rate":
            rate[0] *= 2
        elif odd == "word":  # the last of its detectors is one word later
            last = np.flatnonzero(flips[c, :-3])[-1]
            flips[c, [last, last + 64]] = False, True
        elif odd == "missing":
            rate[4 * columns - 1] = 0  # the last one of the step
        elif odd:
            flips[c, {"detector": 64 * words * period + 1, "observable": -1}[odd]] ^= True

    flips, rate, own, table = long_table(
        np.random.default_rng(SEED + words), periods, words, columns, reach, change
    )
    sampler = _engine.Sampler(table)
    if words <= 32:
        assert (
            sampler.steps >= 6
            and sampler.chunk_shots == 1024
            and sampler.blocks < (25 if odd else 15)
        )
    else:
        assert sampler.steps == 8 and sampler.chunk_shots == 4096
    det, obs = (np.unpackbits(x, axis=1, bitorder="little") for x in sampler.bytes(shots, seed=11))
    got = np.concatenate([det[:, : table.detectors], obs[:, :3]], axis=1)
    drawn = got[:, own].astype(np.int32)  # the number of times, modulo 2
    np.testing.assert_array_equal(
        got, (csr_array(drawn) @ csr_array(flips.astype(np.int32))).toarray() % 2
    )
    p = -np.expm1(-2 * rate) / 2
    assert not drawn[:, p == 0].any()
    for part in (drawn, drawn[: shots // 4]):  # the start of a chunk is like the rest of it
        z = (part - p)[:, p > 0].mean(axis=0) / np.sqrt(p * (1 - p) / len(part))[p > 0]
        assert (
            np.abs(z).max() < 5.5
            and abs(z.mean()) < 5 / len(z) ** 0.5
            and abs(np.mean(z**2) - 1) < 5 * (2 / len(z)) ** 0.5
        )
    z = ((drawn - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9)))[:, p > 0]
    z = (z[:, 1:] * z[:, :-1]).mean(axis=0) * np.sqrt(shots)  # neighbours are independent
    assert abs(np.mean(z**2) - 1) < 5 * (2 / len(z)) ** 0.5


def test_every_event_is_drawn_with_its_rate():
    rng = np.random.default_rng(SEED + 3)
    table = Table(rng, 50, 1, 400, groups=30)
    counts = np.array([0, 10**6, 0, 0, 1, 5000])  # shots may have any number of events
    sampler = _engine.EventSampler(table.engine)
    rows, events, _ = sampler.sample(counts, seed=6)
    seen, want = np.bincount(events, minlength=400), counts.sum() * table.rate / table.rate.sum()
    assert np.mean((seen - want) ** 2 / want) < 1.4
    np.testing.assert_array_equal(table.bits(rows, sampler.layout), table.render(counts, events))


def test_exactly_one_event_of_a_group_counts_in_every_shot():
    # 60 events per shot
    table = _engine.FaultTable(3, 0, [0, 1, 2, 3], [0, 1, 2], [20.0] * 3, [1] * 3, [0], [], [])
    events = _engine.EventSampler(table)
    for rows in (
        _engine.Sampler(table).rows(10_000, seed=21),
        events.sample(_engine.poisson_counts(60, 10_000, seed=22), seed=23)[0],
    ):
        value, seen = np.unique(rows, return_counts=True)
        assert value.tolist() == [1, 2, 4] and np.abs(seen - 10_000 / 3).max() < 5 * np.sqrt(
            10_000 * 2 / 9
        )


@pytest.mark.parametrize("mean", [1e-300, 1e-12, 0.3, 1, 7.5, 300, 5000.5, 3e6])
def test_numbers_of_events_are_poisson(mean):
    slots, shift, lo = _engine.poisson_table(mean)
    threshold, alias = slots >> np.uint64(24), (slots & np.uint64(2**24 - 1)).astype(int)
    p = (threshold + np.bincount(alias, 2.0**40 - threshold, len(slots))) / 2.0 ** (104 - shift)
    n = lo + np.arange(len(p))
    np.testing.assert_allclose(p, poisson.pmf(n, mean), rtol=1e-7, atol=2**-51)
    assert poisson.cdf(lo - 1, mean) + poisson.sf(n[-1], mean) < 1e-17


# ---- independence ----


@pytest.mark.parametrize("plain", [True, False])
def test_shots_do_not_depend_on_each_other(plain):
    """If they did, every single shot could still look right, but all error bars would be wrong."""
    table = _engine.FaultTable(
        4, 0, [0, 1, 2, 4], [0, 1, 1, 2], [0.05, 0.1, 0.1], [0, 1, 1], [0, 1], [3], []
    )
    n = 1000 * 1024
    events = _engine.EventSampler(table)
    rows = (
        _engine.Sampler(table).rows(n, seed=11)
        if plain
        else events.sample(_engine.poisson_counts(events.total_rate, n, 12), 13)[0]
    )
    odd = np.bitwise_count(rows & np.array([1, 2, 4, 8, 3, 6], np.uint64)) % 2
    z = (odd - odd.mean(axis=0)) / odd.std(axis=0)
    per_chunk = z.reshape(1000, 1024, -1).sum(axis=1) / 32
    assert (np.abs(np.mean(per_chunk**2, axis=0) - 1) < 5 * np.sqrt(2 / 1000)).all()
    for lag in (1, 2, 3, 64, 512, 1023, 1024, 1025, 2048):
        assert np.abs(z[lag:].T @ z[:-lag]).max() < 5 * np.sqrt(n)


def test_random_streams_do_not_repeat():
    """64 coins make a shot a random word of 64 bits.

    None comes twice, whatever the seed, the chunk and the sampler.
    """
    table = _engine.FaultTable(64, 0, [0], [], [], [], np.arange(65), np.arange(64), [])
    plain, events, none = (
        _engine.Sampler(table),
        _engine.EventSampler(table),
        np.zeros(150 * 1024, np.uint32),
    )
    words = [
        rows
        for seed in (0, 1, 2, 2**32, 2**63, 2**64 - 1)
        for rows in (
            plain.rows(len(none), seed),
            events.sample(none, seed)[0],
            events.render(none, [], seed),
        )
    ]
    assert len(np.unique(words)) == 18 * len(none)


def generator_state(seed, kind, chunk):
    """What streams.hpp promises: four outputs of SplitMix64, and no output belongs to two chunks."""
    golden, limit = 0x9E3779B97F4A7C15, 2**64

    def mix(z):
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 % limit
        z = (z ^ z >> 27) * 0x94D049BB133111EB % limit
        return z ^ z >> 31

    start = mix((mix((seed + golden) % limit) + kind * golden) % limit)
    return [mix((start + (4 * chunk + j + 1) * golden) % limit) for j in range(4)]


@pytest.mark.parametrize("seed", [0, SEED, 2**64 - 1])
def test_the_random_words_of_every_chunk(seed):
    """The kernels, run by hand.

    If this fails, seeds give other shots than they used to, or chunks share random numbers.
    """

    def draw(kind, chunk, table, n=1024):
        slots, shift, lo = table
        return _engine.run_kernel(
            "draw",
            dict(shift=shift, lo=lo, n=n),
            dict(st=generator_state(seed, kind, chunk), tab=slots.tolist(), dst=[0] * n),
        )["dst"]

    rate = np.random.default_rng(SEED).integers(1, 100, 50) / 1024
    table = _engine.FaultTable(50, 0, np.arange(51), np.arange(50), rate, [], [0], [], [])
    column, number = _engine.alias_table(rate), _engine.poisson_table(rate.sum() * 1024)
    scalars = dict(cshift=number[1], lo=number[2], shift=column[1], smask=1023, words=1, stride=1)
    rows = _engine.Sampler(table).rows(3 * 1024, seed, first=1024).reshape(3, 1024)
    events = _engine.EventSampler(table).sample([1] * 3 * 1024, seed)[1].reshape(3, 1024)
    for i in range(3):
        arrays = dict(
            ctab=number[0].tolist(),
            tab=column[0].tolist(),
            wd=[0] * 50,
            mk=[1 << c for c in range(50)],
            out=[0] * 1024,
        )
        assert (
            rows[i].tolist()
            == _engine.run_kernel(
                "scatter", scalars, dict(arrays, st=generator_state(seed, 1, i + 1))
            )["out"]
        )
        assert events[i].tolist() == draw(2, i, column)
    coin = _engine.EventSampler(_engine.FaultTable(1, 0, [0], [], [], [], [0, 1], [0], []))
    assert coin.render([0] * 1024, [], seed)[:, 0].tolist() == draw(
        3, 0, _engine.alias_table([1.0, 1.0])
    )
    assert _engine.poisson_counts(2.5, 1024, seed).tolist() == draw(
        4, 0, _engine.poisson_table(2.5)
    )


def test_many_short_runs_with_the_same_seed_for_everything():
    rng = np.random.default_rng(SEED + 6)
    table = Table(rng, **TABLES["one group"])
    plain, events = _engine.Sampler(table.engine), _engine.EventSampler(table.engine)
    seeds = range(20_000)
    check(table, np.concatenate([plain.rows(3, seed) for seed in seeds]), plain.layout, rng)
    check(
        table,
        np.concatenate(
            [
                events.sample(_engine.poisson_counts(events.total_rate, 3, seed), seed)[0]
                for seed in seeds
            ]
        ),
        plain.layout,
        rng,
    )


# ---- by hand ----


def test_prescribed_events_give_prescribed_shots():
    """Groups keep the first event only, equal events of a shot cancel, and the null column does
    nothing.
    """
    #                               column 0: D0 D1, column 1: D1 (group 1), column 2: L0 (group 1),
    #                               column 3: D0 (group 2)
    table = _engine.FaultTable(
        2, 1, [0, 2, 3, 4, 5], [0, 1, 1, 2, 0], [0.1] * 4, [0, 1, 1, 2], [0], [], []
    )
    want = {
        (): 0,
        (0,): 0b11,
        (0, 0): 0,
        (1, 2): 0b10,
        (2, 1): 1 << 8,
        (1, 1): 0b10,
        (3, 1, 2, 0): 0b01 ^ 0b10 ^ 0b11,
        (4,): 0,
        (4, 1, 4): 0b10,
        (4,) * 9: 0,
    }
    rows = _engine.EventSampler(table).render([len(s) for s in want], [e for s in want for e in s])
    assert rows[:, 0].tolist() == list(want.values())


def test_output_bits_may_come_in_any_order_and_cancel_in_pairs():
    """Detector 129 is bit 129 and observable 1 is bit 8 * 17 + 1 of a row; columns 1 and 2 cancel
    to nothing.
    """
    bits = [131, 3, 129, 3, 64, 7, 7, 100, 5, 100, 5]
    table = _engine.FaultTable(
        130,
        2,
        [0, 5, 7, 11],
        bits,
        [1.0] * 3,
        [0] * 3,
        [0, 5],
        [65, 9, 65, 9, 9],
        [70, 1, 90, 70, 70],
    )
    rows = _engine.EventSampler(table).render([1] * 300, np.arange(300) % 3, seed=1)
    want = np.zeros((300, 3), np.uint64)
    want[::3] = [0, 1, 1 << 1 | 1 << 9]
    want ^= np.array([1 << 1, 1 << 6 | 1 << 26, 0], np.uint64)
    want[:, 0] |= rows[:, 0] & np.uint64(1 << 9)  # the coin
    np.testing.assert_array_equal(rows, want)
    assert 100 < np.count_nonzero(rows[:, 0] & np.uint64(1 << 9)) < 200


@pytest.mark.parametrize("kind", ["busy", "quiet", "long"])
def test_all_ways_to_ask_give_the_same_shots(kind):
    shape = {
        "busy": dict(detectors=75, observables=3, columns=500, groups=20, coins=2, rate=0.0005),
        "quiet": dict(detectors=200, observables=3, columns=100, rate=0.01),
        "long": dict(detectors=4005, observables=11, columns=300, rate=0.002),
    }[kind]
    table = Table(np.random.default_rng(SEED + 4), **shape)
    sampler = _engine.Sampler(table.engine)
    chunk = sampler.chunk_shots
    assert (sampler.steps > 1) == (kind == "long")
    rows = sampler.rows(3 * chunk + 100, seed=9, threads=1)
    flat = rows.view(np.uint8).reshape(len(rows), -1)
    for threads in (0, 2, 5):
        np.testing.assert_array_equal(sampler.rows(3 * chunk + 100, seed=9, threads=threads), rows)
        np.testing.assert_array_equal(
            sampler.rows(chunk + 100, seed=9, first=2 * chunk, threads=threads), rows[2 * chunk :]
        )
        np.testing.assert_array_equal(
            sampler.nonzero_rows(3 * chunk + 100, seed=9, threads=threads), rows[rows.any(axis=1)]
        )
        np.testing.assert_array_equal(
            sampler.nonzero_rows(2 * chunk, seed=9, first=chunk, threads=threads),
            rows[chunk : 3 * chunk][rows[chunk : 3 * chunk].any(axis=1)],
        )
        old = [
            np.full((len(rows), n), 255, np.uint8)
            for n in (sampler.layout.det_bytes, sampler.layout.obs_bytes)
        ]
        for det, obs in (
            sampler.bytes(3 * chunk + 100, seed=9, threads=threads),
            sampler.bytes(3 * chunk + 100, 9, 0, threads, *old),
        ):
            np.testing.assert_array_equal(
                np.concatenate([det, obs], axis=1), flat[:, : det.shape[1] + obs.shape[1]]
            )
    if kind != "busy":  # then many rows are empty, and many others only at the start
        assert (~rows.any(axis=1)).sum() > 500 and (
            rows.any(axis=1) & (rows[:, 0] == 0)
        ).sum() > 500
    for call in (sampler.rows, sampler.bytes, sampler.nonzero_rows):
        with pytest.raises(ValueError, match="multiple of chunk_shots"):
            call(1, seed=9, first=1)


@pytest.mark.parametrize(
    "bits",
    [
        (0, 0),
        (0, 1),
        (1, 0),
        (8, 8),
        (56, 8),
        (57, 1),
        (70, 200),
        (130, 100),
        (190, 60),
        (260, 30),
        (500, 9),
    ],
)
def test_bytes_are_the_rows(bits):
    n = sum(bits)  # every bit is a coin
    sampler = _engine.Sampler(
        _engine.FaultTable(*bits, [0], [], [], [], np.arange(n + 1), np.arange(n), [])
    )
    d, o = sampler.layout.det_bytes, sampler.layout.obs_bytes
    assert (d, o) == ((bits[0] + 7) // 8, (bits[1] + 7) // 8) and sampler.chunk_shots == 1024
    flat = sampler.rows(4000, seed=1).view(np.uint8).reshape(4000, -1)
    assert flat.any(axis=0).sum() == d + o
    for first, shots in [(0, 0), (0, 1), (0, 7), (0, 1023), (0, 1025), (1024, 5), (2048, 1952)]:
        det, obs = sampler.bytes(shots, seed=1, first=first, threads=2)
        np.testing.assert_array_equal(det, flat[first : first + shots, :d])
        np.testing.assert_array_equal(obs, flat[first : first + shots, d : d + o])
        assert _engine.EventSampler(_engine.FaultTable(*bits, [0], [], [], [], [0], [], [])).render(
            np.zeros(shots), []
        ).shape == (shots, sampler.layout.words)


# ---- what is refused ----


def fault_table(
    detectors=3,
    observables=0,
    start=(0, 1),
    bits=(0,),
    rate=(0.1,),
    group=(0,),
    coin_start=(0,),
    coin_bits=(),
    constant=(),
):
    return _engine.FaultTable(
        detectors, observables, start, bits, rate, group, coin_start, coin_bits, constant
    )


@pytest.mark.parametrize(
    "wrong",
    [
        # used to give rows of one word, and shots that wrote into the next row
        dict(detectors=2**32 - 1),
        dict(detectors=2**31, observables=2**31),
        dict(coin_start=()),  # used to crash, like the next one
        dict(coin_start=(0, 5_000_000), coin_bits=(1,)),
        dict(start=(1, 1)),
        dict(start=(0, 2, 1), rate=(0.1, 0.1), group=(0, 0)),
        dict(rate=(0.1, 0.1)),
        dict(rate=(-0.1,)),
        dict(rate=(np.nan,)),
        dict(rate=(np.inf,)),
        dict(bits=(3,)),
        dict(coin_start=(0, 1), coin_bits=(3,)),
        dict(constant=(3,)),
    ],
    ids=str,
)
def test_malformed_tables_are_refused(wrong):
    for kind in (
        _engine.Sampler,
        _engine.EventSampler,
        lambda table: _engine.EventSampler(table, [0.1] * len(table.rate)),
    ):
        with pytest.raises(ValueError):
            kind(fault_table(**wrong))


@pytest.mark.parametrize("wrong", [-1, 1.5, 2**32])
def test_integers_that_do_not_fit_are_refused(wrong):
    """numpy alone would cut or wrap them: 1.5 events would be 1, and column 2^32 would be column 0."""
    sampler, wrong = _engine.EventSampler(fault_table()), np.array([wrong])
    calls = [
        lambda: sampler.sample(wrong, seed=1),
        lambda: sampler.render(wrong, []),
        lambda: sampler.render([1], wrong),
    ]
    calls += [
        lambda key=key: fault_table(**{key: wrong})
        for key in ("bits", "group", "coin_bits", "constant")
    ]
    for call in calls:
        with pytest.raises(ValueError, match="uint32 cannot represent"):
            call()
    assert sampler.sample(np.array([2.0]), seed=1)[1].tolist() == [0, 0]


def test_malformed_events_are_refused():
    sampler = _engine.EventSampler(
        fault_table(start=(0, 1, 2), bits=(0, 1), rate=(0.1, 0.2), group=(1, 1))
    )
    # Event number 2 is the null column. It used to be looked up behind the end of the list of
    # groups.
    assert not sampler.render(np.ones(1000, np.uint32), np.full(1000, 2, np.uint32)).any()
    for counts, events in [([1], [3]), ([2], [0]), ([0], [0])]:
        with pytest.raises(ValueError):
            sampler.render(counts, events)
    with pytest.raises(ValueError, match="no columns"):
        _engine.EventSampler(fault_table(start=(0,), bits=(), rate=(), group=())).sample(
            [1], seed=1
        )
    with pytest.raises(ValueError, match="positive draw rate"):
        _engine.EventSampler(fault_table(), [0.0])
    for draw_rate in ([0.1, 0.1], [-1.0], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="draw rate"):
            _engine.EventSampler(fault_table(rate=(0.0,)), draw_rate)


def test_impossible_events_have_weight_zero_and_extreme_ratios_do_not_wrap():
    sampler = _engine.EventSampler(
        fault_table(start=(0, 1, 2), bits=(0, 1), rate=(0.0, 0.1), group=(0, 0)), [1.0, 1e-9]
    )
    assert (np.exp(sampler.sample([1, 1000, 32767], seed=1)[2]) == 0).all()
    # an error in the last chunk reaches the caller, whichever thread finds it
    for threads in (0, 1, 3):
        # the sum of the logarithms used to wrap to 0
        with pytest.raises(ValueError, match="too many events"):
            sampler.sample([1] * 5000 + [2**16], seed=1, threads=threads)
    # Logarithms are rounded to multiples of 2^-32. Here n times the exact one is within the limit,
    # and n times the rounded one is not.
    n = 1_600_011
    ratio = (2**63 // n + 0.75) / 2**32
    nearly = _engine.EventSampler(fault_table(rate=(np.exp(-ratio / 2),)), [np.exp(ratio / 2)])
    with pytest.raises(ValueError, match="too many events"):
        nearly.sample([n], seed=1)
    np.testing.assert_allclose(nearly.sample([n - 1], seed=1)[2], (1 - n) * ratio, rtol=1e-12)
    extreme = _engine.EventSampler(fault_table(rate=(1e-300,)), [1e300])
    np.testing.assert_allclose(
        extreme.sample([1, 5], seed=1)[2], [-600 * np.log(10), -3000 * np.log(10)], rtol=1e-12
    )
    same = _engine.EventSampler(
        fault_table(start=(0, 1, 2), bits=(0, 1), rate=(0.0, 0.1), group=(0, 0))
    )
    # the impossible column is never drawn, so nothing limits the counts
    assert same.sample([2**20], seed=1)[2] == 0
