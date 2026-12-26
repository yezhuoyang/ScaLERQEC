"""How far is the output of `Sampler` from independent shots of the noise model?

This evaluates `Sampler.error` in ScalerProb/Chunk.lean, the bound in the theorem `run_law`, for a
circuit: with the alias tables that the sampler really uses (`check` in pattern.py makes two chunks
with them and compares these, bit for bit, with those of the sampler), and with 60 digits. The rates
in the fault table, as double-precision numbers, count as the noise model.

usage: python epsilon.py [circuit.stim]     (default: rotated surface code, distance 5, 5 rounds, p = 0.001)

For one alias table with integer weights w[c], out of 2^(k+40), that shall draw c with probability q[c]:
  tv   = 1/2 sum |w[c] / 2^(k+40) - q[c]|              total variation distance
  chi2 = sum (w[c] / 2^(k+40) - q[c])^2 / q[c]
"""

import pathlib
import sys
from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import zip_longest

import numpy as np
import stim
from pattern import Columns, check, total

from scalerqec import _engine

getcontext().prec = 60


def weights(slots):
    """The integer weight of every outcome (`weight` in Alias.lean, `got` in alias.hpp)."""
    n = len(slots)
    threshold = slots >> np.uint64(24)
    w = threshold.copy()
    np.add.at(w, (slots & np.uint64(0xFFFFFF)).astype(np.int64), np.uint64(1 << 40) - threshold)
    assert int(w.sum(dtype=object)) == n << 40
    return [int(x) for x in w]


def decimal(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def event_table(rates):
    """tv and chi2 of the column table, and the largest relative error of a column."""
    slots, _, _ = _engine.alias_table(rates)
    w, r = weights(slots), list(map(Fraction, rates))
    assert not any(a for a, b in zip_longest(w, r, fillvalue=0) if not b)
    w, r = zip(*((a, b) for a, b in zip(w, r) if b))
    one = max(x.denominator for x in r)  # all denominators are powers of 2
    r = [int(x * one) for x in r]
    W, R = len(slots) << 40, sum(r)
    d = [Decimal(abs(a * R - b * W)) for a, b in zip(w, r)]  # |w / W - r / R|, times W R
    return (
        sum(d) / (2 * W * R),
        sum(x * x / b for x, b in zip(d, r)) / (W * W * R),
        max(x / b for x, b in zip(d, r)) / W,
    )


def count_table(mean, table_mean):
    """tv of the table that `poisson_table(table_mean)` builds and Poisson(mean)."""
    slots, _, lo = _engine.poisson_table(table_mean)
    w, mean = weights(slots), decimal(mean)
    mode = int(mean)
    p = {mode: Decimal(1)}  # Poisson probabilities times a constant, outwards from the largest
    n = mode
    while p[n] > Decimal("1e-50"):
        n += 1
        p[n] = p[n - 1] * mean / n
    n = mode
    while n > 0 and p[n] > Decimal("1e-50"):
        n -= 1
        p[n] = p[n + 1] * (n + 1) / mean
    norm = sum(p.values())
    r = {lo + i: Decimal(x) / (len(slots) << 40) for i, x in enumerate(w) if x}
    return sum(abs(r.get(n, 0) - p.get(n, 0) / norm) for n in r.keys() | p.keys()) / 2


def main(text):
    for k in range(1, 9):  # tables of coins make no error (`Coins.equal` in Stages.lean)
        slots, _, lo = _engine.alias_table([1.0] * 2**k)
        assert lo == 0 and weights(slots) == [1 << 40] * 2**k
    t = _engine.compile_circuit(text)
    sampler = check(t)
    shots = sampler.chunk_shots
    # (name, rates, number of blocks with these rates, number of draws from the count table in a
    # chunk)
    same = Counter(tuple(t.rate[block].tolist()) for block in Columns(t, sampler.layout).blocks())
    stages = [("block", rates, times, 1) for rates, times in same.items()]
    grouped = t.rate[t.rate * t.group > 0].tolist()
    if grouped:
        stages.append(("groups", grouped, 1, shots))
    if not stages:
        sys.exit("this circuit has no faults with a rate, so its samples are exact")
    count = event = chi2 = Decimal(0)
    print(f"{shots} shots per chunk, drawn in {sampler.steps} steps; per chunk:")
    print("stage    columns     events  tv(counts)  tv(column)  chi2(column)  times")
    for name, rates, times, draws in stages:
        mean = sum(map(Fraction, rates)) * (shots // draws)
        tv_count = draws * count_table(mean, total(rates) * (shots // draws))
        tv, c2, _ = event_table(rates)
        events = decimal(mean * draws)
        print(
            f"{name:7} {len(rates):8} {events:10.1f}  {float(tv_count):10.2e}  {float(tv):10.2e}  "
            f"{float(c2):12.2e}  {times:5}"
        )
        count, event, chi2 = (
            count + times * tv_count,
            event + times * events * tv,
            chi2 + times * events * c2,
        )
    epsilon = count + event
    print(
        f"\nepsilon = {epsilon:.2e} per chunk ({count:.1e} from the number of events, {event:.1e} "
        "from their columns)"
    )

    # `Sampler.error` for this many chunks; the limit 9 only prevents an overflow where the bound is
    # far above 1
    def run(chunks):
        return min(
            chunks * epsilon, chunks * count + (min(chunks * chi2, Decimal(9)).exp() - 1).sqrt() / 2
        )

    lo, hi = Decimal(1), Decimal(10) ** 30
    for _ in range(300):
        mid = (lo * hi).sqrt()
        lo, hi = (mid, hi) if run(mid) < Decimal("0.01") else (lo, mid)
    print(
        "If the random words were truly random, no test of all shots could tell the sampler from "
        "the noise model with an advantage of 1 %\n"
        f"  up to {Decimal('0.01') / epsilon * shots:.1e} shots, by adding up epsilon;\n"
        f"  up to {lo * shots:.1e} shots, by the bound for whole runs."
    )
    print(
        "`EventSampler` has one table for all columns. It draws every column with its probability "
        "up to a relative error of\n"
        f"  {event_table(t.rate.tolist())[2]:.1e}, so f(n) has at most about n times this relative "
        "error (`failAt_table` in EventSampler.lean)."
    )


def example():
    return str(
        stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=5,
            rounds=5,
            after_clifford_depolarization=1e-3,
            before_round_data_depolarization=1e-3,
            before_measure_flip_probability=1e-3,
            after_reset_flip_probability=1e-3,
        )
    )


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else example())
