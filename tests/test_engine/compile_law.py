"""The law of a shot, computed from its definition, for a fault table and for the noise channels of
a circuit.

A shot is a XOR of independent parts. A part is a pair of arrays: sets of output bits, of which at
most one is flipped, and their probabilities. The sets are integers here, so there are at most 63
output bits.
"""

import itertools

import numpy as np


def as_sets(start, bits):
    return [frozenset(bits[a:b].tolist()) for a, b in itertools.pairwise(start)]


def masks(sets):
    return np.array([sum(1 << b for b in s) for s in sets], dtype=np.uint64)


def parts_of_table(table):
    """From the definition of a fault table in faults.hpp."""
    assert np.isfinite(table.rate).all() and (table.rate > 0).all()
    columns = masks(as_sets(table.start, table.bits))
    parts = [(masks([table.constant.tolist()]), np.ones(1))]
    parts += [
        (masks([coin]), np.full(1, 0.5)) for coin in as_sets(table.coin_start, table.coin_bits)
    ]
    parts += [
        (columns[[c]], -np.expm1(-2 * table.rate[[c]]) / 2)
        for c in np.flatnonzero(table.group == 0)
    ]
    for group in range(1, table.groups + 1):
        members = np.flatnonzero(table.group == group)
        assert len(members), "an empty group"
        rate = table.rate[members]
        parts.append((columns[members], -np.expm1(-rate.sum()) * rate / rate.sum()))
    return parts


def parts_of_channels(truth):
    """From the noise channels and coins of compile_oracle.Truth."""
    channels = [
        (masks([flips for _, flips in channel]), np.array([p for p, _ in channel]))
        for channel in truth.channels
    ]
    return channels + [(masks([coin]), np.full(1, 0.5)) for coin in truth.coins]


def characters(parts, s):
    """E[(-1)^(s.x)] for sets s of output bits.

    They determine the law, and those of a XOR are the products over its parts.
    """
    value = np.ones(len(s))
    for sets, p in parts:
        value *= 1 - 2 * ((np.bitwise_count(s[:, None] & sets) & 1) @ p)
    return value


def distribution(parts, bits):
    """The probabilities of all shots.

    They are sums of positive numbers: also the smallest ones have all their digits.
    """
    law = np.zeros(1 << bits)
    law[0] = 1
    shot = np.arange(1 << bits, dtype=np.uint64)
    for sets, p in parts:
        law = max(0, 1 - p.sum()) * law + sum(q * law[shot ^ flips] for q, flips in zip(p, sets))
    return law


def reduced_basis(sets):
    """A basis of the span of the sets, as {p: vector}: only this vector has bit p."""
    pivots = {}
    for v in masks(sets).tolist():
        for p, w in pivots.items():
            v ^= w * (v >> p & 1)
        if v:
            p = v.bit_length() - 1
            pivots = {q: w ^ v * (w >> p & 1) for q, w in pivots.items()} | {p: v}
    return pivots


def informative_characters(sets, bits, rng, count=2048):
    """Random s, or all, that overlap evenly with each of the given sets (coins): all others have
    character 0.
    """
    pivots = reduced_basis(sets)
    basis = [
        1 << f | sum(1 << p for p, w in pivots.items() if w >> f & 1)
        for f in range(bits)
        if f not in pivots
    ]
    span = [0]
    if 1 << len(basis) <= count:
        for b in basis:
            span += [x ^ b for x in span]
    else:
        for picks in rng.integers(0, 2, (count, len(basis))):
            span.append(int(np.bitwise_xor.reduce([b for b, k in zip(basis, picks) if k] or [0])))
    return np.array(span, dtype=np.uint64)
