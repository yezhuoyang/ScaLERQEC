"""A second calculation of the fault table of a circuit, to compare with the table that the samplers
use.

From the engine it takes only what every error flips (`_engine.sensitivities`), which certify.py
lets the verified checker prove. The probabilities are those that Stim's parser reads.

A shot is the XOR of independent parts. In the circuit these are the noisy places and the coins; in
the table the columns, the groups and the coins. The same law can be written in many ways: for
example, the table merges equal faults, and makes independent faults of a channel where it can. So
both sides are brought into a form that leaves no choice. The character of a part is chi(a) =
E[(-1)^(a.x)], for every set a of outputs. If all characters are positive, then

    ln chi(a) = -2 (sum of rate(b) over all sets b that have an odd overlap with a)

has exactly one solution `rate`. For a column of the table it is the rate of the column; for
exclusive faults some rates are negative. The character of a XOR is the product of the characters of
its parts, so the rates add up. Hence the table is right if for every set of outputs the rates of
its parts have the same sum as those of the noisy places. Sets that differ by coins count as one.

Sets of outputs are integers here, with one bit for each output.
"""

import math
import secrets
from collections import defaultdict
from functools import reduce
from operator import xor

import stim

TINY = 1e-14  # a character below this is 0 but for rounding
EXACT = 1e-12  # by how much a rate may be off, as a fraction of the noise that contributes to it
XZ = [0, 1, 3, 2]  # I, X, Y, Z as errors X (bit 0) and Z (bit 1)


def integer(bits):
    return sum(1 << b for b in bits)


def outputs(s):
    found = []
    while s:
        found.append((s & -s).bit_length() - 1)
        s &= s - 1
    return found


def reduced(s, basis):
    """The same for all sets that differ by sums of basis elements, and 0 for these sums themselves."""
    for b in basis:
        s = min(s, s ^ b)
    return s


def span(sets, basis=()):
    """A basis for `reduced`: every element lacks the highest bits of those before it."""
    basis = list(basis)
    for s in sets:
        if rest := reduced(s, basis):
            basis.append(rest)
    return basis


def combinations(errors):
    """The XOR of the errors in b, for all b."""
    sums = [0]
    for e in errors:
        sums += [s ^ e for s in sums]
    return sums


def canonical(law):
    """The form of the introduction for one part, {set: probability}.

    Returns a set that is always flipped, coins, and [(set, rate, noise)] for all others, where
    `noise` is the scale of the rounding errors. Instead of this list it returns None if there are
    coins, or if there is no such form.
    """
    # the likeliest set: if all chi >= 0, then sum chi(a) (-1)^(a.s) is largest for s = 0
    always = max(law, key=law.get)
    basis = span(s ^ always for s in law)
    if len(basis) > 10:
        raise ValueError(
            "this program cannot judge a chain of more than 10 independent correlated errors"
        )
    sums = combinations(basis)
    p = [law.get(s ^ always, 0.0) for s in sums]
    # P(odd overlap with a)
    odd = [math.fsum(q for b, q in enumerate(p) if (a & b).bit_count() & 1) for a in range(len(p))]
    seen = [a for a, q in enumerate(odd) if abs(1 - 2 * q) > TINY]
    coins = [sums[b] for b in range(1, len(p)) if not any((a & b).bit_count() & 1 for a in seen)]
    if len(seen) < len(p) or max(odd) > 0.5:
        return always, coins, None
    log = [math.log1p(-2 * q) for q in odd]
    # if a rare fault has the probability 1 - p, its error is that of p
    noise = math.expm1(-min(log)) + (1e-3 if always else 0)
    rate = [
        math.fsum(-x if (a & b).bit_count() & 1 else x for a, x in enumerate(log)) / len(p)
        for b in range(len(p))
    ]
    return always, coins, [(sums[b], rate[b], noise) for b in range(1, len(p))]


class Law:
    """The independent parts of a shot."""

    def __init__(self, always, coins):
        self.always = always  # flipped in every shot
        self.coins = coins  # each flipped with probability 1/2, whatever else happens
        self.parts = []  # {set: probability}: exclusive outcomes, whose probabilities add up to 1
        # others(key) yields (fingerprint, rate, noise, what it is) for everything else
        self.others = None

    def add(self, outcomes):
        part = defaultdict(float)
        for s, p in outcomes:
            part[s] += p
        self.parts.append(part)

    def settle(self):
        """Find all coins, and bring the parts into the form: then they are a list of (set, rate,
        noise). False if one has no form.
        """
        self.coins, forms, known = span(self.coins), [], -1
        # but for the new coins, a part may be simpler and give another one
        while known < len(self.coins):
            known, forms = len(self.coins), []
            for part in self.parts:
                law = defaultdict(float)
                for s, p in part.items():
                    law[reduced(s, self.coins)] += p
                forms.append(canonical(law))
            self.coins = span((c for _, coins, _ in forms for c in coins), self.coins)
        if any(rates is None for _, _, rates in forms):
            return False
        self.always = reduce(xor, (always for always, _, _ in forms), self.always)
        self.parts = [fault for _, _, rates in forms for fault in rates]
        return True

    def faults(self, key):
        """(fingerprint, rate, noise, what it is) for all faults, after settle().

        The same set can come many times.
        """
        yield from self.others(key)
        for s, rate, noise in self.parts:
            yield fingerprint(outputs(s), key), rate, noise, outputs(s)


# ---- the two sides ----


class Sets:
    """Sets of outputs that are stored back to back."""

    def __init__(self, start, bits):
        self.start, self.bits = start.tolist(), bits

    def __getitem__(self, i):
        return self.bits[self.start[i] : self.start[i + 1]].tolist()

    def __iter__(self):
        return (self[i] for i in range(len(self.start) - 1))


def channel(name, p):
    """The law of a noise instruction at one place.

    The errors are X and Z on the first qubit (bits 0 and 1), on the second one, or for heralded
    noise the herald (bit 2). For a noisy measurement bit 0 is the wrong result.
    """
    if name in ("DEPOLARIZE2", "PAULI_CHANNEL_2"):
        p = [p[0] / 15] * 15 if name == "DEPOLARIZE2" else p
        law = {XZ[e // 4] | XZ[e % 4] << 2: q for e, q in enumerate(p, 1)}
    elif name in ("DEPOLARIZE1", "PAULI_CHANNEL_1"):
        law = dict(zip(XZ[1:], [p[0] / 3] * 3 if name == "DEPOLARIZE1" else p))
    elif name.startswith("HERALDED"):
        law = {4 | e: q for e, q in zip(XZ, [p[0] / 4] * 4 if name == "HERALDED_ERASE" else p)}
    else:
        law = {{"Y_ERROR": 3, "Z_ERROR": 2}.get(name, 1): p[0]}
    return {0: max(0.0, 1 - math.fsum(law.values()))} | law


def law_of_circuit(circuit, claims):
    """`claims` is what `_engine.sensitivities` returned for the circuit."""
    x, z, results, coins = (
        Sets(claims[k + "_start"], claims[k + "_bits"]) for k in ("x", "z", "rec", "coin")
    )
    law = Law(0, [integer(c) for c in coins])
    places, chain, site, result = defaultdict(list), [], 0, 0

    def end_chain():
        nothing, outcomes = 1.0, []
        for s, p in chain:
            outcomes.append((s, nothing * p))
            nothing *= 1 - p
        law.add([*outcomes, (0, nothing)])
        chain.clear()

    for inst in circuit.flattened():
        name, data, args = inst.name, stim.gate_data(inst.name), tuple(inst.gate_args_copy())
        if name in ("E", "ELSE_CORRELATED_ERROR"):
            if name == "E":
                end_chain()
            s = 0
            for t in inst.targets_copy():
                s ^= (integer(x[site]) if t.pauli_type in "XY" else 0) ^ (
                    integer(z[site]) if t.pauli_type in "YZ" else 0
                )
                site += 1
            chain.append((s, args[0]))
        elif (data.is_noisy_gate or data.produces_measurements) and name not in (
            "I_ERROR",
            "II_ERROR",
        ):
            n, qubits = len(inst.target_groups()), 1 + data.is_two_qubit_gate
            if data.produces_measurements and not name.startswith("HERALDED"):
                qubits = 0  # nothing but the result is noisy
            if any(args):
                places[name, args].append((site, result, n))
            site += n * qubits
            result += n * data.produces_measurements
    end_chain()

    def errors(name, x, z, results):
        """What each error of the channel flips, for all places."""
        for site, result, n in places[name]:
            for i in range(n):
                if name[0] in ("DEPOLARIZE2", "PAULI_CHANNEL_2"):
                    yield x[site + 2 * i], z[site + 2 * i], x[site + 2 * i + 1], z[site + 2 * i + 1]
                elif name[0].startswith("HERALDED"):
                    yield x[site + i], z[site + i], results[result + i]
                elif stim.gate_data(name[0]).produces_measurements:
                    yield (results[result + i],)
                else:
                    yield x[site + i], z[site + i]

    weak = {}
    for name in places:
        part = channel(*name)
        always, coins, rates = canonical(part)
        # then this is so whatever the errors flip, and the rates are the same everywhere
        if rates is not None and not always:
            weak[name] = rates
            continue
        for sets in errors(name, x, z, results):
            sums = combinations(map(integer, sets))
            law.add((sums[b], p) for b, p in part.items())

    def others(key):
        prints = [[fingerprint(s, key) for s in sets] for sets in (x, z, results)]
        for (name, args), rates in weak.items():
            what = f"a fault of {name}({', '.join(map(str, args))})"
            for flips in errors((name, args), *prints):
                sums = combinations(flips)
                for b, rate, noise in rates:
                    yield sums[b], rate, noise, what

    law.others = others
    return law


def law_of_table(table):
    """By the definition in faults.hpp."""
    columns, rate = Sets(table.start, table.bits), table.rate.tolist()
    law = Law(
        integer(table.constant.tolist()),
        [integer(c) for c in Sets(table.coin_start, table.coin_bits)],
    )
    groups = defaultdict(list)
    for c, g in enumerate(table.group.tolist()):
        groups[g].append(c)
    alone = groups.pop(0, [])
    for members in groups.values():  # only the first event of a group counts
        total = math.fsum(rate[c] for c in members)
        law.add(
            [(0, math.exp(-total))]
            + [(integer(columns[c]), -math.expm1(-total) * rate[c] / total) for c in members]
        )
    law.others = lambda key: (
        (fingerprint(s, key), rate[c], rate[c], s) for c in alone for s in [columns[c]]
    )
    return law


# ---- the comparison ----


def keys(size, coins):
    """128 random bits for every output, so that their XOR is 0 for every coin.

    Two sets that do not differ by coins have the same XOR, their fingerprint, only with probability
    2^-128.
    """
    key = [secrets.randbits(128) for _ in range(size)]
    for c in reversed(coins):  # its highest bit is in none of those that come later in the list
        top = c.bit_length() - 1
        key[top] = fingerprint(outputs(c ^ 1 << top), key)
    return key


def fingerprint(bits, key):
    f = 0
    for b in bits:
        f ^= key[b]
    return f


def shown(bits):
    return str(sorted(bits)[:20]).replace("]", ", ...]" if len(bits) > 20 else "]")


def compare(circuit, claims, table):
    """Returns (whether the table has the law of the noise of the circuit, message)."""
    if (table.detectors, table.observables) != (circuit.num_detectors, circuit.num_observables):
        return False, "wrong: it has other numbers of detectors and observables than the circuit"
    want, got = law_of_circuit(circuit, claims), law_of_table(table)
    if not want.settle():
        raise ValueError(
            "this program cannot judge exclusive errors that are so likely as those of "
            "DEPOLARIZE1(0.9) or HERALDED_ERASE(0.5)"
        )
    if not got.settle():
        return False, "wrong: it has exclusive errors that are not in the circuit"
    for c in want.coins + got.coins:
        if reduced(c, want.coins) or reduced(c, got.coins):
            return (
                False,
                f"wrong: the outputs {shown(outputs(c))} are a coin in the circuit or in the "
                "table, but not in both",
            )
    if s := reduced(want.always ^ got.always, want.coins):
        return (
            False,
            f"wrong: the outputs {shown(outputs(s))} are always flipped in the circuit or in the "
            "table, but not in both",
        )
    key = keys(table.detectors + table.observables, want.coins)
    # the difference of the rates, and the size of the noise
    total = defaultdict(lambda: [0.0, 0.0])
    for sign, law in (1, want), (-1, got):
        for f, rate, noise, _ in law.faults(key):
            t = total[f]
            t[0] += sign * rate
            t[1] += noise
    total.pop(0, None)  # what flips nothing
    wrong = {
        f: abs(difference)
        for f, (difference, noise) in total.items()
        if not abs(difference) <= EXACT * noise
    }
    if not wrong:
        return True, f"ok: {len(table.rate)} columns with the rates of the noise"
    worst = max(wrong, key=wrong.get)
    rates = []
    for law in want, got:
        found = [(rate, what) for f, rate, _, what in law.faults(key) if f == worst]
        rates.append(math.fsum(rate for rate, _ in found))
        if found:
            example = found[0][1]
    if not isinstance(example, str):
        example = f"the faults that flip {shown(example)}"
    return (
        False,
        f"wrong for {len(wrong)} sets of outputs, such as {example}: rate {rates[1]:.12g} instead "
        f"of {rates[0]:.12g}",
    )
