"""Shor-style error correction that stops early (Tansuwannont, Pato and Brown, arXiv:2208.05601).

Measured: the pseudothresholds of hexagonal color codes, the average number of rounds, and the
logical error rates of figure 3, for the usual rule of Shor and for the two adaptive ones of the
paper. The pseudothreshold is the p at which the logical error rate is 2 p / 3.

This is a dynamic circuit. One round measures all checks with cat states. After every round the rule
looks at which syndromes differ from the one before, and says whether one of them can be trusted, or
another round is needed. So the number of rounds depends on the results.

Every gate with two qubits is followed by one of its 15 errors with probability p, each qubit of a
cat state has an X, Y or Z error with probability p, and every result is wrong with probability p.
The Hadamard gates before the measurements have no errors. The order of the checks and what the
decoder does after more than t errors matter: see the choices of the study, and what differs.

For d = 3, the three rules are programs with a specification, in `p2208_05601`.

Two noise models describe their errors: `CatGates` for p ≤ 3/4, and `CatGatesTo1` for the averages at
p = 1. Both have the same errors for p ≤ 3/4. This is tested, not proved.
"""

from functools import reduce
from itertools import combinations, pairwise
from operator import xor

import numpy as np
import stim
from claims import Paper, claimed
from compare import Choice, Item, Ours, Study
from noises import noise_of
from p2208_05601 import AdaptiveStrong, AdaptiveWeak, Lookup, Shor, flips

from scalerqec import Test, codes, logical_error_rate, test
from scalerqec.feedback import dynamic
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import Color


def usable(changes, t):
    """The first syndrome of a run of equal ones that can be trusted if there were at most t faults:
    algorithm 1 of the paper. None if there is no such run yet.
    """
    start = 0
    for zeros in "".join(map(str, map(int, changes))).split("1"):
        end = start + len(zeros)
        around = changes[: max(start - 1, 0)], changes[end + 1 :]
        if zeros and sum(sum(faults(part)) for part in around) + len(zeros) >= t:
            return start
        start = end + 1
    return None


def faults(changes):
    """How many faults these changes need at least: one for every two in a row, and one for each of
    the others.
    """
    text = "".join(map(str, map(int, changes)))
    return text.count("11"), text.replace("11", "").count("1")


def adaptive(changes, t):
    trusted = usable(changes, t)
    return -1 if trusted is None and faults(changes)[0] >= t else trusted


# Each rule gets the list of changes: whether the first syndrome is not zero, whether the second one
# differs from the first, and so on. It returns the number of the syndrome to use, where 0 is no
# correction and -1 the last one, or None if another round is needed.


def shor(changes, t):
    """t + 1 equal syndromes in a row, or (t + 1)^2 rounds."""
    enough = len(changes) > t and not any(changes[-t:])
    return -1 if enough or len(changes) == (t + 1) ** 2 else None


def strong(changes, t):
    trusted = adaptive(changes[1:], t)
    return trusted + 1 if trusted is not None and trusted >= 0 else trusted


def weak(changes, t):
    """As if a round with the syndrome zero had come before."""
    if t == 1:
        return None if changes == [True] else int(changes == [True, False])
    first = changes[0]
    trusted = adaptive(changes[2 * first :], t - first)
    return trusted + 2 * first if trusted is not None and trusted >= 0 else trusted


RULES = {"Shor": shor, "adaptive strong": strong, "adaptive weak": weak}


class Decoder:
    """Finds an error for the syndrome of the checks of one kind.

    Up to t errors, it is the lightest one. For any other syndrome it is a fixed error, the product
    of one for each check, the "canonical recovery operator" of arXiv:2306.12862, or with `lightest`
    also the lightest one.
    """

    def __init__(self, h, t, lightest=False):
        checks, qubits = h.shape
        columns = (1 << np.arange(checks)) @ h
        self.table = {0: 0}
        for weight in range(1, t + 1):
            for some in combinations(range(qubits), weight):
                self.table[reduce(xor, columns[[*some]].tolist())] = sum(1 << q for q in some)
        # for every check, an error that no other check sees
        rows, self.fixed = np.hstack([h, np.eye(checks, dtype=h.dtype)]), [0] * checks
        for r in range(checks):
            pivot = np.flatnonzero(rows[r:, :qubits].any(axis=0))[0]
            swap = r + rows[r:, pivot].argmax()
            rows[[r, swap]] = rows[[swap, r]]
            others = rows[:, pivot].astype(bool) & (np.arange(checks) != r)
            rows[others] ^= rows[r]
        for row in rows:
            for k in np.flatnonzero(row[qubits:]):
                self.fixed[k] |= 1 << int(np.flatnonzero(row[:qubits])[0])
        self.qubits, self.checks, self.columns = qubits, 1 << np.arange(checks), columns.tolist()
        self.few = np.array([*self.table])  # first those of few errors
        self.lightest, self.many = lightest and np.sort(self.few), {}

    def unusual(self, syndrome):
        """The error for a syndrome that no t errors explain."""
        if self.lightest is False:
            return reduce(xor, (e for k, e in enumerate(self.fixed) if syndrome >> k & 1))
        if syndrome not in self.many:
            every = (
                some for n in range(self.qubits) for some in combinations(range(self.qubits), n)
            )
            self.many[syndrome] = next(e for some in every if (e := self.more(syndrome, some)))
        return self.many[syndrome]

    def more(self, syndrome, some):
        """These errors, t others, and as few further ones as possible. 0 if this is not enough."""
        rest = self.few ^ reduce(xor, (self.columns[q] for q in some), syndrome)
        found = self.lightest[np.searchsorted(self.lightest, rest) % len(rest)] == rest
        first = found.argmax()
        if not found[first]:
            return 0
        others = self.table[int(rest[first])] ^ self.table[int(self.few[first])]
        return others ^ sum(1 << q for q in some)

    def __call__(self, syndromes):
        errors = [
            self.table[s] if s in self.table else self.unusual(s)
            for s in (syndromes @ self.checks).tolist()
        ]
        return np.array(errors)[:, None] >> np.arange(self.qubits) & 1 > 0


def differ(changes):
    return changes.any(axis=1)


def one_round(groups, first, p, other=""):
    """The lines that measure these checks, each with a cat state on the qubits from `first` on."""
    lines = []
    for basis, face in groups:
        cat = range(first, first + len(face))
        every = " ".join(map(str, cat))
        lines += [f"R {every}", f"H {cat[0]}", *(f"CX {cat[0]} {a}" for a in cat[1:])]
        lines += [f"DEPOLARIZE1({p}) {every}"]
        for a, q in zip(cat, face):
            lines += [f"C{basis} {a} {q}", f"DEPOLARIZE2({p}) {a} {q}"]
        lines += [f"DEPOLARIZE1({p}) {every}"] * (other == "noisy H")
        lines += [f"MX({p}) {every}"]
    return lines


def error_correction(d, rule, p, other=""):
    """One error correction of a logical zero, and then an ideal one. A shot fails if the logical
    qubit is flipped. The Z checks, which see such errors, are measured before the X checks.

    `other` is one of the ways that the paper does not exclude: "X checks first", "both errors" (the
    logical qubit is entangled with one that has no errors, and a wrong phase is a failure, too),
    "lightest" (see `Decoder`), or "noisy H" (before the measurements).
    """
    h, t = np.array(codes.color_code(d).hx), d // 2
    checks, n = h.shape
    decoder, order = Decoder(h, t, other == "lightest"), "ZX"
    data, both = "*".join(f"{{0}}{q}" for q in range(n)), other == "both errors"
    if other == "X checks first":
        order = "XZ"
    groups = [(basis, np.flatnonzero(row).tolist()) for basis in order for row in h]
    lines = one_round(groups, n + both, p, other)
    logical = [f"{data}*{{0}}{n}".format(b) for b in "ZX"] if both else [data.format("Z")]
    products = ["*".join(f"{basis}{q}" for q in face) for basis, face in groups]
    zero = stim.Tableau.from_stabilizers(map(stim.PauliString, [*products, *logical])).to_circuit()
    ends = np.cumsum([0] + [len(face) for _, face in groups])

    @dynamic(most=(t + 1) ** 2)
    def program(c):
        def syndrome():
            bits = c("\n".join(lines))
            return [reduce(xor, bits[a:b]) for a, b in pairwise(ends)]

        def correct(values):
            half = dict(zip(order, (values[:checks], values[checks:])))
            c.x(range(n), when=c.compute(decoder, *half["Z"]))
            c.z(range(n), when=c.compute(decoder, *half["X"]))

        c(zero)
        syndromes, changes, trusted = [[False] * 2 * checks], [], None
        while trusted is None:
            syndromes.append(syndrome())
            changes.append(bool(c.compute(differ, *map(xor, *syndromes[-2:]))))
            trusted = RULES[rule](changes, t)
            if rule == "Shor":  # it needs no more than this, and with shorter lists more paths join
                syndromes, changes = syndromes[-1:], [True] * len(changes[:-t]) + changes[-t:]
        c.count("rounds", len(changes))
        correct(syndromes[trusted])
        correct(c("MPP " + " ".join(products)))
        for k, product in enumerate(logical):
            c.observable(k, c(f"MPP {product}"))

    return program


PROGRAMS = {"Shor": Shor, "adaptive strong": AdaptiveStrong, "adaptive weak": AdaptiveWeak}


def by_program(rule) -> Trial:
    """The same for d = 3, with the program of the rule. Its input is a state of the code."""
    return PROGRAMS[rule].trial(observables="Z", unproved=True)


def cats(p):
    return noise_of("2208.05601", "d = 3" if p <= 3 / 4 else "d = 3, p = 1")(p=p, data=range(7))


class Twice:
    """The decoder for d = 3: the table for the results that the rule trusts, and then for the perfect checks after them.

    The detectors of a check are that of the results, at the time 0, and that of the perfect check after them, at the time 1. If
    there is no detector, its value is always 0.
    """

    def __init__(self, model):
        checks = len(Color(3).check_matrices(unproved=True).hx)
        self.table = Lookup.compile(unproved=True)(flips(Color(3)))
        self.places = [
            (i, int(time), int(check) - checks)
            for i, (check, time) in model.get_detector_coordinates().items()
            if check >= checks  # a Z check
        ]
        self.checks = checks

    def decode_batch(self, detectors):
        layers = np.zeros((2, len(detectors), self.checks), bool)
        for i, time, check in self.places:
            layers[time, :, check] = detectors[:, i]
        first, second = (self.table.decode_batch(layer) for layer in layers)
        return first ^ second


def twice():
    return Twice


def pseudothreshold(d, rule, **options):
    """The p at which the logical error rate is 2 p / 3."""
    return crossing(lambda p: error_correction(d, rule, p), 2 / 3, d // 2, 1e-3, **options)


def crossing(build, factor, t, p, seconds, **options):
    """The p at which the logical error rate of build(p) is `factor` times p. It is about
    proportional to p^(t + 1), and the search begins at `p`.
    """

    def excess(p, share):
        """The logarithm of the rate over factor * p, and its standard error."""
        a = logical_error_rate(build(p), seconds=share * seconds, **options)
        return np.log(a.ler / p / factor), np.log(a.high / a.low) / 3.92

    for _ in range(3):
        p *= np.exp(-excess(p, 0.1)[0] / t)
    # a power law between two points on both sides
    x = np.log(p) + np.array([-0.15, 0.15])
    (a, da), (b, db) = (excess(np.exp(y), 0.35) for y in x)
    part = a / (a - b)
    found = x[0] + part * (x[1] - x[0])
    error = 1.96 * np.hypot((1 - part) * da, part * db) * (x[1] - x[0]) / (b - a)
    return Ours(*np.exp([found, found - error, found + error]), "power law between two rates")


def rounds(d, rule, p, seconds, workers, seed):
    """The average number of rounds."""
    test = Test("Rounds", error_correction(d, rule, p))
    found = test.experiment(workers).means(seconds, seed)["𝔼[rounds]"]
    return Ours(float(found), found.low, found.high, "mean of ordinary shots")


CURVES = "curves of figure 3"
NO_ERRORS = "The paper gives no errors, and does not say how many shots were averaged."

study = Study(
    paper="2208.05601",
    title="Adaptive syndrome measurements for Shor-style error correction",
    authors="T. Tansuwannont, B. Pato, K. R. Brown",
    journal="Quantum 7, 1075 (2023)",
    choices=[
        Choice(
            "The checks that see the errors which count are measured first. This was chosen with figure 3 for d = 3, where "
            "the decoder leaves nothing open: every syndrome is that of at most one error. For the three rules, our "
            "rates are 1.01 ± 0.01, 1.01 ± 0.01 and 1.02 ± 0.02 times the published ones. The other way it is 1.15 to 1.22 times.",
            "They could be the last ones, as in arXiv:2306.12862, a later paper of the same group. This was our choice before.",
            looked=True,
            about=["pseudothresholds", CURVES],
        ),
        Choice(
            "Only a flipped logical zero is a failure, as in that later paper.",
            "Logical errors of both kinds could count.",
            looked=True,
            about=["pseudothresholds", CURVES],
        ),
        Choice(
            "A syndrome that no t errors explain gets the canonical recovery operator of that later paper.",
            "It could get the lightest error.",
            looked=True,
            about=["pseudothresholds", CURVES],
        ),
        Choice(
            "The Hadamard gates before the measurements have no errors.",
            "They could have those of a gate with one qubit.",
            looked=True,
            about=["pseudothresholds", "numbers of rounds", CURVES],
        ),
    ],
    differs="The curves for d = 3 agree within 2 %, those for d = 5, 7 and 9 differ by 4 to 17 %, and one pseudothreshold of 12 by 4.7 ± 0.3 %. "
    "A possible reason, which is not proved: the paper does not say what its decoder does with a syndrome that no t errors explain.\n"
    "For d = 3 there is no such syndrome. The pseudothreshold is that for d = 9 with the rule of Shor, and ours is the higher one. With eight other sets of fixed operators, chosen at random, our rate at the published pseudothreshold for d = 9 "
    "with the rule of Shor was 0.91 to 1.13 times the published one, and with those that we use it is 0.82 times. So this choice "
    "alone moves the rate by as much. This does not say which of the two results is right.",
    items=[
        Item(
            "Pseudothresholds, d = 3",
            measure=pseudothreshold,
            of=by_program,
            quick={"d": 3, "rule": "adaptive weak"},
        ),
        Item("Pseudothresholds, d = 5 to 9", measure=pseudothreshold, agrees=False),
        Item(
            "Average number of rounds, d = 3",
            measure=rounds,
            of=by_program,
            noise=cats,
            decoder="none",
            tolerance=0.01,
            why=NO_ERRORS,
        ),
        Item(
            "Average number of rounds, d = 5 to 9",
            measure=rounds,
            tolerance=0.01,
            why=NO_ERRORS,
            quick={"d": 5, "rule": "adaptive strong", "p": 0.001},
        ),
        *(
            Item(f"Figure 3, {rule}, d = 3", build=by_program, noise=cats, decoder=twice)
            if d == 3
            else Item(f"Figure 3, {rule}, d = {d}", build=error_correction, agrees=False)
            for rule in RULES
            for d in (3, 5, 7, 9)
        ),
    ],
)


# The same as claims: every number of Table I

RULE = dict(Shor="Shor", adaptive_strong="adaptive strong", adaptive_weak="adaptive weak")
OTHER = dict(
    X_checks_first="X checks first",
    both_errors="both errors",
    lightest="lightest",
    noisy_H="noisy H",
)
PSEUDO, ROUNDS = "pseudothresholds", "numbers of rounds"


def table(other="", kinds=(PSEUDO, ROUNDS)):
    """Table I of the paper, as one test for each rule."""
    source = "by paper [2208.05601, Table I]"
    published = study.published()
    where, rounds_ = (
        [x for item in study.items if item.measure is f for x in published[item.name]["points"]]
        for f in (pseudothreshold, rounds)
    )
    for name, rule in RULE.items():
        claims = [
            f"P[fail] = 2/3*p at p = {claimed(x)} for d = {x['d']} {source}"
            for x in where
            if x["rule"] == rule and PSEUDO in kinds
        ]
        claims += [
            f"E[rounds] = {x['value']} for d = {x['d']}, p = {x['p']:g} {source} within 1 %"
            for x in rounds_
            if x["rule"] == rule and ROUNDS in kinds
        ]
        program, names = f"error_correction(d, {name}, p)", {name: rule}
        if other:
            program, names[other] = program.replace("p)", f"p, {other})"), OTHER[other]
        title = f"{rule[0].upper()}{rule[1:]}"
        text = f"test {title} (d : Nat) (p : Real) |= {', '.join(claims)} := {program} | own noise"
        yield test(text, error_correction=error_correction, **names)


paper = Paper(
    study,
    tests=[*table()],
    instead_of=[item.name for item in study.items if item.measure],
    code=codes.color_code,
    about="An error correction of the logical zero of a hexagonal color code, with cat states. A pseudothreshold is the p "
    "at which the logical error rate is 2/3·p.",
    choices=[  # the same, each with tests of the other way
        choice._replace(tests=[*table(other, choice.about)])
        for choice, other in zip(study.choices, OTHER)
    ],
)
