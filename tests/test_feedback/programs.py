"""Random programs with nested decisions, loops and calls."""

import random

from scalerqec import feedback

QUBITS = 3
GATES1 = ["H", "S", "SQRT_X", "C_XYZ", "Y", "SQRT_Y_DAG", "H_YZ"]
GATES2 = ["CX", "CZ", "ISWAP", "XCY", "SQRT_ZZ", "CXSWAP", "CY"]


def text(rng, results):
    """A few gates and errors, and then some measurements."""
    lines = []
    for _ in range(rng.randint(1, 4)):
        a, b = rng.sample(range(QUBITS), 2)
        lines.append(
            rng.choice(
                [
                    f"{rng.choice(GATES1)} {a}",
                    f"{rng.choice(GATES2)} {a} {b}",
                    f"{rng.choice(GATES2)} {a} {b}",
                    f"{rng.choice(['R', 'RX', 'RY'])} {a}",
                    f"DEPOLARIZE1(0.1) {a} {b}",
                    f"DEPOLARIZE2(0.2) {a} {b}",
                    f"PAULI_CHANNEL_1(0.1,0.02,0.05) {b}",
                    f"PAULI_CHANNEL_2({','.join(['0.01'] * 7 + ['0.02'] * 8)}) {a} {b}",
                    f"E(0.1) X{a} Y{b}",
                ]
            )
        )
    for i in range(results):
        a, b = rng.sample(range(QUBITS), 2)
        kind = rng.choice(["M", "MX", "MY", "MR", "MRX", "MPP", "MXX", "HERALDED_ERASE", "MRY"])
        wrong = rng.choice(["", "(0.1)"])
        if kind == "MPP":
            lines.append(f"MPP{wrong} !X{a}*Z{b}")
        elif kind == "MXX":
            lines.append(f"MXX{wrong} {a} !{b}")
        elif kind == "HERALDED_ERASE":
            lines.append(f"HERALDED_ERASE(0.2) {a}")
        else:
            lines.append(f"{kind}{wrong} {rng.choice(['', '!'])}{a}")
        if i and rng.random() < 0.4:
            lines.append(f"{rng.choice(['CX', 'CY', 'CZ'])} rec[-{rng.randint(1, i)}] {a}")
    return "\n".join(lines)


def expression(rng):
    return (
        tuple(rng.randrange(3) for _ in range(rng.randint(1, 3))),
        rng.choice("^^&|"),
        rng.random() < 0.5,
    )


def block(rng, depth):
    """A row of statements."""
    out = [("run", text(rng, rng.randint(1, 2)))]
    for _ in range(rng.randint(1, 3)):
        kind = rng.choice(
            ["run", "flip", "observe", "count", "compute", "end"]
            + ["if", "while", "call", "call"] * (depth > 0)
        )
        if kind == "run":
            out.append((kind, text(rng, rng.randint(0, 2))))
        elif kind == "flip":
            out.append((kind, rng.choice("xyz"), rng.randrange(QUBITS), expression(rng)))
        elif kind == "observe":
            out.append((kind, rng.randrange(2), expression(rng)))
        elif kind == "count":
            out.append((kind, rng.choice("ab"), rng.randint(1, 3)))
        elif kind == "compute":
            out.append((kind, tuple(rng.randrange(2) for _ in range(8))))
        elif kind == "end":
            out.append((rng.choice(["fail", "discard"]), (tuple(range(3)), "&", False)))
        elif kind == "if":
            out.append(
                (kind, expression(rng), block(rng, depth - 1), rng.choice([(), block(rng, 0)]))
            )
        elif kind == "while":
            out.append((kind, expression(rng), block(rng, 0)))
        else:
            out.append((kind, block(rng, depth - 1), rng.random() < 0.3))
    return tuple(out)


def value(have, what):
    """A sum, product or "or" of some of the last bits."""
    places, kind, flip = what
    out = have[places[0]]
    for k in places[1:]:
        out = out ^ have[k] if kind == "^" else out & have[k] if kind == "&" else out | have[k]
    return ~out if flip else out


def play(c, statements, have):
    """Runs a block. `have` are the last three bits; returns those after it."""
    for kind, *what in statements:
        if kind == "run":
            new = c(what[0])
            have = [*have, *(new if isinstance(new, tuple) else [new])][-3:]
        elif kind == "flip":
            getattr(c, what[0])(what[1], when=value(have, what[2]))
        elif kind == "observe":
            c.observable(what[0], value(have, what[1]))
        elif kind == "count":
            c.count(*what)
        elif kind == "compute":
            table = what[0]
            new = c.compute(
                lambda x: [table[4 * a + 2 * b + d] for a, b, d in x.astype(int)], *have
            )
            have = [*have, new][-3:]
        elif kind in ("fail", "discard"):
            getattr(c, kind)(when=value(have, what[0]))
        elif kind == "if":
            have = play(c, what[1] if value(have, what[0]) else what[2], have)
        elif kind == "while":
            have = repeat(c, *what, have)
        elif kind == "call":
            have = inner(c, what[0], have) if what[1] else [*inner(c, what[0], have)][:2] + have[:1]
    return have


@feedback.dynamic(most=2)
def repeat(c, condition, body, have):
    while value(have, condition):
        have = play(c, body, have)
    return have


@feedback.dynamic
def inner(c, body, have):
    return play(c, body, have)


def program(seed, depth=2):
    """A random program that ends with a measurement of all qubits."""
    rng = random.Random(seed)
    body = block(rng, depth)
    then = rng.choice(["fail", "discard"])

    @feedback.dynamic(then=then)
    def random_program(c):
        have = [*c("H 0\nCX 0 1\nM 0\nMX 1\nM 2")]
        c.observable(0, have[0])
        c.observable(1, have[1])
        have = play(c, body, have)
        c.observable(0, *have)

    return random_program


def source(seed):
    """The source of a random program without calls, with all kinds of statements."""
    rng = random.Random(seed)
    lines = ["@dynamic(most=2)", "def flat(c):"]

    def add(depth, line):
        lines.append("    " * depth + line)

    def condition():
        a, b, d = (rng.choice("abd") for _ in range(3))
        return rng.choice(
            [
                a,
                f"~{a}",
                f"{a} ^ {b}",
                f"{a} & {b}",
                f"not {a}",
                f"{a} or {d}",
                f"any([{a}, {b}])",
                f"{a} == {b}",
            ]
        )

    def statements(depth, budget, loop):
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(
                ["run", "run", "flip", "observe", "count", "set"]
                + ["if", "for", "while", "try", "match"] * (budget > 0)
                + ["leave"] * loop
            )
            if kind == "run":
                add(depth, f"{rng.choice('abd')} = c({text(rng, 1)!r})")
            elif kind == "flip":
                add(
                    depth,
                    f"c.{rng.choice('xyz')}({rng.randrange(QUBITS)}, when={rng.choice('abd')})",
                )
            elif kind == "observe":
                add(depth, f"c.observable({rng.randrange(2)}, {rng.choice('abd')})")
            elif kind == "count":
                add(depth, f"c.count({rng.choice('uv')!r}, n + {rng.randint(1, 3)})")
            elif kind == "set":
                add(
                    depth,
                    rng.choice(
                        [
                            "a, b = b, a",
                            "n += 1",
                            "n = 0",
                            "kept.append(a)",
                            "kept = [b]",
                            "same = kept",
                            "d = d ^ kept[-1]",
                            "same.append(d)",
                            "n = len(kept)",
                            "f = lambda x: x ^ (n % 2)",
                            "a = f(a)",
                            "d = c.compute(lambda x: x.sum(axis=1) == n, a, b)",
                        ]
                    ),
                )
            elif kind == "leave":
                add(depth, f"if {condition()}:")
                add(depth + 1, rng.choice(["break", "continue", "return b"]))
            elif kind == "if":
                add(depth, f"if {condition()}:")
                statements(depth + 1, budget - 1, loop)
                if rng.random() < 0.5:
                    add(depth, "else:")
                    statements(depth + 1, budget - 1, loop)
            elif kind == "for":
                over = rng.choice(
                    [
                        "range(2)",
                        "enumerate(kept[:2])",
                        "zip([1, 2], 'xy')",
                        "[a, b]",
                        "product([0, 1])",
                        "reversed([a, d])",
                        "{1: a}.items()",
                        "(q for q in [a])",
                    ]
                )
                add(depth, f"for i in {over}:")
                statements(depth + 1, 0, True)
                if rng.random() < 0.3:
                    add(depth, "else:")
                    statements(depth + 1, 0, loop)
            elif kind == "while":
                add(depth, f"while {condition()}:")
                add(depth + 1, f"{rng.choice('abd')} = c({text(rng, 1)!r})")
                statements(depth + 1, 0, True)
            elif kind == "try":
                add(depth, "try:")
                statements(depth + 1, 0, loop)
                add(depth + 1, f"if {condition()}:")
                add(depth + 2, "raise KeyError")
                add(depth, "except KeyError:")
                statements(depth + 1, 0, loop)
                add(depth, "finally:")
                add(depth + 1, "n += 1")
            else:
                add(depth, "match n:")
                add(depth + 1, "case 0 | 1:")
                statements(depth + 2, 0, loop)
                add(depth + 1, "case _:")
                statements(depth + 2, budget - 1, loop)

    add(1, "a, b, d = c('H 0\\nCX 0 1\\nM 0\\nMX 1\\nM 2')")
    add(1, "n, kept, i = 0, [a], 0")
    add(1, "same, f = kept, lambda x: x")
    add(1, "c.observable(0, a)")
    add(1, "c.observable(1, b)")
    statements(1, 2, False)
    add(1, "c.observable(0, a, b, d, *kept, *same)")
    return "\n".join(lines) + "\n"
