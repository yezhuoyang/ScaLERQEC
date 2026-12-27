"""Random programs of the Clifford layer, and an interpreter for them.

The interpreter goes through the tree line by line, with a list of all results. So it has nothing of
what makes `scalerqec.feedback.text` difficult: there is no source, and nothing waits or is joined.
"""

import random
from collections import Counter
from dataclasses import replace

import numpy as np

from scalerqec.feedback.program import Stop
from scalerqec.language import clifford as c
from scalerqec.language.tables import Table

from .programs import QUBITS, text

PAULIS = {"CX": "x", "CY": "y", "CZ": "z", "XCZ": "x", "YCZ": "y"}
FUNCTIONS = {
    "table": np.array([[[0, 1], [1, 1]], [[1, 0], [0, 1]]], bool),  # two bits to two bits
    "fix": Table.of(lambda a, b, c: (a and not b, b != c), inputs=3, outputs=2),
    "most": lambda bits: bits.sum(axis=1) * 2 > bits.shape[1],
}


NAMES = ["a", "b", "s[0]", "s[1]", "s[10]", "v0"]


class Interpreter:
    """Runs a tree on a machine."""

    def __init__(self, tree, functions=FUNCTIONS):
        self.tree, self.functions = tree, functions

    def __call__(self, machine):
        self.c, self.names, self.record, self.at = machine, {}, [], []
        self.sums = Counter()
        self.lines(self.tree.lines)

    def value(self, bit):
        match bit:
            case c.Bit():
                return bool(bit.value)
            case c.Variable():
                return self.names[bit.name]
            case c.Record():
                return self.record[-bit.back]
            case c.Not():
                return self.value(bit.of) ^ True
        total = self.value(bit.parts[0])
        for part in bit.parts[1:]:
            other = self.value(part)
            if bit.sign == "^":
                total = total ^ other
            else:
                total = total & other if bit.sign == "&" else total | other
        return total

    def lines(self, lines):
        for line in lines:
            match line:
                case c.Operation():
                    self.operation(line)
                case c.Repeat():
                    for _ in range(line.times):
                        self.lines(line.body)
                case c.If():
                    for condition, body in [*line.branches, (c.Bit(1), line.otherwise or ())]:
                        if self.value(condition):
                            self.lines(body)
                            break
                case c.While():
                    turns = 0
                    while self.value(line.condition):
                        turns += 1
                        if turns > line.most:
                            raise Stop(line.then.lower(), True)
                        self.lines(line.body)
                case c.Let():
                    self.names[line.name] = self.value(line.value)
                case c.Stop():
                    if self.value(line.condition):
                        raise Stop(line.how.lower())
                case c.Count():
                    self.c.count(line.name)
                case c.Syndrome():
                    self.c.syndrome(*map(self.value, line.checks))
                case c.Call():
                    function = self.functions[line.function]
                    found = self.c.compute(function, *map(self.value, line.bits))
                    found = found if isinstance(found, tuple) else (found,)
                    self.names.update(zip(line.results, found, strict=True))
                case c.Decode():
                    now = self.sums[line.observable]
                    self.names[line.results[0]] = self.c.decode(now, decoder=line.decoder) ^ now

    def operation(self, line):
        values = [None if isinstance(t, (c.Qubit, c.Star)) else self.value(t) for t in line.targets]
        if line.name == "SHIFT_COORDS":
            longer = max(len(self.at), len(line.arguments))
            both = [[*x, *[0] * (longer - len(x))] for x in (self.at, line.arguments)]
            self.at = [a + b for a, b in zip(*both)]
        elif line.name == "DETECTOR":
            at = [a + b for a, b in zip(line.arguments, [*self.at, *[0] * len(line.arguments)])]
            self.c.detector(*values, coordinates=at, tag=line.tag)
        elif line.name == "OBSERVABLE_INCLUDE":
            self.c.observable(int(line.arguments[0]), *values)
            for v in values:
                self.sums[line.arguments[0]] = self.sums[line.arguments[0]] ^ v
        elif any(v is not None for v in values):
            for i in range(0, len(values), 2):
                pair, bits = line.targets[i : i + 2], values[i : i + 2]
                if bits == [None, None]:
                    self.c(str(replace(line, targets=pair)))
                elif None in bits:
                    k = bits.index(None)
                    getattr(self.c, PAULIS[line.name])(pair[k].number, when=bits[1 - k])
        else:
            found = self.c(str(replace(line, results=())))
            found = found if isinstance(found, tuple) else (found,)
            self.record += found
            self.names.update(zip(line.results, found))


def written(seed, decoder=True, depth=2):
    """The text of a random program. `decoder`: with lines that are for a decoder."""
    lines, _, _, _ = Maker(random.Random(seed), decoder).block(frozenset(), 0, depth, 8)
    return "\n".join(lines)


class Maker:
    def __init__(self, rng, decoder):
        self.rng, self.decoder = rng, decoder

    def bit(self, names, back, depth=2):
        r = self.rng
        kind = r.choice(["rec", "rec", "name", "name", "0", "!"] + ["^", "&", "|"] * (depth > 0))
        if kind == "rec" and back:
            return f"rec[-{r.randint(1, min(back, 5))}]"
        if kind == "name" and names:
            return r.choice(sorted(names))
        if kind == "!":
            return f"!{self.bit(names, back, 0)}"
        if kind in "^&|":
            parts = [self.bit(names, back, depth - 1) for _ in range(r.randint(2, 3))]
            return f"({f' {kind} '.join(parts)})"
        return r.choice("01")

    def results(self, names, back, most=3):
        """Targets that are results."""
        have = [*sorted(names), *(f"rec[-{k}]" for k in range(1, min(back, 6) + 1))]
        return " ".join(self.rng.choices(have, k=self.rng.randint(1, most))) if have else ""

    def block(self, names, back, depth, most=4):
        """Lines, the names after them, how far rec can look back then, and their results."""
        lines, total = [], 0
        for _ in range(self.rng.randint(1, most)):
            new, names, back, number = self.line(names, back, depth)
            lines += new
            total = None if None in (total, number) else total + number
        return lines, names, back, total

    def line(self, names, back, depth):
        r = self.rng
        a, b = r.sample(range(QUBITS), 2)
        kinds = ["gates", "measure", "measure", "measure", "feedback", "feedback", "let", "call"]
        kinds += ["count", "stop", "observable", "TICK"]
        kinds += ["detector", "detector", "syndrome", "shift", "decode"] * self.decoder
        kinds += ["if", "if", "while", "repeat", "repeat"] * (depth > 0)
        kind = r.choice(kinds)
        some = self.results(names, back)
        out, number = [], 0
        match kind:
            case "gates":
                out = text(r, 0).split("\n")
            case "measure":
                name = r.choice(["M", "MR", "MX", "MRY", "MXX", "MPP"])
                targets = {"MXX": f"{a} !{b}", "MPP": f"X{a}*Z{b} !Y{b}"}
                targets = targets.get(name, r.choice([f"{a}", f"{a} {b}", f"!{b} {a}"]))
                number = len(targets.split()) - (name == "MXX")
                given = r.sample(NAMES[:-1], number) if r.random() < 0.5 else []
                out = [f"{', '.join(given)}{' = ' * bool(given)}{name}(0.1) {targets}"]
                names |= {*given}
            case "feedback" if some:
                one = some.split()[0]
                out = [
                    r.choice(
                        [
                            f"{r.choice(['CX', 'CY', 'CZ'])} {one} {a}",
                            f"{r.choice(['XCZ', 'YCZ', 'CZ'])} {a} {one}",
                            f"CX {one} {a} {b} {a} {some.split()[-1]} {b}",
                        ]
                    )
                ]
            case "let":
                name = r.choice(NAMES)
                out = [f"LET {name} = {self.bit(names, back)}"]
                names |= {name}
            case "call":
                two = r.sample(NAMES, 2)
                bits = [self.bit(names, back, 1) for _ in range(3)]
                if r.random() < 0.6:
                    function = r.choice([f"table {bits[0]} {bits[1]}", f"fix {' '.join(bits)}"])
                    out = [f"{', '.join(two)} = CALL {function}"]
                    names |= {*two}
                else:
                    out = [f"{two[0]} = CALL most {' '.join(bits)}"]
                    names |= {two[0]}
            case "count":
                out = [f"COUNT {r.choice('ab')}"]
            case "stop":
                bits = [self.bit(names, back, 0) for _ in range(3)]
                out = [f"{r.choice(['FAIL', 'DISCARD'])} IF {' & '.join(bits)}"]
            case "observable":
                out = [f"OBSERVABLE_INCLUDE({r.randint(0, 1)}) {some}"]
            case "detector":
                at = r.choice(["", "(1)", "(1, 2.5)", "(0, 0, 3)"])
                out = [f"DETECTOR{r.choice(['', '[tag]'])}{at} {some}"]
            case "syndrome" if some:
                out = [f"SYNDROME {some}"]
            case "shift":
                out = [f"SHIFT_COORDS{r.choice(['(1)', '(0, 0.5)', '(0, 0, 1)'])}"]
            case "decode":
                name = r.choice(NAMES)
                out = [f"{name} = DECODE matching {r.randint(0, 1)}"]
                names |= {name}
            case "if":
                return self.decision(names, back, depth)
            case "while":
                condition = self.bit(names, 0)
                body, *_ = self.block(names, 0, depth - 1)
                then = r.choice(["", " THEN FAIL", " THEN DISCARD"])
                out = [f"WHILE {condition} MAX {r.randint(1, 2)}{then} {{", *body, "}"]
                return out, names, 0, None
            case "repeat":
                times = r.randint(1, 3)
                body, names, after, number = self.block(names, back, depth - 1)
                if number is None and times > 1:  # the second turn sees less than the first one
                    body, names, after, number = self.block(names, 0, depth - 1)
                after = after if number is None else back + number * times
                number = None if number is None else number * times
                return [f"REPEAT {times} {{", *body, "}"], names, after, number
            case _:
                out = ["TICK"]
        return out, names, back + number, number

    def decision(self, names, back, depth):
        ways = [self.block(names, back, depth - 1) for _ in range(self.rng.randint(2, 3))]
        if self.rng.random() < 0.7 and None not in (numbers := [way[3] for way in ways]):
            for i, (lines, known, there, number) in enumerate(ways):  # as many results on all ways
                more = max(numbers) - number
                ways[i] = [*lines, *["M(0.1) 0"] * more], known, there + more, number + more
        out = [f"IF {self.bit(names, back)} {{", *ways[0][0]]
        for body, *_ in ways[1:-1]:
            out += [f"}} ELIF {self.bit(names, back)} {{", *body]
        if self.rng.random() < 0.7:
            out += ["} ELSE {", *ways[-1][0]]
        else:
            ways[-1] = [], names, back, 0
        numbers = {way[3] for way in ways}
        names = frozenset.intersection(*(way[1] for way in ways))
        if len(numbers) > 1 or None in numbers:
            return [*out, "}"], names, 0, None
        return [*out, "}"], names, back + max(numbers), max(numbers)
