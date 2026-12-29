"""The rate of a triangular color code under bit flips for the matching decoder of arXiv:2404.07482, as one file for Lean with all layers.

    code       Color(d) ⊨ ⟦n, 1, d⟧ with its X̄ and Z̄
    program    Checks measures all checks, and Changes measures them again and gives the decoder what has changed
    noise      Flip(p): X with the probability p on each data qubit at the start of a round
    decoder    ColorMatching (color_matching.decoder), a program in DecoderIR, and every other decoder with the same promise
    rate       both ends of ℙ[ Z̄(q) ≠ (−1)^c ] at one value of p, from the sum over all d
    link       the errors, their probabilities and the weights of the decoder are those of the programs with this noise

The promise leaves open which one of several lightest sets the decoder takes. So an answer is a list of possible values, and the two ends count
the d for which all of them, or some of them, differ from Z̄(q).

Python finds the numbers in this file: what each error flips, the weights, the lightest sets for each d, and the sum. Lean checks all of them.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from ... import decoder_lean, decoders
from ...decoder_language import WrittenProgram
from ...decoder_names import Graph, weight_of
from ...language.expressions import Binary
from ...logicalq import Code, noise, program
from ...logicalq.library import Color
from .. import derived
from ..ends import polynomial
from ..theorems import Theorem, theorem
from .near import _number

SCALE, MOST, LONG = 64, 64, 1 << 23
"""An error with the probability P weighs round(SCALE·ln((1 − P)/P)); a matching has at most MOST nodes, and a path is shorter than LONG."""
PART = 128
"""Lean checks the lightest sets for so many syndromes in one theorem."""
CLOSE = 1e-7
"""The ends are this much wider than the sum of the floating-point numbers, relative to it."""

CHECKS = """
def Checks (q : Color(«d»)) : (q : Color(«d»), s : 𝔹^«m»)
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..«m − 1»} ≔
  for i ∈ {0..«m − 1»} { s[i] ← M(S[i](q)) } ;
  return q, s
"""
CHANGES = """
def Changes (q : Color(«d»), s : 𝔹^«m») : (q : Color(«d»), d : 𝔹^«m»)
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q),
    (−1)^s[«z»] ↦ (−1)^d[«place»] | «all»,
    (−1)^s[«z»]·S[«z»](q) ↦ (−1)^d[«h» + «place»] | «all» ≔
  for i ∈ {0..«m − 1»} { r[i] ← M(S[i](q)) } ;
  for «all» { d[«place»] ← s[«z»] } ;
  for «all» { d[«h» + «place»] ← s[«z»] ⊕ r[«z»] } ;
  return q, d
"""
FLIP = "noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔ at round ↦ {X : p} ; joint ↦ nothing"
THEOREM = """
theorem «name» (p : ℝ)
  ⊨ «p» ≤ p ≤ «p», { q : Color(«d»), Z̄(q) = 1 } ↦ { «low» ≤ ℙ[ Z̄(q) ≠ (−1)^c ] ≤ «high» }
  ≔ (q, s ← Checks(q)) ∥ Flip(p) ;
    (q, d ← Changes(q, s)) ∥ Flip(p) ;
    c ← ColorMatching(d)
"""

At = tuple[int, ...]
Kind = tuple[tuple[tuple[int, int], ...], ...]
"""For each color what the lightest second sets weigh and flip."""


def either(p: float, q: float) -> float:
    """One of two independent events happens, and the other one does not."""
    return p + q - 2 * p * q


def bits(v: int) -> At:
    """The places of the bits that are set."""
    return tuple(i for i in range(v.bit_length()) if v >> i & 1)


def lightest(near: list[list[tuple[int, int, int]]], t: int, step: int) -> list[tuple[int, int]]:
    """The weight and the flips of all lightest sets of edges with the nodes `t`. `near` has the edges of each node."""

    def sets(t: int, room: int, left: int) -> list[tuple[int, int]]:
        if t == 0:
            return [(0, 0)]
        if left == 0:
            return []
        return [
            (w + weight, o ^ flips)
            for weight, at, flips in near[t.bit_length() - 1]
            if weight <= room
            for w, o in sets(t ^ at, room - weight, left - 1)
        ]

    room = 0
    while not (found := sets(t, room, MOST)):
        room += step
        if room >= LONG:
            raise ValueError("no set of edges has these nodes")
    low = min(w for w, _ in found)
    return [x for x in found if x[0] == low]


def possible(one: Kind, two: Kind) -> set[int]:
    """The answers that the promise allows if the syndromes of the two layers are of these kinds."""
    sums = [
        {(w + v, c ^ o) for w, c in a for v, o in b} for a, b in zip(one, two)
    ]  # for each color
    return {c for l in sums for w, c in l if all(any(w <= v for v, _ in k) for k in sums)}


@dataclass(frozen=True)
class Colored:
    """The rate of two rounds on `Color(d)`, for one value of p.

    Attributes:
        name: The name of the theorem.
        d: The distance.
        p: The probability of a flip of each data qubit, in each of the two rounds.
    """

    name: str
    d: int
    p: Fraction

    # ---- the programs, the noise and the assertion ----

    @property
    def m(self) -> int:
        """How many checks the code has. Half of them are products of Z, and each color has a third of these."""
        return 3 * (self.d**2 - 1) // 4

    def fill(self, text: str, **more: object) -> str:
        """The text with the numbers of this code in place of «…»."""
        h, faces = self.m // 2, self.m // 6
        values: dict[str, object] = {
            "d": self.d,
            "m": self.m,
            "m − 1": self.m - 1,
            "h": h,
            "p": self.p,
            "name": self.name,
            **more,
        }
        # the face number j of the color a: its check is S[z], and its bit in d has the color a, too
        if faces == 1:
            values |= {"all": "a ∈ {0..2}", "z": f"{h} + a", "place": "a"}
        else:
            values |= {"all": f"j ∈ {{0..{faces - 1}}}, a ∈ {{0..2}}"}
            values |= {"z": f"{h} + {faces}·a + j", "place": "3·j + a"}
        return re.sub("«(.+?)»", lambda found: str(values[found[1]]), text)

    @cached_property
    def code(self) -> Any:
        """The code of the program."""
        return Color(self.d)

    @cached_property
    def names(self) -> dict[str, Any]:
        """What the names in the theorem mean. The decoder is only a name here: its program and its proof are in `decoder`."""
        return {
            "Checks": program(self.fill(CHECKS)),
            "Changes": program(self.fill(CHANGES)),
            "Flip": noise(FLIP),
            "ColorMatching": decoders.fewest(2),
        }

    def stated(self, low: Fraction, high: Fraction) -> Theorem:
        """The assertion with these two ends."""
        return theorem(self.fill(THEOREM, low=_decimal(low), high=_decimal(high)), **self.names)

    # ---- the errors ----

    @cached_property
    def outcomes(self) -> list[int]:
        """What a flip at each place changes: the bits of d, and then the sign of Z̄(q)."""
        e = self.stated(Fraction(0), Fraction(1)).experiment
        if len(e.asked) != self.m or any(len(row) != 1 for row in e.errors.flips):
            raise ValueError("each place has one error, and the decoder gets a bit for each check")
        return [v for (v,) in e.errors.flips]

    @cached_property
    def chances(self) -> dict[int, float]:
        """How likely it is that an odd number of the flips with the same effect happen."""
        out: dict[int, float] = {}
        for v in self.outcomes:
            out[v] = either(out.get(v, 0.0), float(self.p))
        return out

    def without(self, v: int, color: int) -> int:
        """The bits of d in `v` that have another color."""
        return sum(1 << i for i in bits(v) if i < self.m and i % 3 != color)

    @cached_property
    def errors(self) -> dict[int, int]:
        """The weight of each error."""
        return {v: weight_of(q, SCALE) for v, q in self.chances.items()}

    @cached_property
    def pairs(self) -> list[dict[int, int]]:
        """For each color what is left of the errors without it, with its weight."""
        out = []
        for color in range(3):
            left: dict[int, float] = {}
            for v, q in self.chances.items():
                if x := self.without(v, color):
                    left[x] = either(left.get(x, 0.0), q)
            out.append({x: weight_of(q, SCALE) for x, q in left.items()})
        return out

    @cached_property
    def graph(self) -> Graph:
        """The graph of the program. For each color `a` first the pairs, between the nodes 8·i + a, each with a node of its own, and then the errors,
        between the nodes 8·i + 4 + a and the node of the pair that is left of them.
        """
        edges: list[tuple[At, int, int]] = []
        for color, left in enumerate(self.pairs):
            node = {x: 8 * (self.m + k) + 4 + color for k, x in enumerate(left)}
            edges += [(tuple(8 * i + color for i in bits(x)), node[x], w) for x, w in left.items()]
            for v, w in self.errors.items():
                own = (8 * i + 4 + color for i in bits(v) if i < self.m and i % 3 == color)
                x = self.without(v, color)
                edges.append(((*own, *([node[x]] if x else [])), v >> self.m, w))
        if any(not 0 < len(at) <= 2 for at, _, _ in edges):
            raise ValueError("an edge has one or two nodes")
        return Graph(8 * (self.m + max(map(len, self.pairs))), 32, edges)

    # ---- all d ----

    @cached_property
    def flat(self) -> list[tuple[int, int, int]]:
        """The weight, the nodes as bits, and the flips of each edge."""
        return [(w, sum(1 << v for v in at), o) for at, o, w in self.graph.edges]

    @cached_property
    def copies(self) -> list[int]:
        """The three nodes of each detector."""
        return [
            sum(1 << 8 * i + a + (4 if a == i % 3 else 0) for a in range(3)) for i in range(self.m)
        ]

    def mask(self, k: int) -> int:
        """The bits of the nodes k, k + 8, k + 16 and so on."""
        return sum(1 << v for v in range(k, self.graph.detectors, 8))

    @cached_property
    def finders(self) -> tuple[list[list[tuple[int, int, int]]], list[list[tuple[int, int, int]]]]:
        """The edges of each node. In the first step an edge flips the node with the number `o`."""
        n = self.graph.detectors
        second = [[(w, t, o) for w, t, o in self.flat if t >> v & 1] for v in range(n)]
        return [[(w, t, 1 << o if o < n else 0) for w, t, o in l] for l in second], second

    @cached_property
    def least(self) -> int:
        """The smallest weight."""
        return min(w for w, _, _ in self.flat)

    def layer(self, sel: list[int]) -> SimpleNamespace:
        """For each syndrome of these detectors its kind, the weights of the lightest sets, and how likely it is with each sign of Z̄(q)."""
        size, place = 2 << len(sel), {i: 2 << j for j, i in enumerate(sel)}
        chance, every = np.zeros(size), np.arange(size)
        chance[0] = 1
        for v, q in self.chances.items():
            at = [i for i in bits(v) if i < self.m]
            if not at:
                raise ValueError("the decoder does not see this error")
            if set(at) <= set(sel):
                moved = every ^ sum(place[i] for i in at) ^ (v >> self.m)
                chance = (1 - q) * chance + q * chance[moved]
        first, second = self.finders
        kinds: list[Kind] = []
        hints = []
        for v in range(size // 2):
            s = 0
            for j in bits(v):
                s ^= self.copies[sel[j]]
            kind, hint = [], []
            for a in range(3):
                one = lightest(first, s & self.mask(a), self.least // 2)
                two = [lightest(second, s & self.mask(4 + a) ^ x, self.least // 2) for _, x in one]
                kind.append(tuple(sorted({x for l in two for x in l})))
                hint.append((one[0][0], sorted({l[0][0] for l in two})))
            kinds.append(tuple(kind))
            hints.append(hint)
        order = [k for k, _ in Counter(kinds).most_common()]
        number = {k: i for i, k in enumerate(order)}
        which = [number[k] for k in kinds]
        per = np.zeros((len(order), 2))
        np.add.at(per, which, chance.reshape(-1, 2))
        return SimpleNamespace(sel=sel, kinds=order, which=which, hints=hints, per=per)

    @cached_property
    def layers(self) -> tuple[SimpleNamespace, SimpleNamespace]:
        """The detectors of the first and of the second round. No error is seen by both."""
        h = self.m // 2
        return self.layer([*range(h)]), self.layer([*range(h, 2 * h)])

    @cached_property
    def ends(self) -> tuple[float, float]:
        """How likely it is that all possible answers differ from Z̄(q), and that some do."""
        low = high = 0.0
        one, two = self.layers
        for x, a in enumerate(one.kinds):
            for y, b in enumerate(two.kinds):
                answers = possible(a, b)
                for l in range(4):
                    q = one.per[x, l & 1] * two.per[y, l >> 1]
                    differ = [c != (l & 1) ^ (l >> 1) for c in answers]
                    low += q * all(differ)
                    high += q * any(differ)
        return float(low), float(high)

    @cached_property
    def unit(self) -> int:
        """The two ends are whole numbers divided by this."""
        return 10 ** (6 - math.floor(math.log10(self.ends[0])))

    @property
    def decoders(self) -> str:
        """The decoders that it is about."""
        return "ColorMatching, and every other one that answers by smallest sets on each lattice, however it breaks ties"

    @cached_property
    def low(self) -> Fraction:
        """The lower end."""
        return Fraction(math.floor(self.ends[0] * (1 - CLOSE) * self.unit), self.unit)

    @cached_property
    def high(self) -> Fraction:
        """The upper end."""
        return Fraction(math.ceil(self.ends[1] * (1 + CLOSE) * self.unit), self.unit)

    # ---- the text ----

    def _said(self, says: list[str]) -> list[str]:
        """The assertion without the decoder."""
        return [f"p = {self.p}" if x.startswith(f"{self.p} ≤ p") else x for x in says[:-1]]

    @cached_property
    def spec(self) -> str:
        """The assertion as people read it. Lean compares this text with the one that it writes itself."""
        says = self._said(derived.says(self._made))
        return "\n".join([*says, *self.fill(PROMISE).strip("\n").split("\n")])

    @cached_property
    def _made(self) -> _Stated:
        return _Stated(
            self.stated(self.low, self.high).experiment,
            cast(
                WrittenProgram,  # all that is read of it
                SimpleNamespace(
                    name="ColorMatching",
                    proof=SimpleNamespace(lean=SimpleNamespace(text=self.decoder)),
                    graph=self.graph,
                ),
            ),
        )

    @cached_property
    def lean(self) -> str:
        """The programs with their triples, the decoder with its derivation, the noise, and the rate."""
        made = self._made
        text = derived.lean(made)
        text = text[: text.index("/-- The circuit is the program, the errors flip what")]
        options = "set_option autoImplicit false\n"
        text = text.replace("import LogicalQ.Steps\n", "")
        text = text.replace(options, "import LogicalQ.ColorLines\n" + options, 1)
        return text + self.link()

    def whole(self, code: Code) -> str:
        """The proof of the code, `lean`, and the theorem about all layers."""
        layer, rate = str(code.proof.lean), self.lean
        imports = {x for t in (layer, rate) for x in re.findall(r"^import .+$", t, re.MULTILINE)}
        layer, rate = (re.sub(r"^import .+\n", "", t, flags=re.MULTILINE) for t in (layer, rate))
        for word in ("namespace", "end"):
            layer = layer.replace(f"{word} LogicalQ.Checked", f"{word} LogicalQ.Paper")
        return "\n".join(sorted(imports)) + "\n" + layer + rate + self.fill(WHOLE)

    @cached_property
    def decoder(self) -> str:
        """The program, its derivation, and the lightest sets for each syndrome of the two layers."""
        text = Path(__file__).with_name("color_matching.decoder").read_text(encoding="utf-8")
        written: Any = decoders.decoder(text).compile(unproved=True)
        made: Any = WrittenProgram(written, cast(Any, self.graph))
        one, two = self.layers
        top = max(x for l in (one, two) for hint in l.hints for b, more in hint for x in (b, *more))
        n = -(-top // self.least)
        if 4 * top > MOST * self.least or 2 * top >= LONG:
            raise ValueError("a syndrome can have more fired nodes than one matching takes")
        first, second = self.finders
        own = self.fill(
            DECODER,
            turns=made.written.turns(self.graph),
            copies=self.copies,
            first=_tree(first),
            second=_tree(second),
            f=_masks(self.mask, (0, 1, 2)),
            g=_masks(self.mask, (4, 5, 6)),
            layer1=self.kinds(1, one, n, top),
            layer2=self.kinds(2, two, n, top),
            n=n,
            least=self.least,
            top=top,
            M1=self.reached(one.sel),
            M2=self.reached(two.sel),
        )
        program = decoder_lean._whole(*decoder_lean._one_circuit(made))
        return "import DecoderProof.ColorDerived\nimport LerProof.ColorRate\n" + program + own

    def reached(self, sel: list[int]) -> int:
        """All nodes that edges connect with these detectors."""
        n, pairs = self.graph.detectors, sum(self.mask(a) for a in range(3))
        nodes = [t | (1 << o if o < n and t & pairs else 0) for _, t, o in self.flat]
        found, more = 0, sum(self.copies[i] for i in sel)
        while more != found:
            found = more
            for t in nodes:
                more |= t if t & more else 0
        return found

    def kinds(self, k: int, l: SimpleNamespace, n: int, top: int) -> str:
        """The kinds of the syndromes of layer `k`, and what the kernel checks for each of them, in parts."""
        kinds = ",\n  ".join(f"({', '.join(_list(kind, _pair))})" for kind in l.kinds)
        text = f"\n/-- What the lightest second sets weigh and flip, for each kind of syndromes of layer {k} -/\n"
        text += f"def kinds{k} : List Named.Color.Kind := [{kinds}]\n"
        text += f"def layer{k} : List Nat := {l.sel}\n"

        def said(which: str, hints: str, start: int) -> str:
            rule = f"LerProof.Color.every first second {self.least} {n} {top} f g"
            return f"{rule} layer{k} copies {self.reached(l.sel)} kinds{k} {which} {hints} {start} = true"

        starts = range(0, len(l.which), PART)
        for j, v in enumerate(starts):
            hints = ", ".join(
                f"({', '.join(f'({b}, {more})' for b, more in hint)})"
                for hint in l.hints[v : v + PART]
            )
            text += f"def which{k}_{j} : List Nat := {l.which[v : v + PART]}\n"
            text += f"def hints{k}_{j} : List Named.Color.Hint := [{hints}]\n"
            text += f"theorem every{k}_{j} : {said(f'which{k}_{j}', f'hints{k}_{j}', v)} := by decide +kernel\n"
        last = len(starts) - 1
        for name, of, what in (
            ("which", "Nat", "The kind of each syndrome"),
            ("hints", "Named.Color.Hint", "What the lightest sets weigh"),
        ):
            joined = " ++ (".join(f"{name}{k}_{j}" for j in range(last + 1)) + ")" * last
            text += f"/-- {what} -/\ndef {name}{k} : List {of} := {joined}\n"
        proof = f"every{k}_{last}"
        for j in reversed(range(last)):
            proof = f"LerProof.Color.every_append (by decide +kernel) every{k}_{j} ({proof})"
        return text + f"theorem every{k} : {said(f'which{k}', f'hints{k}', 0)} := {proof}\n"

    @cached_property
    def _words(self) -> tuple[str, list[str]]:
        """What Lean prints for the program with the errors T, and what the names in the derivation mean."""
        made = self._made
        tree = made.of.tree
        ends = ", ".join([f"{tree.decoder.arguments[0]} = ∂T", *made._equations()])
        errors = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips"]
        answers = "answers(s) ≔ the values c = L(V[a]) for d = s: one for each choice among equally small sets"
        return (
            f"{{ {tree.input} }} {derived.calls(made.of)} with errors T {{ {ends} }}",
            [f"E ≔ {made.event}", *errors, *derived._changes(made), answers],
        )

    @property
    def _lines(self) -> str:
        """The derivation: what each line says, and its proof."""
        low, high = _number(self.low), _number(self.high)
        ends = [f"≥ {_decimal(self.low)}", f"≤ {_decimal(self.high)}"]
        table = "(S := S) even allowed (by decide +kernel) rated (by decide +kernel) (by norm_num [Rate.at])"
        last = "(S := S) (f := found) (by decide +kernel) rfl proper small le_rfl (line2 V)"
        some = [
            (".flow", self._words[0], "H_flow_known (V := V) known shared"),
            (".takes", "∀ s: { s = d } D { c ∈ answers(s) }", "H_class_smallest"),
            (
                ".own",
                "∀ s: { s = d } ColorMatching { c ∈ answers(s) }",
                "H_decoder_smallest even keeps",
            ),
            (
                f".every {low}",
                f"ℙ[ c ≠ L(T) for every c ∈ answers(∂T) ] {ends[0]}",
                f"H_sum_answers_every {table}",
            ),
            (
                f".some {high}",
                f"ℙ[ c ≠ L(T) for a value c ∈ answers(∂T) ] {ends[1]}",
                f"H_sum_answers_some {table}",
            ),
            (f".bound .ge {low}", f"ℙ[E] {ends[0]}", f"H_weaken_answers_every {last} (line4 V)"),
            (f".bound .le {high}", f"ℙ[E] {ends[1]}", f"H_weaken_answers_some {last} (line5 V)"),
        ]
        facts = [f"def fact{i} : ColorFact := {x}" for i, (x, _, _) in enumerate(some, 1)]
        printed = ", ".join(f"fact{i}.text assertion found" for i in range(1, len(some) + 1))
        said = ",\n  ".join(derived.quoted(x) for _, x, _ in some)
        small = (
            "theorem small : ∀ s < 2 ^ found.asked.bits.length, ∀ c, S.Answer found s c → c < 2 := "
            "fun _ hs _ h => (Drawn.Answer.listed (S := S) (f := found) even allowed hs h).1"
        )
        proofs = [
            f"theorem line{i} (V : Values) : fact{i}.Holds assertion found S V :=\n  {x}\n"
            for i, (_, _, x) in enumerate(some, 1)
        ]
        return "\n".join([*facts, f"#guard [{printed}] = [\n  {said}]", "", small, "", *proofs])

    def link(self) -> str:
        """From the programs and the decoder to the assertion."""
        num, den = self.p.numerator, self.p.denominator
        number = {v: 1 << k for k, v in enumerate(self.errors)}
        small = CLOSE * self.ends[0] / 10
        r = math.ceil(math.log2(4 * len(self.outcomes) / small))
        s = math.ceil(math.log2(len(self.errors) * (2 << self.m) / small))
        parts, begin, size = [], 0, len(self.errors)
        for a, left in enumerate(self.pairs):
            i, j, total = begin, begin + len(left), len(self.graph.edges)
            cuts = [(0, i), (i, j), (j, total), (0, j), (j, j + size), (j + size, total)]
            where = " ".join(f"(cut {x} {y - x})" for x, y in cuts)
            parts.append(self.fill(DRAWING, a=a, cuts=where))
            begin = j + size
        (one,), (part,) = {*self.errors.values()}, {w for left in self.pairs for w in left.values()}
        pairs = [
            _parted(left, [_place(left, self.without(v, a)) for v in self.outcomes], self.m)
            for a, left in enumerate(self.pairs)
        ]
        return self.fill(
            RATE,
            scale=SCALE,
            errors=_parted(self.errors, [number[v] for v in self.outcomes], self.m),
            pairs0=pairs[0],
            pairs1=pairs[1],
            pairs2=pairs[2],
            said=",\n  ".join(map(derived.quoted, self.spec.split("\n"))),
            about=",\n  ".join(map(derived.quoted, self._words[1])),
            lines=self._lines,
            one=one,
            part=part,
            shares=", ".join(f"[({v}, {num})]" for v in self.outcomes),
            num=num,
            den=den,
            drawings="\n".join(parts),
            sizes=", ".join(map(str, (self.m + 1, max(43, s + r + 2), s, r, 1, 1 << r))),
            low=int(self.low * self.unit),
            high=int(self.high * self.unit),
            unit=self.unit,
        )


class _Stated(derived.Derivation):
    """Only the assertion, and what the errors are."""

    def _range(self) -> Fraction:
        """The one value of p."""
        (part,) = self.of.tree.range
        assert isinstance(part, Binary)
        (p,) = polynomial(part.parts[-1], self.of.parameter)
        return p

    def _search(self) -> None:
        self.low = self.high = 0


def _decimal(x: Fraction) -> str:
    """0.1671419"""
    digits = 0
    while (x * 10**digits).denominator > 1:
        digits += 1
    return f"{int(x * 10**digits) / 10**digits:.{digits}f}"


def _pair(x: tuple[int, int]) -> str:
    return f"({x[0]}, {x[1]})"


def _list(l: Iterable[Iterable[Any]], text: Callable[[Any], str]) -> list[str]:
    return [f"[{', '.join(map(text, x))}]" for x in l]


def _tree(near: list[list[tuple[int, int, int]]]) -> str:
    """The edges of each node, as a tree of the nodes."""

    def of(nodes: list[int]) -> str:
        if len(nodes) == 1:
            edges = ", ".join(f"({w}, {t}, {o})" for w, t, o in near[nodes[0]])
            return f"(.leaf {nodes[0]} [{edges}])"
        k = len(nodes) // 2
        return f"(.fork {1 << nodes[k]}\n  {of(nodes[:k])}\n  {of(nodes[k:])})"

    return of([v for v, l in enumerate(near) if l])


def _masks(mask: Callable[[int], int], which: At) -> str:
    return f"({', '.join(str(mask(k)) for k in which)})"


def _place(left: dict[int, int], x: int) -> int:
    """The bit of `x` in this list, or nothing."""
    return 1 << [*left].index(x) if x else 0


def _parted(weights: dict[int, int], split: list[int], m: int) -> str:
    """The edges with their weights, and which one each outcome is."""
    edges = (
        f"⟨{w}, {[i for i in bits(v) if i < m]}, {[0] if v >> m else []}⟩"
        for v, w in weights.items()
    )
    return f"([{', '.join(edges)}],\n      [{', '.join(f'[{x}]' for x in split)}])"


PROMISE = """
c ← D(d), for ColorMatching and every other decoder D with
  c = L(V[a]) for a color a with the least |V[a]| of the three colors
  V[a] ≔ a smallest set of errors with ∂V[a] = d and V[a] without a = E[a]
  E[a] ≔ a smallest set of parts e without a of errors e, with ∂E[a] = d without a
  V without a ≔ ⊕ {e without a | e ∈ V}: equal parts cancel in pairs, and empty ones do not count
  d without a, e without a ≔ the bits of d, or those that the error e flips, but not those of the color a; d[i] has the color i mod 3
"""
DECODER = """
theorem same_text : text = Named.Color.cmd := by decide +kernel

/-- Two of its arrays stand in the memory where the proof looks for them. -/
theorem planned : Named.Color.Planned plan source := by
  have compiled := source_named
  rw [same_text] at compiled
  exact ⟨compiled, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩

/-- How many turns the limits of its loops allow together -/
def turns : Named.Size := (Named.Color.cmd.turning).getD (.num 0)

theorem same_turns : Named.Color.cmd.turning = some turns := by decide +kernel
theorem program_pairs : board.Pairs := Named.Blossom.pairs (by decide +kernel)
theorem program_enough : turns.val board ≤ «turns» := by decide +kernel

/-- What is asked of the program and of its graph. -/
theorem colors : LerProof.Colors plan board «turns» source where
  good := inferInstance
  planned := planned
  pairs := program_pairs
  turning := ⟨turns, same_turns, program_enough⟩
  sound := source_sound _ _
  sized := by have h := program_sized; rwa [program_tables] at h

/-- **ColorMatching ⊨ { any s } ↦ { c = ⊥ ∨ c = L(V[a]) for a color a with weight(V[a]) ≤ weight(V[b]) for all b < 3 }**, for this circuit.
N are the nodes of the detectors in s. For each color b, E[b] is a lightest set of edges with ∂E[b] = {v ∈ N | v & 7 = b}, and V[b] is a lightest one with
∂V[b] = {v ∈ N | v & 7 = 4 + b} ⊕ {g.flips[e] | e ∈ E[b]}. -/
theorem program_chosen : (program : Tabled).promising.Every board.detectors fun s c => ∃ w, Named.Color.Chosen board (Named.Color.stands s board.detectors) 3 w c := by
  have sized := program_sized
  rw [program_tables] at sized ⊢
  exact Named.Color.chosen planned program_pairs (source_sound _ _) sized

/-- The same as the derivation line by line, about the program with names -/
theorem program_derived (s : Nat) : Named.Blossom.Holds board (Named.Color.Begins s) Named.Color.cmd.body (Named.Color.Answer board (Named.Color.stands s board.detectors)) :=
  Named.Color.derivation s (Named.Color.suits planned program_pairs colors.sized)

/-! ### All d: which answers are possible -/

/-- The nodes of each detector -/
def copies : List Nat := «copies»
def first : Named.Finder := «first»
def second : Named.Finder := «second»
def f : Nat × Nat × Nat := «f»
def g : Nat × Nat × Nat := «g»
«layer1»«layer2»
/-- What the kernel knows of the two layers -/
def layers : LerProof.Layers board copies layer1 layer2 where
  first := first
  second := second
  n := «n»
  m := «least»
  top := «top»
  f := f
  g := g
  M := «M1»
  M' := «M2»
  kinds := kinds1
  kinds' := kinds2
  which := which1
  which' := which2
  hints := hints1
  hints' := hints2
  once := by decide +kernel
  first_right := by decide +kernel
  second_right := by decide +kernel
  f_eq := by decide +kernel
  g_eq := by decide +kernel
  pos := by decide
  least := by decide +kernel
  room := by decide
  few := by decide
  light := by decide
  sides := ⟨by decide +kernel, by decide +kernel, by decide +kernel⟩
  low := by decide +kernel
  length := by decide +kernel
  length' := by decide +kernel
  bits := by decide +kernel
  every := every1
  every' := every2

theorem placed : LerProof.Placing board id copies (layer1 ++ layer2) :=
  LerProof.placing «m» (fun _ _ => rfl) (by decide +kernel) (fun _ low => Nat.lt_of_lt_of_le low (by decide +kernel)) (by decide +kernel)
theorem all_bits : LerProof.scope (layer1 ++ layer2) = 2 ^ «m» - 1 := by decide +kernel
theorem inside (d : Nat) (low : d < 2 ^ «m») : d &&& LerProof.scope (layer1 ++ layer2) = d := by
  rw [all_bits, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt low]

/-- **For each d of «m» bits the program has an answer**, and it is one that the promise allows. -/
theorem answers (d : Nat) (low : d < 2 ^ «m») : ∃ w c, (program : Tabled).decoder d = some c ∧ Named.Color.Chosen board (Named.Color.stands d board.detectors) 3 w c := by
  rw [program_tables]; exact LerProof.color_chosen colors layers placed (inside d low)

#print axioms program_chosen
#print axioms program_derived
#print axioms answers
"""

DRAWING = """theorem drawing«a» : Drawing (colored.rule «m») ColorMatching.board «a» «cuts» where
  first := ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
  second := ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel⟩
  first_weight := by decide +kernel
  first_dets := by decide +kernel
  first_flips := by decide +kernel
  second_weight := by decide +kernel
  second_flips := by decide +kernel
  second_dets := by decide +kernel
  marks := by decide +kernel
  once := by decide +kernel
  nonzero := by decide +kernel
  pairs_inside := by decide +kernel
  left := by decide +kernel
  low := by decide +kernel
  room := by decide +kernel
"""

RATE = """/-- What the promise of the decoder speaks of: each error once, with its weight, and what is left of the errors without one of the colors -/
def colored : Colored where
  scale := «scale»
  errors := «errors»
  pairs := fun
    | 0 => «pairs0»
    | 1 => «pairs1»
    | _ => «pairs2»

#guard assertion.textForSmallest = [
  «said»]

/-! ## The link: the errors and their probabilities are those of the programs with their noise -/

theorem same : found.same assertion = true := by decide +kernel
theorem known : found.known assertion = true := by decide +kernel
/-- For each place of an error: what it flips, the «m» bits of d and then the sign of Z̄(q), and its probability times «den» -/
def shares : Shares := [«shares»]
def names : Terms := [("p", 1, 1, 1)]
theorem shared : found.shared assertion names «num» «num» «num» «den» shares = true := by decide +kernel
def table : LerProof.Circuit := asCircuit «den» «m» 1 shares
theorem proper : table.Proper := LerProof.Circuit.proper_of_all (by decide +kernel)

/-- The weights are those of the noise, for the errors and for what is left of them. -/
theorem weights_of_errors : colored.partly colored.errors «den» «m» shares ((colored.weighs colored.errors).within shares) = true := by decide +kernel
/-- The table without the bits of the color a -/
def left (a : ℕ) : Shares := shares.through ((colored.rule «m»).without a)
theorem weights_of_pairs : ∀ a < 3, colored.partly (colored.pairs a) «den» «m» (left a) ((colored.weighs (colored.pairs a)).within (left a)) = true := by decide +kernel

/-! ## The graph of the program is drawn from these errors -/

section
open DecoderProof.IR.Named.Color (Drawing DrawnFrom)
/-- So many edges of the graph, from the number i on -/
def cut (i k : ℕ) : DecoderProof.Graph := (ColorMatching.board.graph.drop i).take k
«drawings»
theorem drawn : DrawnFrom (colored.rule «m») ColorMatching.board := fun
  | 0, _ => ⟨_, _, _, _, _, _, drawing0⟩
  | 1, _ => ⟨_, _, _, _, _, _, drawing1⟩
  | 2, _ => ⟨_, _, _, _, _, _, drawing2⟩
end

/-- **ColorMatching keeps the promise**, by its derivation. -/
theorem keeps : colored.About «m» ColorMatching.program.decoder := fun d low =>
  let ⟨_, c, answers, chosen⟩ := ColorMatching.answers d low
  ⟨c, answers, drawn.answer low chosen⟩
/-- What the promise allows is in the table of the kernel. -/
theorem allowed (d : ℕ) (low : d < 2 ^ «m») (c : ℕ) (h : (colored.rule «m»).Answer d c) :
    LerProof.Syndromes.allowed (ColorMatching.layer1 ++ ColorMatching.layer2) ColorMatching.layers.possible d (some c) :=
  let ⟨_, chosen⟩ := drawn.chosen low h
  ColorMatching.layers.each ColorMatching.program_pairs ColorMatching.placed (ColorMatching.inside d low) chosen

/-! ## The rate -/

/-- **The sum over all d of both rounds** -/
theorem summed : LerProof.Syndromes.ratedLayers LerProof.Color.code ⟨«sizes»⟩ table [] ColorMatching.layer1 ColorMatching.layer2
    ColorMatching.kinds1 ColorMatching.kinds2 ColorMatching.which1 ColorMatching.which2 «low» «high» «unit» = true := by decide +kernel
theorem rated : LerProof.Syndromes.Rated table (ColorMatching.layer1 ++ ColorMatching.layer2) ColorMatching.layers.possible («low» / «unit») («high» / «unit») :=
  LerProof.Syndromes.layers_sound ([], [], []) proper summed

theorem value (V : Values) (h : assertion.InRange V) : V.number "p" = «num» / «den» := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => le_antisymm b a

/-- **All errors are equally likely, and so are all their parts without a color.** So a set is a lightest one if and only if it has the fewest elements. -/
theorem even : colored.even «one» «part» = true := by decide +kernel

/-! ## The derivation -/

/-- What the kernel has to know about the errors. -/
def S : Drawn := { rule := colored, names := names, L := «num», m := «num», α := «num», β := «den», den := «den», shares := shares }
#guard Drawn.text assertion = [
  «about»]
«lines»
/-- **«name»**, from these lines, by Born's rule, for ColorMatching and every other decoder that answers by smallest sets -/
theorem «name» : assertion.HoldsForSmallest colored :=
  assertion.holds_color_lines found S (t := «num» / «den») same known shared Noise.Checked.fits weights_of_errors weights_of_pairs (by norm_num) (by norm_num [S]) (by norm_num [S])
    (fun V h => by simpa [S, names, Terms.Right] using value V h) (fun V _ => line3 V)
    (fun V _ => List.forall_mem_cons.2 ⟨line6 V, List.forall_mem_cons.2 ⟨line7 V, List.forall_mem_nil _⟩⟩)

#print axioms «name»
end LogicalQ.Stated
"""

WHOLE = """
namespace LogicalQ.Paper
/-- Both programs are about the code above. -/
theorem same_code : rows = Checked.Checks.code1 ∧ rows = Checked.Changes.code1 := ⟨rfl, rfl⟩
/-- **All layers**: the code meets its specification, both programs on this code have theirs, the noise has its own, the decoder keeps its promise for every d,
and the rate. -/
theorem layers : (listed.words _ = Checked.Checks.code1.words ∧ ∀ c ∈ spec, code.Has c) ∧ Checked.Checks.program.Meets Checked.Checks.spec ∧
    Checked.Changes.program.Meets Checked.Changes.spec ∧ Stated.assertion.noise.IsNoiseOf Stated.assertion.data Stated.assertion.resting (Noise.unroll Stated.assertion.circuit) ∧
    Stated.colored.Smallest «m» ColorMatching.program.decoder ∧ Stated.assertion.HoldsForSmallest Stated.colored :=
  ⟨⟨same_code.1 ▸ rows_right, meets⟩, Checked.Checks.meets, Checked.Changes.meets, Noise.Checked.fits, (Colored.smallest_iff Stated.even _ _).2 Stated.keeps, Stated.«name»⟩
#print axioms layers
end LogicalQ.Paper
"""
