"""The rules of Hoare logic: one family of names for programs and for decoders.

For a decoder, ``{ P } c { Q }`` says: from every state with P the program c ends, and then Q holds, or c has given up
(`abort`, `require`). For a program with qubits, A and B are operators, and ``{ A } c { B }`` says: in every course of
events, measuring B afterwards is the same as measuring A before. Shots that `abort` discards are not counted.

A rule derives its conclusion from its premises. The proofs in Lean use these rules, and the printed proofs name
them. ``print(hoare.TABLE["H-while"])`` shows one.

==============  ===================================================================================
both            H-skip, H-seq, H-if, H-weaken
programs only   H-init, H-meas, H-gate, H-pauli, H-abort, H-cases, H-never, H-rec,
                H-repeat
decoders only   H-assign, H-store, H-require, H-while, H-for, H-frame
==============  ===================================================================================

In the premises, ``Q[x := e]`` is Q with e for x. In a program with qubits, e is a sum of results, ``e = 1 → B`` says B only
for the courses with e = 1, and H-weaken is used for the checks of the input: they are 1, so A can be multiplied by them.
`derived` rules follow from the others: a printed proof shows them as one step, and Lean gets this step from the
others.
"""

from __future__ import annotations

from dataclasses import dataclass

from .shown import Shown

BOTH = ("LogicalQ", "DecoderIR")
QUBITS = ("LogicalQ",)


@dataclass(frozen=True)
class Rule(Shown):
    """A rule.

    Attributes:
        name: Such as ``H-seq``.
        premises: What has to be known.
        conclusion: What follows.
        says: The same in words.
        kinds: The languages that have this rule.
        derived: Whether it follows from the other rules.
    """

    name: str
    premises: tuple[str, ...]
    conclusion: str
    says: str
    kinds: tuple[str, ...] = ("DecoderIR",)
    derived: bool = False

    @property
    def text(self) -> str:
        """The premises over a line, and the conclusion under it."""
        over = "      ".join(self.premises)
        line = "─" * max(len(over), len(self.conclusion))
        more = " It follows from the other rules." if self.derived else ""
        return "\n".join(
            [*([over] * bool(over)), f"{line} {self.name}", self.conclusion, "", self.says + more]
        )


RULES = (
    Rule("H-skip", (), "{ P } skip { P }", "A program that does nothing changes nothing.", BOTH),
    Rule(
        "H-seq",
        ("{ P } c { R }", "{ R } d { Q }"),
        "{ P } c ; d { Q }",
        "What holds after the first part has to be what the second part needs.",
        BOTH,
    ),
    Rule(
        "H-if",
        ("{ P ∧ b } c { Q }", "{ P ∧ ¬ b } d { Q }"),
        "{ P } if b { c } else { d } { Q }",
        "Both branches have to lead to the same.",
        BOTH,
    ),
    Rule(
        "H-weaken",
        ("P → P'", "{ P' } c { Q' }", "Q' → Q"),
        "{ P } c { Q }",
        "One can know more before the program, and forget something after it.",
        BOTH,
    ),
    Rule(
        "H-init",
        (),
        "{ A } q ← |0⟩ { A }      { A } q ← |0⟩ { Z(q)·A }",
        "A does not contain the qubit q. Afterwards Z(q) is 1, so it can be added.",
        QUBITS,
        derived=True,
    ),
    Rule(
        "H-meas",
        ("P·A = A·P",),
        "{ A } m ← M(P) { A }      { A } m ← M(P) { (−1)^m·P·A }",
        "What commutes with P stays. Afterwards P is (−1)^m, so it can be added with this sign.",
        QUBITS,
    ),
    Rule(
        "H-gate",
        ("U·A = B·U",),
        "{ A } U { B }",
        "The gate U makes B from A.",
        QUBITS,
    ),
    Rule(
        "H-pauli",
        ("P·A = −A·P",),
        "{ (−1)^e·A } P^e { A }",
        "P is applied if the sum e is 1. This changes the sign of A. What commutes with P stays.",
        QUBITS,
    ),
    Rule(
        "H-abort",
        (),
        "{ A } abort { B }",
        "A discarded shot is not counted, so nothing has to be known for it.",
        QUBITS,
    ),
    Rule(
        "H-cases",
        ("{ A } c { e = 1 → B }", "{ A } c { e = 0 → B }"),
        "{ A } c { B }",
        "There is one proof for each value of the sum e.",
        QUBITS,
    ),
    Rule(
        "H-never",
        ("{ 1 } c { (−1)^e }",),
        "{ A } c { e = 1 → B }",
        "The sum e is always 0. So nothing has to be known for e = 1.",
        QUBITS,
    ),
    Rule(
        "H-rec",
        ("{ A } c(0) { B }", "{ A } c(n) { B } → { A } c(n + 1) { B }"),
        "{ A } c(n) { B }",
        "The program calls itself with the number before, and what is said of it can be used for this call.",
        QUBITS,
    ),
    Rule(
        "H-repeat",
        ("{ A } c { (−1)^e A }",),
        "{ A } repeat n { c } { (−1)^(e[0] ⊕ … ⊕ e[n − 1]) A }",
        "The same commands n times, each time with their own results: e[r] is the sum e of round r. It is true for every n.",
        QUBITS,
    ),
    Rule(
        "H-assign",
        (),
        "{ Q[x := e] } x ← e { Q }",
        "What is wanted of x has to hold for e. The places in e exist, or the program gives up.",
    ),
    Rule(
        "H-store",
        (),
        "{ i < n → Q[a := a with e at i] } a[i] ← e { Q }",
        "The array a has n entries. After this step it is as before, but for the entry i, which is e.",
    ),
    Rule(
        "H-require",
        (),
        "{ b → Q } require b { Q }",
        "After it, b is known: the program gives up if b is 0.",
    ),
    Rule(
        "H-while",
        ("{ I ∧ b ∧ v = n } c { I ∧ v < n }",),
        "{ I } while b { c } { I ∧ ¬ b }",
        "The invariant I holds before every turn. The number v gets smaller in every turn, so the loop ends.",
    ),
    Rule(
        "H-for",
        ("{ I ∧ i < n } c { I[i := i + 1] }",),
        "{ I[i := 0] } for i < n { c } { I[i := n] }",
        "In the invariant I, i is the number of turns that are done.",
        derived=True,
    ),
    Rule(
        "H-frame",
        ("{ P } c { Q }", "c writes nothing that R reads"),
        "{ P ∧ R } c { Q ∧ R }",
        "What a part of a program does not touch stays as it is.",
        derived=True,
    ),
)
TABLE = {r.name: r for r in RULES}
"""All rules by their names."""

__all__ = ["RULES", "TABLE", "Rule"]
