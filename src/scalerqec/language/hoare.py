"""The rules of Hoare logic: one family of names for programs, for decoders, and for how likely an event is.

For a decoder, ``{ P } c { Q }`` says: from every state with P the program c ends, and then Q holds, or c has given up
(`abort`, `require`). For a program with qubits, A and B are operators, and ``{ A } c { B }`` says: in every course of
events, measuring B afterwards is the same as measuring A before. Shots that `abort` discards are not counted.

For a program with noise and a decoder, ``ℙ[E] ≤ v`` says how likely the event E is at the end. T are the errors that happen.

A rule derives its conclusion from its premises. The proofs in Lean use these rules, and the printed proofs name
them. ``print(hoare.TABLE["H-while"])`` shows one.

==============  ===================================================================================
all             H-weaken
both programs   H-skip, H-seq, H-if
programs only   H-init, H-meas, H-gate, H-pauli, H-abort, H-cases, H-never, H-rec,
                H-repeat, H-loop
decoders only   H-assign, H-store, H-require, H-while, H-for, H-frame
how likely      H-flow, H-decoder, H-order, H-sum, H-minus, H-groups, H-promise, H-twins,
                H-union, H-both, H-noise, H-independent, H-large, H-unit, H-share
how many        H-turns, H-calls, H-words, H-mean
which way       H-ways
==============  ===================================================================================

In the premises, ``Q[x := e]`` is Q with e for x. In a program with qubits, e is a sum of results, ``e = 1 → B`` says B only
for the courses with e = 1, and H-weaken is used for the checks of the input: they are 1, so A can be multiplied by them.
`derived` rules follow from the others: a printed proof shows them as one step, and Lean gets this step from the
others.

H-sum, H-minus and H-groups are enough for all statements about ℙ[E]. `Rule.on` says which of them another rule follows from. A line with
"by the kernel" has no rule: it is a fact about the errors and what each of them flips, and the kernel of Lean computes it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .shown import Shown, listed

BOTH = ("LogicalQ", "DecoderIR")
QUBITS = ("LogicalQ",)
RATES = ("ℙ",)


@dataclass(frozen=True)
class Rule(Shown):
    """A rule.

    Attributes:
        name: Such as ``H-seq``.
        premises: What has to be known.
        conclusion: What follows.
        says: The same in words.
        kinds: The languages that have this rule, and "ℙ" for a rule about how likely an event is.
        derived: Whether it follows from the other rules.
        on: For a rule about ℙ, those of the three basic ones that it follows from.
    """

    name: str
    premises: tuple[str, ...]
    conclusion: str
    says: str
    kinds: tuple[str, ...] = ("DecoderIR",)
    derived: bool = False
    on: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """The premises over a line, and the conclusion under it."""
        over = "      ".join(self.premises)
        line = "─" * max(len(over), len(self.conclusion))
        more = " It follows from the other rules." if self.derived else ""
        more = f" It follows from {listed(self.on)}." if self.on else more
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
        "One can know more before the program, and forget something after it. In the same way ℙ[E] ≤ v holds for a larger v, and for an event that "
        "says more than E.",
        BOTH + RATES,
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
        "H-loop",
        ("{ A } b { I(0) }", "{ I(r) } c { I(r + 1) }", "{ I(n) } d { B }"),
        "{ A } b ; repeat n { c } ; d { B }",
        "I is the invariant: it is true after b, every turn of the loop keeps it, and d turns it into B. It is true for every n.",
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
    Rule(
        "H-flow",
        ("an error flips the results and the signs of the operators that anticommute with it",),
        "{ Z̄(q) = (−1)^x } q, d ← c(q) with errors T { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) }",
        "What the program does, and what the errors change of it: ∂T are the results that T flips, and L(T) says whether T changes the sign.",
        RATES,
    ),
    Rule(
        "H-decoder",
        ("the specification of D, proved on its program",),
        "∀ T, φ: { s = ∂T } D { c = L(T) }",
        "What the decoder promises for the errors T with φ, such as |T| ≤ 1.",
        RATES,
    ),
    Rule(
        "H-order",
        (
            "each error flips three checks or more, and two errors share at most one",
            "for k = 3: no error meets three others at a check that it does not flip",
        ),
        "∀ T, |T| ≤ k: |T ∖ B| ≤ 1, for k = 2 or 3",
        "B is the basis that an elimination finds, and it takes the errors with more fired checks first. After few errors T no other error has as many fired checks as they have, so they come first, and at most one of them is outside of B.",
        RATES,
    ),
    Rule(
        "H-sum",
        (),
        "ℙ[φ] = the sum of ℙ[T] over all T with φ",
        "φ is about the errors only, such as |T| > 1.",
        RATES,
    ),
    Rule(
        "H-promise",
        ("∀ T, φ: { s = ∂T } D { E does not happen }", "ℙ[¬φ] ≤ v"),
        "ℙ[E] ≤ v",
        "After errors with φ the promise of the decoder says whether E happens. If it does not, E needs other errors. If it does, then ℙ[E] ≥ ℙ[φ].",
        RATES,
        on=("H-sum", "H-minus", "H-groups"),
    ),
    Rule(
        "H-twins",
        ("∂T = ∂T'", "for each answer c, E happens after T or after T'"),
        "ℙ[E] ≥ the smaller one of ℙ[T] and ℙ[T'], and the sum of these over many pairs",
        "The decoder gets the same bits for both, so it gives both the same answer. This holds for every decoder.",
        RATES,
        on=("H-groups",),
    ),
    Rule(
        "H-union",
        ("ℙ[A] ≤ a", "ℙ[B] ≤ b"),
        "ℙ[A ∨ B] ≤ a + b",
        "Two events together are at most as likely as the sum.",
        RATES,
        on=("H-sum", "H-minus"),
    ),
    Rule(
        "H-minus",
        ("ℙ[A] ≤ a", "ℙ[A ∧ ¬ B] ≥ b"),
        "ℙ[A ∧ B] ≤ a − b",
        "What A has without B is missing in A ∧ B.",
        RATES,
    ),
    Rule(
        "H-groups",
        (
            "all T ∈ F have the same ∂T",
            "for each answer that is possible, E happens after k of them, or more",
        ),
        "ℙ[E] ≥ k·w, if each T ∈ F has ℙ[T] ≥ w, and the sum of these over many families F",
        "The decoder gives all of them the same answer. If its promise excludes some answers, the others are the possible ones.",
        RATES,
    ),
    Rule(
        "H-both",
        ("ℙ[E] ≤ v", "ℙ[E] ≥ v"),
        "ℙ[E] = v",
        "The upper and the lower end are the same number.",
        RATES,
    ),
    Rule(
        "H-noise",
        ("(∂T, L(T)) has the same law in both descriptions of the noise",),
        "ℙ[E] is the same number for both",
        "For E it does not matter which error it was, only what it flips.",
        RATES,
    ),
    Rule(
        "H-independent",
        ("at each place at most one of some errors happens",),
        "ℙ[E] is the same number for independent errors",
        "At most one of X, Y and Z happens at a place. If instead each one happens by itself with a probability q, the same is flipped equally often. For p/3 each, (1 − 2·q)² = 1 − 4·p/3.",
        RATES,
    ),
    Rule(
        "H-large",
        ("ℙ[ ∂T = 0 ] ≤ v for p = r", "every error is likelier for a larger p"),
        "ℙ[ ∂T = 0 ] ≤ v for r ≤ p ≤ u",
        "The probability that nothing is seen is a mean of products, with a factor for each place. More noise makes no factor larger in size. So the value for the least p is an end for all the others.",
        RATES,
    ),
    Rule(
        "H-unit",
        ("ℙ[E] ≤ v", "f(x) ≤ f(y) for x ≤ y"),
        "f(ℙ[E]) ≤ f(v)",
        "f is the formula of a paper for one of several rounds or copies. It is a statement about the number ℙ[E], not about the copies. For 3 rounds, ℙ[E] ≤ 0.01 gives (1 − 0.98^(1/3))/2 ≤ 0.00336 for one.",
        RATES,
    ),
    Rule(
        "H-share",
        (
            "each of the n places has one kind of error, with probability p",
            "E happens for at least a and at most b of the sets T with |T| = k",
        ),
        "a/C(n, k) ≤ ℙ[ E | |T| = k ] ≤ b/C(n, k)",
        "If all errors have one kind and one probability p, all sets with k errors are equally likely. So the value is the share of the sets for which E happens, and it is the same for every p.",
        RATES,
    ),
    Rule(
        "H-turns",
        ("rounds is 0 before the loop, and each turn adds 1", "at most m turns"),
        "𝔼[ rounds ] = 1 + ℙ[ again = 1 after turn 1 ] + … + ℙ[ again = 1 after turns 1, …, m − 1 ]",
        "The mean number of turns is 1 plus the probabilities of further turns.",
        RATES,
    ),
    Rule(
        "H-calls",
        (
            "k calls come before the first decision",
            "each other call stands on a way W of decisions",
        ),
        "𝔼[ rounds ] = k + ℙ[ W₁ ] + ℙ[ W₂ ] + …",
        "The mean number of calls: those that are always there, and each other one with the probability that a run takes its way. For example, 𝔼[ rounds ] = 2 + ℙ[ a ≠ b ] + ℙ[ a ≠ b ∧ b ≠ c ].",
        RATES,
    ),
    Rule(
        "H-words",
        ("a rule ends the rounds by which neighbouring results differ",),
        "𝔼[ rounds ] ≤ a sum of products of E₁, E₂, …",
        "A round is measured until a rule ends it, and the rule only looks at which neighbouring results differ. For each such pattern the number of rounds is known. Eₖ is the probability that k comparisons in a row see no difference, and comparisons that are not neighbours are independent. For example, 𝔼[ rounds ] ≤ 5 − E₁ + 2·E₁² − 3·E₂.",
        RATES,
    ),
    Rule(
        "H-ways",
        ("each run takes exactly one of the ways W₁, …, W_k through the decisions",),
        "ℙ[E] = ℙ[ W₁ ∧ E ] + ℙ[ W₂ ∧ E ] + …",
        "A program with decisions has several ways to its end, and each of them is a circuit without decisions. So the ends for the ways are added. For example, ℙ[E] = ℙ[ a ≠ b ∧ E ] + ℙ[ a = b ∧ E ].",
        RATES,
    ),
    Rule(
        "H-mean",
        ("N ≤ m", "ℙ[ j ≤ N ] = q(j) for j = 1, …, m"),
        "𝔼[N] = q(1) + … + q(m)",
        "The mean of a number that counts is the sum of the probabilities that it is 1 or more, 2 or more, and so on. With ≤ or ≥ for all of them it is ≤ or ≥ for the mean. If one more turn of at most 3 has probability u = 0.18 each time, 𝔼[ rounds ] = 1 + u + u² = 1.2124.",
        RATES,
    ),
)
TABLE = {r.name: r for r in RULES}
"""All rules by their names."""

__all__ = ["RULES", "TABLE", "Rule"]
