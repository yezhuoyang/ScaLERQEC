"""Writes numbers of arXiv:2208.05601, distance 3, for one rule and one p, as a file for Lean.

    python verified/rates/cat_states.py rounds Shor 0.01 FOLDER    the mean number of rounds: FOLDER/Mean_Shor_0_01.lean
    python verified/rates/cat_states.py rate Shor 0.001 FOLDER     the logical error rate: FOLDER/Rate_Shor_0_001.lean
    cd verified/prob && lake build CatStates && lake env lean FOLDER/Mean_Shor_0_01.lean

The rules are Shor, strong and weak.  p is a decimal up to 0.75, with the noise CatGates, or 1, with CatGatesTo1, for the mean
only.  Python finds the numbers and writes how to add them up; Lean checks everything, with the program, with the noise
and with the promise of the decoder.  Nothing is sampled.
"""

import re
import sys
from fractions import Fraction
from pathlib import Path

import stim

from scalerqec.certify._factors import Chance, Test, bit, chance, every, steps_text, theorem_text
from scalerqec.certify._kept import table_of

X_CHECKS = [[1, 2, 3, 4], [0, 1, 3, 5], [3, 4, 5, 6]]
MEASURED = [("CZ", [0, 1, 3, 5], 4), ("CZ", [1, 2, 3, 4], 3), ("CZ", [3, 4, 5, 6], 5)]
MEASURED += [("CX", [0, 1, 3, 5], 1), ("CX", [1, 2, 3, 4], 0), ("CX", [3, 4, 5, 6], 2)]
ALL = " ".join("*".join(f"{x}{q}" for q in check) for x in "XZ" for check in X_CHECKS)


def rounds(k: int, p: str) -> stim.Circuit:
    """``k`` rounds of the six checks with cat states, and then all checks and Z̄ without errors.

    Result ``i`` of round ``r`` is detector ``6r + i``, compared with the check at the beginning.  ``6k + i`` is the check
    at the end, compared with the last round.
    """
    apart = 7 + 24 * k
    logical = f"MPP Z0*Z1*Z2*Z{apart}"
    lines, count = [f"R {apart}", logical, f"MPP {ALL}"], 7
    for r in range(k):
        places = {}
        for j, (gate, qubits, check) in enumerate(MEASURED):
            a = 7 + 24 * r + 4 * j
            cat = " ".join(str(a + i) for i in range(4))
            both = " ".join(f"{a + i} {q}" for i, q in enumerate(qubits))
            lines += [f"R {a}", f"RX {a + 1} {a + 2} {a + 3}"]
            lines += [f"CX {a + i} {a}" for i in (1, 2, 3)]
            lines += [f"H {cat}", f"DEPOLARIZE1({p}) {cat}", f"{gate} {both}"]
            lines += [f"DEPOLARIZE2({p}) {both}", f"MX({p}) {cat}"]
            places[check] = [count + 4 * j + i for i in range(4)]
        count += 24
        for i in range(6):
            lines += ["DETECTOR " + " ".join(f"rec[{x - count}]" for x in [1 + i, *places[i]])]
        lines += ["TICK"]
    lines += [f"MPP {ALL}"]
    for i in range(6):
        lines += [f"DETECTOR rec[{i - 6}] " + " ".join(f"rec[{x - count - 6}]" for x in places[i])]
    lines += [logical, f"OBSERVABLE_INCLUDE(0) rec[{-count - 7}] rec[-1]"]
    return stim.Circuit("\n".join(lines))


def same(r: int, q: int) -> list[Test]:
    """Rounds ``r`` and ``q`` have the same results."""
    return [~bit(6 * r + i, 6 * q + i) for i in range(6)]


def answer(x: Test, y: Test, z: Test) -> Test:
    """Whether the correction for three Z checks changes Z̄: an error on one qubit is behind each of the seven syndromes."""
    return (x | y | z) ^ z


def fails(k: int, last: int | None) -> Test:
    """Z̄ is not as at the beginning after the correction for round ``last``, or without one, and then one without noise."""
    at_end = [
        bit(6 * k + i, 6 * (k - 1) + i, *([] if last is None else [6 * last + i]))
        for i in (3, 4, 5)
    ]
    found = bit(6 * k + 6)
    if last is not None:
        found = found ^ answer(*(bit(6 * last + i) for i in (3, 4, 5)))
    return found ^ answer(*at_end)


zero = [~bit(i) for i in range(6)]
differ = ~every(same(0, 1))
differ_again = ~every(same(1, 2))
PROGRAMS = {"Shor": ("Shor", 103), "strong": ("AdaptiveStrong", 79), "weak": ("AdaptiveWeak", 55)}
# the results of each program, with the hidden ones of `prepare`: 48 in a round
RESULTS = {"Shor": 192, "strong": 144, "weak": 96}
# for each rule: the rounds that there are always, and what is added to them: after k rounds, ℙ[ all of these ]
MEANS = {
    "Shor": (2, [(2, [differ]), (3, [differ, differ_again])]),
    "strong": (2, [(2, [differ])]),
    "weak": (1, [(1, [~every(zero)])]),
}
# for each rule: the ways through the program, first with the most rounds.  The second one is subtracted: it is the part of the
# first one that takes another way.
RATES = {
    "Shor": [
        (4, [differ, fails(4, 3)]),
        (4, [differ, *same(1, 2), fails(4, 3)]),
        (3, [differ, *same(1, 2), fails(3, 2)]),
        (2, [*same(0, 1), fails(2, 1)]),
    ],
    "strong": [(3, [differ, fails(3, 2)]), (2, [*same(0, 1), fails(2, 1)])],
    "weak": [
        (2, [~every(zero), fails(2, None)]),
        (2, [~every(zero), *same(0, 1), fails(2, None)]),
        (2, [~every(zero), *same(0, 1), fails(2, 1)]),
        (1, [*zero, fails(1, None)]),
    ],
}


def decimal(x: Fraction, digits: int = 9, up: bool = False) -> str:
    n = -(-x * 10**digits // 1) if up else x * 10**digits // 1
    return f"{n // 10**digits}.{n % 10**digits:0{digits}d}"


def power(x: Fraction, digits: int = 5, up: bool = False) -> str:
    e = 0
    while x * 10**e < 1:
        e += 1
    return decimal(x * 10**e, digits, up) + (f"·10^−{e}" if e else "")


def numbers(p: str, parts: list[tuple[int, list[Test]]]) -> tuple[list[str], list[Chance]]:
    """The errors after each number of rounds, and the probability of each part, as definitions and theorems for Lean."""
    lines, found, tables = [], [], {}
    for i, (k, tests) in enumerate(parts):
        if k not in tables:
            table = tables[k] = table_of(rounds(k, p))
            ops = ",\n  ".join("[" + ", ".join(map(str, row)) + "]" for row in table.rows)
            lines += [
                f"def after{k} : LerProof.Circuit where\n  den := {table.denominator}\n"
                f"  ops := [{ops}].map fun r => .noise (r.map fun x => ⟨x.2, [], [], (List.range {table.detectors + 1}).filter x.1.testBit⟩)\n"
                f"  detectors := (List.range {table.detectors}).map ([·])\n  observables := [[{table.detectors}]]"
            ]
        found += [chance(tables[k], tests)]
        lines += [
            f"def steps{i} : List LerProof.Factors.Step := {steps_text(found[i])}",
            theorem_text(found[i], f"part{i}", f"after{k}", f"steps{i}").rstrip(),
        ]
    return lines, found


def text(what: str, rule: str, p: str) -> str:
    """The file: the errors after each round, the numbers, and the theorem about the program."""
    (program, qubits), plan = PROGRAMS[rule], rule.lower()
    a, b = (1, 1) if p == "1" else (int(p[2:]), 10 ** (len(p) - 2))
    cat, model = ("upTo1", "CatGatesTo1") if p == "1" else ("usual", "CatGates")
    always, parts = MEANS[rule] if what == "rounds" else (0, RATES[rule])
    lines, found = numbers(p, parts)
    signs = [1, -1, 1, 1] if len(parts) == 4 else [1] * len(parts)
    low = always + sum(f.low if s > 0 else -f.high for s, f in zip(signs, found, strict=True))
    high = always + sum(f.high if s > 0 else -f.low for s, f in zip(signs, found, strict=True))
    seen = sorted({k for k, _ in parts}, reverse=what == "rate")
    given = " ".join([f"table{k}" for k in seen] + [f"part{i}" for i in range(len(parts))])
    if what == "rounds":
        name = "mean"
        lines += [
            f"theorem table{k} : isTable {k} {qubits} ({plan.title()}{k}.before {cat}) {a} {b} after{k} = true := by decide +kernel"
            for k in seen
        ]
        said = f"{{ any state of the code }} rounds ← {program}(q) ∥ {model}({p}, data) {{ {decimal(low)} ≤ 𝔼[ rounds ] ≤ {decimal(high, up=True)} }}"
        claim = f"Checked.{program}.counted.Mean (beside {cat} {qubits}) (({plan} {cat}).run (bits 3)) (at_ {a} {b})"
        proof = (
            f"{plan}_mean (N := {cat}) (by simp [both]) (by decide) {given}"
            + " (by decide +kernel)" * len(parts)
        )
        head = "theorem mean :"
    else:
        name = "rate"
        way = {k: i for i, k in enumerate(seen)} if rule != "weak" else {2: 0, 1: 2}
        lines += [
            f"theorem table{k} : isTableZ {k} {qubits} {plan}Ways.way{way[k]} {a} {b} after{k} = true := by decide +kernel"
            for k in seen
        ]
        said = (
            f"{{ any state of the code with Z̄(q) = (−1)^x }} (q, u ← {program}(q)) ∥ {model}({p}, data) ; (q, s ← Checks(q)) ∥ nothing ; "
            f"f ← Lookup(u[3..5]) ; g ← Lookup(u[3..5] ⊕ s[3..5]) {{ {power(low)} ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ {power(high, up=True)} }}"
        )
        both = f"(Counted.seq Checked.{program}.counted (.run (Checked.Checks.on {qubits})))"
        returned = f"(returned Checked.{program}.u {RESULTS[rule]})"
        claim = f"{both}.Rate {returned} (besideZ {qubits} x) ((({plan} usual).followed checks).run (sums 4)) operators (fails Checked.Lookup.tabled.decoder x) (at_ {a} {b})"
        proof = f"{plan}_rate Checked.Lookup.answers x (by decide) {given}"
        head = "theorem rate (x : Bool) :"
    space = f"LogicalQ.Noise.CatStates.{plan}_{p.replace('.', '_')}"
    return "\n".join(
        [
            f"import CatStates.{'Averages' if what == 'rounds' else 'Rates'}",
            f"/-! {program}, p = {p}: `python verified/rates/cat_states.py {what} {rule} {p}` writes this file. -/",
            "set_option maxRecDepth 1000000",
            "set_option maxHeartbeats 0",
            "set_option linter.dupNamespace false",
            f"namespace {space}",
            *lines,
            f"/-- `{said}` -/",
            head,
            f"    {claim} .ge (fun _ => (({low} : ℚ) : ℝ)) ∧",
            f"    {claim} .le (fun _ => (({high} : ℚ) : ℝ)) := by",
            f"  have := {proof}",
            "  norm_num at this ⊢",
            "  exact this",
            f"#print axioms {name}",
            f"end {space}",
            "",
        ]
    )


def main() -> None:
    match sys.argv[1:]:
        case [("rounds" | "rate") as what, rule, p, folder] if rule in PROGRAMS and re.fullmatch(
            r"0\.\d+|1", p
        ):
            pass
        case _:
            sys.exit(__doc__)
    if Fraction(3, 4) < Fraction(p) and (what, p) != ("rounds", "1"):
        sys.exit("The noise models are for p ≤ 3/4, and for the mean also for p = 1.")
    Path(folder).mkdir(parents=True, exist_ok=True)
    kind = {"rounds": "Mean", "rate": "Rate"}[what]
    file = Path(folder) / f"{kind}_{rule}_{p.replace('.', '_')}.lean"
    file.write_text(text(what, rule, p), encoding="utf8", newline="\n")
    print(file)


if __name__ == "__main__":
    main()
