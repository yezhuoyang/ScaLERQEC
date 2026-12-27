"""What Lean says about the texts that Python writes. Without Lean these tests are skipped."""

import dataclasses
import json
import random
import re
from collections import Counter

import numpy as np
import pytest

from scalerqec.language import lean
from scalerqec.language.expressions import Unary
from scalerqec.language.forms import Unread
from scalerqec.logicalq import (
    XZZX,
    Code,
    CodeProof,
    Color,
    Iceberg,
    Planar,
    PlanarRectangle,
    StabilityPatch,
    Surface,
    SurfacePatches,
    SurfaceRectangle,
    Toric,
    ToricRectangle,
    YokedSurface,
    YokedSurfaceY,
    _algebra,
    _branch,
    _check,
    _code,
    _code_text,
    _distance,
    _many,
    _proof,
    _proof_text,
    _statement,
    bicycle,
    code,
    concatenated,
    product,
    program,
)
from scalerqec.logicalq._algebra import ANY, Fail, Is, Word
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq._syntax import parse
from scalerqec.logicalq.library import LIBRARY
from scalerqec.logicalq.rounds import SurfaceRound, SurfaceRoundCZ

from . import (
    test_algebra,
    test_codes,
    test_inputs,
    test_many,
    test_matrices,
    test_repeat,
    test_signs,
)
from .changes import changes, harmless
from .examples import FAULT, RIGHT, TELEPORT, TRY, TWO
from .reference import Random
from .trees import source

LEAN = RULES.find()
pytestmark = pytest.mark.skipif(LEAN is None, reason="needs Lean and the compiled rules")


@pytest.fixture(autouse=True)
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    return tmp_path


def checked(texts, folder):
    """The names of the texts that Lean refuses."""
    files = {}
    for i, text in enumerate(texts.values()):
        (folder / f"text{i}").mkdir(exist_ok=True)
        file = folder / f"text{i}/Proof.lean"
        file.write_text(text, encoding="utf-8", newline="\n")
        files[file] = text.count("#print axioms")
    said = dict(LEAN.judge_all(files))
    assert all(a.ran for a in said.values()), [a.text for a in said.values() if not a.ran]
    return {name for name, file in zip(texts, files) if not said[file].good}


def check(texts, folder):
    """The names of the texts that Lean refuses. What Lean refuses, the second checker in Python refuses, too."""
    wrong = checked(texts, folder)
    # the second checker looks at the promises of a code itself, so it accepts other tables and matrices for Lean
    accepted = wrong - refused(texts)
    assert not any("def program" in texts[name] for name in accepted)
    promises = [
        promised(text) for name, text in texts.items() if name not in wrong and "def code :" in text
    ]
    assert all(promised(texts[name]) in promises for name in accepted)
    return wrong


def promised(text):
    """The operators of a code and its promises."""
    p = _code_text.read(text)
    spec = [
        w for w in p.spec if not w.startswith(".weight") or p.rows_S
    ]  # without checks, all of these are true
    return p.n, p.k, p.free, p.rows_S, p.rows_X, p.rows_Z, spec


def refused(texts):
    """The names of the proofs that the second checker refuses."""
    found = set()
    for name, text in texts.items():
        try:
            if "def code " not in text:
                _check.check(_proof_text.read(text))
            elif isinstance(p := _code_text.read(text), _code_text.CodeProof):
                _code_text.check(p)
        except (Unread, _check.Refused):
            found.add(name)
    return found


def claimed(text, old, new):
    """The same text with another promise, everywhere: such as "distance ≥ 3"."""
    names = {
        "distance ≥": "AtLeast",
        "distance ≤": "AtMost",
        "weight ≤": "Weight",
        "degree ≤": "Degree",
    }
    (what, a), (_, b) = (claim.rsplit(" ", 1) for claim in (old, new))
    means = names[what]
    pairs = [(old, new), (f".{means} {a} :=", f".{means} {b} :=")]
    pairs.append((f".{means[0].lower()}{means[1:]} {a}", f".{means[0].lower()}{means[1:]} {b}"))
    for x, y in pairs:
        assert x in text, x
        text = text.replace(x, y)
    return text


def test_codes_and_programs_between_codes(folder):
    rng, texts, spoilt, kinds = random.Random(8), {}, {}, set()

    def false(name, text, *changes):
        """The same text with a false claim."""
        for old, new in changes:
            assert re.search(old, text), (name, old)
            text = re.sub(old, new, text, count=1)
        spoilt[name] = text

    sheets = [code(text) for text in (test_codes.FIVE, test_codes.STEANE, test_codes.FOUR)]
    more = "⟦4, 2, 2⟧, degree ≤ 3, assume distance ≥ 2 ≔ ⟨XXXX, YYYY, ZZZZ⟩"
    sheets.append(code(f"code More ⊨ {more}"))
    for number in range(8):
        n = rng.randrange(4, 8)
        k = rng.randrange(1, 3)
        checks = test_codes.random_code(rng, n, k, css=number % 2 == 0)
        size = f"{n}, {k}, {test_codes.lightest(test_codes.code_of(n, k, checks))}"
        rows = ", ".join(_code._plain(n, s) for s in checks)
        weight = max(map(_algebra.weight, checks))
        degree = max(sum(s.qubits >> q & 1 for s in checks) for q in range(n))
        claims = f"⟦{size}⟧, weight ≤ {weight}, degree ≤ {degree}"
        sheets.append(code(f"code Random{number} ⊨ {claims} ≔ ⟨{rows}⟩"))
    for c in sheets:
        text, d = c.proof.lean, c.proof.evidence.d
        texts[c.title] = text
        kinds.add(type(c.proof.evidence))
        larger = claimed(text, f"distance ≥ {d}", f"distance ≥ {d + 1}")
        false(f"{c.title}, larger", larger)
        for claim in c.claims:  # one less is wrong
            if claim.sign == "≤":
                less = str(claim).replace(str(claim.value), str(claim.value - 1))
                false(f"{c.title}, {claim}, but less", claimed(text, str(claim), less))
        nothing = f"C_operator {_proof.word(Word(), c.sheet.n)}"
        false(f"{c.title}, no operator", text, (r"C_operator ⟨.*?⟩", nothing))
        one = _proof.word(c.sheet.S[0], c.sheet.n)
        other = _proof.word(_algebra.witnesses(c.sheet.S, c.sheet.n)[0], c.sheet.n)
        false(
            f"{c.title}, another check in the proof",
            text,
            (rf"(sheet : .*\n  S := \[){re.escape(one)}", rf"\g<1>{other}"),
        )
        false(
            f"{c.title}, another check for programs",
            text,
            (rf"(rows : (?:.*\n)*?  S := \[){re.escape(one)}", rf"\g<1>{other}"),
        )
        false(f"{c.title}, another check everywhere", text.replace(one, other))
        false(
            f"{c.title}, another text",
            text,
            (
                r"(listed : (?:.*\n)*?  S := \[.*?)\.([XYZ])\b",
                lambda m: f"{m[1]}.{'YZX'['XYZ'.index(m[2])]}",
            ),
        )
        false(
            f"{c.title}, X̄ in the place of Z̄",
            text,
            (
                r"(listed : (?:.*\n)*?)  X := (.*(?:\n    .*)*)\n  Z := (.*(?:\n    .*)*)\n",
                r"\1  X := \3\n  Z := \2\n",
            ),
        )
        if len(c.sheet.S) > 1:
            false(
                f"{c.title}, a check is forgotten",
                text,
                (r"(listed\.words \d+\) \d+ \[)\d+, ", r"\1"),
            )
        if any(s.x and s.z for s in c.sheet.S):
            css = "theorem css : code.CSS := same ▸ sheet.C_css (by decide +kernel)\n#print axioms css\n"
            false(f"{c.title}, CSS", text, (r"(?=#print axioms meets)", css))
        if isinstance(c.proof.evidence, _distance.Copies):
            one = r"(copies : .*? := \[\[)(0x\w+)"
            false(f"{c.title}, one copy more", larger, (one, r"\g<1>\g<2>, \g<2>"))
            false(f"{c.title}, a copy", text, (one, r"\g<1>0x1\g<2>"))
        else:
            halves = f"{(d - 1) // 2} {d // 2} columns0"
            more = f"{d // 2} {(d + 1) // 2} columns0"
            leaf = "def table0 : Tree := .leaf"
            false(f"{c.title}, larger with its table", larger, (halves, more))
            false(f"{c.title}, no table", text, (r"def table0 : Tree := .*", leaf))
            false(f"{c.title}, a column", text, (r"def columns0 (.*?)0x", r"def columns0 \g<1>0x1"))
        if len(c.sheet.S) > 1:
            errors = _statement.words(_algebra.witnesses(c.sheet.S, c.sheet.n)[::-1], c.sheet.n)
            false(
                f"{c.title}, errors",
                text,
                (r"(?s)(def errors : List \(Word \d+\) := )\[.*?\]", rf"\g<1>{errors}"),
            )
    for name, text in {**test_codes.RIGHT, **test_signs.RIGHT}.items():
        q = program(text)
        right = proof_text(q)
        texts[name] = right
        if q.cases[0].given:
            other = (r"0b(\d*)(\d) \(by decide", lambda m: f"0b{m[1]}{1 - int(m[2])} (by decide")
            false(f"{name}, other checks", right, other)
    text = texts["More"]
    false("More, another sign", text, (r"T := \[⟨0", "T := [⟨2"))
    false("More, another product", text, (r"errors \[0x\d+", "errors [0x0"))
    refused = check({**texts, **spoilt}, folder)
    assert refused == set(spoilt)
    assert len(spoilt) > 90 and len(kinds) == 2


def test_the_library_is_what_lean_has_proved(folder):
    codes = [Surface(1), Surface(3), Surface(4), XZZX(2), XZZX(5), Iceberg(1), Iceberg(3)]
    codes += [
        Toric(3),
        ToricRectangle(2, 3),
        Planar(3),
        PlanarRectangle(3, 4),
        SurfaceRectangle(2, 5),
    ]
    families = [c for c in LIBRARY.values() if isinstance(c, Code)]
    assert [c.name for c in families if c.proof.gap] == ["StabilityPatch", "Color"]
    proved = [c for c in families if not c.proof.gap]
    # each size has a proof of its own
    patches = [StabilityPatch(2, 3), StabilityPatch(3, 3), Color(3), Color(5)]
    texts = {c.name: c.proof.lean for c in [*proved, *patches, *codes]}
    texts["nine copies"] = CodeProof.lean.func(Code(Surface.definition)(9).proof)
    spoilt = {}
    for c in codes:
        text, d = texts[c.name], c.claims[0].value
        spoilt[f"{c.name}, larger"] = claimed(text, f"distance ≥ {d}", f"distance ≥ {d + 1}")
        spoilt[f"{c.name}, smaller"] = claimed(text, f"distance ≤ {d}", f"distance ≤ {d - 1}")
        if c.title != "Iceberg":
            spoilt[f"{c.name}, lighter"] = claimed(text, "weight ≤ 4", "weight ≤ 3")
        if c.sheet.S:
            other = _algebra.plain(c.sheet.S[0] * c.sheet.S[1])
            old, new = (_proof.word(p, c.sheet.n) for p in (c.sheet.S[0], other))
            assert old in text
            spoilt[f"{c.name}, another check"] = text.replace(old, new, 1)
    text = texts["nine copies"]
    copies = re.search(r"copies : .*? := \[\[(0x\w+), (0x\w+)", text)
    spoilt["a copy twice"] = text.replace(copies[2], copies[1], 1)
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def test_a_code_inside_a_code(folder):
    """The theorem for all codes, used for codes of the library and for others."""
    levels = f"""{test_codes.FIVE}
code Two ⊨ ⟦25, 1, ≥ 9⟧ ≔ Five ∘ Five
code Three ⊨ ⟦125, 1, ≥ 27⟧ ≔ Five ∘ Two"""
    mixed = (
        f"{test_codes.FIVE}code Mixed (d : ℕ) ⊨ ⟦5·d², 1, ≥ 3·d⟧, weight ≤ 12 ≔ Five ∘ Surface(d)"
    )
    found = [
        *(YokedSurface(1, 3), YokedSurface(2, 2), SurfacePatches(3, 2), YokedSurfaceY(2, 3)),
        *(code(levels), code(mixed)(3)),
        concatenated(Surface(2), product([[1, 1, 0], [0, 1, 1]], [[1, 1]]), "Other"),
    ]
    texts = {c.name: c.proof.lean for c in found}
    spoilt = {}
    for c in (c for c in found if c.sheet.n <= 36):  # the large ones take long
        text, d = texts[c.name], c.claims[0].value
        spoilt[f"{c.name}, larger"] = claimed(text, f"distance ≥ {d}", f"distance ≥ {d + 1}")
        # the last operator of this kind belongs to the code itself, and not to a part
        for p in (c.sheet.S[0], c.sheet.S[-1], c.sheet.X[0], c.sheet.Z[-1]):
            old, new = (
                _proof.word(q, c.sheet.n) for q in (p, _algebra.plain(p * Word(0, 0b11, 0)))
            )
            assert text.count(old) >= 2
            spoilt[f"{c.name}, another {old}"] = text.replace(old, new)
    text = texts[found[0].name]
    for old, new in (
        ("Outer.lower Inner.lower", "Outer.lower Outer.lower"),
        ("Outer.rows.over Inner.rows", "Inner.rows.over Outer.rows"),
        ("sound.2.1", "sound.2.2"),
        ("namespace Inner", "namespace Other"),
    ):
        assert old in text
        spoilt[f"{old} is {new}"] = text.replace(old, new)
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def test_codes_from_matrices(folder):
    rng, texts, spoilt = np.random.default_rng(9), {}, {}
    given = [(test_matrices.RING, test_matrices.HAMMING), (test_matrices.PATH, test_matrices.RING)]
    given += [[test_matrices.random_matrix(rng, 4) for _ in "ab"] for _ in range(6)]
    for i, (a, b) in enumerate(given):
        texts[f"product {i}"] = product(a, b).proof.lean
    signs = """code Signs (n : ℕ) ⊨ ⟦2·n, 0⟧ ≔ ⟨X: [a | b], Z: [bᵀ | (1[n] + b)ᵀ]⟩
      where b = [01, 00] ⊗ 1[n/2], a = b + 1[n]ᵀ"""
    texts["signs"] = code(signs)(4).proof.lean

    def false(name, text, old, new):
        assert re.search(old, text), (name, old)
        spoilt[name] = re.sub(old, new, text, count=1)

    text = texts["product 0"]
    false("another matrix", text, r"\[0x3, 0x6, 0x5\]", "[0x3, 0x6, 0x6]")
    false("a wider matrix", text, r"⟨3, \[0x3", "⟨4, [0x3")
    false("not turned", text, r"\(Given.g.turned\)", "Given.g")
    false("another check is left out", text, r"\[true, true", "[false, true")
    spoilt["a larger distance"] = claimed(text, "distance ≥ 3", "distance ≥ 4")
    false("a word is missing", text, r"C_word \[\(0x\w+, \d+\)\]", "C_word []")
    false("another word", text, r"C_word \[\(0x7", "C_word [(0x3")
    false("another sum", text, r"(C_word \[\(0x7, \d+\)\]) \[0x\w+", r"\1 [0x4")
    false("other matrices", text, r"\(A := Given.h\)", "(A := Given.g)")
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def small(n, k, d, checks):
    @code(f"⟦{n}, {k}, {d}⟧")
    def Small():
        return {"S": [_code._plain(n, p) for p in checks]}

    return Small


def test_codes_found_by_the_search(folder, monkeypatch):
    """Lean proves a bicycle code from its polynomials, and refuses a search that leaves something out."""
    texts, spoilt = {"[[72,12,6]]": bicycle("[[72,12,6]]").proof.lean}, {}
    assert (
        "C_branch" in texts["[[72,12,6]]"] and "Table.generator Given.«ℤ» 0" in texts["[[72,12,6]]"]
    )
    # small codes have a table that is shorter; without it they are searched, too
    monkeypatch.setattr(_distance, "evidence", lambda *_: None)
    rng = random.Random(3)
    while len(texts) < 12:
        n, k = rng.randrange(5, 10), rng.randrange(1, 3)
        checks = test_codes.random_code(rng, n, k, css=True)
        d = test_codes.lightest(test_codes.code_of(n, k, checks))
        c = small(n, k, d, checks)
        if isinstance(c.proof.evidence, _branch.Branches):
            texts[f"code {len(texts)}"] = c.proof.lean
    text = texts["[[18,4,4]]"] = bicycle(3, 3, "1 + x + y", "1 + x² + y²").proof.lean

    def false(name, *changes, of=text):
        for old, by in changes:
            assert re.search(old, of), (name, old)
            of = re.sub(old, by, of)
        spoilt[name] = of

    false("another distance in one place", ("AtLeast 4 :=", "AtLeast 5 :="))
    larger = claimed(text, "distance ≥ 4", "distance ≥ 5")
    false("another distance", of=larger)
    pairs = ("length 4 :=", "length 5 :="), (r"\(4 - 2\)", "(5 - 2)")
    false("a larger distance everywhere", *pairs, of=larger)
    false("an orbit is left out", (r"\[\(0, 0x1\), \(9, 0x3ff\)\]", "[(0, 0x1)]"))
    false(
        "one orbit instead of two",
        (r"\[\(0, 0x1\), \(9, 0x3ff\)\]", "[(0, 0x1)]"),
        ("(orbit0 .*:= ).*", r"\1" + str([0] * 18)),
    )
    false("too many qubits forbidden", (r"\(0, 0x1\)", "(0, 0x3ffff)"))
    false("part of the search is left out", (r"take 2\)", "take 1)"), ("cut 0 2 2", "cut 0 1 2"))
    false("a move to another place", (r"⟨\[6, 7, 8,", "⟨[7, 6, 8,"))
    false("no symmetry of the checks", (r"\[0x80c, 0x1416", "[0x80d, 0x1416"))
    false("not the same as Z errors", (r"\[0x901, 0x83", "[0x900, 0x83"))
    false("other columns", (r"cols := nat_lit \d", "cols := nat_lit 2"))
    false("other qubits in a check", (r"adj := nat_lit (\d+)\d\n", r"adj := nat_lit \g<1>1\n"))
    false("a qubit in fewer checks", ("c := nat_lit 3", "c := nat_lit 2"))
    # without its check S[7]. An X check more would change nothing here: these rows are about Z
    false("another product", (r"products0 (.*)\[0x3980", r"products0 \1[0x3900"))
    false("a logical operator is missing", (r"logical0 (.*)\[0x60c0, ", r"logical0 \1["))
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def flow(text):
    """A line of a specification for a program with the qubits a, b and c."""
    (definition,) = parse(f"def F (a b c : 𝒬) : (a b c : 𝒬) ⊨ {text} ≔ H(a)")
    return definition.flows[0]


def restated(q, *flows):
    """The proof of a program, with another specification in the place of its own."""
    p = q.proof
    found, checks = ([d for (d,) in each] for each in (p.derivations, p.checks))
    (made,), wanted = q.cases, p._wanted
    return _proof.lean(made, flows, wanted, [*found, *checks], q.name)


def proof_text(q):
    """What Lean gets if the codes are proved."""
    for c in q.cases[0].codes.values():
        c.proof._answer = lean.Answer(True, "", True, "4", "", "")
    return q.proof.lean


def test_lean_accepts_every_right_program(folder):
    texts = {name: program(text).proof.lean for name, text in RIGHT.items()}
    texts |= {
        f"{name} goes in": proof_text(program(text)) for name, text in test_inputs.RIGHT.items()
    }
    texts["with a number"] = program(TRY)(n=5).proof.lean
    texts["like something else"] = program(ALIKE).proof.lean
    assert check(texts, folder) == set()


# steps that look like a gate or like |0⟩ if they stand side by side, and steps that do nothing
ALIKE = """
    def Reset (q : 𝒬) : (q : 𝒬) ≔ x ← M(Z(q)) ; X(q)^x
    def Turn (q : 𝒬) : (q : 𝒬) ≔ SQRT_X(q) ; S(q)
    def Flip (q : 𝒬) : (q : 𝒬) ≔ S(q) ; S(q)
    def Alike (a b : 𝒬) : (a b : 𝒬, m n : 𝔹) ⊨ 1 ↦ Z(a), 1 ↦ −(−1)^m ≔
      a ← Turn(a) ; b ← Flip(b) ; a ← Reset(a) ; m ← M(−1) ; n ← M(1) ; X(b)^0 ; (−X(b))^1 ; M(Y(b)) ;
      if m ⊕ ¬n { } else { S(b) }
"""


def signed(condition):
    """A program with three results that changes a sign if the condition is true."""
    return program(
        test_algebra.three(condition).replace("; return", f"; if {condition} {{ Z(a) }} ; return")
    )


def test_lean_reads_a_specification_as_it_is_written(folder):
    """The sign of a result with a condition in any form, and the same proof for a condition with other values."""
    rng, texts, spoilt = random.Random(4), {}, {}
    while len(spoilt) < 40:
        (_, one, f), (_, two, g) = (test_algebra.a_condition(rng, 4) for _ in range(2))
        q, other = signed(one), signed(two)
        texts[one] = right = q.proof.lean
        if any(f(r) != g(r) for r in test_algebra.RECORDS):
            spoilt[f"{one}, but {two}"] = wrong = restated(q, *other.definition.flows)
            line = r"def line1 : .*\n"
            spoilt[f"{one}, not {two}"] = re.sub(line, lambda _: re.search(line, wrong)[0], right)
    assert check({**texts, **spoilt}, folder) == set(spoilt)


# parts of a specification that the other examples do not have
RARE = (
    test_codes.FOUR
    + "def Rare (a : Four) : (a : Four, m : 𝔹) ⊨ X̄₀(a) ↦ S[0](a)·X̄₀(a), 1 ↦ −(−1)^(m ∨ 1) ≔ m ← M(S[0](a))"
)
# small changes of a specification and of the names of a program
OTHERS = [
    (r"\.([XYZI])\b", lambda m: "." + "YZIX"["XYZI".index(m[1])]),
    (r"\.part (\d+) (\d+)", lambda m: f".part {m[1]} {int(m[2]) + 1}"),
    (r"\.part (\d+) (\d+)", lambda m: f".part {int(m[1]) + 1} {m[2]}"),
    (r"\.all (\d+)", lambda m: f".all {int(m[1]) + 1}"),
    (r"\.check (\d+)", lambda m: f".check {int(m[1]) + 1}"),
    (r"\.([xz])bar", lambda m: f".{'zx'['xz'.index(m[1])]}bar"),
    (r"bar none", "bar (some 0)"),
    (r"\.xor", ".or"),
    (r"\.and", ".xor"),
    (r"\.or", ".and"),
    (r"\.const true", ".const false"),
    (r"\.sign", ".neg <| .sign"),
    (r"\.neg", "id"),
    (r"\.one", ".neg .one"),
    (r"spec : (.*) := \[line1(, )?", r"spec : \1 := ["),
    (r"qubits := \[(\d+), (\d+)", r"qubits := [\2, \1"),
    (r"qubits := \[(\d+)", lambda m: f"qubits := [{int(m[1]) ^ 1}"),
    (r"\.sum 0b(\d*)(\d)", lambda m: f".sum 0b{m[1]}{int(m[2]) ^ 1}"),
    (r"name := \"", 'name := "o'),
    (r", code := some code\d", ""),
    (r"code := some code\d", 'code := some { code1 with name := "" }'),
    (r", signs := \.(any|bits \d+)", ""),
    (r"signs := \.any", "signs := .bits 0"),
    (r"signs := \.bits \d+", "signs := .any"),
    (r"signs := \.bits (\d+)", lambda m: f"signs := .bits {int(m[1]) + 1}"),
    (r"columns := \d+", "columns := 0"),
    (r"columns := (\d+)", lambda m: f"columns := {int(m[1]) + 1}"),
    (r"\n  known := \d+", ""),
    (r"known := (\d+)", lambda m: f"known := {int(m[1]) - 1}"),
    (r"known := (\d+)", lambda m: f"known := {int(m[1]) + 1}"),
    (r"bits := \[\(\.sum (\w+)\), ", r"bits := [(.sum 0b1000), "),
]


def test_lean_refuses_another_specification(folder):
    """What is not said is refused: every part of a specification, and every name. Each change in a few programs."""
    rng, spoilt, used = random.Random(6), {}, Counter()
    signs, inputs = test_signs.RIGHT, test_inputs.RIGHT
    every = list({**RIGHT, **test_codes.RIGHT, **signs, **inputs, "rare": RARE}.items())
    for name, text in rng.sample(every, len(every)):
        head, rest = proof_text(program(text)).split("def program", 1)
        middle, end = rest.split("-- Lean prints them.", 1)
        for k, (old, new) in enumerate(OTHERS):
            if used[k] < 6 and (found := list(re.finditer(old, middle))):
                m = rng.choice(found)
                if ": Program 1 where" in rest and "qubits" in old:
                    continue  # there is only one qubit: 1 is 0 there, and nothing has changed
                other = middle[: m.start()] + re.sub(old, new, m[0]) + middle[m.end() :]
                spoilt[f"{name}, {k}: {m[0]}"] = (
                    f"{head}def program{other}-- Lean prints them.{end}"
                )
                used[k] += 1
    assert set(used) == set(range(len(OTHERS)))
    assert check({"rare": proof_text(program(RARE))}, folder) == set()
    assert check(spoilt, folder) == set(spoilt)


FLAT = """
/-- The same commands in the same order, without parentheses -/
def flat : Circuit n → Circuit n → Circuit n
  | .seq c d, k => flat c (flat d k)
  | .skip, k => k
  | .ite e c d, k => .seq (.ite e (flat c .skip) (flat d .skip)) k
  | c, k => .seq c k
noncomputable def right : Bool := match source.program with
  | none => false
  | some p => Many.same_as (flat p.circuit .skip) (flat program.circuit .skip) && p.known = program.known &&
    p.outputs.map (·.bits) = program.outputs.map (·.bits) && p.allowed spec
theorem same : right = true := by decide +kernel
#print axioms same
end LogicalQ.Checked
"""


def test_the_theorem_about_texts_is_about_our_programs(folder):
    """`Source.complete` says that every true specification has a proof. It reads the text of a program as we do."""
    texts = {}
    lists = RIGHT, test_codes.RIGHT, test_signs.RIGHT, test_inputs.RIGHT
    for name, text in ((k, v) for some in lists for k, v in some.items()):
        q = program(text)
        q = q(3) if q.missing else q
        head, _ = proof_text(q).split("-- Lean prints them.")
        end = FLAT.replace("Circuit n", f"Circuit {len(q.cases[0].qubits)}")
        texts[f"{name}, {len(texts)}"] = (
            f"import LogicalQ.Many\nimport LogicalQ.Source\n{head}\n{source(q)}{end}"
        )
    # another name, or a name that is not there
    some = [k for k, text in texts.items() if '.name "' in text]
    spoilt = {f"{k}, spoilt": texts[k].replace('.name "', '.name "no ', 1) for k in some[::9]}
    assert len(spoilt) > 3 and check({**texts, **spoilt}, folder) == set(spoilt)


def test_the_second_checker_is_as_strict_as_lean(folder):
    """Small changes of proofs. `check` looks at both."""
    rng, texts = random.Random(9), {}
    some = ("teleport", "a flag", "branches", "sign that is no sum", "recursion")
    every = {name: RIGHT[name] for name in some}
    every |= {"cases": TWO, "a measured check": test_codes.RIGHT["a measured check"]}
    every |= {
        name: test_signs.RIGHT[name] for name in ("a syndrome", "an error", "a correction by bits")
    }
    for name, text in every.items():
        q = program(text)
        right = _proof_text.read(proof_text(q))
        form = _proof_text.form_of(proof_text(q))
        for where, bad in rng.sample([x for x in changes(right) if not harmless(x[0])], 20):
            try:
                texts[f"{name}{where} {len(texts)}"] = form.write(bad)
            except (KeyError, TypeError, ValueError, AttributeError):
                pass  # there is no such text
    assert len(check(texts, folder)) > 40


def test_lean_refuses_another_circuit(folder):
    """The proof is right, but people would get a circuit that is not the proved one."""
    rng, spoilt = random.Random(5), {}
    for name, text in {**RIGHT, "alike": ALIKE}.items():
        text = program(text).proof.lean
        if "#guard circuit.reads" not in text:  # for every number: there is no circuit yet
            continue
        head, rest = text.split("#guard circuit.reads ")
        names, rest = rest.split(" [\n", 1)
        end = rest.index('"]\n')
        rows = rest[: end + 1].split(",\n")
        if "[]" in names or name == "alike":  # a name for a result that nobody reads
            other = names.replace("[", '[(77, "other"), ', 1).replace(", ]", "]")
            assert check({name: f"{head}#guard circuit.reads {other} [\n{rest}"}, folder) == set()
        k = rng.choice([k for k, row in enumerate(rows) if re.search(r"\d", row)])
        digit = re.search(r"\d(?=\D*$)", rows[k])
        others = {
            "another number": [
                *rows[:k],
                rows[k][: digit.start()] + str(int(digit[0]) ^ 1) + rows[k][digit.end() :],
                *rows[k + 1 :],
            ],
            "a line less": rows[:k] + rows[k + 1 :],
            "a line twice": [*rows[: k + 1], *rows[k:]],
            "the other way round": rows[::-1],
        }
        for what, changed in others.items():
            if changed != rows:
                new = ",\n".join(changed)
                spoilt[f"{name}, {what}"] = (
                    f"{head}#guard circuit.reads {names} [\n{new}{rest[end + 1 :]}"
                )
    assert len(spoilt) > 40
    assert check(spoilt, folder) == set(spoilt)


def spoil(tree, rng):
    """The same proof, but one of its cases is not right: the other sign in a line, or something else never happens."""
    if isinstance(tree, _proof.Split):
        side = "yes" if rng.integers(2) else "no"
        return dataclasses.replace(tree, **{side: spoil(getattr(tree, side), rng)})
    if isinstance(tree, _proof.Never):
        return dataclasses.replace(tree, of=tree.of ^ 1)
    some = [k for k, s in enumerate(tree.steps) if isinstance(s.before, Is)]
    k = some[int(rng.integers(len(some)))]
    s = tree.steps[k]
    bad = dataclasses.replace(s, before=Is(-s.before.word, s.before.sign))
    return dataclasses.replace(tree, steps=(*tree.steps[:k], bad, *tree.steps[k + 1 :]))


def random_proofs(rng, count):
    """Proofs of random programs, and others in which one line is a bit different. `uses`: how many have cases."""
    texts, spoilt, uses = {}, {}, 0
    for number in range(count):
        if number % 6 == 0:  # six wishes for each program
            made = program(Random(rng).program(int(rng.integers(3, 12)))[0]).cases[0]
        after = Is(Word(int(rng.integers(2)), int(rng.integers(8)), int(rng.integers(8))))
        if not after.word.observable:
            continue
        failed = {}
        steps, first = _proof._steps(made, made.rows, after, _proof.Tools(made.words), failed)
        if failed or first == ANY or first.word.qubits >> 2:
            continue
        found = _proof.derive(made, first.word, after)
        assert not found.wrong
        name = f"program {number}"
        line, ends = (
            flow(f"{made.words(first.word)} ↦ {made.words(after.word)}"),
            (first.word, after),
        )
        # and once more with cases, also if they are not needed
        derived = [found]
        if tree := _proof._Cases(made, first.word, after).split(()):
            uses += 1
            derived.append(tree)
            spoilt[f"{name}, a case is wrong"] = _proof.lean(
                made, [line], [ends], [spoil(tree, rng)], name
            )
        k = len(derived)
        texts[name] = _proof.lean(made, [line] * k, [ends] * k, derived, name)
        wrong = flow(f"{made.words(first.word)} ↦ {made.words(-after.word)}")
        other = first.word, Is(-after.word)
        spoilt[f"{name}, the other sign"] = _proof.lean(made, [wrong], [other], [found], name)
        k = int(rng.integers(len(steps)))
        if isinstance(steps[k].before, Is) and not isinstance(steps[k].before, Fail):
            bad = Is(-steps[k].before.word, steps[k].before.sign)
            other = dataclasses.replace(found.steps[k], before=bad)
            lines = (*found.steps[:k], other, *found.steps[k + 1 :])
            spoilt[f"{name}, spoilt"] = _proof.lean(
                made, [line], [ends], [dataclasses.replace(found, steps=lines)], name
            )
    return texts, spoilt, uses


def test_lean_accepts_what_python_finds_and_refuses_the_rest(folder):
    texts, spoilt, uses = random_proofs(np.random.default_rng(3), 600)
    assert len(texts) > 20 and len(spoilt) > 15 and uses > 5, (len(texts), len(spoilt), uses)
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def test_results_that_are_certain(folder):
    """Python says which sums of results are certain. If it is wrong, then every specification has a derivation."""
    texts, spoilt = {}, {}
    one, join = program(test_codes.CORRECT + test_codes.ONE), program(test_codes.JOIN)
    for name, q in {
        "a flag": program(FAULT)(3),
        "a result seen twice": program(RIGHT["a result seen twice"]),
        "no error": one(q=0, p=0),
        "an error": one(q=6, p=3),
        "a lost qubit": one(q=2, p=4),
        "two codes joined": join(3),
    }.items():
        texts[name] = proof_text(q)
    assert sum("H_never" in text for text in texts.values()) == 4

    def lie(name, q, *claims):
        """The proof of a wrong specification, if these sums had these values."""
        assert q.proof.wrong
        made, q.found = q.cases[0], type(q.found)(q)
        why = [_proof._derive(made, Word(2 * v), Is(Word(), s), 1) for s, v in claims]
        some = [_proof.Never(s, v, w) for (s, v), w in zip(claims, why)]
        every = [*q.flows, *((Word(), c.after) for c in made.wanted)]
        q.found._found = q.cases, [(_proof._Cases(made, *f).found(some),) for f in every]
        assert not q.proof.wrong and q.proof.certain
        spoilt[name] = proof_text(q)

    lie("one result", program("def F (a : 𝒬) : (a : 𝒬) ⊨ 1 ↦ X(a) ≔ m ← M(X(a))"), (1, False))
    twice = RIGHT["a result seen twice"].replace("↦ −Z(a)·Z(b)", "↦ Z(a)·Z(b)")
    lie("both values", program(twice), (3, False), (3, True))
    two = test_codes.ONE.replace("b, s ←", "X(a[6]) ; b, s ←")
    lie("two errors", program(test_codes.CORRECT + two)(q=2, p=1), (1, False), (1, True))
    text, q = texts["an error"], one(q=6, p=3)
    first, *others = q.definition.flows
    first = dataclasses.replace(first, before=Unary("−", first.before))
    proof_text(q)
    spoilt["another sign"] = restated(q, first, *others)
    assert "H_never certain2" in text
    spoilt["another sum is certain"] = text.replace("H_never certain2", "H_never certain1")
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def test_many_lines_together(folder, monkeypatch):
    monkeypatch.setattr(_many, "MANY_STEPS", 0)
    rng, texts, spoilt = random.Random(2), {}, {}
    changes = [
        (r"(?<=lines : )(.*?\n(?:.*\n)*?.*)⟨(\d), 0x", lambda m: f"{m[1]}⟨{int(m[2]) ^ 2}, 0x"),
        (r"⟩, 0x0⟩", "⟩, 0x1⟩"),
        (r"\.one \.S ", lambda m: ".one .S_DAG "),
        (r"\.two \.CX (\d) (\d)", lambda m: f".two .CX {m[2]} {m[1]}"),
        (r"⟨(true|false), false, ", lambda m: f"⟨{m[1]}, true, "),
        (r"def line1 : (.*)\(\.on", r"def line1 : \1(.neg <| .on"),
        (r" ;>\n  \.step \(\.meas .*", ""),
    ]
    while (k := len(texts)) < 24:
        p = program(test_many.with_flows(rng, rng.randint(5, 40), 5, 70 if k < 2 else 4))
        text = test_many.proof_text(p)
        if "Many.program" not in text:  # a line needs that some shots are discarded
            continue
        texts[f"program {k}"] = text
        for i, (old, new) in enumerate(changes):
            other = re.sub(old, new, text, count=1)
            if other != text and rng.random() < 0.4:
                spoilt[f"program {k}, {i}"] = other
    assert len(spoilt) > 20, len(spoilt)
    texts["round"] = text = test_many.proof_text(program(test_many.rounds(3)))
    spoilt["another qubit"] = text.replace("two .CX 10 4", "two .CX 10 5", 1)
    spoilt["not a check"] = re.sub(r"used : List ℕ := \[0x1", "used : List ℕ := [0x2", text)
    spoilt["a wrong start"] = re.sub(r"last : (.*)\[some 0", r"last : \1[some 1", text)
    assert "Many" in text and text not in list(spoilt.values())
    assert check({**texts, **spoilt}, folder) == set(spoilt)


def test_any_number_of_rounds(folder, monkeypatch):
    """One proof for all of them. It fails for other checks, other signs, and for what does not come back."""
    signs = test_repeat.PAIR + (
        "def Signs (q : Pair) : (q : Pair, s : 𝔹) ⊨ −S[0](q) ↦ −(−1)^s, −S[0](q) ↦ (−1)^(1 ⊕ s) ≔\n"
        "  s ← M(S[0](q)) ; return q, s"
    )
    wide = (
        "code Four ⊨ ⟦4, 1⟧, X̄ = XXII, Z̄ = ZIZI ≔ ⟨XXXX, ZZII, IIZZ⟩\n"
        "def Wide (q : Four) : (q : Four, a : 𝔹, b : 𝔹) ⊨ X̄(q) ↦ (−1)^b·X̄(q), "
        "ZZZZ(q) ↦ (−1)^(a ⊕ b), S[1](q) ↦ (−1)^a, S[2](q) ↦ (−1)^b ≔\n"
        "  a ← M(S[1](q)) ; b ← M(S[2](q)) ; Z̄(q)^b ; return q, a, b"
    )
    rounds = {
        "a check": program(test_repeat.LOOK),
        "a sign for every round": program(test_repeat.COIN),
        "signs in front": program(signs),
        "a product of checks": program(wide),
        "a round of a surface code": SurfaceRoundCZ(3),
    }
    texts, spoilt = {}, {}
    for name, q in rounds.items():
        assert proof_text(q)
        texts[name] = str(q.repeated.lean)
    monkeypatch.setattr("scalerqec.logicalq._repeat.LARGE", 10)  # all checks are written once
    texts["many checks"] = str(SurfaceRound(4).repeated.lean)
    assert "Many.repeat" in texts["many checks"]

    def spoil(name, old, new):
        assert texts[name].count(old) == 1, (name, old)
        spoilt[f"{name}: {old}"] = texts[name].replace(old, new)

    spoil("a check", "about : List ℕ := [0x0, 0x0, 0x1]", "about : List ℕ := [0x0, 0x0, 0x0]")
    spoil("a check", '"S[0](q) ↦ (−1)^s[1]"', '"S[0](q) ↦ (−1)^s[0]"')
    spoil("a check", "(k : ℕ) : (program.times k)", "(k : ℕ) : (program.times (k + 1))")
    spoil("a sign for every round", "(−1)^m[1]·(−1)^m[0]·X̄(q)", "(−1)^m[1]·X̄(q)")
    spoil("signs in front", "about : List ℕ := [0x1, 0x1]", "about : List ℕ := [0x1, 0x0]")
    spoil("a product of checks", "[0x0, 0x6, 0x2, 0x4]", "[0x0, 0x7, 0x2, 0x4]")
    many = texts["many checks"]
    about = re.search(r"def about .*", many)[0]
    spoil("many checks", about, about.replace("0x1,", "0x3,", 1))
    spoil("many checks", about[:-1], about[: about.rindex(",")])  # one line less
    spoil("many checks", "def all : List (Word 31) := [⟨0,", "def all : List (Word 31) := [⟨2,")
    assert checked({**texts, **spoilt}, folder) == set(spoilt)


def test_a_false_record_does_not_survive_a_check(folder):
    q = program("def F (a : 𝒬) : (a : 𝒬) ⊨ Z(a) ↦ Z(a) ≔ Z(a)")
    bad = q.proof.lean.replace("by decide +kernel", "by sorry")
    q.proof.lean = bad  # a text that proves nothing
    place = folder / "proofs" / lean.fingerprint(bad)
    place.mkdir(parents=True)
    (place / "Proof.lean").write_text(bad, encoding="utf-8", newline="\n")
    record = lean.Answer(True, "", True, LEAN.version, LEAN.rules(bad), "2026-12-26")
    (place / "answer.json").write_text(json.dumps(dataclasses.asdict(record)), encoding="utf-8")
    assert q.proof.status.startswith("✓")  # a record is believed
    assert q.proof.check().startswith("✗ NOT PROVED: Lean refuses the proof")
    assert q.proof.status.startswith("✗")


def test_from_the_text_to_the_status(folder):
    q = program(TELEPORT)
    assert str(q.proof.status) == f"✓ proved, checked by Lean {LEAN.version.lstrip('v')}"
    assert not q.compile().mark
    again = program(TELEPORT).proof.answer
    rules = LEAN.rules(q.proof.lean)
    assert again.here and again.rules == rules
    # other rules: the record does not count any more
    place = folder / "proofs" / lean.fingerprint(q.proof.lean) / "answer.json"
    place.write_text(place.read_text().replace(rules, "0"), encoding="utf-8")
    assert program(TELEPORT).proof.answer.rules == rules


@pytest.mark.parametrize(
    "change",
    [
        (r"by decide \+kernel", "by sorry"),
        (r"^theorem (flow1 .*) :=\n.*\n", r"axiom \1\n"),
        (r"#print axioms meets\n", ""),
    ],
)
def test_a_text_that_proves_too_little(change, monkeypatch):
    text = program(TELEPORT).proof.lean
    bad = re.sub(change[0], change[1], text, flags=re.MULTILINE)
    assert bad != text
    assert not RULES.ask(bad, 1).good
