"""Programs with time steps and with many lines: the rounds of the library, and what they are written with."""

import itertools
import re

import numpy as np
import pytest
import stim

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.logicalq import program, rounds
from scalerqec.logicalq._css import measured
from scalerqec.logicalq._walk import marked
from scalerqec.logicalq.library import (
    XZZX,
    Color,
    Planar,
    PlanarRectangle,
    StabilityPatch,
    Surface,
    SurfaceRectangle,
    Toric,
    ToricRectangle,
    bicycle,
)
from scalerqec.logicalq.rounds import (
    ColorRound,
    PlanarRectangleRound,
    PlanarRound,
    StabilityPatchRound,
    SurfaceRectangleRound,
    SurfaceRound,
    ToricRectangleRound,
    ToricRound,
    bicycle_round,
    checks_round,
    direct_round,
    memory_program,
)

from . import old_families

pytestmark = [
    pytest.mark.usefixtures("without_lean"),
    pytest.mark.filterwarnings("ignore:THE SPECIFICATION OF"),
]

FAMILIES = {
    "surface": (Surface, SurfaceRound, SurfaceRectangle, SurfaceRectangleRound),
    "toric": (Toric, ToricRound, ToricRectangle, ToricRectangleRound),
    "planar": (Planar, PlanarRound, PlanarRectangle, PlanarRectangleRound),
}
NAMES = {"surface": "surface_code", "toric": "toric_code", "planar": "planar_code"}


def circuit(q):
    return str(q.compile(unproved=True).program)


def steps(circuit):
    """The operations of every time step. Their order in one step does not matter, and MR is M and then R."""
    found, results = [[]], {}
    for op in circuit.flattened():
        if op.name == "TICK":
            found.append([])
            continue
        size = 2 if op.name == "CX" else 1
        for i in range(0, len(op.targets_copy()), size):
            where = tuple(t.value for t in op.targets_copy()[i : i + size])
            for name in {"MR": ("M", "R"), "MRX": ("MX", "RX")}.get(op.name, (op.name,)):
                if name in ("M", "MX"):
                    results[len(results)] = where
                if name in ("M", "MX", "R", "RX", "CX", "I_ERROR"):
                    found[-1].append((name, *where))
    return [sorted(step) for step in found], results


def in_stim(q):
    """The circuit of a round without the names of its results. The numbers of the qubits are the same."""
    lines = circuit(q).split("\n")
    return stim.Circuit("\n".join(line.split(" = ")[-1] for line in lines if line[:2] != "--"))


# The grammar


def test_a_loop_with_several_ranges_is_a_loop_in_a_loop():
    one, two = (
        program(f"def A : (q : 𝒬^6) ⊨ 1 ↦ ZZIIII(q) ≔ for i ∈ {{0..5}} {{ q[i] ← |0⟩ }} ; {loop}")
        for loop in (
            "for i ∈ {0..2} with i ≠ 1, j ∈ {i + 1..4} with (i + j) % 2 = 1 { CX(q[i], q[j]) ; H(q[j]) }",
            "for i ∈ {0..2} with i ≠ 1 { for j ∈ {i + 1..4} with (i + j) % 2 = 1 { CX(q[i], q[j]) ; H(q[j]) } }",
        )
    )
    assert circuit(one) == circuit(two)
    assert [line for line in circuit(one).split("\n") if line[:2] == "CX"] == [
        "CX 0 1",
        "CX 0 3",
        "CX 2 3",
    ]
    assert program(str(one)) == one and "for i ∈ {0..2} with i ≠ 1, j ∈ {i + 1..4}" in str(one)


def test_a_line_for_every_number():
    one, two = (
        program(f"def A : (q : 𝒬^4) ⊨ {lines} ≔ for i ∈ {{0..3}} {{ q[i] ← |0⟩ }}")
        for lines in (
            "1 ↦ Z(q[i])·Z(q[j]) | i ∈ {0..3} with i % 2 = 0, j ∈ {i + 1..3}, 1 ↦ Z(q[2])",
            "1 ↦ Z(q[0])·Z(q[1]), 1 ↦ Z(q[0])·Z(q[2]), 1 ↦ Z(q[0])·Z(q[3]), 1 ↦ Z(q[2])·Z(q[3]), 1 ↦ Z(q[2])",
        )
    )
    assert one.flows == two.flows and len(one.instances) == 5 and not one.proof.again
    assert "1 ↦ Z(q[0])·Z(q[3])" in one.proof.text
    # there is one that is not true
    wrong = program(
        "def A : (q : 𝒬^4) ⊨ 1 ↦ Z(q[i]) | i ∈ {0..3} ≔ for i ∈ {0..3} { q[i] ← |0⟩ } ; X(q[2])"
    )
    number, _ = wrong.proof.wrong
    assert number == 2 and "Z(q[2])" in wrong.proof.gap


def test_a_list_of_measurements():
    lines = "X(q[i]) ↦ (−1)^s[i] | i ∈ {0..2}, 1 ↦ (−1)^s[3]·Z(q[0])·Z(q[1])"
    one, two = (
        program(f"def A (q : 𝒬^3) : (q : 𝒬^3, s : 𝔹^4) ⊨ {lines} ≔ {body} ; return q, s")
        for body in (
            "s ← ⟨M(X(q[i])) | i ∈ {0..2}, M(Z(q[0])·Z(q[1]))⟩",
            "s[0] ← M(X(q[0])) ; s[1] ← M(X(q[1])) ; s[2] ← M(X(q[2])) ; s[3] ← M(Z(q[0])·Z(q[1]))",
        )
    )
    assert circuit(one) == circuit(two) and not one.proof._open and not one.proof.again
    assert circuit(one).split("\n")[0] == "s[0] = MX 0"


def test_names_with_two_numbers():
    q = program("""
        def A (a : 𝒬^2) : (a : 𝒬^2) ⊨ Z(a[0]) ↦ Z(a[0]) ≔
          for i ∈ {0..1}, j ∈ {0..1} { b[i, j] ← |0⟩ ; CX(a[i], b[i, j]) } ;
          m[1, 0] ← M(Z(b[1, 0])) ; X(a[1])^m[1, 0]""")
    assert q.cases[0].qubits[2:] == ["b[0, 0]", "b[0, 1]", "b[1, 0]", "b[1, 1]"]
    made = circuit(q)
    assert "m_1_0 = M 4" in made and "IF m_1_0" in made and not q.proof.again
    built = program("def A : () ≔ skip").__class__("B")
    b = built.plus("b[1, 2]")
    built.cz(b, built.zero("b[2, 1]"))
    built.tick()
    built.h(built["b"][1, 2])
    assert str(built.definition).count("b[1, 2]") == 3 and "tick" in str(built.definition)


@pytest.mark.parametrize(
    "body, message",
    [
        ("q[1, 0] ← |0⟩ ; H(q[1, 1])", r"there is no q\[1, 1\] here"),
        ("H(a[0, 1])", r"there is no a\[0, 1\] here"),
        ("s, t ← ⟨M(X(a[0])), M(X(a[1]))⟩", "a list has one name, such as s"),
        ("s ← ⟨M(X(a[i])) | i ∈ {0..1}⟩ ; s ← ⟨M(X(a[0]))⟩", "s is there already"),
        ("for i ∈ {0..1}, i ∈ {0..1} { H(a[i]) }", "i is there already"),
        ("for i ∈ {0..j}, j ∈ {0..1} { H(a[i]) }", "there is no j here"),
        ("tick ; tick(a)", "expected ';' and the next step"),
    ],
)
def test_mistakes(body, message):
    with pytest.raises(LanguageError, match=message):
        _ = program(f"def A (a : 𝒬^2) : (a : 𝒬^2) ≔ {body}").cases


def test_an_operator_of_a_block_has_one_number():
    q = program("def A (a : Surface(3)) : (a : Surface(3)) ⊨ S[1, 2](a) ↦ S[0](a) ≔ skip")
    with pytest.raises(LanguageError, match=r"S\[i\] has one number, not two"):
        _ = q.flows


def test_a_time_step_is_only_in_the_circuit():
    """`tick` changes no proof. |+⟩ is one operation of the circuit, and |0⟩ with H in the proof."""
    text = "def A : (a b : 𝒬) ⊨ 1 ↦ X(a), 1 ↦ −Z(b) ≔ a ← |+⟩ ;{} b ← |1⟩ ; if 1 = 1 {{{} skip }}"
    with_, without = program(text.format(" tick ;", " tick ;")), program(text.format("", ""))
    assert circuit(with_) == "RX 0\nTICK\nR 1\nX 1\nTICK"
    assert circuit(without) == "RX 0\nR 1\nX 1"
    assert with_.proof.lean.split("theorem")[1:] == without.proof.lean.split("theorem")[1:]
    assert ".H" in with_.proof.lean.replace(".gate ", ".") or "H" in with_.proof.lean


# The rounds


@pytest.mark.parametrize("name", FAMILIES)
def test_the_codes_and_the_gates_are_the_old_ones(name):
    """The same checks in the same order, and every gate in the same time step."""
    own, own_round, family, family_round = FAMILIES[name]
    for a, b in itertools.product(range(2, 7), repeat=2):
        old = getattr(old_families, name)(a, b)
        new = getattr(codes, NAMES[name])(a, b)
        assert new == old and np.array_equal(new.positions, old.positions)
        assert family(a, b).check_matrices(family_round, unproved=True) == old
        if a == b:
            assert own(a).check_matrices(own_round, unproved=True) == old
    assert getattr(codes, NAMES[name])(11) == getattr(old_families, name)(11, 11)


@pytest.mark.parametrize("name", FAMILIES)
def test_large_codes_are_read_from_the_text(name):
    """This reads a loop in one step. The other way goes through every command, and compares it with the checks of the code."""
    own, own_round, family, family_round = FAMILIES[name]
    for d in range(2, 16):
        assert measured(own_round(d)) == own(d).check_matrices(own_round, unproved=True)
    for a, b in ((2, 9), (9, 2), (5, 8), (8, 5)):
        assert measured(family_round(a, b)) == family(a, b).check_matrices(
            family_round, unproved=True
        )
    assert getattr(codes, NAMES[name])(31) == getattr(old_families, name)(31, 31)


def test_other_rounds_can_be_read_like_this():
    q = bicycle_round("[[144,12,12]]")
    assert measured(q) == codes.bicycle_code("[[144,12,12]]")
    q = checks_round(Surface(3), None)
    assert measured(q) == Surface(3).check_matrices(q, unproved=True)


@pytest.mark.parametrize(
    "text, message",
    [
        ("H(b)", "cannot be read here"),
        ("CX(q[1], b)", "measures no check"),
        ("CX(a, b)", "no CX between"),
        ("CX(q[9], b) ; s ← ⟨M(Z(b))⟩", "one ancilla for each check"),
        ("CX(q[1], b) ; CX(q[1], b) ; s ← ⟨M(Z(b))⟩", "one ancilla for each check"),
        ("CX(q[1], b) ; s ← ⟨M(X(b))⟩", "one ancilla for each check"),
        ("CX(q[1], b) ; s ← ⟨M(Z(a))⟩", "one ancilla for each check"),
        ("CX(q[1], b) ; s ← ⟨M(Y(b))⟩", "does not measure X or Z"),
        ("for i ∈ {0..1} { tick }", "tick cannot be read here"),
        ("for i ∈ {0..max(1, 2)} { CX(q[i], b) } ; s ← ⟨M(Z(b))⟩", "cannot be read here"),
    ],
)
def test_what_cannot_be_read_like_this(text, message):
    q = program(
        f"def A (q : Surface(3)) : (q : Surface(3)) ≔ a ← |0⟩ ; b ← |0⟩ ; {text} ; return q"
    )
    with pytest.raises(ValueError, match=message):
        measured(q)


def test_the_patch_without_a_logical_qubit():
    for a, b in itertools.product((2, 4, 6), repeat=2):
        old, new = old_families.stability(a, b), codes.stability_patch(a, b)
        assert new == old and np.array_equal(new.positions, old.positions)
        assert StabilityPatch(a, b).check_matrices(StabilityPatchRound, unproved=True) == old
        q = StabilityPatchRound(a, b)
        assert not q.proof._open and not q.proof.again


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_the_triangular_color_code(d):
    """The hexagons are those of `codes.color_code`, in another order, and each row of qubits is read from the right to the
    left. There is an X check and a Z check on each of them.
    """
    own, old = Color(d).check_matrices(ColorRound, unproved=True), codes.color_code(d)
    rows = np.cumsum([0, *(d - 2 * (r // 3) - r % 3 for r in range(3 * (d // 2) + 1))])
    turned = np.concatenate([np.arange(i, j)[::-1] for i, j in itertools.pairwise(rows)])
    for new, matrix in ((own.hx, old.hx), (own.hz, old.hz)):
        assert {tuple(row) for row in new[:, turned]} == {tuple(row) for row in np.array(matrix)}
        assert len(new) == len(matrix) == 3 * (d * d - 1) // 8
    assert (own.hx == own.hz).all()
    (x, z), steps = own.schedule, range(1, 8)
    assert (x == z + (z > 0)).all() and {*x.flat} | {*z.flat} == {0, *steps}
    for step in steps:  # no qubit has two gates in one step
        assert (((x == step).sum(axis=0) + (z == step).sum(axis=0)) <= 1).all()
        assert max((x == step).sum(axis=1).max(), (z == step).sum(axis=1).max()) <= 1
    color = np.arange(len(own.hx)) * 3 // len(own.hx)
    for c in range(3):  # two hexagons of one color have no common qubit
        assert own.hx[color == c].sum(axis=0).max() == 1


@pytest.mark.parametrize("name", ["[[72,12,6]]", "[[90,8,10]]", "[[144,12,12]]", "[[288,12,18]]"])
def test_bicycle_codes_have_the_published_gates(name):
    code = bicycle(name, d=2, name="Own")  # the distance does not matter here
    assert code.check_matrices(bicycle_round(code), unproved=True) == codes.bicycle_code(name)
    assert bicycle_round(code).title == "OwnRound" and bicycle_round(code, "R").title == "R"


@pytest.mark.parametrize("name", ["[[72,12,6]]", "[[144,12,12]]"])
def test_a_bicycle_round_in_eight_steps(name):
    """The gates are the same. The ancillas of the Z checks are prepared at the end, for the next round."""
    code = bicycle(name, d=2, name="Own")
    short, long = bicycle_round(code, "A", steps=8), bicycle_round(code, "A")
    n, half = code.sheet.n, len(code.sheet.checks) // 2
    # in the short round the ancillas z come first, because they go into the program
    new = {i: i if i < n else n + (i - n + half) % (2 * half) for i in range(2 * n)}

    def gates(q, name=lambda i: i):
        found = []
        for step in str(in_stim(q)).split("TICK"):
            pairs = [
                tuple(name(t.value) for t in pair)
                for op in stim.Circuit(step)
                if op.name == "CX"
                for pair in op.target_groups()
            ]
            found += [sorted(pairs)] if pairs else []
        return found

    assert circuit(short).count("TICK") == 7 and circuit(long).count("TICK") == 8
    assert gates(short) == gates(long, new.get)


def test_a_bicycle_round_with_cz():
    """The same qubits meet in the same steps. That the results are the checks is the matter of the proof."""
    code = bicycle("[[72,12,6]]", d=2, name="Own")
    text = str(circuit(bicycle_round(code, gates="CZ")))
    assert not re.search("CX|RX|MX", text)
    steps_ = [step.split()[0] for step in text.split("TICK")]
    assert steps_ == [*"RH", *2 * ["CZ"], "H", *3 * ["CZ"], "H", *2 * ["CZ"], "H", "s[0]"]
    pairs = [
        [
            {
                t.value
                for op in stim.Circuit(step)
                if len(op.targets_copy()) == 2
                for t in op.targets_copy()
            }
            for step in str(in_stim(bicycle_round(code, gates=gates))).split("TICK")
        ]
        for gates in ("CX", "CZ")
    ]
    assert [p for p in pairs[0] if p] == [p for p in pairs[1] if p]


@pytest.mark.parametrize("options", [dict(steps=7), dict(gates="CY"), dict(gates="CZ", steps=8)])
def test_a_bicycle_round_that_does_not_exist(options):
    with pytest.raises(ValueError, match="with 8 and with 9|it is 'CX' or 'CZ'|has CX gates"):
        bicycle_round("[[72,12,6]]", **options)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("d", [2, 3])
def test_all_checks_measured_as_products(name, d):
    """For every size, and for one: the same specification as the round with ancillas."""
    code, round_, _, _ = FAMILIES[name]
    every, one = direct_round(code)(d), direct_round(code(d))
    for q in (every, one):
        assert not q.proof._open and not q.proof.again
        assert in_stim(q).num_measurements == len(code(d).sheet.checks)
    assert [str(f) for f in direct_round(code).definition.flows] == [
        str(f) for f in round_.definition.flows
    ]
    assert direct_round(code).title == f"{code.title}Checks" and one.title == every.title
    assert str(circuit(every)) == str(circuit(one))


def test_a_code_whose_number_of_checks_is_not_known():
    q = direct_round(XZZX(3), "Mixed")
    assert q.title == "Mixed" and not q.proof._open
    with pytest.raises(ValueError, match="how many checks XZZX has for every size"):
        direct_round(XZZX)


def test_other_codes_have_no_bicycle_round():
    with pytest.raises(ValueError, match="is not written as a bicycle code"):
        bicycle_round(Surface(3))
    with pytest.raises(ValueError, match="two polynomials with three terms each"):
        bicycle_round(bicycle(3, 3, "1 + x", "1 + y"))


ALL = [(r, (d,)) for _, r, _, _ in FAMILIES.values() for d in (2, 3, 4)]
ALL += [(r, ab) for _, _, _, r in FAMILIES.values() for ab in ((2, 3), (4, 3))]
ALL += [(ColorRound, (d,)) for d in (3, 5)]


@pytest.mark.parametrize("round_, numbers", ALL, ids=lambda x: getattr(x, "title", str(x)))
def test_every_round_has_a_proof(round_, numbers):
    """The search finds it, and the second checker accepts it."""
    q = round_(*numbers)
    code = next(iter(q.cases[0].codes.values()))
    assert len(q.instances) == 2 * code.sheet.k + len(code.sheet.checks)
    assert not q.proof._open and not q.proof.again


@pytest.mark.parametrize("options", [dict(steps=8), dict(steps=9), dict(gates="CZ")])
def test_a_round_of_a_bicycle_code_has_a_proof(options):
    q = bicycle_round(bicycle(6, 3, "1 + x + y", "1 + x^2 + y^2", d=2), **options)
    assert not q.proof._open and not q.proof.again


def test_a_wrong_order_of_the_gates_is_refused():
    """With the first and the last step of the X checks exchanged, the results are random."""
    text = str(SurfaceRound.definition)
    one, two = "CX(x[r, c], q[d·r + c])", "CX(x[r, c], q[d·(r − 1) + c − 1])"
    ranges = [
        f"c ∈ {over} with (r + c) % 2 = 1 {{ {gate}"
        for over, gate in (("{0..d − 1}", one), ("{1..d}", two))
    ]
    assert all(text.count(part) == 1 for part in ranges)
    swapped = text.replace(ranges[0], "?").replace(ranges[1], ranges[0]).replace("?", ranges[1])
    q = program(swapped)(3)
    assert q.proof._open
    with pytest.raises(ValueError, match="random"):
        Surface(3).check_matrices(q, unproved=True).memory(2)
    # and a gate that is missing
    q = program(text.replace(ranges[1], ranges[1].replace("{1..d}", "{2..d}")))(3)
    assert q.proof._open
    with pytest.raises(ValueError, match="does not measure the checks"):
        Surface(3).check_matrices(q, unproved=True)


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("many", [1, 2, 4])
def test_rounds_make_the_old_memory_circuit(name, many):
    """R on the data, some written rounds, and M on the data: the same operations in every time step, the same results in
    the same order, and the mark of the round at the same place.
    """
    code, own, _, _ = FAMILIES[name]
    n, old = code(3).sheet.n, getattr(old_families, name)(3, 3)
    data = " ".join(map(str, range(n)))
    new = stim.Circuit(f"R {data}") + in_stim(own(3)) * many + stim.Circuit(f"M {data}")
    assert steps(new) == steps(old.memory(many, common_readout=True))
    assert steps(marked(new, range(n))) == steps(old.memory(many, common_readout=True, marks=True))


BEGIN = """
def Row (d : ℕ) (a : 𝒬) : (q : Surface(d)[?]) ⊨ X(a) ↦ X̄(q), LINE1 ↦ S[i](q) | i ∈ {(d² − 1)/2..d² − 2} ≔
  q[0] ← a ; for j ∈ {1..d² − 1} { q[j] ← |0⟩ } ; for j ∈ {1..d − 1} { CX(q[0], q[j]) } ; return q
"""


def test_a_memory_begins_with_the_injection_of_a_state():
    row = program(BEGIN.replace("LINE", "Z(a) ↦ Z̄(q), "), Surface=Surface)
    assert not row(3).proof._open
    of = memory_program(SurfaceRound, begin=row)
    assert "a ← |0⟩ ;\n  q ← Row(d, a) ;" in of.text and "L ← Surface(d).Z̄(m)" in of.text
    assert not of(3, 2).proof._open
    ours, old = (x(3, 2).trial(unproved=True).circuit() for x in (of, memory_program(SurfaceRound)))
    assert (ours.num_detectors, ours.num_observables) == (old.num_detectors, old.num_observables)
    line = "Z(a) ↦ ∏ i ∈ {0..d − 1}, Z(q[d·i]), "
    of = memory_program(SurfaceRound, begin=program(BEGIN.replace("LINE", line), Surface=Surface))
    assert "u[i + 1] ← u[i] ⊕ m[d·i]" in of.text and not of(3, 2).proof._open
    with pytest.raises(ValueError, match=r"needs the line Z\(a\) ↦"):
        memory_program(SurfaceRound, begin=program(BEGIN.replace("LINE", ""), Surface=Surface))


@pytest.mark.parametrize("basis", "XZ")
def test_the_injection_has_one_proof_for_every_number_of_rounds(basis):
    """The checks that are known after the injection are those of Z. For a memory of Z̄ these are the ones that the last results give, too."""
    row = program(BEGIN.replace("LINE", "Z(a) ↦ Z̄(q), "), Surface=Surface)
    of = memory_program(SurfaceRound, basis, begin=row)
    for many in (2, 5):
        q = of(3, many)
        assert not q.proof._open and not q.proof.again
        text = str(q.proof._written)
        assert "basis := [4, 5, 6, 7]" in text if basis == "Z" else "basis := [0, 1, 2, 3]" in text
        assert ("known := [4, 5, 6, 7]" in text) == (basis == "X")


def test_the_injection_goes_into_a_block_with_the_same_checks():
    text = BEGIN.replace("LINE", "Z(a) ↦ Z̄(q), ").replace("Surface", "Color")
    with pytest.raises(ValueError, match=r"Color\(d\) has other checks than Surface\(d\)"):
        memory_program(SurfaceRound, begin=program(text, Color=Color))


def test_a_program_on_other_qubits():
    row = program(BEGIN.replace("LINE", "Z(a) ↦ Z̄(q), "), Surface=Surface)(3)
    to, old = [8, 0, 1, 2, 3, 4, 5, 6, 7], in_stim(row)
    (own,) = row.cases
    row.__dict__["cases"] = (own.moved(to),)
    moved = stim.Circuit()
    for ins in old:
        moved.append(ins.name, [to[t.value] for t in ins.targets_copy()], ins.gate_args_copy())
    assert steps(in_stim(row)) == steps(moved) != steps(old)


@pytest.mark.parametrize("schedule", [True, False])
def test_a_round_for_any_schedule(schedule):
    old = codes.surface_code(3)
    q = checks_round(Surface(3), old.schedule if schedule else None)
    assert not q.proof._open and not q.proof.again and q.title == "SurfaceRound"
    made = Surface(3).check_matrices(q, unproved=True)
    assert made == (old if schedule else codes.CheckMatrices(old.hx, old.hz, made.schedule))
    if schedule:
        assert steps(in_stim(q)) == steps(in_stim(SurfaceRound(3)))
    else:
        assert made.schedule[0].max() < made.schedule[1][made.schedule[1] > 0].min()


def test_a_round_needs_checks_with_one_letter():
    with pytest.raises(ValueError, match="has X and Z: write its round as a text"):
        checks_round(XZZX(3), None)
    with pytest.raises(ValueError, match="has X and Z, so it is in none"):
        XZZX(3).check_matrices(unproved=True)
    assert Surface(3).check_matrices(unproved=True).schedule is None


@pytest.mark.parametrize(
    "text, message",
    [
        ("q ← B(q)", "does not measure the checks of Surface"),
        ("b ← |0⟩ ; H(b)", "H is no CX between an ancilla and a data qubit"),
        ("b ← |0⟩ ; CX(q[0], b) ; CX(b, q[1])", "CX in two directions"),
        ("b ← |0⟩ ; CX(q[0], b) ; CX(q[0], b)", "twice with one qubit"),
    ],
)
def test_programs_that_are_no_round(text, message):
    q = program(
        f"def B (q : Surface(3)) : (q : Surface(3)) ≔ skip def A (q : Surface(3)) : (q : Surface(3)) ≔ {text}"
    )
    with pytest.raises(ValueError, match=message):
        Surface(3).check_matrices(q, unproved=True)
    with pytest.raises(ValueError, match="one block with 16 qubits"):
        Surface(4).check_matrices(q, unproved=True)


def test_the_status_of_a_family_of_programs():
    assert str(SurfaceRound).endswith(
        "-- each d has a proof of its own, such as SurfaceRound(d=3).proof"
    )
    assert "each a and b has a proof of its own" in SurfaceRectangleRound.brief
    assert set(rounds._ROUNDS) <= set(program("def A : () ≔ skip").library)
    q = program("def A (q : Surface(3)) : (q : Surface(3), s : 𝔹^8) ≔ q, s ← SurfaceRound(3, q)")
    assert in_stim(q) == in_stim(SurfaceRound(3))


def test_one_line_of_a_large_proof():
    """`line` shows the derivation of one line."""
    q = SurfaceRound(3)
    assert q.proof.line(0).strip().startswith(
        "X̄(q) ↦ X̄(q)"
    ) and "S[7](q) ↦ (−1)^s[7]" in q.proof.line(9)
