"""The lower ends of `surface_memory` that allow other errors: their records, their tables, and Lean on them."""

import re
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import LeanError, surface_memory
from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean
from scalerqec.certify._others import ERRORS, LEAST, Digits, Others, Table, gap, hush, tables
from scalerqec.claims.schemes.every_round import memory_curve

ALL = [(d, x) for d in (3, 5, 7, 9, 11) for x in surface_memory(d).others]
IDS = [f"{d}, {x.limit}" for d, x in ALL]


def test_the_records_are_there():
    limits = {d: [x.limit for x in surface_memory(d).others] for d in (3, 5, 7, 9, 11)}
    assert limits[7] == limits[9] == [Fraction(1, 1000), Fraction(1, 2000)]
    assert limits[11] == [Fraction(1, 2000)]
    for d, x in ALL:
        assert x.limit <= surface_memory(d).limit and x.memory and x.seconds
    # only the program with these weights has them, and no theorem about other decoders takes them
    assert not surface_memory(7, weights="balanced").others and not memory_curve(7).curve.others
    alone = replace(surface_memory(7), others=())
    assert memory_curve(7).at("1/1000") == alone.at(1e-3) != surface_memory(7).at(1e-3)


@pytest.mark.parametrize("d, x", ALL, ids=IDS)
def test_the_end_is_the_formula(d, x):
    one, h = surface_memory(d), (d + 1) // 2
    each, less = one.sets
    for p in (x.limit, x.limit / 3, Fraction(1, 10**6)):
        for r in (d, 10 * d):
            rest = (1 - x.ways * (r + 1) * p) * (each * (r + 1) - less)
            rest -= (r + 1) * (x.spoiled * p + x.lost)
            q = float(p)
            quiet = (1 - (8 * q / 15) ** 2) ** (4 * d * (d - 1) * r) * (1 - 2 * q * q / 3) ** (
                2 * d * d
            )
            quiet *= (1 - q / (15 - 58 * q)) ** x.near * (1 - 58 * q / 15) ** h
            low, high = one.at(p, r)
            assert np.isclose(float(x.at(d, one.sets, p, r)), quiet * q**h * float(rest))
            assert x.at(d, one.sets, p, r) <= low < high
    exact = p**h * rest
    for y, n in hush(d, r, x.near, p):
        exact *= y**n
    assert exact * (1 - Fraction(1, 10**15)) <= x.at(d, one.sets, p, r) <= exact


def test_where_it_says_nothing():
    d, x = ALL[0]
    one = surface_memory(d)
    assert x.at(d, one.sets, x.limit, 99_999) == 0 < one.at(x.limit, 99_999)[0]
    for p, others in ((x.limit, one.others), (x.limit * Fraction(101, 100), ())):
        if p <= one.limit:
            assert one.at(p)[0] == replace(one, others=others).at(p)[0]


def test_both_ends_are_closer():
    """At p = 1/1000 and 1/2000, with d and 10 d rounds."""
    for d, most in ((7, (16, 12, 5, 4.5)), (9, (52, 32, 8, 7))):
        one, i = surface_memory(d), 0
        for p in (Fraction(1, 1000), Fraction(1, 2000)):
            for r in (d, 10 * d):
                low, high = one.at(p, r)
                assert high / low < most[i] < high / replace(one, others=()).at(p, r)[0]
                i += 1
    one, p = surface_memory(11), Fraction(1, 2000)
    for r, most, before in ((11, 12.5, 95), (110, 10.5, 123)):
        low, high = one.at(p, r)
        assert high / low < most < before < high / replace(one, others=()).at(p, r)[0]


@pytest.mark.parametrize("d, x", ALL, ids=IDS)
def test_it_can_be_read(d, x):
    one = surface_memory(d)
    formula = x.formula(d, one.sets)
    assert f"≥ {formula} }}     for r ≥ {d} and p ≤ {x.limit}\n      F = {x.quiet(d)}\n" in str(one)
    # the last line is printed by Lean
    assert x.steps[-1].rule == "H-differ"
    assert x.steps[-1].formula == f"ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ {formula}"
    shown = one.derivation()
    assert "ℙ[∀ C, ∂C = s ∧ C is lightest → L(C) ≠ L(T)]" in shown
    for unread in ("let", "Differs", "⋯", "hush", "↑", "fun "):
        assert unread not in shown
    for y in (x.ways, x.spoiled, x.lost):
        text = curves._shown(y)
        assert text in formula
        digits, _, power = text.partition("·10")
        up = int(power.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")) or 0)
        assert Fraction(digits) * Fraction(10) ** up == y


@pytest.mark.parametrize("p, shots", [(1e-3, 60_000)])
def test_samples_of_a_long_memory_fit(p, shots):
    """No sample is in a bound. This compares the theorem with the circuit and the decoder that a user has."""
    one, rounds = surface_memory(5), 50
    memory = codes.surface_code(5).memory(rounds, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(p).apply(memory)
    decoder = one.decoder(circuit.detector_error_model(decompose_errors=True))
    fired, flipped = circuit.compile_detector_sampler(seed=5).sample(
        shots, separate_observables=True
    )
    rate = (decoder.decode_batch(fired) != flipped).any(axis=1).mean()
    error = 4 * np.sqrt(rate / shots)
    low, high = map(float, one.at(p, rounds=rounds))
    assert low <= rate + error and rate - error <= high


# the tables


def with_one_error(d: int, goal: tuple[int, int, int], n: int) -> np.ndarray:
    """All arcs with one error to this place, added up one by one: the fees of those that lose at most -13, -12, … units."""
    far, layers = d - 2, 21
    side = np.arange(-far, far + 1)
    grid = np.stack(np.meshgrid(side, side, np.arange(-layers, layers + 1), indexing="ij"))
    here = grid.reshape(3, -1)
    first, sums = gap(*here), np.zeros(n)
    for step, (weight, fee) in ERRORS.items():
        for sign in (1, -1):
            rest = np.array(goal)[:, None] - here - sign * np.array(step)[:, None]
            last = gap(*rest)
            fine = (abs(rest[:2]) <= far).all(0) & (first >= 7) & (last >= 7)
            lost = first[fine] + last[fine] - weight + LEAST
            sums += fee * np.bincount(lost[lost < n], minlength=n)
    return sums.cumsum()


@pytest.mark.parametrize("goal", [(0, 0, 0), (1, 0, 1), (3, 1, 2)])
def test_a_table_has_all_arcs(goal):
    """For very small p, arcs with one error are nearly all."""
    of, n = Table(5, 15 * 10**7, Digits(), side=False), 40
    at = slice(of.rows_from, of.rows_from + n)
    found = of.found[of.place(*goal), at] / 2.0**of.digits.unit
    own = with_one_error(5, goal, n)
    assert own[-1] > 1000 and own[0] == 0
    # the program divides by a little less
    more = of.num * of.den / 2**30
    assert (found >= own).all() and (found <= own * more * 1.001 + 1).all() and more < 1.2
    # and more of them with more noise
    more = Table(5, 15_000, Digits(), side=False)
    assert (more.found[more.place(*goal), at] / 2.0**more.digits.unit >= found).all()


def test_the_rows_are_bounds():
    of, n = Table(5, 15_000, Digits(), side=False), 40
    rows = of.between(4, n)
    at = slice(of.rows_from, of.rows_from + n)
    for x, row in enumerate(rows):
        assert len(row) == n and row == sorted(row)
        assert (np.array(row) >= of.found[of.place(x, 0, x), at]).all()


def test_no_table_for_too_much_noise():
    with pytest.raises(ValueError, match="has no end at p = 0.005"):
        tables(5, Fraction(1, 200), Digits())
    with pytest.raises(ValueError, match="needs more turns"):
        tables(5, Fraction(1, 1000), Digits(turns=3))
    with pytest.raises(ValueError, match="more than 8 binary digits"):
        tables(5, Fraction(1, 1000), Digits(word=8))
    with pytest.raises(ValueError, match="more than 90 binary digits"):
        tables(5, Fraction(1, 1000), Digits(middle=90))


# without Lean: what the search makes of the sums that Lean gives


def test_the_end_from_the_sums(monkeypatch):
    one = surface_memory(5)

    def numbers(term, before=""):
        assert "def store" in before or "Tube" in term
        return [2**20 * 15**3 * 7000, 15**3 * 40] if "adds" in term else [6337]

    monkeypatch.setattr(curves, "numbers", numbers)
    x = curves.search_other(one, Fraction(1, 1000))
    assert (x.near, x.limit) == (6337, Fraction(1, 1000))
    assert 7_000_000 < x.spoiled <= 7_001_000 and 40 < x.lost <= Fraction(4001, 100)
    p = x.limit
    assert (
        0
        <= x.ways * p - p**3 * sum(a * p**i for i, a in enumerate(one.coefficients))
        < 1e-3 * x.ways * p
    )
    text = one.text_of(x)
    for part in ("6337", str(int(x.spoiled)), "theorem others_derived", "memory_others"):
        assert part in text
    with pytest.raises(ValueError, match="only for the weights 'uneven'"):
        curves.search_other(surface_memory(5, weights="balanced"), Fraction(1, 1000))


def test_a_proof_that_uses_other_axioms_is_none(monkeypatch):
    one, x = surface_memory(ALL[0][0]), ALL[0][1]

    def compile_file(folder, name, **_):
        assert (folder / f"{name}.lean").read_text(encoding="utf-8") == one.text_of(x)
        return SimpleNamespace(messages=["'others' depends on axioms: [sorryAx]"], seconds=1)

    monkeypatch.setattr(lean, "compile_file", compile_file)
    with pytest.raises(LeanError, match="other axioms: .*sorryAx"):
        curves.prove_other(one, x)


def test_the_sum_in_parts(monkeypatch):
    """For d = 11 the sum over all sets is in eight theorems, and each large theorem has its own file."""
    one = surface_memory(11)
    (x,) = one.others
    assert x.digits.parts == len(x.pieces) == 8
    harm, lost = (sum(column) for column in zip(*x.pieces, strict=True))
    # what the end has is a little more than what Lean has counted
    for number, sums in ((x.spoiled * x.limit * 2**curves.KEPT, harm), (x.lost, lost)):
        assert 0 <= number * 15**6 - sums < number * 15**6 / 1000
    text = one.text_of(x)
    files = curves._apart(text)
    large = ["counted", "spans", "near", *(f"words_{q}" for q in range(8))]
    assert [*files] == ["Tables", *(f"Check_{name}" for name in large), "Curve"]
    names = re.findall(r"^theorem (\w+)", text, re.MULTILINE)
    own = {m: re.findall(r"^theorem (\w+)", t, re.MULTILINE) for m, t in files.items()}
    assert sorted(sum(own.values(), [])) == sorted(names) and own["Tables"] == []
    assert all(own[f"Check_{name}"] == [name] for name in large)
    assert all(f"\nimport {module}\n" in files["Curve"] for module in [*files][:-1])
    assert "".join(files.values()).count("def store") == 1 and "def store" in files["Tables"]
    # the search asks for one part after the other
    asked = []

    def numbers(term, before=""):
        asked.append(term)
        return [10**6, 0] if "adds" in term else [6337]

    monkeypatch.setattr(curves, "numbers", numbers)
    found = curves.search_other(surface_memory(5), Fraction(1, 1000), Digits(parts=4))
    assert found.pieces == ((10**6 + 1, 0),) * 4
    assert [f" 4 {q})" in asked[q] for q in range(4)] == [True] * 4 and len(asked) == 5


# with Lean


@pytest.fixture(scope="module")
def smallest() -> tuple[curves.RateCurve, Others]:
    d, x = ALL[0]
    return surface_memory(d), x


def test_lean_proves_it_again(library, smallest):
    one, x = smallest
    again = curves.prove_other(one, x)
    assert (again.steps, again.lean) == (x.steps, x.lean)


def test_the_search_finds_what_is_recorded(library, smallest):
    one, x = smallest
    found = curves.search_other(one, x.limit)
    for name in ("limit", "near", "ways", "spoiled", "lost", "digits"):
        assert getattr(found, name) == getattr(x, name)


def test_lean_proves_it_in_parts(library, smallest):
    one, x = smallest
    found = curves.search_other(one, x.limit, x.digits._replace(parts=2))
    assert len(found.pieces) == 2 and (found.spoiled, found.lost) == (x.spoiled, x.lost)
    assert curves.prove_other(one, found).steps == x.steps


@pytest.mark.parametrize("name", ["near", "ways", "spoiled", "lost", "limit"])
def test_lean_refuses_what_does_not_follow(library, tmp_path, name):
    """One of the numbers is 1 % better than the one in the theorem, and the tables stay as they are."""
    d, x = next((d, x) for d, x in ALL if name != "lost" or x.lost)
    one = surface_memory(d)
    better = {"near": x.near - 1, "limit": x.limit * Fraction(101, 100)}.get(
        name, getattr(x, name) * Fraction(99, 100)
    )
    text = one.text_of(replace(x, **{name: better}) if name != "limit" else x)
    if name == "limit":
        text = text.replace(f"/ b ≤ {curves._text(x.limit)}", f"/ b ≤ {curves._text(better)}")
    (tmp_path / "Curve.lean").write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(LeanError):
        lean.compile_file(tmp_path, "Curve")
