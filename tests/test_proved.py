"""The catalogue of what is proved: `scalerqec.proved`."""

import re

import pytest

from scalerqec import decoders, diagram, proved
from scalerqec.language import hoare
from scalerqec.tasks import attempt

ALL = proved.every()


def test_every_entry_says_what_it_is():
    assert {x.kind for x in ALL} == set(proved.KINDS)
    for x in ALL:
        assert x.name and x.about and x.says and x.covers, x
        assert x.status.startswith("Lean 4.") or x.kind in ("rule", "form"), x
    # two papers can use the same theorem, and `about` says which paper it is
    assert len({(x.kind, x.name, x.says, x.about) for x in ALL}) == len(ALL)


def test_every_decoder_and_every_rule_is_there():
    made = {
        name
        for name in decoders.__all__
        if name not in proved._DECODERS
        and callable(what := getattr(decoders, name))
        and not isinstance(what, type)
    }
    assert made == {"decoder", "ours", "outside", "with_heralds"}, (
        "add the new decoder to proved._DECODERS"
    )
    assert set(hoare.TABLE) <= {x.name for x in ALL if x.kind == "rule"}


@pytest.mark.parametrize(
    "entry",
    [x for x in ALL if x.use.startswith("from ") and "circuit" not in x.use],
    ids=lambda x: x.name,
)
def test_the_python_of_an_entry_runs(entry):
    *lines, last = entry.use.split("; ")
    names = {}
    exec("\n".join(lines), names)
    if last.startswith("from "):
        exec(last, names)
    elif entry.kind not in ("program", "form") and not entry.name.startswith(
        "bicycle"
    ):  # they need more, or take seconds
        assert eval(last, names) is not None


@pytest.mark.parametrize(
    ("words", "kind", "name"),
    [
        ("pymatching", "decoder", "Matching"),
        ("union find", "decoder", "UnionFind"),
        ("BP+OSD", "decoder", "BpOsd"),
        ("a decoder for the fewest errors", "decoder", "Fewest"),
        ("steane code", "code", "Color"),
        ("[[72,12,6]]", "code", "bicycle [[72,12,6]]"),
        ("toric code", "code", "Toric"),
        ("syndrome extraction round with CZ", "program", "SurfaceRoundCZ"),
        ("lattice surgery error rate", "rate", "surgery-ZZ-d3"),
        ("SI1000 distance 5", "rate", "SI1000-d5"),
        ("surface memory for all p", "curve", "surface_memory(3)"),
        ("one theorem for every distance", "curve", "every_surface_memory()"),
        ("SI1000 every distance", "curve", "every_surface_memory(SI1000NoiseModel)"),
        ("15-to-1 distillation", "paper", "Fifteen_to_one"),
        ("error rate of my own circuit", "form", "memory_rate"),
        ("SI1000 noise model", "noise", "SI1000"),
        ("phase flips noise", "noise", "PhaseFlips"),
        ("post-selection", "form", "kept_rate"),
        ("union bound for two events", "rule", "H-union"),
        ("H-promise", "rule", "H-promise"),
    ],
)
def test_the_first_answer_is_the_right_one(words, kind, name):
    found = proved.find(words)
    assert (found[0].kind, found[0].name) == (kind, name), found


def test_words_that_nothing_is_proved_about_are_named():
    found = proved.find("flux capacitor")
    assert not found and found.unknown == ("flux", "capacitor")
    assert "Nothing here is about 'flux' or 'capacitor'." in str(found.text)
    some = proved.find("union find on a flux")
    assert some[0].name == "UnionFind" and some.unknown == ("flux",)


def test_a_kind_alone_gives_all_of_it():
    assert [x.name for x in proved.find(kind="curve")] == [
        *(
            f"surface_memory({d}{of})"
            for of in ("", ", weights='balanced'")
            for d in (3, 5, 7, 9, 11)
        ),
        "every_surface_memory()",
        "every_surface_memory(SI1000NoiseModel)",
    ]
    with pytest.raises(ValueError, match="kind must be one of"):
        proved.find(kind="lemma")


def test_a_statement_by_its_name():
    x = proved.of("blossom")
    assert "∀ T, ∂T = s → weight(C) ≤ weight(T)" in x.says and "holds for" in str(x)
    assert re.search(r"use +from scalerqec import decoders; decoders.blossom\(\)", str(x))
    with pytest.raises(KeyError, match="Perhaps Blossom"):
        proved.of("Blosom")


def test_the_same_for_agents():
    found = attempt("proved", {"what": "union find"})
    assert found["entries"][0]["name"] == "UnionFind" and "says" not in found["entries"][0]
    assert found["unknown"] == [] and "decoders.union_find()" in found["text"]
    one = attempt("proved", {"name": "H-union"})
    assert "ℙ[A ∨ B] ≤ a + b" in one["entry"]["says"]
    assert "Perhaps Blossom" in attempt("proved", {"name": "Blosom"})["error"]


@pytest.mark.parametrize("kind", ["decoder", "code", "program", "noise"])
def test_what_an_entry_is_about_can_be_loaded_and_drawn(kind):
    some = [x for x in ALL if x.kind == kind and not x.use.startswith("https:")]
    loaded = [x.load() for x in some]
    assert len({id(x) for x in loaded}) == len(some)
    assert some[0].diagram().title == diagram(loaded[0]).title
    assert some[0].name in some[0]._repr_html_()


@pytest.mark.parametrize("name", ["H-union", "Perfect3"])
def test_a_statement_has_nothing_to_load(name):
    with pytest.raises(ValueError, match=f"{name} .* can't be loaded by its name. See "):
        proved.of(name).load()
