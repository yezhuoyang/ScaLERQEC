"""Both ends of a rate of the color code for the matching decoder of 2404.07482: the numbers that Lean gets, against all sets of errors and the program."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import s2404_07482 as study  # noqa: E402
from p2404_07482 import ABOUT, THEOREMS  # noqa: E402

from scalerqec import decoders  # noqa: E402
from scalerqec.claims.schemes import colored  # noqa: E402
from scalerqec.decoder_language import WrittenProgram  # noqa: E402


def all_sets(weights):
    """What each set of these errors flips, and its weight."""
    sets = np.arange(1 << len(weights))
    flips, weight = np.zeros_like(sets), np.zeros_like(sets)
    for k, (v, w) in enumerate(weights.items()):
        flips ^= (sets >> k & 1) * v
        weight += (sets >> k & 1) * w
    return flips, weight


def allowed(of):
    """The possible answers for each d, from all sets of errors, word by word as the promise says it."""
    flips, weight = all_sets(of.errors)
    d, sign = flips & (1 << of.m) - 1, flips >> of.m
    masks = [sum(1 << i for i in range(of.m) if i % 3 != a) for a in range(3)]
    # what is left of each error without the color a, as a set of pairs
    left = []
    for a, pairs in enumerate(of.pairs):
        number = {x: 1 << k for k, x in enumerate(pairs)}
        sets = np.arange(len(flips))
        found = np.zeros_like(sets)
        for k, v in enumerate(of.errors):
            found ^= (sets >> k & 1) * number.get(v & masks[a], 0)
        left.append(found)
    out = []
    for s in range(1 << of.m):
        values = []
        for a, pairs in enumerate(of.pairs):
            some, heavy = all_sets(pairs)
            fits = np.flatnonzero(some == s & masks[a])
            values.append(set())
            for e in fits[heavy[fits] == heavy[fits].min()]:
                v = np.flatnonzero((d == s) & (left[a] == e))
                least = weight[v].min()
                values[a] |= {(int(least), int(c)) for c in sign[v[weight[v] == least]]}
        out.append(
            {c for x in values for w, c in x if all(any(w <= u for u, _ in y) for y in values)}
        )
    return out


def likely(of):
    """How likely each d is with each sign of Z̄(q)."""
    chance = np.zeros(2 << of.m)
    chance[0] = 1
    for v in of.outcomes:
        chance = (1 - float(of.p)) * chance + float(of.p) * chance[np.arange(len(chance)) ^ v]
    return chance.reshape(2, -1)


def answers(of, shots):
    """What the program answers for these d."""
    text = Path(colored.__file__).with_name("color_matching.decoder").read_text(encoding="utf-8")
    program = WrittenProgram(decoders.decoder(text).compile(unproved=True), of.graph)
    bits = np.zeros((len(shots), of.graph.detectors), np.uint8)
    bits[:, : of.m] = np.asarray(shots)[:, None] >> np.arange(of.m) & 1
    out, refused, _ = program._run(np.packbits(bits, axis=1, bitorder="little"), 1)
    assert not refused.any()
    return [int.from_bytes(row.tobytes(), "little") for row in out]


def test_the_ends_are_those_of_the_promise():
    of = THEOREMS[3, 0.08]
    every, chance = allowed(of), likely(of)
    low = sum(chance[l, s] for s, x in enumerate(every) for l in (0, 1) if l not in x)
    high = sum(chance[l, s] for s, x in enumerate(every) for l in (0, 1) if x != {l})
    assert of.ends == pytest.approx((low, high), rel=1e-12)
    assert of.low < low <= high < of.high


def test_the_program_keeps_the_promise():
    of = THEOREMS[3, 0.08]
    got = answers(of, range(1 << of.m))
    assert all(c in x for c, x in zip(got, allowed(of), strict=True))
    chance = likely(of)
    rate = sum(chance[1 - c, s] for s, c in enumerate(got))
    assert of.low < rate < of.high


@pytest.mark.parametrize("labels", [(5, 0.02), (5, 0.05)])
def test_the_program_keeps_the_promise_for_a_larger_code(labels):
    """For d = 5, on some of the 2¹⁸ patterns of detectors."""
    of, some = THEOREMS[labels], np.random.default_rng(5).integers(1 << 18, size=300)
    one, two = of.layers
    for s, c in zip(some, answers(of, some), strict=True):
        kinds = one.kinds[one.which[s & 511]], two.kinds[two.which[s >> 9]]
        assert c in colored.possible(*kinds)


def test_one_round_by_hand():
    """What the page says about d = 3: a lightest error for each value of the three Z checks, over all sets of the seven flips."""
    faces, p, right = (0b0011110, 0b0101011, 0b1111000), 0.08, {}
    for x in sorted(range(1 << 7), key=int.bit_count):
        right.setdefault(tuple((x & f).bit_count() % 2 for f in faces), x)
    r = sum(
        p ** x.bit_count() * (1 - p) ** (7 - x.bit_count())
        for x in range(1 << 7)
        if ((x ^ right[tuple((x & f).bit_count() % 2 for f in faces)]) & 0b111).bit_count() % 2
    )
    assert f"r = {r:.8f}" in ABOUT.says and f"= {2 * r * (1 - r):.8f}" in ABOUT.says
    assert THEOREMS[3, 0.08].low < 2 * r * (1 - r) < THEOREMS[3, 0.08].high


@pytest.mark.parametrize("labels", THEOREMS)
def test_exact_weights_allow_the_same_answers(labels, monkeypatch):
    """The paper does not round the weights. With weights that are 1024 times finer the same answers are possible, for every d."""
    of, (d, _) = THEOREMS[labels], labels
    monkeypatch.setattr(colored, "SCALE", colored.SCALE << 10)
    fine = colored.Colored("Fine", d, of.p)
    layers = [Counter(zip(a.which, b.which, strict=True)) for a, b in zip(of.layers, fine.layers)]
    (one, two), (first, second) = of.layers, fine.layers
    for k, u in layers[0]:
        for l, v in layers[1]:
            rounded = colored.possible(one.kinds[k], two.kinds[l])
            assert colored.possible(first.kinds[u], second.kinds[v]) == rounded


@pytest.mark.parametrize("labels", THEOREMS)
def test_pymatching_gives_answers_that_the_promise_allows(labels):
    """Algorithm 1 of the paper with PyMatching, as in the study, for every d."""
    (d, p), of = labels, THEOREMS[labels]
    model = study.bit_flips(d).circuit(noise=study.flips(p)).detector_error_model()
    h, faces = of.m // 2, of.m // 6
    # the study has the checks of the color 0 first, then those of the color 1 and of the color 2
    place = [h * (k // h) + 3 * (k % h % faces) + k % h // faces for k in range(of.m)]
    every = np.arange(1 << of.m)
    # and it measures all checks once more at the end, where no error is left
    shots = np.zeros((len(every), of.m + h), np.uint8)
    shots[:, : of.m] = every[:, None] >> np.array(place) & 1
    answers = study.ConcatenatedMatching(d, "Z", model).decode_batch(shots)[:, 0]
    one, two = of.layers
    which = np.array(one.which)[every & (1 << h) - 1], np.array(two.which)[every >> h]
    allowed = np.array(
        [[[c in colored.possible(a, b) for c in (0, 1)] for b in two.kinds] for a in one.kinds]
    )
    assert allowed[which[0], which[1], answers].all()
    chance = likely(of)
    assert float(of.low) < chance[1 - answers, every].sum() < float(of.high)


@pytest.mark.parametrize("labels", THEOREMS)
def test_the_published_numbers(labels):
    """The ends and the 99 % interval of the paper have values in common."""
    d, p = labels
    file = json.loads((FOLDER / "published" / "2404.07482.json").read_text(encoding="utf-8"))
    (item,) = (x for x in file["items"] if x["name"] == "Bit flips")
    (point,) = (x for x in item["points"] if (x["d"], x["p"]) == (d, p))
    of = THEOREMS[labels]
    assert point["low"] < of.high and of.low < point["high"]
    assert (of.d, float(of.p)) == labels


@pytest.mark.parametrize("labels", THEOREMS)
def test_all_errors_weigh_the_same(labels):
    """So a lightest set is a smallest one. The file has the proof of it, and the theorem says it with smallest sets."""
    of = THEOREMS[labels]
    (one,), (part,) = {*of.errors.values()}, {w for pairs in of.pairs for w in pairs.values()}
    text = of.whole(of.code)
    assert f"theorem even : colored.even {one} {part} = true" in text
    assert "with\n  c = L(V[a]) for a color a with the least |V[a]| of the three colors" in of.spec
    assert "weigh" not in of.spec and "HoldsForSmallest" in text


def test_how_far_the_samples_are_from_the_ends():
    """What the page says about the published numbers: all three are a little below the lower end, and their own error is larger."""
    file = json.loads((FOLDER / "published" / "2404.07482.json").read_text(encoding="utf-8"))
    points = {
        (x["d"], x["p"]): x for i in file["items"] if i["name"] == "Bit flips" for x in i["points"]
    }
    some = [(points[labels], float(of.low)) for labels, of in THEOREMS.items()]
    assert [round(100 * (1 - x["value"] / low), 2) for x, low in some] == [0.08, 0.29, 0.13]
    assert [round(100 * (1 - x["low"] / x["value"]), 1) for x, _ in some] == [0.5, 3.8, 3.8]
    assert (
        "0.08, 0.3 and 0.13 % below the lower ends" in ABOUT.says
        and "±0.5, ±3.8 and ±3.8 %" in ABOUT.says
    )
