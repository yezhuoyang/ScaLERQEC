"""The small file with the ways of a lower end: all other data for Lean follow from it."""

import pytest

from scalerqec import SI1000NoiseModel
from scalerqec.certify._walks import data, find_walks
from scalerqec.certify._walks.numbers import long_numbers
from scalerqec.certify._walks.ways import read_ways, ways

from .test_walks import after_surgery, surface


def everything(table, limits):
    with long_numbers():
        return [*data.lines(table, limits, table.route.ruler), *data.large(table, limits)]


def circuits():
    yield "stim", surface(3, 2), {}
    yield "x", surface(3, 1, 3e-3, "x"), {}
    yield "every", surface(3, 2), {"every": True}
    yield "weak", surface(3, 2, 1e-5), {"ratio": (5, 4)}
    yield "strong", surface(3, 1, 1e-2), {"loss": 0}
    yield "si1000", SI1000NoiseModel(1e-3).apply(surface(3, 2, 0)), {}
    yield "surgery", after_surgery(2), {}


@pytest.mark.parametrize(
    ("circuit", "options"), [pytest.param(c, o, id=n) for n, c, o in circuits()]
)
def test_the_rest_follows(circuit, options):
    """The same data, number by number, and a file that is much smaller."""
    walks = find_walks(circuit, **options)
    text = list(ways(walks.table))
    table, limits = read_ways("\n".join(text).split("\n"))
    now, then = everything(walks.table, walks.limits), everything(table, limits)
    assert now == then
    assert table.bound == walks.exact
    assert 500 * sum(map(len, text)) < sum(map(len, now))


def test_other_weights():
    """The weights are in the file, and a smaller one gives a smaller lower end. Whether a weight is
    allowed is not checked here but by Lean."""
    walks = find_walks(surface(3, 1))
    text = list(ways(walks.table))
    last = text[-1].split(" ")
    path, _, weights = last[-1].partition(":")
    lane, low, high = weights.split(".")
    last[-1] = f"{path}:{lane}.{int(low, 16) // 2:x}.{int(high, 16) // 2:x}"
    table, _ = read_ways([*text[:-1], " ".join(last)])
    assert 0 < table.bound < walks.exact
    # the runs to one door have an order
    i = next(i for i, line in enumerate(text) if line.startswith("to ") and line.count(":") > 1)
    words = text[i].split(" ")
    turned = " ".join([*words[:4], *reversed(words[4:])])
    with pytest.raises(ValueError, match="order"):
        read_ways([*text[:i], turned, *text[i + 1 :]])


def test_shares_are_not_in_the_file():
    walks = find_walks(surface(3, 1), every=True, shared=True)
    with pytest.raises(ValueError, match="shares"):
        list(ways(walks.table))
