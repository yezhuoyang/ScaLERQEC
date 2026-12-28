"""Numba compiles these functions. Compiled, and as the Python that they are written in, they give the same.

It is also how a debugger and the coverage can look into them.
"""

import numpy as np
import pytest

pytest.importorskip("numba")

from scalerqec import hypergraph
from scalerqec.certify import _fewest as fewest
from scalerqec.certify._model import read_circuit
from scalerqec.certify._strip import edge_prices

from .test_certify.circuits import NOISE, strip_of
from .test_decoders.small import every_row
from .test_decoders.test_hypergraph import random_graph


def in_python(module, run, monkeypatch):
    """What ``run`` gives if nothing of the module is compiled, and which of these functions it called."""
    called = set()

    def noted(name, python):
        def function(*given):
            called.add(name)
            return python(*given)

        return function

    compiled = {name: f for name, f in vars(module).items() if hasattr(f, "py_func")}
    with monkeypatch.context() as patch, np.errstate(over="ignore"):
        for name, f in compiled.items():
            patch.setattr(module, name, noted(name, f.py_func))
        out = run()
    assert called == set(compiled)
    return out


def same(ours, theirs):
    assert len(ours) == len(theirs) > 0
    for one, other in zip(ours, theirs, strict=True):
        assert np.array_equal(one, other)


def test_the_lightest_errors(monkeypatch):
    def run():
        rng, out = np.random.default_rng(1), []
        for _ in range(12):
            graph = random_graph(rng, detectors=5, edges=9)
            syndromes = every_row(graph.detectors)
            for options in (
                {},
                {"ties": False},
                {"limit": 3},
                {"flips": syndromes[:, :1] @ [[1, 0]]},
            ):
                found = graph.lightest_batch(syndromes, **options)
                out += [found.corrections, found.weight, found.tied, found.nodes, found.finished]
            best = graph.lightest_batch(syndromes).corrections
            out += graph.judge(syndromes, best)
            out += [graph.proof(s, x, room=200) for s, x in zip(syndromes, best, strict=True)]
        return out

    same(run(), in_python(hypergraph, run, monkeypatch))


@pytest.mark.parametrize("name", ["capacity", "biased"])
def test_the_table_for_an_upper_end(name, monkeypatch):
    strip = strip_of(NOISE[name])
    prices = edge_prices(strip, read_circuit(NOISE[name]))

    def run():
        found = fewest.search(strip, prices, resolution=20, classes=3, groups=3)
        return [found.bound, *fewest.levels(found), fewest.certificate_text(found, listed=True)]

    same(run(), in_python(fewest, run, monkeypatch))
