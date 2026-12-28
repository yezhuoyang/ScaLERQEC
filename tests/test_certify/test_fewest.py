"""The search for the chain with the fewest faults."""

import numpy as np
import pytest

from scalerqec.certify import Certificate, certificate, certify, fewest, lean, routes
from scalerqec.certify.chain import edge_prices, search, thresholds
from scalerqec.certify.model import TooStrong, read_circuit

from .test_certify import matching_answers, rate, strip_of, surface
from .test_chain import NOISE


def both(circuit, **options):
    """The search for all chains, and the one for the chain with the fewest faults."""
    strip = strip_of(circuit)
    price = edge_prices(strip, read_circuit(circuit))
    return search(strip, price), fewest.search(strip, price, **options)


@pytest.mark.parametrize("name", NOISE)
def test_between_the_rate_and_the_bound_for_all_chains(name):
    circuit = NOISE[name]
    look = strip_of(circuit).detectors
    every, few = both(circuit)
    assert rate(circuit, look, matching_answers(circuit, look)) < few.bound < every.bound


def test_memory_and_a_finer_mesh_help():
    circuit = surface(5, 2e-3, 5)
    every, none = both(circuit, resolution=100, classes=1, groups=1)
    some = both(circuit, resolution=100, classes=8, groups=8)[1]
    fine = both(circuit, resolution=300, classes=8, groups=8)[1]
    assert fine.bound < some.bound < none.bound
    assert fine.bound < 0.95 * every.bound


@pytest.mark.parametrize("circuit", [surface(1), surface(3), surface(5, 2e-3, 5)])
def test_the_number_of_faults(circuit):
    """The count over the links needs as many faults for a failure as the tables of the other
    search.
    """
    every, few = both(circuit)
    factor, level = fewest.levels(few)
    assert len(level) == thresholds(every).faults
    # with more faults a chain can cost less
    assert (np.diff(level, axis=0) <= 0).all() and factor > 0


def test_the_mesh_is_fine_enough_to_count():
    """Here the default mesh would miss the last fault by a little."""
    circuit = surface(9, 1e-4, 9)
    strip = strip_of(circuit)
    price = edge_prices(strip, read_circuit(circuit))
    f = fewest.search(strip, price, classes=1, groups=1)
    assert len(fewest.levels(f)[1]) == 5
    coarse = fewest.search(strip, price, resolution=300, classes=1, groups=1)
    assert len(fewest.levels(coarse)[1]) == 4


@pytest.mark.usefixtures("library")
def test_auto_proves_the_lower_bound(tmp_path):
    circuit = surface(3, 3e-3)
    every = certify(circuit, route="chain", directory=tmp_path / "chain", shots=0)
    few = certify(circuit, directory=tmp_path / "auto", seed=1, shots=200)
    asked = certify(circuit, route="fewest", directory=tmp_path / "fewest", shots=0)
    look = strip_of(circuit).detectors
    assert (every.route, few.route, asked.route) == ("chain", "fewest", "fewest")
    assert rate(circuit, look, matching_answers(circuit, look)) < few.bound < every.bound
    assert few.bound == asked.bound and few.faults == every.faults == 2
    assert few.axioms == every.axioms == sorted(lean.AXIOMS)
    # the statement is the same up to the number
    assert [c.text for c in few.claims] == [c.text for c in every.claims]
    texts = [(tmp_path / name / "statement.txt").read_bytes() for name in ("chain", "auto")]
    assert texts[0] == texts[1]


@pytest.mark.usefixtures("library")
def test_what_follows_from_a_certificate(tmp_path):
    circuit = surface(1, 2e-3)
    certify(circuit, route="fewest", directory=tmp_path, shots=0)
    out = Certificate.load(tmp_path)
    assert out.route == "fewest"
    weaker = out.weaker(surface(1, 1e-3))
    assert weaker.bound <= out.bound / 2**out.faults * 1.001
    assert out.stratified(shots=5000, seed=1, tell=lambda _: None).faults == out.faults
    drawn = out.drawn(2000, "0.999", 1)
    look = strip_of(circuit).detectors
    assert drawn.route == "drawn" and drawn.directory == tmp_path / "chain"
    assert drawn.limit >= rate(circuit, look, matching_answers(circuit, look))
    # the certificate with all chains is there for the next draws
    before = (tmp_path / "chain" / "Proof.lean").stat().st_mtime_ns
    out.drawn(2000, "0.999", 2)
    assert (tmp_path / "chain" / "Proof.lean").stat().st_mtime_ns == before


@pytest.mark.usefixtures("library")
def test_in_parts(tmp_path, monkeypatch):
    circuit = surface(5, 2e-3, 5)
    options = dict(route="fewest", resolution=100, shots=0)
    whole = certify(circuit, directory=tmp_path / "whole", **options)
    monkeypatch.setattr(certificate, "PART_MEGABYTES", 20)
    parts = certify(circuit, directory=tmp_path / "parts", **options)
    assert not (tmp_path / "whole" / "ProofPart1.lean").exists()
    assert (tmp_path / "parts" / "ProofPart2.lean").exists()
    assert parts.bound == whole.bound and parts.faults == whole.faults == 3
    assert parts.axioms == whole.axioms == sorted(lean.AXIOMS)


@pytest.mark.usefixtures("library")
def test_a_long_boundary(tmp_path):
    """The prices of all faults at one side add up to more than two. The walks from there must not
    get a price that is too low, and the sums need more room.
    """
    circuit = surface(100, 4e-3)
    strip = strip_of(circuit)
    price = edge_prices(strip, read_circuit(circuit))
    f = fewest.search(strip, price, resolution=60, classes=1, groups=1)
    assert np.bincount(f.links.begin, f.links.price).max() > 2.3
    assert f.load.bit_length() == f.price_bits + 2
    out = certify(circuit, route="fewest", resolution=60, directory=tmp_path, shots=0)
    assert out.bound < 0.5 and out.axioms == sorted(lean.AXIOMS)


def test_the_prices_of_walks():
    """They are computed as in Lean: with whole numbers, and rounded up after each fault."""
    circuit = surface(3, 4e-3)
    strip = strip_of(circuit)
    f = fewest.search(strip, edge_prices(strip, read_circuit(circuit)), resolution=60)
    q, many, last = fewest._rounded(f)
    near, one = strip.near, 2**f.price_bits
    out = {}
    prices = [f.price[i] for i in f.links.link]
    for a, b, price, exact in zip(f.links.begin, f.links.end, q, prices):
        assert b != near and 0 <= price - exact * one < 1
        out.setdefault(int(a), []).append((int(b), int(price)))
    level = [{c: one if c == a else 0 for c in range(strip.n + 2)} for a in range(strip.n + 2)]
    total = np.zeros((strip.n + 2, strip.n + 2), dtype=object)
    for k in range(f.faults):
        level = [
            {
                c: -(-sum(p * level[b][c] for b, p in out.get(a, [])) // one)
                for c in range(strip.n + 2)
            }
            for a in range(strip.n + 2)
        ]
        if k:
            total += np.array([[row[c] for c in range(strip.n + 2)] for row in level], dtype=object)
    at = f.walks.begin, f.walks.end
    assert (many == total[at]).all() and (many >= f.walks.price * one * (1 - 1e-12)).all()
    assert last.tolist() == [level[a][c] for a, c in zip(*(x.tolist() for x in at))]


def test_noise_that_is_too_strong():
    """There is no number then."""
    circuit = surface(200, 4e-3)
    strip = strip_of(circuit)
    with pytest.raises(TooStrong, match="the noise is too strong"):
        fewest.search(strip, edge_prices(strip, read_circuit(circuit)), resolution=60)


def number(line, word, by):
    """Add ``by`` to one number of a line."""

    def change(lines):
        words = lines[line(lines)].split()
        words[word] = f"{int(words[word], 16) + by:x}"
        lines[line(lines)] = " ".join(words)

    return change


def noise(p):
    """Another strength for the first noise of the circuit."""

    def change(lines):
        i = next(i for i, x in enumerate(lines) if x.startswith("X_ERROR"))
        assert lines[i].startswith("X_ERROR(0.002)")
        lines[i] = lines[i].replace("0.002", p)

    return change


def rest(lines):
    """The first edge of the graph that is not in the strip."""
    return 5 + int(lines[3], 16)


def link(lines):
    """The first link."""
    return rest(lines) + int(lines[rest(lines) - 1], 16) + 4


def near(lines):
    """The potentials of the near side: the bound is the first number."""
    n, m = (int(x, 16) for x in lines[link(lines) - 1].split()[:2])
    return link(lines) + m + 5 * (n + 2) - 1


OTHER = "the theorem is about another circuit"


@pytest.mark.usefixtures("library")
@pytest.mark.parametrize(
    "file, change, message",
    [
        # true theorems, but not about the circuit and the graph that were asked for
        ("circuit.stim", noise("0.0019"), OTHER),
        ("certificate.txt", number(rest, 0, 1), OTHER),
        # no theorems
        ("circuit.stim", noise("0.0021"), "was rejected"),
        ("certificate.txt", number(lambda lines: 4, 0, 1), "was rejected"),
        ("certificate.txt", number(link, 3, -1), "was rejected"),
        ("certificate.txt", number(near, 0, -16), "was rejected"),
    ],
    ids=["weaker noise", "other edge", "stronger noise", "edge", "price", "bound"],
)
def test_a_changed_file(tmp_path, monkeypatch, file, change, message):
    """What is written for Lean is not trusted, and neither is the circuit that Lean has read."""

    def compile_in_parts(folder, *more):
        path = folder / file
        lines = path.read_text(encoding="utf8").split("\n")
        change(lines)
        path.write_text("\n".join(lines), encoding="utf8", newline="\n")
        return certificate.compile_in_parts(folder, *more)

    monkeypatch.setattr(routes, "compile_in_parts", compile_in_parts)
    with pytest.raises(lean.LeanError, match=message):
        certify(surface(3, 2e-3), route="fewest", resolution=60, directory=tmp_path, shots=0)
