"""The upper end for ``matching``: the search for the table of chains against exact rates, and what Lean
accepts and refuses."""

from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import LeanError, Unsupported
from scalerqec.certify import _fewest as fewest
from scalerqec.certify import _upper as upper
from scalerqec.certify._model import TooStrong, read_circuit
from scalerqec.certify._strip import edge_prices
from scalerqec.certify._upper import prove_upper

from .circuits import (
    NOISE,
    best_decoder,
    biased,
    capacity,
    correlated,
    matching_rate,
    memory,
    strip_of,
    surface,
)


def table(circuit, **options):
    strip = strip_of(circuit)
    return fewest.search(strip, edge_prices(strip, read_circuit(circuit)), **options)


def prove(folder, circuit, resolution=None):
    """The end for ``matching``, which is the same as that with one basis."""
    found = prove_upper(folder, circuit, resolution=resolution, tell=lambda m: None)
    whole, part = found["matching"], found["matching on one basis"]
    assert whole.value == part.value
    return whole.value


@pytest.mark.parametrize("name", NOISE)
def test_close_to_the_exact_rate(name):
    circuit = NOISE[name]
    found = table(circuit)
    assert matching_rate(circuit) < found.bound < 1.15 * matching_rate(circuit)
    assert len(fewest.levels(found)[1]) == 2


def test_the_best_decoder_is_not_much_better():
    """The table is not only about a bad decoder."""
    circuit = biased(3, 1e-3)
    best = best_decoder(circuit, strip_of(circuit).detectors)
    assert best < table(circuit).bound < 1.2 * best


def test_memory_and_a_finer_mesh_help():
    circuit = surface(5, 2e-3, 5)
    none = table(circuit, resolution=100, classes=1, groups=1)
    some = table(circuit, resolution=100, classes=8, groups=8)
    fine = table(circuit, resolution=300, classes=8, groups=8)
    assert fine.bound < some.bound < none.bound


@pytest.mark.parametrize(
    ("circuit", "faults"),
    [(surface(1), 2), (surface(3), 2), (surface(5, 2e-3, 5), 3), (capacity(9, 1e-2), 5)],
)
def test_the_number_of_faults(circuit, faults):
    """A failure needs half as many faults as the distance, rounded up."""
    factor, level = fewest.levels(table(circuit))
    assert len(level) == faults
    # with more faults a chain can cost less
    assert (np.diff(level, axis=0) <= 0).all() and factor > 0


def test_the_bound_falls_with_the_distance():
    found = [table(surface(d, 2e-3, d)).bound for d in (3, 5, 7)]
    assert found[0] > found[1] > found[2] > 0


def test_a_fault_on_two_edges():
    circuit = correlated(1e-3)
    with pytest.raises(Unsupported, match="does not flip a single edge"):
        edge_prices(strip_of(circuit), read_circuit(circuit))


def test_the_mesh_is_fine_enough_to_count():
    """Here the default mesh would miss the last fault by a little."""
    circuit = surface(9, 1e-4, 9)
    strip = strip_of(circuit)
    price = edge_prices(strip, read_circuit(circuit))
    f = fewest.search(strip, price, classes=1, groups=1)
    assert len(fewest.levels(f)[1]) == 5
    coarse = fewest.search(strip, price, resolution=300, classes=1, groups=1)
    assert len(fewest.levels(coarse)[1]) == 4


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


@pytest.mark.usefixtures("library")
@pytest.mark.parametrize("name", ["phenomenological", "biased"])
def test_lean_proves_the_number_of_the_search(name, tmp_path):
    circuit = NOISE[name]
    found = prove(tmp_path, circuit)
    assert matching_rate(circuit) < found
    assert np.isclose(float(found), table(circuit).bound, rtol=1e-4)


@pytest.mark.usefixtures("library")
def test_in_parts(tmp_path, monkeypatch):
    """With little memory for one Lean process, a table is checked by a chain of files."""
    circuit = surface(5, 2e-3, 5)
    whole = prove(tmp_path / "whole", circuit, 100)
    monkeypatch.setattr(upper, "PART_MEGABYTES", 20)
    assert prove(tmp_path / "parts", circuit, 100) == whole
    assert not (tmp_path / "whole" / "ProofPart1.lean").exists()
    assert (tmp_path / "parts" / "ProofPart2.lean").exists()
    said = [(tmp_path / x / "statement.txt").read_bytes() for x in ("whole", "parts")]
    assert said[0] == said[1]


@pytest.mark.usefixtures("library")
def test_a_table_in_the_file(tmp_path, monkeypatch):
    """Lean computes the table, or reads it if it is large. The numbers in the file have few digits, so
    this end is a little larger.
    """
    circuit = surface(3, 2e-3, 3)
    computed = prove(tmp_path / "computed", circuit, 100)
    monkeypatch.setattr(upper, "_LISTED", 0)
    listed = prove(tmp_path / "listed", circuit, 100)
    assert computed <= listed <= computed * (1 + Fraction(1, 10_000))
    small, large = (
        (tmp_path / x / "certificate.txt").stat().st_size for x in ("computed", "listed")
    )
    assert 20 * small < large


@pytest.mark.usefixtures("library")
def test_a_long_boundary(tmp_path):
    """The prices of all faults at one side add up to more than two. The walks from there must not
    get a price that is too low, and the sums need more room.
    """
    circuit = surface(100, 4e-3)
    f = table(circuit, resolution=60, classes=1, groups=1)
    assert np.bincount(f.links.begin, f.links.price).max() > 2.3
    assert f.load.bit_length() == f.price_bits + 2
    assert prove(tmp_path, circuit, 60) < 0.5


def test_a_loud_far_side():
    """Lean adds up the prices at each node in a lane, also at the far side, which no chain leaves."""
    circuit = stim.Circuit()
    noise = {"before_round_data_depolarization": 1e-3, "before_measure_flip_probability": 1e-3}
    for ins in memory(3, 60, **noise).flattened():
        if ins.name == "DEPOLARIZE1":
            circuit.append("X_ERROR", [15, 17, 19], 0.012)
        circuit.append(ins)
    f = table(circuit, resolution=60, classes=1, groups=1)
    q, _, _ = fewest._rounded(f)
    near, far = (q[x].sum() for x in (f.links.begin == f.strip.near, f.links.end == f.strip.far))
    assert near < 2**f.price_bits and 2 * 2**f.price_bits < far
    *_, width = fewest._widths(f)
    assert far * 2 ** fewest._cap(f) < 2 ** (width - 1)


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


def nodes(lines, blocks):
    """The first line after so many blocks of lines for all nodes."""
    n, m = (int(x, 16) for x in lines[link(lines) - 1].split()[:2])
    return link(lines) + m + blocks * (n + 2)


def near(lines):
    """The potentials of the near side, if the file has them: the bound is the first number."""
    assert lines[nodes(lines, 4)] == "listed"
    return nodes(lines, 5)


def hidden(lines):
    """A class of the first node hides no gap, and now it hides the first one."""
    line = nodes(lines, 2)
    words = lines[line].split()
    assert words[0] == "0" and lines[nodes(lines, 4)] == "least"
    lines[line] = " ".join(["1", *words[1:]])


OTHER = "the theorem is about another circuit"


@pytest.mark.usefixtures("library")
@pytest.mark.parametrize(
    "file, change, message, listed",
    [
        # true theorems, but not about the circuit and the graph that were asked for
        ("circuit.stim", noise("0.0019"), OTHER, False),
        ("certificate.txt", number(rest, 0, 1), OTHER, False),
        # no theorems
        ("circuit.stim", noise("0.0021"), "was rejected", False),
        ("certificate.txt", number(lambda lines: 4, 0, 1), "was rejected", False),
        ("certificate.txt", number(link, 3, -1), "was rejected", False),
        ("certificate.txt", hidden, "was rejected", False),
        ("certificate.txt", number(near, 0, -16), "was rejected", True),
    ],
    ids=["weaker noise", "other edge", "stronger noise", "edge", "price", "hidden gap", "bound"],
)
def test_a_changed_file(tmp_path, monkeypatch, file, change, message, listed):
    """What is written for Lean is not trusted, and neither is the circuit that Lean has read, nor the
    table that it computes from the file.
    """
    if listed:
        monkeypatch.setattr(upper, "_LISTED", 0)
    compile_ = upper._compile

    def changed(folder, *more):
        path = folder / file
        lines = [x for x in path.read_text(encoding="utf8").split("\n") if not x.startswith("#")]
        change(lines)
        path.write_text("\n".join(lines), encoding="utf8", newline="\n")
        return compile_(folder, *more)

    monkeypatch.setattr(upper, "_compile", changed)
    with pytest.raises(LeanError, match=message):
        prove(tmp_path, surface(3, 2e-3), 60)
