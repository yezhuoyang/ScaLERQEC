"""Lower bounds from runs and gaps: the generator against plain enumeration, and what Lean
refuses.
"""

import itertools
import math
import re
from fractions import Fraction

import pytest
import stim

from scalerqec.certify import LeanError, floor, lean, runs

from .test_floor import ATOMIC, SMALL, SOURCE, THREE, surface

CASES = {name: (circuit, None) for name, circuit in SMALL.items()} | {
    "surface 3, two rounds, by rounds": (surface(3, 2), 1),
    "surface 3, three rounds, by rounds": (surface(3, 3), 1),
}

SHARED = stim.Circuit(
    str(THREE).replace("MPP", "PAULI_CHANNEL_2(0.01,0,0,0.01,0,0,0,0,0,0,0,0,0,0,0) 0 1\nMPP")
)
"""Three bits, and an operation that can flip the first or the second one, but not both."""


def groups_of(window: runs.RunWindow, den: int):
    """For each choice of cuts, of nodes at the cuts and of the kind of the first piece: the number
    of layers in runs, and the products of the path sums of the runs and of the gaps.
    """
    n, size = len(window.layers), len(window.pots)
    arcs = iter(window.q)
    layers = [[(u, v, Fraction(next(arcs), den)) for u, v in layer] for layer in window.layers]

    def sums(start: int, first: int, last: int) -> dict[int, Fraction]:
        at = {start: Fraction(1)}
        for layer in layers[first:last]:
            new: dict[int, Fraction] = {}
            for u, v, q in layer:
                if u in at:
                    new[v] = new.get(v, Fraction(0)) + at[u] * q
            at = new
        return at

    for pieces in range(1, n + 1):
        for cuts in itertools.combinations(range(1, n), pieces - 1):
            ends = [0, *cuts, n]
            for run_first in (True, False):
                kinds = [(i % 2 == 0) == run_first for i in range(pieces)]
                c = sum(b - a for a, b, run in zip(ends, ends[1:], kinds) if run)
                found = {0: [(Fraction(1), Fraction(1))]}
                for a, b, run in zip(ends, ends[1:], kinds):
                    new: dict[int, list] = {}
                    for u, products in found.items():
                        for v, s in sums(u, a, b).items():
                            new.setdefault(v, []).extend(
                                (t * s, x) if run else (t, x * s) for t, x in products
                            )
                    found = new
                for t, x in found.get(size - 1, []):
                    yield c, t, x


class TestGenerator:
    @pytest.mark.parametrize("name", CASES)
    def test_by_enumeration(self, name):
        """The claims are at most what the inequality gives, group by group, and that is at most the
        minimum of the two products; the whole bound is below the best decoder.
        """
        circuit, rounds = CASES[name]
        found = runs.find_runs(circuit, rounds=rounds)
        den = found.den
        assert (len(found.windows) > 1) == (rounds is not None)
        for t, w in enumerate(found.windows):
            n = len(w.layers)
            groups = list(groups_of(w, den))
            factor = w.factor * den**w.c
            assert 0 < factor <= Fraction(w.j, w.j + 1)
            mine = [(a, b) for c, a, b in groups if c == w.c]
            lowest = sum(min(a, b) for a, b in mine)
            shares = sum(
                ((w.j + 1) * factor * a - (factor * a) ** (w.j + 1) / b**w.j) / w.j for a, b in mine
            )
            quiet = math.prod(
                1 - Fraction(found.classes[t][i], den)
                for i in runs._class_of(w, found.classes[t]).values()
            )
            assert 0 < Fraction(w.x, found.z) <= quiet * shares <= quiet * lowest
            # the kernel's rounding loses little
            assert Fraction(w.x, found.z) > Fraction(99, 100) * quiet * shares
            mass = sum(a for c, a, _ in groups if c == w.c) + sum(
                a for c, a, _ in groups if c == n - w.c
            )
            assert min(Fraction(1), mass) <= Fraction(w.mass, found.z)
        assert found.bound <= found.exact
        if found.detectors < 22:  # the exact distribution has two entries for each syndrome
            assert float(found.exact) <= floor.best_decoder(circuit) * (1 + 1e-9)

    @pytest.mark.parametrize("keep", [False, True])
    @pytest.mark.parametrize("rounds", [None, 1])
    def test_operations(self, rounds, keep):
        """Each operation belongs to one window, its faults are listed where they do what the arc
        does, and all others that can be seen are counted as forbidden. Two arcs of one operation
        lie on no common path.
        """
        circuit = surface(3, 2)
        strip = floor.strip_detectors(circuit) if keep else None
        found = runs.find_runs(circuit, rounds=rounds, keep=strip)
        faults = floor._faults(circuit, strip)
        seen = set()
        for t, w in enumerate(found.windows):
            assert not seen & set(w.ops)
            seen |= set(w.ops)
            flat = [a for layer in w.layers for a in layer]
            assert all(w.pots[u] ^ w.pots[v] == name for (u, v), name in zip(flat, w.names))
            assert w.pots[0] == 0 and w.pots[-1] == 1 << found.detectors
            reach = w.reach()
            total = [0] * len(flat)
            for j, i in runs._class_of(w, found.classes[t]).items():
                visible, _, nothing, cells = w.ops[j]
                faults_of = [(int(p * found.den), e) for p, e in faults.effects[j]]
                assert all((e == 0) == bool(nothing >> k & 1) for k, (_, e) in enumerate(faults_of))
                assert visible == sum(v for v, e in faults_of if e) <= found.classes[t][i]
                for r, mask in cells.items():
                    total[r] += sum(v for k, (v, _) in enumerate(faults_of) if mask >> k & 1)
                    assert all(
                        e == w.names[r] for k, (_, e) in enumerate(faults_of) if mask >> k & 1
                    )
                for a, b in itertools.permutations(cells, 2):
                    assert not reach[flat[a][1]] >> flat[b][0] & 1
            assert total == w.q

    def test_below_the_best_reader(self):
        """The floor for the strip is below its best reader, and better than the slabs."""
        circuit = surface(3, 2)
        keep = floor.strip_detectors(circuit)
        found = runs.find_runs(circuit, keep=keep)
        best = floor.best_decoder(circuit, keep=keep)
        assert found.keep == keep and float(found.exact) <= best * (1 + 1e-9)
        assert found.bound > floor.find_slabs(circuit, keep=keep).bound
        assert floor.best(circuit, keep=keep).bound == found.bound

    def test_trimmed(self):
        """Where many operations must show nothing, arcs that are not worth it are left out, with
        operations that serve no other.
        """
        circuit = surface(3, 4, p=0.03)
        faults = floor._faults(circuit, None)
        (whole,) = runs._split(faults, [0] * faults.count, 1)
        less = runs._trimmed(faults, whole)
        assert set(less.names) < set(whole.names) and set(less.ops) < set(whole.ops)
        assert len(less.layers) == len(whole.layers) and min(less.q) > 0
        assert runs._estimate([less], faults.den) > 2 * runs._estimate([whole], faults.den)
        # with little noise all arcs stay
        faults = floor._faults(surface(3, 2, p=1e-4), None)
        (whole,) = runs._split(faults, [0] * faults.count, 1)
        assert runs._trimmed(faults, whole).names == whole.names

    def test_classes(self):
        """With fewer classes no operation is counted for less than its faults, and the bound can
        only get smaller.
        """
        circuit = surface(3, 2)
        many, one = runs.find_runs(circuit), runs.find_runs(circuit, classes=1)
        assert len(one.classes[0]) == 1 < len(many.classes[0])
        assert one.classes[0][0] == max(op[0] for op in one.windows[0].ops.values())
        assert 0 < one.bound <= many.bound


def tampered(text: str, kind: str) -> str:
    """A certificate with one wrong entry, in the last window."""
    lines = text.splitlines()
    words = [x.split() for x in lines]
    last = max(i for i, w in enumerate(words) if w[0] == "window")
    t = sum(w[0] == "window" for w in words) - 1
    at = {
        key: [
            i
            for i, w in enumerate(words)
            if w[0] == key and (key in ("bound", "op", "format") or i >= last)
        ]
        for key in ("bound", "format", "window", "classes", "node", "arc", "op")
    }
    ops = [i for i in at["op"] if int(words[i][2]) == t]
    arcs = [(int(words[i][1]), int(words[i][2])) for i in at["arc"]]

    def change(i: int, field: int, new) -> None:
        words[i][field] = str(new(int(words[i][field])))

    if kind == "a larger bound":
        change(at["bound"][0], 1, lambda x: x + 1)
    elif kind == "a larger claim of the window":
        change(last, 10, lambda x: x + x // 1000 + 1)
    elif kind == "a mass that is too small":
        change(last, 11, lambda x: x * 9 // 10)
    elif kind == "more layers in runs":
        change(last, 1, lambda c: c + 1)
    elif kind == "fewer layers in runs":
        # c - 1 layers and one more in the gaps: the two numbers still add up, but these groups are
        # not the ones counted
        change(last, 1, lambda c: c - 1)
        change(last, 2, lambda c: c + 1)
    elif kind == "another exponent":
        change(last, 3, lambda j: j + 1)
    elif kind == "no exponent":
        change(last, 3, lambda j: 0)
    elif kind == "a scale that is too small":
        change(last, 4, lambda s: 0)
    elif kind == "digits that overflow":
        change(last, 5, lambda y: y - 2)
    elif kind == "arcs with more than their bound":
        change(last, 6, lambda delta: delta - 1)
    elif kind == "layers with more nodes than their bound":
        change(last, 7, lambda mu: mu - 1)
    elif kind == "a factor that is too large":
        change(last, 8, lambda a: 4 * a)
    elif kind == "a factor over nothing":
        change(last, 9, lambda b: 0)
    elif kind == "a class that is too small":
        change(at["classes"][0], len(words[at["classes"][0]]) - 1, lambda v: v - 1)
    elif kind == "an operation in a smaller class":
        i = next(i for i in ops if int(words[i][3]) > 0)
        change(i, 3, lambda _: 0)
    elif kind == "a fault that does something, called nothing":
        i = next(i for i in ops if len(words[i]) > 5)
        fault = int(words[i][6]) & -int(words[i][6])
        change(i, 4, lambda zeros: zeros | fault)
        change(i, 6, lambda mask: mask & ~fault)
    elif kind == "a fault in a slot of another effect":
        i = next(i for i in ops if len(words[i]) > 5)
        change(i, 5, lambda r: (r + 1) % len(arcs))
    elif kind == "a fault that is listed twice":
        i = next(i for i in ops if len(words[i]) > 5)
        words[i] += words[i][5:7]
    elif kind == "a fault that is left out":
        del words[next(i for i in ops if len(words[i]) > 5)]
    elif kind == "an operation in another window":
        i = next(i for i in ops if len(words[i]) > 5)
        change(i, 2, lambda t: t - 1)
    elif kind == "an arc to another node":
        i = next(i for i, (u, _) in zip(at["arc"], arcs) if u == len(at["node"]) - 1)
        other = next(v for u, v in arcs if u == len(at["node"]) - 1 and v != int(words[i][2]))
        change(i, 2, lambda _: other)
    elif kind == "an arc that flips something else":
        change(at["arc"][0], 3, lambda o: 1 - o)
    elif kind == "a node with another potential":
        change(at["node"][1], 1, lambda o: 1 - o)
    elif kind == "an end that is not the observable":
        change(at["node"][0], 1, lambda o: 1 - o)
    elif kind == "a start that is not empty":
        change(at["node"][-1], 1, lambda o: 1 - o)
    elif kind == "a larger common number":
        change(at["format"][0], 3, lambda z: z // 2)
    else:
        raise ValueError(kind)
    return "\n".join(" ".join(w) for w in words) + "\n"


KINDS = (
    "a larger bound",
    "a larger claim of the window",
    "more layers in runs",
    "fewer layers in runs",
    "another exponent",
    "no exponent",
    "a scale that is too small",
    "digits that overflow",
    "arcs with more than their bound",
    "layers with more nodes than their bound",
    "a factor that is too large",
    "a factor over nothing",
    "a class that is too small",
    "an operation in a smaller class",
    "a fault that does something, called nothing",
    "a fault in a slot of another effect",
    "a fault that is listed twice",
    "a fault that is left out",
    "an arc to another node",
    "an arc that flips something else",
    "a node with another potential",
    "an end that is not the observable",
    "a start that is not empty",
    "a larger common number",
)
SEVERAL = (
    "a larger bound",
    "a mass that is too small",
    "an operation in another window",
    "a fault that is left out",
)


def write(folder, circuit, text: str, name: str = "floor") -> None:
    (folder / "circuit.stim").write_text(floor.circuit_text(circuit), encoding="utf8", newline="\n")
    (folder / "floor.txt").write_text(text, encoding="utf8", newline="\n")
    source = SOURCE.replace("run.floor\n", f"run.{name}\n")
    (folder / "FloorProof.lean").write_text(source, encoding="utf8", newline="\n")


def refused(folder) -> None:
    with pytest.raises(LeanError) as said:
        lean.compile_file(folder, "FloorProof")
    assert re.search(r"\(kernel\)", str(said.value)), str(said.value)[:500]


class TestLean:
    @pytest.mark.parametrize("keep", [False, True])
    @pytest.mark.parametrize("rounds", [None, 1])
    def test_accepts(self, library, tmp_path, rounds, keep):
        circuit = surface(3, 2)
        found = runs.find_runs(
            circuit, rounds=rounds, keep=floor.strip_detectors(circuit) if keep else None
        )
        assert len(found.windows) == (1 if rounds is None else 3)
        assert floor.prove(tmp_path, circuit, found) == found.bound
        written = (tmp_path / ("strip.txt" if keep else "floor.txt")).read_text(encoding="utf8")
        assert written.startswith("floor 3\n") and written.count("window ") == len(found.windows)

    def test_trimmed(self, library, tmp_path):
        """Operations that are not listed may do anything: the kernel accepts a window without some
        of its arcs.
        """
        circuit = surface(3, 4, p=0.03)
        found = runs.find_runs(circuit)
        assert len(found.windows[0].q) < 20
        assert floor.prove(tmp_path, circuit, found) == found.bound

    def test_three_bits(self, library, tmp_path):
        found = runs.find_runs(THREE)
        assert floor.prove(tmp_path, THREE, found) == found.bound

    @pytest.mark.parametrize("kind", KINDS)
    def test_refuses(self, library, tmp_path, kind):
        """Lean's kernel refuses the certificate with a wrong entry."""
        circuit = surface(3, 1)
        good = floor.text(runs.find_runs(circuit))
        wrong = tampered(good, kind)
        assert wrong != good
        write(tmp_path, circuit, wrong)
        refused(tmp_path)

    @pytest.mark.parametrize("kind", SEVERAL)
    def test_refuses_several(self, library, tmp_path, kind):
        circuit = surface(3, 2)
        found = runs.find_runs(circuit, rounds=1)
        assert len(found.windows) > 1
        write(tmp_path, circuit, tampered(floor.text(found), kind))
        refused(tmp_path)

    @pytest.mark.parametrize("pairs", [0, 25])
    def test_pieces(self, library, tmp_path, pairs):
        """The sweep in pieces, down to one layer each, proves the same; what is refused in one
        piece is refused there too.
        """
        circuit = surface(3, 2)
        found = runs.find_runs(circuit)
        write(tmp_path, circuit, floor.text(found))
        path = tmp_path / "FloorProof.lean"
        source = path.read_text(encoding="utf8").replace(
            "circuit_floor", f"set_option lerproof.pairsAtOnce {pairs}\ncircuit_floor", 1
        )
        path.write_text(source + "#check run.window.piece0_1\n", encoding="utf8", newline="\n")
        said = lean.compile_file(tmp_path, "FloorProof").messages
        assert lean.axioms_of(said, "run.floor") <= lean.AXIOMS
        assert any("piece0_1" in m for m in said)
        for kind in (
            "a larger claim of the window",
            "digits that overflow",
            "a fault that is left out",
        ):
            (tmp_path / "floor.txt").write_text(
                tampered(floor.text(found), kind), encoding="utf8", newline="\n"
            )
            refused(tmp_path)

    def test_shared_operation(self, library, tmp_path):
        """An operation that is listed for two arcs of one path is refused, even though both lists
        of faults are right.
        """
        found = runs.find_runs(SHARED)
        (w,) = found.windows
        effects = floor._faults(SHARED).effects
        (j,) = [j for j, mine in enumerate(effects) if len(mine) == 2]
        seen, whole, nothing, cells = w.ops[j]
        assert len(w.layers) == 3 and len(cells) == 1
        assert floor.prove(tmp_path / "good", SHARED, found) == found.bound
        for r, name in enumerate(w.names):
            mask = sum(1 << i for i, (p, e) in enumerate(effects[j]) if e == name and p)
            if mask and r not in cells:
                w.q[r] += sum(
                    int(p * found.den) for i, (p, _) in enumerate(effects[j]) if mask >> i & 1
                )
                cells = cells | {r: mask}
        assert len(cells) == 2
        w.ops[j] = (seen, whole, nothing, cells)
        smaller = found.exact
        runs._claim(found)
        assert found.exact > smaller
        write(tmp_path, SHARED, floor.text(found))
        refused(tmp_path)

    def test_strip_is_not_all(self, library, tmp_path):
        """A certificate for the strip, where a fault that flips other detectors only does nothing,
        is none for all decoders.
        """
        circuit = surface(3, 2)
        text = floor.text(runs.find_runs(circuit, keep=floor.strip_detectors(circuit)))
        write(tmp_path, circuit, re.sub(r"strip \d+\n", "", text))
        refused(tmp_path)

    @pytest.mark.parametrize("keep", [None, "strip"])
    def test_nothing_is_left(self, library, tmp_path, keep):
        circuit = surface(3, 1)
        good = floor.text(
            runs.find_runs(circuit, keep=floor.strip_detectors(circuit) if keep else None)
        )
        write(tmp_path, circuit, good)
        (tmp_path / "wrong.txt").write_text(
            tampered(good, "a larger bound"), encoding="utf8", newline="\n"
        )
        name = "floor_strip" if keep else "floor"
        (tmp_path / "Atomic.lean").write_text(
            ATOMIC.replace("@NAME@", name), encoding="utf8", newline="\n"
        )
        said = lean.compile_file(tmp_path, "Atomic").messages
        assert lean.axioms_of(said, f"run.{name}") <= lean.AXIOMS
        assert sum("logical error rate at least" in m for m in said) == 1
