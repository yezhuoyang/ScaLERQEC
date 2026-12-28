"""Lower bounds for every decoder: the generator against exact results, and what Lean refuses."""

import re
from fractions import Fraction

import pytest
import stim

from scalerqec.certify import LeanError, certify, floor, lean, runs
from scalerqec.certify.certificate import Certificate
from scalerqec.certify.walks import find_walks

P = Fraction(1, 100)
THREE = stim.Circuit(
    """
    R 0 1 2
    X_ERROR(0.01) 0 1 2
    MPP Z0*Z1 Z1*Z2
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    M 0
    OBSERVABLE_INCLUDE(0) rec[-1]
    """
)
"""Three bits with one parity check for each pair of neighbours. Flipping all three flips the
observable alone.
"""
FLAG = stim.Circuit(
    """
    R 0 1 2 3
    X_ERROR(0.01) 0 1 2
    CX 0 3
    MPP Z0*Z1 Z1*Z2
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    M 3
    DETECTOR rec[-1]
    M 0
    OBSERVABLE_INCLUDE(0) rec[-1]
    """
)
"""The same, with a third detector that tells whether the first bit, and so the observable, is
flipped.
"""


def surface(distance, rounds, p=1e-3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def repetition(distance, rounds, p=1e-2):
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


SMALL = {
    "three bits": THREE,
    "repetition 3, one round": repetition(3, 1),
    "repetition 3, two rounds": repetition(3, 2),
    "repetition 5, two rounds": repetition(5, 2),
    "surface 3, one round": surface(3, 1),
    "surface 3, one round, strong noise": surface(3, 1, 1e-2),
    "surface 3, two rounds": surface(3, 2),
}


class TestGenerator:
    def test_by_hand(self):
        """One line with three slots, each with the numerator ``p * den``: two of the three flips,
        and no third fault of the line, against the one flip that gives the same detectors.
        """
        found = floor.find(THREE)
        assert found.den == 1500 and len(found.lines) == 1
        (line,) = found.lines
        assert (line.h, line.cap, line.low, line.q, line.m) == (
            2,
            15,
            15,
            [15, 15, 15],
            [15, 15, 15],
        )
        by_hand = 3 * P**2 * (1 - P) ** 3 * (1 - (3 * P**2 + 3 * P))
        assert found.exact == by_hand
        assert found.bound <= by_hand < found.bound + Fraction(1, found.y)
        # the best decoder takes the majority, and fails for two or three flips
        best = 3 * P**2 * (1 - P) + P**3
        assert floor.best_decoder(THREE) == pytest.approx(float(best), rel=1e-12)
        assert by_hand < best

    @pytest.mark.parametrize("name", SMALL)
    def test_below_the_best_decoder(self, name):
        """No decoder is better than the one that answers, for each syndrome, with the more likely
        value of the observable.
        """
        circuit = SMALL[name]
        found = floor.find(circuit)
        best = floor.best_decoder(circuit)
        assert 0 < found.bound <= found.exact
        assert float(found.exact) <= best * (1 + 1e-9)
        # the bound is not empty: it sees the leading power of the noise
        assert float(found.exact) > best / 200

    def test_lines(self):
        """Each line flips the observable alone, no operation is listed twice, and the listed faults
        do what the slot does.
        """
        circuit = surface(3, 2)
        found = floor.find(circuit)
        effects = floor.fault_effects(floor.read_circuit(circuit))
        seen = set()
        for line in found.lines:
            whole = 0
            for name, ops, q, m in zip(line.names, line.ops, line.q, line.m):
                whole ^= name
                assert not seen & set(ops)
                seen |= set(ops)
                assert q == sum(
                    p * found.den
                    for j, mask in ops.items()
                    for i, (p, e) in enumerate(effects[j])
                    if mask >> i & 1
                )
                assert m == sum(p * found.den for j in ops for p, _ in effects[j])
                assert all(
                    e == name
                    for j, mask in ops.items()
                    for i, (_, e) in enumerate(effects[j])
                    if mask >> i & 1
                )
            assert whole == 1 << found.detectors
            assert (
                line.cap**line.h * found.den ** (len(line.q) - line.h)
                <= line.low ** (len(line.q) - line.h) * found.den**line.h
            )

    @pytest.mark.parametrize("find", [floor.find, floor.find_slab, floor.find_slabs, floor.best])
    def test_masses_above_one(self, find):
        """The masses of one effect, added over the operations, can exceed one: the search still
        ends.
        """
        circuit = stim.Circuit("""
            R 0 1
            X_ERROR(0.4) 0
            X_ERROR(0.4) 0
            X_ERROR(0.4) 0
            X_ERROR(0.01) 1
            M 0 1
            DETECTOR rec[-1] rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        found = find(circuit)
        assert found is None or float(found.bound) <= floor.best_decoder(circuit)

    def test_denominator(self):
        assert floor.denominator(THREE) == 1500
        assert floor.denominator(surface(3, 1, 5e-5)) == 15 * 10**5
        assert (
            floor.denominator(stim.Circuit("X_ERROR(0.25) 0\nM 0\nDETECTOR(1.5, 2.125) rec[-1]"))
            == 1500
        )


def tampered(text: str, kind: str) -> str:
    """A certificate with one wrong entry."""
    lines = text.splitlines()
    at = {
        key: [i for i, x in enumerate(lines) if x.startswith(key + " ")]
        for key in ("bound", "line", "slot", "op")
    }

    def change(i: int, field: int, new) -> None:
        words = lines[i].split()
        words[field] = str(new(int(words[field])))
        lines[i] = " ".join(words)

    if kind == "a larger bound":
        change(at["bound"][0], 1, lambda x: x + 1)
    elif kind == "a fault that does something else":
        # the operations of the three bits have one fault each, so this needs the surface code: list
        # all faults of one
        i = next(i for i in at["op"] if int(lines[i].split()[3]).bit_count() < 3)
        change(i, 3, lambda mask: mask | 0b111)
    elif kind == "a slot that flips something else":
        lines[at["slot"][0]] += " 0" if lines[at["slot"][0]].split()[2:3] != ["0"] else " 1"
    elif kind == "a line that is no logical operator":
        change(at["line"][0], 1, lambda n: n - 1)
        change(at["line"][0], 2, lambda h: h - 1)
        lines.insert(at["line"][0] + 1, "line 1 1 1 1")
    elif kind == "a cap that is too large":
        change(at["line"][0], 3, lambda cap: 100 * cap)
    elif kind == "a low that is too large":
        change(at["line"][0], 4, lambda low: low + 1)
    elif kind == "half of the slots":
        change(at["line"][0], 2, lambda h: h - 1)
    elif kind == "a fault that is left out":
        del lines[at["op"][0]]
    else:
        raise ValueError(kind)
    return "\n".join(lines) + "\n"


KINDS = (
    "a larger bound",
    "a fault that does something else",
    "a slot that flips something else",
    "a line that is no logical operator",
    "a cap that is too large",
    "a low that is too large",
    "half of the slots",
    "a fault that is left out",
)
SOURCE = (
    "import LerProof.LoadWindow\nset_option Elab.async false\nset_option maxRecDepth 100000\n"
    'circuit_floor run "circuit.stim" "floor.txt"\n#print axioms run.floor\n'
)


class TestLean:
    def test_accepts(self, library, tmp_path):
        found = floor.find(THREE)
        assert floor.prove(tmp_path, THREE, found) == found.bound
        claim = (tmp_path / "FloorClaim.lean").read_text(encoding="utf8")
        assert f"({found.x} : Rat) / {found.y} ≤ run.circuit.ler D" in claim

    def test_certificate(self, library, tmp_path):
        """The proved pair of a certificate lies around the logical error rate of the best decoder,
        and so does the pair for the decoders that read only the strip.
        """
        circuit = surface(3, 2)
        out = certify(circuit, "pymatching", route="chain", directory=tmp_path, seed=1, shots=0)
        assert out.interval() == (0, out.bound)
        lower = out.floor()
        assert out.interval() == (lower, out.bound) and lower == floor.best(circuit).bound
        assert float(lower) <= floor.best_decoder(circuit) <= float(out.bound)
        assert "Every decoder: at least" in str(out)
        keep = floor.strip_detectors(circuit)
        narrow, upper = out.interval(strip=True)
        assert (
            narrow == floor.best(circuit, keep=keep).bound and lower < narrow and upper == out.bound
        )
        assert float(narrow) <= floor.best_decoder(circuit, keep=keep) <= float(upper)
        assert "Every decoder that reads only the detectors of the strip: at least" in str(out)
        again = type(out).load(tmp_path)
        assert again.interval() == (lower, out.bound)
        assert again.interval(strip=True) == (narrow, out.bound)

    def test_certificate_with_walks(self, library, tmp_path, monkeypatch):
        """The bounds from walks are claims of the certificate, and they are the larger ones."""
        circuit = surface(3, 2)
        out = certify(circuit, "pymatching", route="chain", directory=tmp_path, seed=1, shots=0)
        proved = []

        def accept(folder, circuit, walks, **options):
            proved.append((folder.name, walks.theorem))
            return walks.bound

        # what Lean says about these files is tested in test_walks.py
        monkeypatch.setattr("scalerqec.certify.walks.prove_walks", accept)
        lower = out.floor(walks=True)
        assert proved == [("walks", "walks_every_bound"), ("walks_strip", "walks_strip_bound")]
        assert lower == find_walks(circuit, every=True).bound > floor.best(circuit).bound
        narrow = find_walks(circuit).bound
        assert out.interval() == (lower, out.bound)
        assert out.interval(strip=True) == (narrow, out.bound)
        again = type(out).load(tmp_path)
        assert again.interval() == out.interval()
        assert again.interval(strip=True) == out.interval(strip=True)
        check = again.cross_check(seconds=3)
        assert check.consistent and check.lower.theorem == "walks_strip_bound"

    def test_no_walks_for_other_circuits(self, library, tmp_path):
        """The other lower ends are proved, and a note says why the ones from walks are missing."""
        out = Certificate("chain", [], tmp_path)
        assert out.floor(THREE, walks=True) == floor.best(THREE).bound
        assert "walks_every_bound" not in {c.theorem for c in out.claims}
        assert any(note.startswith("no lower end from walks") for note in out.notes)

    @pytest.mark.parametrize("kind", KINDS)
    def test_refuses(self, library, tmp_path, kind):
        """Lean's kernel refuses a certificate with a wrong entry: the loader does not look at what
        the faults do.
        """
        circuit = surface(3, 1)
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        good = floor.text(floor.find(circuit))
        wrong = tampered(good, kind)
        assert wrong != good
        (tmp_path / "floor.txt").write_text(wrong, encoding="utf8", newline="\n")
        (tmp_path / "FloorProof.lean").write_text(SOURCE, encoding="utf8", newline="\n")
        with pytest.raises(LeanError) as refused:
            lean.compile_file(tmp_path, "FloorProof")
        assert re.search(r"\(kernel\)", str(refused.value))

    def test_same_file_untouched(self, library, tmp_path):
        """The certificate that the wrong ones were made from is accepted."""
        circuit = surface(3, 1)
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        (tmp_path / "floor.txt").write_text(
            floor.text(floor.find(circuit)), encoding="utf8", newline="\n"
        )
        (tmp_path / "FloorProof.lean").write_text(SOURCE, encoding="utf8", newline="\n")
        said = lean.compile_file(tmp_path, "FloorProof").messages
        assert lean.axioms_of(said, "run.floor") <= lean.AXIOMS


ATOMIC = """import LerProof.LoadWindow
set_option Elab.async false
set_option maxRecDepth 100000
#guard_msgs (drop error) in
circuit_floor run "circuit.stim" "wrong.txt"
open Lean Elab Command in
run_cmd do
  for (n, _) in (← getEnv).constants.map₂.toList do
    if (`run).isPrefixOf n then throwError "{n} is left"
circuit_floor run "circuit.stim" "floor.txt"
#print axioms run.@NAME@
"""


class TestAtomic:
    @pytest.mark.parametrize("keep", [None, "strip"])
    @pytest.mark.parametrize("find", [floor.find, floor.find_slab])
    def test_nothing_is_left(self, library, tmp_path, find, keep):
        """A refused certificate leaves no constant behind, and the right one is accepted afterwards
        under the same name.
        """
        circuit = surface(3, 1)
        found = find(circuit, keep=floor.strip_detectors(circuit) if keep else None)
        good = floor.text(found)
        wrong = tampered(good, "a larger bound")
        for name, content in (
            ("circuit.stim", floor.circuit_text(circuit)),
            ("floor.txt", good),
            ("wrong.txt", wrong),
        ):
            (tmp_path / name).write_text(content, encoding="utf8", newline="\n")
        name = "floor_strip" if keep else "floor"
        (tmp_path / "Atomic.lean").write_text(
            ATOMIC.replace("@NAME@", name), encoding="utf8", newline="\n"
        )
        said = lean.compile_file(tmp_path, "Atomic").messages
        assert lean.axioms_of(said, f"run.{name}") <= lean.AXIOMS
        assert sum("logical error rate at least" in m for m in said) == 1


def paths_of(slab):
    """All paths from the first node to the last one, as lists of slots, by plain enumeration."""
    arcs = []
    for level, layer in enumerate(slab.layers):
        for s, t in layer:
            arcs.append((level, s, t, len(arcs)))
    out = []

    def walk(level, node, path):
        if level == len(slab.layers):
            if node == len(slab.pots) - 1:
                out.append(path)
            return
        for lv, s, t, r in arcs:
            if lv == level and s == node:
                walk(level + 1, t, [*path, r])

    walk(0, 0, [])
    return arcs, out


WITH_SLAB = (
    "three bits",
    "repetition 5, two rounds",
    "surface 3, one round",
    "surface 3, two rounds",
)


def check_slab(circuit, slab):
    """The numbers of a slab against the plain enumeration of its paths: the sum over the sets of
    ``c`` arcs on a path, each set once; the sums over the paths between two nodes; and what the
    slots and the nodes flip. Returns the operations of the slab.
    """
    from itertools import combinations
    from math import prod

    den, count = slab.den, slab.detectors
    arcs, paths = paths_of(slab)
    assert paths and all(len(path) == slab.c + slab.k for path in paths) and slab.k < slab.c
    sets = {frozenset(sub) for path in paths for sub in combinations(path, slab.c)}
    assert slab.value == sum(prod(min(slab.q[r], slab.theta) for r in sub) for sub in sets)
    assert slab.exact == Fraction(
        prod(den - m for m in slab.m) * slab.value, den ** (len(slab.q) + slab.c)
    )
    # the pieces of the paths between two nodes
    between = {}
    for path in paths:
        for i in range(len(path)):
            for j in range(i + 1, len(path) + 1):
                between.setdefault((arcs[path[i]][1], arcs[path[j - 1]][2], j - i), set()).add(
                    tuple(path[i:j])
                )
    for (_, _, steps), pieces in between.items():
        assert (
            sum(prod(min(slab.q[r], slab.theta) for r in piece) for piece in pieces)
            <= slab.cap**steps
        )
    assert slab.cap**slab.c * den**slab.k <= slab.low**slab.k * den**slab.c and slab.low == min(
        slab.q
    )
    # what is flipped
    assert slab.pots[0] == 0 and slab.pots[-1] == 1 << count
    assert all(slab.names[r] == slab.pots[s] ^ slab.pots[t] for _, s, t, r in arcs)
    effects = floor.fault_effects(floor.read_circuit(circuit))
    seen = set()
    for name_, ops, q, m in zip(slab.names, slab.ops, slab.q, slab.m):
        assert not seen & set(ops)
        seen |= set(ops)
        assert q == sum(
            p * den
            for j, mask in ops.items()
            for i, (p, e) in enumerate(effects[j])
            if mask >> i & 1
        )
        assert m == sum(p * den for j in ops for p, _ in effects[j])
        assert all(
            e == name_
            for j, mask in ops.items()
            for i, (_, e) in enumerate(effects[j])
            if mask >> i & 1
        )
    return seen


class TestSlab:
    @pytest.mark.parametrize("name", WITH_SLAB)
    def test_by_enumeration(self, name):
        circuit = SMALL[name]
        slab = floor.find_slab(circuit)
        check_slab(circuit, slab)
        assert slab.bound <= slab.exact < slab.bound + Fraction(1, slab.y)
        assert float(slab.exact) <= floor.best_decoder(circuit) * (1 + 1e-9)

    def test_more_than_lines(self):
        """With several shortest operators the slab gives more than the lines."""
        circuit = surface(3, 1)
        assert floor.find_slab(circuit).bound > floor.find(circuit).bound
        assert floor.best(circuit).bound >= floor.find_slab(circuit).bound


class TestSlabs:
    @pytest.mark.parametrize("name", WITH_SLAB)
    def test_by_enumeration(self, name):
        """The slabs of all rounds: each one is right, no two share an operation, and the bound is
        the sum of their floors times one minus the sum of the probabilities of the patterns with
        ``c`` or ``k`` slots on, at most.
        """
        from itertools import combinations
        from math import prod

        circuit = SMALL[name]
        many = floor.find_slabs(circuit, least=0)
        den = many.den
        used = set()
        floors = masses = Fraction(0)
        for slab in many.slabs:
            ops = check_slab(circuit, slab)
            assert not used & ops
            used |= ops
            floors += slab.exact
            for size in (slab.c, slab.k):
                masses += sum(Fraction(prod(sub), den**size) for sub in combinations(slab.q, size))
        assert many.exact == floors * max(0, 1 - masses)
        assert many.bound <= many.exact < many.bound + Fraction(1, many.y)
        assert float(many.exact) <= floor.best_decoder(circuit) * (1 + 1e-9)

    def test_more_than_one_slab(self):
        """The rounds add up; and the best of all is at least each of them."""
        circuit = surface(3, 2)
        many = floor.find_slabs(circuit)
        assert len(many.slabs) > 1 and many.bound > floor.find_slab(circuit).bound
        windows = runs.find_runs(circuit)
        assert windows.bound > many.bound > floor.find(circuit).bound
        assert floor.best(circuit).bound == windows.bound and isinstance(
            floor.best(circuit), runs.Runs
        )
        assert len(floor.find_slabs(circuit, most=1).slabs) == 1


def tampered_slab(text: str, kind: str, which: int = 0) -> str:
    """A certificate of a slab with one wrong entry, in the slab number ``which``."""
    lines = text.splitlines()
    slabs = [i for i, x in enumerate(lines) if x.split()[0] == "slab"]
    first = slabs[which]
    last = slabs[which + 1] if which + 1 < len(slabs) else len(lines)
    before = max((i for i in range(first) if lines[i].split()[0] == "arc"), default=0)
    at = {
        key: [
            i
            for i, x in enumerate(lines)
            if x.split()[0] == key and (key in ("bound", "op") or before < i < last)
        ]
        for key in ("bound", "slab", "slot", "op", "node", "arc")
    }
    slots_before = sum(1 for x in lines[:before] if x.split()[0] == "slot")
    at["op"] = [i for i in at["op"] if int(lines[i].split()[2]) >= slots_before]

    def change(i: int, field: int, new) -> None:
        words = lines[i].split()
        words[field] = str(new(int(words[field])))
        lines[i] = " ".join(words)

    nodes = len(at["node"])
    if kind == "a larger bound":
        change(at["bound"][0], 1, lambda x: x + 1)
    elif kind == "a cap that is too large":
        change(at["slab"][0], 4, lambda cap: 100 * cap)
    elif kind == "a low that is too large":
        change(at["slab"][0], 5, lambda low: low + 1)
    elif kind == "half of the slots":
        change(at["slab"][0], 6, lambda c: c - 1)
        change(at["slab"][0], 7, lambda k: k + 1)
    elif kind == "an arc to another node":
        change(at["arc"][0], 2, lambda t: (t + 1) % nodes)
    elif kind == "a node with another potential":
        lines[at["node"][1]] += " 0" if lines[at["node"][1]].split()[2:3] != ["0"] else " 1"
    elif kind == "an end that is not the observable":
        change(at["slab"][0], 2, lambda fin: fin - 1)
    elif kind == "a slot that flips something else":
        lines[at["slot"][0]] += " 0" if lines[at["slot"][0]].split()[2:3] != ["0"] else " 1"
    elif kind == "a fault that is left out":
        del lines[at["op"][0]]
    elif kind == "a value that is too large":
        change(at["slab"][0], 8, lambda value: value + 1)
    elif kind == "a mass that is too small":
        change(at["slab"][0], 9, lambda mass: mass - 1)
    elif kind == "the same slab twice":
        block = lines[before + 1 : last]
        ops = [i for i, x in enumerate(lines) if x.split()[0] == "op"]
        lines[ops[0] : ops[0]] = block
    else:
        raise ValueError(kind)
    return "\n".join(lines) + "\n"


SLAB_KINDS = (
    "a larger bound",
    "a cap that is too large",
    "a low that is too large",
    "half of the slots",
    "an arc to another node",
    "a node with another potential",
    "an end that is not the observable",
    "a slot that flips something else",
    "a fault that is left out",
)


class TestLeanSlab:
    def test_accepts(self, library, tmp_path):
        circuit = surface(3, 1)
        found = floor.find_slab(circuit)
        assert floor.prove(tmp_path, circuit, found) == found.bound
        assert "floor 2" in (tmp_path / "floor.txt").read_text(encoding="utf8")

    @pytest.mark.parametrize("kind", SLAB_KINDS)
    def test_refuses(self, library, tmp_path, kind):
        """Lean's kernel refuses the certificate of a slab with a wrong entry."""
        circuit = surface(3, 1)
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        good = floor.text(floor.find_slab(circuit))
        wrong = tampered_slab(good, kind)
        assert wrong != good
        (tmp_path / "floor.txt").write_text(wrong, encoding="utf8", newline="\n")
        (tmp_path / "FloorProof.lean").write_text(SOURCE, encoding="utf8", newline="\n")
        with pytest.raises(LeanError) as refused:
            lean.compile_file(tmp_path, "FloorProof")
        assert re.search(r"\(kernel\)", str(refused.value))


SLABS_KINDS = (
    "a larger bound",
    "a low that is too large",
    "half of the slots",
    "an arc to another node",
    "a node with another potential",
    "a slot that flips something else",
    "a fault that is left out",
    "a value that is too large",
    "a mass that is too small",
    "the same slab twice",
)


class TestLeanSlabs:
    def test_accepts(self, library, tmp_path):
        circuit = surface(3, 2)
        found = floor.find_slabs(circuit)
        assert len(found.slabs) > 1
        assert floor.prove(tmp_path, circuit, found) == found.bound
        assert (tmp_path / "floor.txt").read_text(encoding="utf8").count("slab ") == len(
            found.slabs
        )

    @pytest.mark.parametrize("kind", SLABS_KINDS)
    def test_refuses(self, library, tmp_path, kind):
        """Lean's kernel refuses the certificate of several slabs with a wrong entry in the second
        one.
        """
        circuit = surface(3, 2)
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        good = floor.text(floor.find_slabs(circuit))
        wrong = tampered_slab(good, kind, 1)
        assert wrong != good
        (tmp_path / "floor.txt").write_text(wrong, encoding="utf8", newline="\n")
        (tmp_path / "FloorProof.lean").write_text(SOURCE, encoding="utf8", newline="\n")
        with pytest.raises(LeanError) as refused:
            lean.compile_file(tmp_path, "FloorProof")
        assert re.search(r"\(kernel\)", str(refused.value))


def rate_of(decoder) -> Fraction:
    """The logical error rate of a decoder on the circuit ``FLAG``, by adding up the eight cases."""
    wrong = Fraction(0)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                syndrome = (a ^ b) | (b ^ c) << 1 | a << 2
                chance = Fraction(1)
                for flip in (a, b, c):
                    chance *= P if flip else 1 - P
                wrong += chance if decoder(syndrome) != a else 0
    return wrong


class TestStrip:
    """The floor for the decoders that read only some of the detectors."""

    def test_detectors(self):
        """The strip of a memory experiment: the places that have a detector in the first round."""
        circuit = surface(3, 2)
        coords = circuit.get_detector_coordinates()
        first = {tuple(v[:2]) for v in coords.values() if v[2] == 0}
        strip = floor.strip_detectors(circuit)
        assert strip == [d for d, v in sorted(coords.items()) if tuple(v[:2]) in first]
        assert len(strip) == 12 < circuit.num_detectors == 16

    @pytest.mark.parametrize("find", [floor.find, floor.find_slab, floor.find_slabs, floor.best])
    def test_below_the_best_reader(self, find):
        """The floor is below the best decoder that reads only the strip. That one is not as good as
        the best of all.
        """
        circuit = surface(3, 2)
        keep = floor.strip_detectors(circuit)
        found = find(circuit, keep=keep)
        best = floor.best_decoder(circuit, keep=keep)
        assert found.keep == keep and found.bound > find(circuit).bound > 0
        assert float(found.exact) <= best * (1 + 1e-9)
        assert floor.best_decoder(circuit) < 0.95 * best

    def test_all_readers(self):
        """All sixteen decoders that read only the first two detectors fail at least as often as the
        floor says; the one that reads the third detector never fails.
        """
        bound = floor.find(FLAG, keep=[0, 1]).bound
        rates = [rate_of(lambda s, table=table: table >> (s & 3) & 1) for table in range(16)]
        assert 0 < bound <= min(rates)
        assert float(min(rates)) == pytest.approx(floor.best_decoder(FLAG, keep=[0, 1]), rel=1e-12)
        assert rate_of(lambda s: s >> 2 & 1) == 0 == floor.best_decoder(FLAG)
        assert floor.find(FLAG).bound == 0

    def test_wrong_detectors(self, tmp_path):
        with pytest.raises(ValueError):
            floor.find(FLAG, keep=[0, 3])
        with pytest.raises(ValueError):
            floor.best_decoder(FLAG, keep=[7])
        with pytest.raises(ValueError):
            floor.prove(tmp_path, FLAG, floor.find(FLAG, keep=[0, 1]), keep=[0])


READERS = """import StripProof
open DecoderProof LerProof

/-- Reads the first two detectors, and nothing else: the first bit is flipped if only the first detector fires. -/
def reader (s : Nat) : Nat := if s &&& 3 = 1 then 1 else 0
/-- Reads the third detector too. -/
def flagged (s : Nat) : Nat := if s.testBit 2 then 1 else 0
"""
COVERED = """
theorem reader_reads (s : Nat) : reader s = reader (s &&& run.strip) := by
  show (if s &&& 3 = 1 then 1 else 0) = if s &&& 3 &&& 3 = 1 then 1 else 0
  rw [Nat.and_assoc]; rfl
theorem covered : (BOUND : Rat) ≤ run.circuit.ler reader := run.floor_strip reader reader_reads
theorem flagged_rate : run.circuit.ler flagged = 0 := by decide +kernel
theorem flagged_reads_more : ¬ ∀ s, flagged s = flagged (s &&& run.strip) := fun h => absurd (h 4) (by decide)
theorem reads_needed : ¬ ∀ D, (BOUND : Rat) ≤ run.circuit.ler D := fun h => absurd (h flagged) (by rw [flagged_rate]; decide +kernel)
#print axioms covered
#print axioms reads_needed
"""


def tampered_strip(text: str, kind: str) -> str:
    """A certificate for the decoders that read a mask, with one wrong entry."""
    lines = text.splitlines()
    at = next(i for i, x in enumerate(lines) if x.startswith("strip "))
    mask = int(lines[at].split()[1])
    if kind == "a detector less":
        # a detector that some slot flips
        d = next(int(x.split()[2]) for x in lines if x.startswith("slot ") and len(x.split()) > 2)
        lines[at] = f"strip {mask ^ 1 << d}"
    elif kind == "all detectors":
        lines[at] = f"strip {(1 << 16) - 1}"
    elif kind == "no mask":
        del lines[at]
    elif kind == "a detector that is not there":
        lines[at] = f"strip {mask | 1 << 16}"
    elif kind == "two masks":
        lines.insert(at, lines[at])
    elif kind == "a larger bound":
        words = lines[at - 1].split()
        lines[at - 1] = f"bound {int(words[1]) + 1} {words[2]}"
    else:
        raise ValueError(kind)
    return "\n".join(lines) + "\n"


class TestLeanStrip:
    def test_readers(self, library, tmp_path):
        """The theorem holds for a decoder that reads the mask only. A decoder that reads the third
        detector is better than the floor, so the hypothesis is needed, and Lean does not take it
        for this decoder.
        """
        bound = floor.prove(tmp_path, FLAG, keep=[0, 1])
        assert bound == floor.best(FLAG, keep=[0, 1]).bound > 0
        claim = (tmp_path / "StripClaim.lean").read_text(encoding="utf8")
        assert "(reads : ∀ s, D s = D (s &&& 3))" in claim and "≤ run.circuit.ler D" in claim
        shown = f"{bound.numerator} / {bound.denominator}"
        (tmp_path / "Readers.lean").write_text(
            READERS + COVERED.replace("BOUND", shown), encoding="utf8", newline="\n"
        )
        said = lean.compile_file(tmp_path, "Readers").messages
        assert lean.axioms_of(said, "covered") <= lean.AXIOMS
        assert lean.axioms_of(said, "reads_needed") <= lean.AXIOMS
        wrong = (
            READERS
            + f"example : ({shown} : Rat) ≤ run.circuit.ler flagged := run.floor_strip flagged (fun _ => rfl)\n"
        )
        (tmp_path / "Wrong.lean").write_text(wrong, encoding="utf8", newline="\n")
        with pytest.raises(LeanError):
            lean.compile_file(tmp_path, "Wrong")

    def test_quiet_end(self, library, tmp_path):
        """The circuit ends with a long stretch of operations that meet no detector of the strip,
        and more than 66 detectors outside of the strip come after it. The sets of that stretch are
        empty and may begin anywhere.
        """
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=13,
            rounds=1,
            before_round_data_depolarization=0.01,
        )
        circuit.append("H", [circuit.num_qubits] * 700)
        keep = floor.strip_detectors(circuit)
        assert circuit.num_detectors - max(keep) > 66
        found = runs.find_runs(circuit, keep=keep)
        assert floor.prove(tmp_path, circuit, found) == found.bound > 0

    @pytest.mark.parametrize("find", [floor.find, floor.find_slab, floor.find_slabs])
    def test_both(self, library, tmp_path, find):
        """The two floors of one circuit, in one file and about the same circuit, for each kind of
        certificate.
        """
        circuit = surface(3, 2)
        wide, narrow = find(circuit), find(circuit, keep=floor.strip_detectors(circuit))
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        (tmp_path / "floor.txt").write_text(floor.text(wide), encoding="utf8", newline="\n")
        (tmp_path / "strip.txt").write_text(floor.text(narrow), encoding="utf8", newline="\n")
        source = SOURCE + (
            'circuit_floor run "circuit.stim" "strip.txt"\n#print axioms run.floor_strip\nopen DecoderProof LerProof\n'
            f"example (D : Nat → Nat) : ({wide.x} : Rat) / {wide.y} ≤ run.circuit.ler D := run.floor D\n"
            f"example (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& {sum(1 << d for d in narrow.keep)})) :\n"
            f"    ({narrow.x} : Rat) / {narrow.y} ≤ run.circuit.ler D := run.floor_strip D reads\n"
        )
        (tmp_path / "Both.lean").write_text(source, encoding="utf8", newline="\n")
        said = lean.compile_file(tmp_path, "Both").messages
        assert lean.axioms_of(said, "run.floor") <= lean.AXIOMS
        assert lean.axioms_of(said, "run.floor_strip") <= lean.AXIOMS

    @pytest.mark.parametrize(
        "kind, by",
        [
            ("a detector less", "kernel"),
            ("all detectors", "kernel"),
            ("no mask", "kernel"),
            ("a larger bound", "kernel"),
            ("a detector that is not there", "loader"),
            ("two masks", "loader"),
        ],
    )
    def test_refuses(self, library, tmp_path, kind, by):
        """A certificate for the strip is refused with another mask."""
        circuit = surface(3, 2)
        (tmp_path / "circuit.stim").write_text(
            floor.circuit_text(circuit), encoding="utf8", newline="\n"
        )
        good = floor.text(floor.find_slabs(circuit, keep=floor.strip_detectors(circuit)))
        (tmp_path / "strip.txt").write_text(
            tampered_strip(good, kind), encoding="utf8", newline="\n"
        )
        source = SOURCE.replace("floor.txt", "strip.txt").partition("#print")[0]
        (tmp_path / "StripProof.lean").write_text(source, encoding="utf8", newline="\n")
        with pytest.raises(LeanError) as refused:
            lean.compile_file(tmp_path, "StripProof")
        assert bool(re.search(r"\(kernel\)", str(refused.value))) == (by == "kernel")
