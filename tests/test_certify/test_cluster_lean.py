"""The Lean command ``cluster_certificate`` on small graphs whose edges have up to seven detectors.

It accepts the certificates of the generator, and its numbers of logical operators are never below
the exact ones. It rejects certificates in which something is wrong, unless the theorem is true all
the same.
"""

import json

import numpy as np
import pytest

from scalerqec.certify import cluster, codes, lean

from .test_cluster import SMALL, exact_counts, random_circuit

ATTEMPT = """import LerProof.LoadCluster
open Lean Elab Command

/-- Load a certificate.  Say how many logical operators of each size there can be, or why it was rejected.  Nothing is kept. -/
elab "attempt " circuit:str file:str most:num : command => do
  let before ← get
  let answer ← try
      elabCommand (← `(cluster_certificate $(mkIdent `c) $circuit $file))
      if let some e := (← get).messages.toList.find? (·.severity == .error) then throwError e.data
      let numbers ← (List.range (most.getNat + 1)).mapM fun w => do
        match Kernel.whnf (← getEnv) {} (mkApp (mkConst `c.number) (mkNatLit w)) with
        | .ok (.lit (.natVal n)) => pure n
        | _ => throwError "there is no number for the size {w}"
      let axioms := (← collectAxioms `c.counts) ++ (← collectAxioms `c.bound)
      unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do throwError "{axioms}"
      pure s!"accepted {numbers}"
    catch e => pure s!"rejected {← e.toMessageData.toString}"
  set before
  logInfo answer
"""


def attempts(folder, cases):
    """What Lean says about some certificates: the numbers of logical operators, or the reason why
    it rejects them. Each case has a circuit, the text of the certificate, and the largest size that
    is asked for.
    """
    lines = [ATTEMPT]
    for i, (circuit, text, most) in enumerate(cases):
        (folder / f"{i}.stim").write_text(str(circuit), encoding="utf8")
        (folder / f"{i}.cert").write_text(text, encoding="utf8")
        lines.append(f'attempt "{i}.stim" "{i}.cert" {most}')
    (folder / "Attempts.lean").write_text("\n".join(lines) + "\n", encoding="utf8")
    said = lean.compile_file(folder, "Attempts", memory=3000).messages
    assert len(said) == len(cases)
    return [
        json.loads(x[9:]) if x.startswith("accepted ") else x.removeprefix("rejected ")
        for x in said
    ]


class Certificate:
    """The numbers in a certificate, so that they can be changed."""

    def __init__(self, circuit, size, symmetric=False):
        self.circuit = circuit
        self.graph = cluster.cluster_graph(circuit)
        self.moves = (
            cluster.symmetries(self.graph) if symmetric else cluster.no_symmetries(self.graph)
        )
        self.forest = cluster.search(self.graph, self.moves, size)
        self.claims = cluster.bounds(self.graph, self.forest)
        text = cluster.certificate_text(self.graph, self.moves, self.forest, self.claims)
        self.lines = [[int(x, 16) for x in line.split()] for line in text.splitlines()]
        self.edge = 1
        self.move = 1 + len(self.graph.edges) + len(self.moves.extra)
        self.root = self.move + 4 * len(self.moves.moves)
        self.claim = self.root + 2 * len(self.moves.starts)

    def case(self, lines):
        """A case for :func:`attempts`."""
        text = "\n".join(" ".join(f"{x:x}" for x in line) for line in lines) + "\n"
        return self.circuit, text, len(self.graph.edges)

    def worth(self, start, plan):
        """The value of a search if nothing is checked: what the checker must find if it accepts the
        plan. A plan that is no list of entries raises an ``IndexError``.
        """
        edges, flips = self.graph.edges + self.moves.extra, self.graph.flips + self.moves.flips
        W, numbers, value = self.forest.size, iter(plan), 0

        def take():
            for x in numbers:
                return x
            raise IndexError("the plan is too short")

        def digit(place, u, n=1):
            nonlocal value
            value += n << 32 * (place * (W + 1) + u)

        def visit(violated, mask, free, u):
            here = take()
            while True:
                e, kind = divmod(take(), 8)
                if kind == 0 and e < 64:
                    digit(1, u + 1, sum(here in edges[f] for f in free) if e else 0)
                    return
                if kind == 0:
                    here = e - 64
                    continue
                free = free - {e}
                after, flip = violated ^ set(edges[e]), mask ^ flips[e]
                if kind == cluster.GO:
                    visit(after, flip, free, u + 1)
                elif kind == cluster.CYCLE:
                    digit(0 if flip else 2, u + 1)
                else:
                    digit(1, u + 1)
                    more = take()
                    for _ in range(more % 8 if kind == cluster.STOP else 1):
                        take()
                    if kind == cluster.CLOSE:
                        digit(0 if flip ^ flips[more] else 2, u + 2)

        visit(set(edges[start]), flips[start], frozenset(range(len(edges))) - {start}, 1)
        return value

    def refit(self, lines):
        """Give each start edge the value that belongs to its plan, so that no other mistake is
        hidden by a wrong value.
        """
        for i in range(self.root, self.claim, 2):
            try:
                lines[i][1] = self.worth(lines[i][0], lines[i + 1])
            except IndexError:
                pass
        return lines


def entries(plan):
    """The place, the kind and the length of each entry in a plan. The kinds are those of the
    generator, ``turn``, ``low`` for the rejection of all other edges, and ``done``. The entry of an
    edge after which the search goes on contains all entries behind it.
    """
    out = []

    def visit(i):
        i += 1
        while True:
            e, kind = divmod(plan[i], 8)
            if kind == 0 and e < 64:
                out.append((i, "low" if e else "done", 1))
                return i + 1
            place = len(out)
            out.append((i, kind or "turn", 0))
            end = {0: i + 1, 1: i + 1, 2: i + 2 + plan[i + 1] % 8, 4: i + 3, 5: i + 3}.get(
                kind
            ) or visit(i + 1)
            out[place] = i, kind or "turn", end - i
            i = end

    assert visit(0) == len(plan)
    return out


SEEDS = range(8)


def test_right_certificates(library, tmp_path, monkeypatch):
    """The numbers in the theorem are those of the generator, and none is below the exact one."""
    certificates = [Certificate(random_circuit(seed), 3 + seed) for seed in SEEDS]
    assert max(len(e) for c in certificates for e in c.graph.edges) == 7
    for name in SMALL:
        monkeypatch.setitem(codes.BICYCLE, name, SMALL[name])
        circuit = codes.capacity(*codes.bicycle(name), 0.01, place=codes.places(name))
        certificates.append(Certificate(circuit, 5, symmetric=True))
    noisy = Certificate(codes.circuit_level("three", 3, 1e-4), 4, symmetric=True)
    assert noisy.moves.extra and any(noisy.moves.flips)
    kinds = {
        kind
        for c in certificates
        for i in range(c.root, c.claim, 2)
        for _, kind, _ in entries(c.lines[i + 1])
    }
    assert kinds == {1, 2, 3, 4, 5, "turn", "low", "done"}  # all entries that a plan can have
    said = attempts(tmp_path, [c.case(c.refit(c.lines)) for c in [*certificates, noisy]])
    for c, numbers in zip([*certificates, noisy], said):
        assert numbers == [c.forest.count(w) for w in range(len(c.graph.edges) + 1)]
        if c is not noisy:
            exact = exact_counts(c.graph)
            assert all(a >= b for a, b in zip(numbers, exact))
            d = c.forest.distance
            assert not any(numbers[:d]) and (d > c.forest.size or numbers[d] == exact[d])


def wrong_graphs(c):
    """Certificates whose edges, start edges, sizes or bounds are wrong, and what Lean should say
    about each of them.
    """
    n = len(c.graph.edges)

    def change(line, new):
        lines = [row.copy() for row in c.lines]
        lines[line] = new
        return lines

    e = next(j for j, ends in enumerate(c.graph.edges) if len(ends) == 7)
    row = c.lines[c.edge + e]
    yield change(c.edge + e, row[:1]), "has no detector"
    yield change(c.edge + e, [*row, 7]), "has 8 detectors, and at most 7 are possible"
    yield change(c.edge + e, [*row[:-1], row[-2]]), "has wrong detectors"
    yield change(c.edge + e, [row[0], row[2], row[1], *row[3:]]), "has wrong detectors"
    yield change(c.edge + e, row[:-1]), "but the certificate has no such edge"
    yield change(c.edge + e, [row[0] ^ 1, *row[1:]]), "but the certificate has no such edge"
    yield change(c.edge + e, c.lines[c.edge + (e + 1) % n]), "but the certificate has no such edge"
    head = c.lines[0]
    twice = [head[:3] + [n + 1] + head[4:], *c.lines[1 : c.edge + n], row, *c.lines[c.edge + n :]]
    yield twice, "but the certificate has such an edge"
    yield [head[:3] + [n, 1] + head[5:], *twice[1:]], "the start edges do not reach all edges"
    less = [head[:6] + [head[6] - 1] + head[7:], *c.lines[1 : c.root], *c.lines[c.root + 2 :]]
    yield less, "the start edges do not reach all edges"
    yield change(0, [*head[:2], head[2] + 1, *head[3:]]), "does not find what the certificate says"
    u, v, top, x, y = c.lines[c.claim]
    yield change(c.claim, [u, v, top, x - 1, y]), "is too small"


def wrong_plans(c):
    """Certificates in which one entry of a plan is wrong, but the value fits. There is at least one
    for each kind of entry.
    """
    for i in range(c.root, c.claim, 2):
        plan = c.lines[i + 1]
        for place, kind, length in entries(plan):
            new = []
            if kind in ("low", "done"):
                if kind == "low":
                    new.append([0])  # there are other free edges
                    t, more = plan[place] // 64, plan[place] // 8 % 8
                    if t:
                        # some edge has more violated detectors
                        new.append([8 * (8 * (t - 1) + more)])
                    new.append([8 * (8 * t + 7)])  # the edges at the detector have more of them
            elif kind == "turn":
                new.append([])  # the next edge does not have the detector where the search went on
            else:
                e = plan[place] // 8
                new.append([])  # an edge was not tried
                if kind != cluster.CYCLE:
                    new.append([8 * e + cluster.CYCLE])  # there are violated detectors
                if kind == cluster.GO:
                    new.append([8 * e + cluster.STOP, 8 * 7])  # the search could go on
                if kind == cluster.STOP and plan[place + 1] >= 8:
                    # some edge has more of them
                    new.append([8 * e + cluster.STOP, plan[place + 1] // 8 * 8 - 8])
                if kind in (cluster.STUCK, cluster.CLOSE):
                    new.append([8 * e + cluster.STOP, 8 * 7])
            for numbers in new:
                lines = [row.copy() for row in c.lines]
                lines[i + 1] = plan[:place] + numbers + plan[place + length :]
                yield kind, c.refit(lines)


def test_wrong_certificates(library, tmp_path):
    c = Certificate(random_circuit(2), 6)
    cases, wanted = zip(*wrong_graphs(c))
    said = attempts(tmp_path, [c.case(lines) for lines in cases])
    for text, answer in zip(wanted, said):
        assert isinstance(answer, str) and text in answer


def test_wrong_plans(library, tmp_path):
    """The kernel notices if an edge is missing, or if the reason for a stop is wrong. Sometimes the
    search needs no reason at this place, and then the theorem is still true.
    """
    rng = np.random.default_rng(1)
    cases = []
    for seed in range(3):
        c = Certificate(random_circuit(seed), 3 + seed)
        found = list(wrong_plans(c))
        for kind in (1, 2, 3, 4, 5, "turn", "low"):
            some = [lines for k, lines in found if k == kind]
            cases += [(kind, c, some[i]) for i in rng.permutation(len(some))[:4]]
    said = attempts(tmp_path, [c.case(lines) for _, c, lines in cases])
    rejected = dict.fromkeys((1, 2, 3, 4, 5, "turn", "low"), 0)
    for (kind, c, _), answer in zip(cases, said):
        if isinstance(answer, str):
            assert "the plan" in answer or "does not find what the certificate says" in answer
            rejected[kind] += 1
        else:
            assert all(a >= b for a, b in zip(answer, exact_counts(c.graph)))
    assert min(rejected.values()) > 0 and sum(rejected.values()) > 0.8 * len(cases)


def test_wrong_symmetries(library, tmp_path, monkeypatch):
    monkeypatch.setitem(codes.BICYCLE, "three", SMALL["three"])
    c = Certificate(
        codes.capacity(*codes.bicycle("three"), 0.01, place=codes.places("three")),
        4,
        symmetric=True,
    )
    assert c.moves.moves and len(c.moves.starts) < len(c.graph.edges)
    cases = []
    for line in range(c.move, c.root):
        lines = [row.copy() for row in c.lines]
        row = lines[line]
        if len(row) > 1:
            row[0], row[1] = (row[1], row[0]) if row[0] != row[1] else (row[0] ^ 1, row[1])
        else:
            row[0] ^= 1
        cases.append(c.case(lines))
    lines = [row.copy() for row in c.lines]
    lines[c.root][2] -= 1  # the walk along the first symmetry stops too early
    cases.append(c.case(lines))
    said = attempts(tmp_path, cases)
    assert all("symmetry" in answer for answer in said[:-1])
    assert "do not reach all edges" in said[-1]


def test_several_modules(library, tmp_path):
    """The parts of a certificate can be checked in several modules. The theorems are the same."""
    c = Certificate(random_circuit(2), 6)
    circuit, text, _ = c.case(c.lines)
    (tmp_path / "c.stim").write_text(str(circuit), encoding="utf8")
    (tmp_path / "c.cert").write_text(text, encoding="utf8")
    n = len(c.moves.starts)
    theorems = [
        f"c.{name}" for name in ("counts", "distance", "bound", "scaled", "falls", "corrects")
    ]
    numbers = [c.forest.count(w) for w in range(len(c.graph.edges) + 1)]
    look = "".join(f"#check @{name}\n#print axioms {name}\n" for name in theorems)
    look += f"example : (List.range {len(numbers)}).map c.number = {numbers} := by decide +kernel\n"

    def module(name, imports, command, more=""):
        lines = [f"import {x}\n" for x in imports] + [
            f"open DecoderProof LerProof\n{command}\n{more}"
        ]
        (tmp_path / f"{name}.lean").write_text("".join(lines), encoding="utf8")
        return lean.compile_file(tmp_path, name, memory=3000).messages

    whole = module(
        "Whole", ["LerProof.LoadCluster"], 'cluster_certificate c "c.stim" "c.cert"', look
    )
    module("Tables", ["LerProof.LoadCluster"], 'cluster_tables c "c.cert"')
    module("First", ["Tables"], f'cluster_searches c "c.cert" 0 {n // 2}')
    with pytest.raises(lean.LeanError, match="found"):  # some searches are missing
        module("Claims", ["First"], 'cluster_claims c "c.stim" "c.cert"')
    module("Second", ["Tables"], f'cluster_searches c "c.cert" {n // 2} {n}')
    split = module("Claims", ["First", "Second"], 'cluster_claims c "c.stim" "c.cert"', look)
    assert len(whole) == 2 * len(theorems) + 1 and whole[1:] == split[1:]
    for name in theorems:
        assert lean.axioms_of(split, name) <= lean.AXIOMS


@pytest.mark.parametrize("seed", [0, 4])
def test_random_changes(library, tmp_path, seed):
    """Whatever is changed at random, Lean never accepts numbers that are too small."""
    c = Certificate(random_circuit(seed), 5)
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(50):
        lines = [row.copy() for row in c.lines]
        row = lines[rng.integers(len(lines))]
        i = rng.integers(len(row))
        old = row[i]
        row[i] = [
            old + 1,
            max(old - 1, 0),
            old ^ 1 << int(rng.integers(6)),
            row[rng.integers(len(row))],
        ][rng.integers(4)]
        if rng.random() < 0.2:
            del row[i]
        cases.append(c.case(c.refit(lines) if rng.random() < 0.7 else lines))
    said = attempts(tmp_path, cases)
    exact = exact_counts(c.graph)
    assert sum(isinstance(answer, str) for answer in said) > 30
    assert all(a >= b for answer in said if isinstance(answer, list) for a, b in zip(answer, exact))
