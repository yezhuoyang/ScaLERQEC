"""One decoder and the draws of a certificate.

The logical error rate of a decoder within the contract is the bound times the probability that a
draw is accepted and the decoder is wrong: exactly in the chain route, and up to the probability of
very many faults in the cluster route. Here tiny circuits are enumerated completely for this
identity, the programs that count are compared with the sums, the theorems of Lean are compared with
them as well, and Lean is given wrong numbers and wrong claims.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import (
    Certificate,
    LeanError,
    Unsupported,
    certify,
    cluster,
    codes,
    drawn,
    lean,
    lightest,
)
from scalerqec.certify import drawn_cluster as dc
from scalerqec.certify.certificate import new_files
from scalerqec.certify.decoders import compile_decoder
from scalerqec.certify.model import error_model, matching_graph, read_circuit

from .test_certify import matching_answers, rate, surface
from .test_drawn import BITS, TINY, lean_list, next_name, sampler_for
from .test_drawn_cluster import SMALL, Everything, close, random_circuit, setting

AXIOMS = {"Classical.choice", "Quot.sound", "propext"}

# ------------------------------------------------------------------------------------------- the
# identity, by enumeration


@pytest.mark.parametrize("seed", range(30))
def test_identity_for_one_decoder(seed):
    """Every pattern of faults of a random circuit. A pattern is accepted with the probability
    ``mu / U`` if the rule selects a way for it (``test_identity_by_enumeration``). So ``U`` times
    the probability that a draw is accepted and a decoder is wrong is the probability of the
    patterns with a way on which it is wrong. For decoders with the fewest marks this is their rate,
    up to patterns with more than ``top / 2`` flipped marks; for any decoder it is at most the rate.
    """
    circuit = random_circuit(seed, pairs=seed % 2)
    graph, all_ = setting(circuit)
    judge = dc.Judge(graph)
    largest = max(map(len, all_.operators), default=0)
    rng = np.random.default_rng(seed)
    syndromes = sorted(all_.classes)
    within = {
        "least": {s: min(all_.classes[s]) for s in syndromes},
        "greatest": {s: max(all_.classes[s]) for s in syndromes},
        "some": {s: sorted(all_.classes[s])[rng.integers(len(all_.classes[s]))] for s in syndromes},
    }
    any_ = {
        "zero": dict.fromkeys(syndromes, 0),
        "random": {s: int(rng.integers(1 << graph.observables)) for s in syndromes},
    }
    tops = sorted({largest, max(largest - 1, 0), max(largest - 2, 0)})
    rates: Counter = Counter()
    drawn: Counter = Counter()
    for pattern, mu in all_.patterns():
        x = all_.odd(pattern)
        marks = [i for i in range(all_.m) if x >> i & 1]
        verdict = judge.verdict(marks)
        s, a = all_.syndrome[x], all_.flips[x]
        assert verdict.finished and verdict.least == (within["least"][s] != a)
        accepted = {
            top: verdict.possible
            and dc.selected_way(graph, top, pattern, verdict.wrong) is not None
            for top in tops
        }
        for name, answer in {**within, **any_}.items():
            if answer[s] == a:
                continue
            rates[name] += mu
            for top in tops:
                if accepted[top]:
                    drawn[name, top] += mu
                elif name in within:
                    # a failure of a decoder with the fewest marks without a way: many marks were
                    # flipped
                    assert 2 * len(marks) > top
    total = sum(all_.price)
    for top in tops:
        k = (top + 2) // 2
        tail = total**k / math.factorial(k)
        for name in within:
            assert drawn[name, top] <= rates[name] <= drawn[name, top] + tail
            if top == largest:
                assert drawn[name, top] == rates[name]
        for name in any_:
            assert drawn[name, top] <= rates[name]


def small_circuit(name="torus", p=0.02):
    """A bicycle code with 12 qubits and perfect syndromes."""
    old = codes.BICYCLE.get(name)
    codes.BICYCLE[name] = SMALL[name]
    try:
        return codes.capacity(*codes.bicycle(name), p, place=codes.places(name))
    finally:
        if old is None:
            del codes.BICYCLE[name]
        else:
            codes.BICYCLE[name] = old


def exact_rates(circuit, graph, answers=None):
    """By enumeration: the rates of the sure and the possible failures, of the decoder with the
    least observables, and of a decoder that is given by its answer for each syndrome.
    """
    all_ = Everything(circuit, graph)
    out: Counter = Counter()
    for pattern, mu in all_.patterns():
        x = all_.odd(pattern)
        s, a = all_.syndrome[x], all_.flips[x]
        out["sure"] += mu * all_.sure(x)
        out["possible"] += mu * all_.possible(x)
        out["least"] += mu * (min(all_.classes[s]) != a)
        if answers is not None:
            out["decoder"] += mu * (answers[s] != a)
    return out


@pytest.mark.parametrize("name, size, top", [("cyclic", 4, 4), ("torus", 3, 6), ("torus", 2, 5)])
def test_sampler_counts_the_least(name, size, top):
    """The number of accepted draws on which the decoder with the least observables is wrong,
    against the exact probability of the patterns with a way on which it is wrong; with the bound
    that Lean checks, one price for all marks and no parity lemma.
    """
    circuit = small_circuit(name, 0.05)
    graph = cluster.cluster_graph(circuit)
    list_ = dc.cover(graph, cluster.symmetries(graph), size, top, parity=False, own_prices=False)
    all_ = Everything(circuit, graph)
    judge = dc.Judge(graph)
    exact: Counter = Counter()
    for pattern, mu in all_.patterns():
        x = all_.odd(pattern)
        verdict = judge.verdict([i for i in range(all_.m) if x >> i & 1])
        wrong = min(all_.classes[all_.syndrome[x]]) != all_.flips[x]
        assert verdict.least == wrong
        exact["rate"] += mu * wrong
        if verdict.possible and dc.selected_way(graph, top, pattern, verdict.wrong) is not None:
            exact["drawn"] += mu * wrong
            exact["accepted"] += mu
    k = (top + 2) // 2
    assert exact["drawn"] <= exact["rate"] <= exact["drawn"] + graph.total**k / math.factorial(k)
    first = dc.first_part(list_.forest, graph.largest, list_.top)
    bound = max(list_.bound, first) * Fraction(11, 10)
    # the certificate counts at least the operators that are listed
    assert first >= sum(list_.listed.values())
    draws = 40_000
    result = dc.Sampler(circuit, list_, threads=2, bound=bound).run(draws, seed=7)
    assert result.undecided == 0
    assert close(result.least, draws, float(exact["drawn"] / bound))
    assert close(result.accepted, draws, float(exact["accepted"] / bound))
    low, high = result.limits(0.999, "least")
    assert low <= float(exact["rate"]) <= high


@pytest.mark.parametrize("slack", [0, 0.4])
def test_chain_sampler_counts_the_decoder(slack):
    """The chain route: the accepted draws on which PyMatching is wrong, against its exact rate on
    all syndromes.
    """
    circuit = surface(1) if slack == 0 else surface(2, 3e-3)
    sampler = sampler_for(circuit, None, slack, True)
    look = sampler.c.strip.detectors
    exact = rate(circuit, look, matching_answers(circuit, look))
    predict = compile_decoder("pymatching", error_model(circuit)[0])
    n = 40_000
    found = sampler.draw(n, np.random.default_rng(3), predict)
    assert found.sure <= found.wrong <= found.possible and (found.sure < found.possible) == (
        slack > 0
    )
    share = exact / float(sampler.bound)
    assert abs(found.wrong - n * share) < 4 * math.sqrt(n * share * (1 - share))
    assert sampler.draw(100, np.random.default_rng(3)).wrong == 0  # no decoder, nothing counted


# Four bits, single flips before and after two rounds of readout: two errors on the four bits are a
# tie.
TIES = """
    R 0 1 2 3 4 5 6
    X_ERROR(0.0625) 0 1 2 3
    CX 0 4 1 5 2 6
    CX 1 4 2 5 3 6
    M(0.03125) 4 5 6
    DETECTOR rec[-3]
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    M 0 1 2 3
    DETECTOR rec[-4] rec[-3] rec[-7]
    DETECTOR rec[-3] rec[-2] rec[-6]
    DETECTOR rec[-2] rec[-1] rec[-5]
    OBSERVABLE_INCLUDE(0) rec[-1]
"""


def all_runs(circuit: stim.Circuit) -> Counter:
    """Every pattern of faults of a circuit, and what it flips according to the simulator of Stim:
    the probabilities of the pairs (detection events, observable). Nothing here is shared with the
    program that draws: each fault is put into the circuit without noise as a Pauli gate, or as a
    gate before and after a measurement, and the circuit is run.
    """
    program = list(circuit.flattened())
    quiet = [
        stim.CircuitInstruction(x.name, x.targets_copy(), []) if x.name in "MR" else x
        for x in program
    ]

    def run(at: int, before: list[tuple[str, int]], after: list[tuple[str, int]]) -> np.ndarray:
        copy = stim.Circuit()
        for k, ins in enumerate(quiet):
            for gate, q in before if k == at else []:
                copy.append(gate, [q])
            if ins.name not in ("X_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"):
                copy.append(ins)
            for gate, q in after if k == at else []:
                copy.append(gate, [q])
        return copy.compile_sampler().sample(1)

    # all results are certain here, so the results that a fault inverts are the difference to a run
    # without it
    first = run(-1, [], [])
    parities = circuit.compile_m2d_converter(skip_reference_sample=True)

    def effect(at: int, before: list[tuple[str, int]], after: list[tuple[str, int]]) -> int:
        row = parities.convert(
            measurements=run(at, before, after) ^ first, append_observables=True
        )[0]
        return sum(int(b) << i for i, b in enumerate(row))

    options: list[list[tuple[Fraction, int]]] = []
    for at, ins in enumerate(program):
        if not ins.gate_args_copy() or ins.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        p, qubits = Fraction(ins.gate_args_copy()[0]), [q.value for q in ins.targets_copy()]
        if ins.name == "M":
            options += [[(p, effect(at, [("X", q)], [("X", q)]))] for q in qubits]
        elif ins.name == "X_ERROR":
            options += [[(p, effect(at, [("X", q)], []))] for q in qubits]
        else:
            size = {"DEPOLARIZE1": 1, "DEPOLARIZE2": 2}[ins.name]
            for group in zip(*[iter(qubits)] * size):
                paulis = [x for x in itertools.product("IXYZ", repeat=size) if set(x) != {"I"}]
                options.append(
                    [(p / len(paulis), effect(at, list(zip(x, group)), [])) for x in paulis]
                )
    law = Counter({0: Fraction(1)})
    for faults in options:
        new: Counter = Counter()
        for old, mu in law.items():
            new[old] += mu * (1 - sum(p for p, _ in faults))
            for p, own in faults:
                new[old ^ own] += mu * p
        law = new
    assert sum(law.values()) == 1
    return law


@pytest.mark.parametrize("text", [TINY, BITS, TIES], ids=["pairs", "bits", "ties"])
def test_chain_sampler_against_all_patterns(text):
    """The numbers of accepted draws on which a decoder is wrong, against sums over all patterns of
    faults of small circuits (``all_runs``) and all sets of edges of the matching graph: for the
    decoder with the least observable, for PyMatching, for the opposite of the former on ties, and
    for a decoder that always answers with no flip, which breaks the contract.
    """
    circuit = stim.Circuit(text)
    n = circuit.num_detectors
    law = all_runs(circuit)
    graph = matching_graph(error_model(circuit)[0])
    weigh: dict[int, dict[int, int]] = {}  # for each syndrome the least weight in each class
    for chosen in itertools.product((0, 1), repeat=len(graph)):
        s = a = w = 0
        for e in itertools.compress(graph, chosen):
            w += e.weight
            for d in e.detectors:
                s ^= 1 << d
            for o in e.observables:
                a ^= 1 << o
        best = weigh.setdefault(s, {})
        best[a] = min(w, best.get(a, w))
    lightest_ = {
        s: {a for a, w in best.items() if w == min(best.values())} for s, best in weigh.items()
    }

    def number(row) -> int:
        return sum(int(b) << d for d, b in enumerate(row))

    sampler = sampler_for(circuit)
    matching = compile_decoder("pymatching", error_model(circuit)[0])
    decoders = {
        "least": lambda x: np.array([min(lightest_[number(row)]) for row in x], dtype=np.uint8),
        "greatest": lambda x: np.array([max(lightest_[number(row)]) for row in x], dtype=np.uint8),
        "pymatching": matching,
        "zero": lambda x: np.zeros(len(x), dtype=np.uint8),
    }
    draws = 40_000
    counts = {}
    for name, decoder in decoders.items():
        # of all patterns, and of those on which a decoder within the contract can fail
        failures = drawn = Fraction(0)
        for effect, mu in law.items():
            s, a = effect & ((1 << n) - 1), effect >> n
            row = np.array([[s >> d & 1 for d in range(n)]], dtype=np.uint8)
            if int(np.asarray(decoder(row)).reshape(-1)[0]) != a:
                failures += mu
                drawn += mu * (lightest_[s] != {a})
        assert drawn == failures if name != "zero" else drawn < failures
        found = sampler.draw(draws, np.random.default_rng(11), decoder)
        assert close(found.wrong, draws, float(drawn / sampler.bound)), name
        counts[name] = found.wrong
        assert found.least == counts["least"]  # the program's own count, without a decoder
    ties = any(
        len(classes) == 2
        for s, classes in lightest_.items()
        if any(e & ((1 << n) - 1) == s for e in law)
    )
    assert ties == (counts["least"] != counts["greatest"]) and (ties or text != TIES)


# ------------------------------------------------------------------------------------------------
# the theorems, cluster


@pytest.fixture(scope="module")
def small(library, tmp_path_factory):
    """The certificate of the cluster route for a code with 12 qubits."""
    circuit = small_circuit()
    folder = tmp_path_factory.mktemp("torus")
    return circuit, certify(
        circuit, "lightest", route="cluster", shots=0, directory=folder, tell=lambda _: None
    )


def numbers_of(base, name) -> list[str]:
    """The lines of a file of draws."""
    return [
        x
        for x in (base.directory / f"{name}.txt").read_text(encoding="utf8").split("\n")
        if x.strip()
    ]


def test_cluster_operations_in_lean(small):
    """The operations in the law of the theorems are those that the program draws from, fault by
    fault: the kernel evaluates the definition for the circuit in ``circuit.stim``. One changed
    number is refused.
    """
    circuit, base = small
    folder = base.directory
    name = next_name(folder)
    base.drawn(300, 0.9, 5, memory=1150)
    ops = dc.operations(circuit, cluster.cluster_graph(circuit))
    den = math.lcm(*(p.denominator for op in ops for p, _ in op))
    scale = 1

    def text(ops) -> str:
        return lean_list([[(int(p * den * scale), i) for p, i in op] for op in ops])

    head = f"import {name}Proof\nopen DecoderProof LerProof\n"
    lines = (folder / f"{name}statement.txt").read_text(encoding="utf8").split("\n")
    scale = int(lines[0].split()[1]) // den
    same = "example : run.circuit.symptomChannels run.graph = {} := by decide +kernel\n"
    law = "example : draws.channels = run.circuit.symptomChannels run.graph := rfl\n"
    (folder / "Same.lean").write_text(head + same.format(text(ops)) + law, encoding="utf8")
    lean.compile_file(folder, "Same", memory=1150)
    p, i = ops[1][0]
    for k, other in enumerate([(p, (i + 1) % 12), (p + Fraction(1, den * scale), i)]):
        changed = [ops[0], [other, *ops[1][1:]], *ops[2:]]
        (folder / f"Other{k}.lean").write_text(head + same.format(text(changed)), encoding="utf8")
        with pytest.raises(LeanError, match="line 3: "):
            lean.compile_file(folder, f"Other{k}", memory=1150)


def test_cluster_limits_in_lean(small):
    """The limits of the theorems contain the exact rates, and those for one decoder are close."""
    circuit, base = small
    graph = cluster.cluster_graph(circuit)
    h = dc.hypergraph(graph)
    # BP+OSD refuses a syndrome that no set of edges explains
    rows = np.zeros((1, graph.detectors), np.uint8)
    for mark in h.checks.toarray().T.astype(np.uint8):
        if not (rows == mark).all(axis=1).any():
            rows = np.concatenate([rows, rows ^ mark])
    flips = h.outcomes(lightest.PROPOSERS["bposd"](h)(rows))[1]
    answers = {
        sum(int(b) << c for c, b in enumerate(row)): sum(int(b) << i for i, b in enumerate(f))
        for row, f in zip(rows, flips)
    }
    exact = exact_rates(circuit, graph, answers)
    name = next_name(base.directory)
    out = base.drawn(4000, 0.99, 1, decoder="bposd", memory=1150)
    assert set(out.axioms) == AXIOMS and out.confidence == "0.99" and out.route == "drawn"
    names = [c.theorem for c in out.claims]
    assert names == [
        "drawn_limits",
        "drawn_confidence",
        "oneDraw_proper",
        "rule_exists",
        "operations",
        "decoder_limits",
        "decoder_confidence",
        "least_limits",
        "lower_bposd",
    ]
    both, *_, least, lower = out.claims
    # the limits of the certificate are those of all decoders within the contract, and each decoder
    # has its own
    assert (both.lower, both.upper) == (out.lower_limit, out.limit)
    assert out.decoder_limits == {
        "Graph.least": (least.lower, least.upper),
        "bposd": (lower.lower, None),
    }
    assert out.summary()["decoder_limits"].keys() == out.decoder_limits.keys()
    for text in (both.text, least.text):  # each claim can be read alone
        assert not text.startswith("The same") and (
            "unlikely" in text or "have a probability of at most" in text
        )
    assert (
        "or these numbers of draws were unlikely" in least.text
        and "it names a half of a logical operator" in least.text
    )
    assert least.lower <= exact["least"] <= least.upper < Fraction(13, 10) * least.lower
    assert both.lower <= exact["sure"] <= exact["possible"] <= both.upper
    assert both.lower <= least.lower and least.upper <= both.upper
    assert lower.lower <= exact["decoder"] and lower.upper is None
    assert (
        out.size["sure"] <= out.size["least"] <= out.size["accepted"] and out.size["undecided"] == 0
    )
    said = (base.directory / f"{name}Claim.lean").read_text(encoding="utf8")
    assert (
        "nor that the program computes this decoder" in " ".join(said.split())
        and "sorry" not in said
    )
    assert (
        "run.circuit.ler run.graph.least" in said
        and "rule (run.circuit.symptomChannels run.graph)" in said
    )
    U = Fraction(*map(int, dict(x.split(" ", 1) for x in numbers_of(base, name))["bound"].split()))
    assert (
        " ".join(said.split()).count(
            f"The draws were made with the bound U = {U.numerator}/{U.denominator}, about"
        )
        >= 4
    )
    numbers = (base.directory / f"{name}.txt").read_text(encoding="utf8").split("\n")
    assert numbers[3] == f"wrong {out.size['least']} {out.size['least']}" and numbers[4].startswith(
        "lower bposd "
    )
    # the other specification has no definition in Lean, and none is needed for the limits of all
    # decoders
    first = base.drawn(1000, 0.99, 2, specification="first", memory=1150)
    assert [c.theorem for c in first.claims][-2:] == ["decoder_limits", "decoder_confidence"]
    none = base.drawn(1000, 0.99, 2, specification=None, memory=1150)
    assert set(first.decoder_limits) == {"first"} and not none.decoder_limits
    # both are about all decoders
    assert (none.lower_limit, none.limit) == (first.lower_limit, first.limit)
    for x in (out, first, none):
        with pytest.raises(Unsupported, match="no upper bound"):
            print(x.bound)
    assert [c.theorem for c in none.claims] == [
        "drawn_limits",
        "drawn_confidence",
        "oneDraw_proper",
        "rule_exists",
        "operations",
    ]
    assert none.size["sure"] == first.size["sure"]  # the same seed, the same draws
    with pytest.raises(ValueError, match="unknown specification"):
        base.drawn(100, specification="majority")
    with pytest.raises(Unsupported, match="chain route"):
        base.drawn(100, circuit=circuit)


def test_cluster_files_in_lean(small):
    """Files of draws with numbers that are wrong, swapped or missing."""
    circuit, base = small
    folder = base.directory
    name = next_name(folder)
    base.drawn(500, 0.9, 3, memory=1150)
    good = dict(
        line.split(" ", 1)
        for line in (folder / f"{name}.txt").read_text(encoding="utf8").split("\n")
        if line.strip()
    )
    good |= {"draws": "1000", "sure": "100", "possible": "300", "wrong": "200 200"}
    sure, possible, wrong = 100, 300, 200
    a, b = map(int, good["price"].split())
    # the least bound that Lean accepts is the first part of the union bound, with the numbers of
    # the certificate
    graph = cluster.cluster_graph(circuit)
    forest = cluster.search(graph, cluster.symmetries(graph), base.size["searched"])
    first = dc.first_part(forest, graph.largest, int(good["top"]))
    x, y = first.numerator, first.denominator
    assert Fraction(*map(int, good["bound"].split())) >= first

    def file(**changes) -> str:
        new = {**good, **{k: str(v) for k, v in changes.items()}}
        return "".join(f"{k} {v}\n" for k, v in new.items() if v != "None")

    small_bound = "the bound [0-9/]* of the draws is less than the first part of the union bound"
    files = [
        (file(bound=f"{x * 10**9 - 1} {y * 10**9}"), small_bound),
        (file(bound=f"{x // 2} {y}"), small_bound),
        (file(bound=f"{b} {a}", price=f"{x} {y}"), "but the largest price is"),
        (file(price=f"{a} {2 * b}"), "but the largest price is"),
        (file(sure=possible, possible=sure), "sure failures are more than"),
        (file(wrong=f"{sure - 1} {sure - 1}"), f"but {sure} draws are sure failures"),
        (
            file(wrong=f"{possible} {possible + 1}"),
            f"but only {possible} draws are possible failures",
        ),
        (file(wrong=f"{wrong + 1} {wrong}"), "is more than"),
        (file(draws=possible - 1), "accepted draws are more than"),
        (file(wrong=wrong), "wrong is followed by 2 numbers"),
        (file(draws=0, sure=0, possible=0, wrong="0 0"), "there are no draws"),
        (file(top=None), "lines with the names"),
        (file(bound=f"{x} 0"), "not a positive fraction"),
        (file(confidence=1), "between zero and one"),
        (file() + "sure 1\n", "two lines with the name sure"),
        (file() + "maybe 1\n", "no line with the name maybe"),
        (file() + "lower drawn 3\n", "the name drawn is taken"),
        (file() + "lower acting 3\n", "the name acting is taken"),
        (
            file(bound="50 1", sure=900, possible=1000, wrong="900 900"),
            "the lower limit [0-9/]* is above one",
        ),
        (file() + "lower plain 1001\n", "accepted draws are more than"),
    ]
    head = "import Proof\nimport LerProof.LoadDrawnCluster\nopen DecoderProof LerProof\n"
    (folder / "right.txt").write_text(
        file(bound=f"{x} {y}") + "lower plain 1000\n", encoding="utf8"
    )
    (folder / "RightFiles.lean").write_text(
        head + 'drawn_cluster_certificate y from run "right.txt"\n', encoding="utf8"
    )
    said = "\n".join(lean.compile_file(folder, "RightFiles", memory=1150).messages)
    assert f"with the bound {x}/{y} and the price" in said and "(plain) at least" in said
    # an upper limit above one says nothing, and is replaced by one
    (folder / "large.txt").write_text(
        file(bound="5 1", sure=0, possible=1000, wrong="0 300"), encoding="utf8"
    )
    one = "example (D : Nat → Nat) (rule : Drawn.Tally → Nat) (chooses : run.graph.Chooses 0 {} rule)\n"
    one += "    (h : MinWeight run.graph D) : (0 ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ (1 : Rat) / 1) ∨ y.unlikely rule :=\n"
    text = head + 'drawn_cluster_certificate y from run "large.txt"\n' + one.format(good["top"])
    (folder / "Large.lean").write_text(
        text + "  y.drawn chooses h\n#print axioms y.drawn\n", encoding="utf8"
    )
    result = lean.compile_file(folder, "Large", memory=1150)
    said = "\n".join(result.messages)
    assert (
        "within the contract at least 0/1 and at most 1/1;" in said
        and "on 0 to 300 draws at least 0/1 and at most 1/1;" in said
    )
    assert "sorryAx" not in said
    text = head
    for k, (content, _) in enumerate(files):
        (folder / f"wrong{k}.txt").write_text(content, encoding="utf8")
        text += f'drawn_cluster_certificate y{k} from run "wrong{k}.txt"\n'
    (folder / "WrongFiles.lean").write_text(text, encoding="utf8")
    with pytest.raises(LeanError) as error:
        lean.compile_file(folder, "WrongFiles", memory=1150)
    for k, (_, message) in enumerate(files):
        assert re.search(rf"line {k + 4}: [^\n]*{message}", str(error.value)), (k, message)
    # larger numbers of failures of other decoders are refused by the claims, not by the file: see
    # the next test


def test_cluster_wrong_claims_in_lean(small):
    """What the theorems do not say is not accepted."""
    _, base = small
    folder = base.directory
    name = next_name(folder)
    out = base.drawn(2000, 0.99, 4, memory=1150)
    said = (folder / f"{name}Claim.lean").read_text(encoding="utf8")
    top = out.size["top"]
    limits_in_text = re.compile(
        r"theorem least_limits.*?\((\d+) : Rat\) / (\d+) ≤ .*? ≤ \((\d+) : Rat\) / (\d+)\)",
        re.DOTALL,
    )
    low, below, high, above = map(int, limits_in_text.search(said).groups())
    assert (Fraction(low, below), Fraction(high, above)) == out.decoder_limits["Graph.least"]
    k = out.size["least"]
    # to see soon that a proof does not fit
    head = f"import {name}Proof\nopen DecoderProof LerProof\nset_option maxHeartbeats 5000\n"

    def claim(
        low=low,
        high=high,
        n=2000,
        a=k,
        b=k,
        side=200,
        top=top,
        decoder="run.graph.least",
        rule=True,
    ) -> str:
        wrong = f"Chance.number (Drawn.Wrong run.graph {decoder}) l"
        other = (
            f" ∨ Chance.Pr (shots (draws.draw rule) {n}) (fun l => {a} ≤ {wrong}) ≤ 1 / {side}"
            f" ∨ Chance.Pr (shots (draws.draw rule) {n}) (fun l => {wrong} ≤ {b}) ≤ 1 / {side}"
        )
        chooses = f"(chooses : run.graph.Chooses 0 {top} rule)" if rule else ""
        proof = (
            "draws.decoder chooses run.graph.least_minWeight"
            if rule
            else "draws.decoder (rule := rule) _ _"
        )
        return (
            f"example (rule : Drawn.Tally → Nat) {chooses} : ({low} / {below} ≤ run.circuit.ler {decoder} ∧ "
            f"run.circuit.ler {decoder} ≤ {high} / {above}){other} := {proof}\n"
        )

    (folder / "Right.lean").write_text(head + claim(), encoding="utf8")
    lean.compile_file(folder, "Right", memory=1150)
    wrong = [
        claim(low=low + 1),
        claim(high=high - 1),
        claim(n=2001),
        claim(a=k - 1),
        claim(b=k + 1),
        claim(side=201),
        claim(top=top + 2),
        claim(decoder="(fun _ => 0)"),  # a decoder without the contract has no upper limit
        claim(rule=False),  # nor has any decoder for a rule that accepts as it likes
        # the lower limit for any decoder needs its own number of draws
        f"example (D : Nat → Nat) (rule : Drawn.Tally → Nat) : {low} / {below} ≤ run.circuit.ler D ∨ Chance.Pr (shots "
        f"(draws.draw rule) 2000) (fun l => {k - 1} ≤ Chance.number (Drawn.Wrong run.graph D) l) ≤ 1 / 200 := by\n"
        "  first | exact draws.decoder _ _ | exact (draws.decoder _ _).imp And.left Or.inl\n",
    ]
    for i, text in enumerate(wrong):  # one by one: the messages are long
        (folder / f"Wrong{i}.lean").write_text(head + text, encoding="utf8")
        with pytest.raises(LeanError, match="line [45]: "):
            lean.compile_file(folder, f"Wrong{i}", memory=1150)


# --------------------------------------------------------------------------------------------------
# the theorems, chain


@pytest.fixture(scope="module")
def chain(library, tmp_path_factory) -> Certificate:
    """The certificate of the chain route for a small surface code."""
    return certify(
        surface(1),
        route="chain",
        shots=0,
        directory=tmp_path_factory.mktemp("surface"),
        tell=lambda _: None,
    )


def test_chain_decoder_in_lean(chain):
    """The limits for PyMatching contain its exact rate. Here no failure is a tie, so they are those
    of all decoders.
    """
    circuit = surface(1)
    folder = chain.directory
    look = sampler_for(circuit).c.strip.detectors
    exact = rate(circuit, look, matching_answers(circuit, look))
    name = next_name(folder)
    out = chain.drawn(4000, 0.99, 1, decoder="pymatching")
    assert set(out.axioms) == AXIOMS
    names = [c.theorem for c in out.claims]
    assert names[:4] == ["drawn_limits", "lightest_limits", "drawn_confidence", "oneDraw_proper"]
    assert names[4:] == [
        "least_limits",
        "least_confidence",
        "decoder_limits",
        "decoder_lower",
        "decoder_confidence",
    ]
    one, lower = out.claims[6], out.claims[7]
    assert (
        one.lower <= exact <= one.upper < Fraction(11, 10) * one.lower and lower.lower == one.lower
    )
    assert (out.claims[0].lower, out.claims[0].upper) == (out.lower_limit, out.limit)
    assert out.decoder_limits == {
        "Graph.least": (out.claims[4].lower, out.claims[4].upper),
        "pymatching": (one.lower, one.upper),
    }
    assert out.size["sure"] <= out.size["wrong"] <= out.size["possible"]
    assert (
        (folder / f"{name}.txt").read_text(encoding="utf8").endswith(f"wrong {out.size['wrong']}\n")
    )
    said = (folder / f"{name}Claim.lean").read_text(encoding="utf8")
    assert (
        "reads : ∀ s, D s = D (s &&& run.part.touched)" in said
        and "nor that the program ran" in " ".join(said.split())
    )
    with pytest.raises(TypeError, match="unknown arguments"):
        chain.drawn(100, top=3)

    # wrong files
    k = out.size["wrong"]
    files = [
        (
            "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nwrong 299\nbound 1 1000",
            "but 300 draws are sure failures",
        ),
        (
            "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nwrong 401\nbound 1 1000",
            "but only 400 draws are possible failures",
        ),
        (
            "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nwrong 350\nwrong 351\nbound 1 1000",
            "two lines with the name wrong",
        ),
        ("draws 1000\nsure 300\npossible 400\nwrong 350\nbound 1 1000", "five lines are expected"),
        (
            "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nwrong x\nbound 1 1000",
            "wrong is not a number",
        ),
    ]
    text = "import Proof\nimport LerProof.LoadDrawn\nopen DecoderProof LerProof\n"
    for i, (content, _) in enumerate(files):
        (folder / f"mistakes{i}.txt").write_text(content, encoding="utf8")
        text += f'drawn_certificate z{i} from run "mistakes{i}.txt"\n'
    (folder / "WrongFiles.lean").write_text(text, encoding="utf8")
    with pytest.raises(LeanError) as error:
        lean.compile_file(folder, "WrongFiles")
    for i, (_, message) in enumerate(files):
        assert re.search(rf'line {i + 4}: "mistakes{i}.txt": [^\n]*{message}', str(error.value)), i

    # wrong claims
    limits_in_text = re.compile(
        r"theorem decoder_limits.*?\((\d+) : Rat\) / (\d+) ≤ .*? ≤ \((\d+) : Rat\) / (\d+)\)",
        re.DOTALL,
    )
    low, below, high, above = map(int, limits_in_text.search(said).groups())
    head = f"import {name}Proof\nopen DecoderProof LerProof\nset_option maxHeartbeats 5000\n"

    def claim(low=low, high=high, n=4000, a=k, b=k, side=200, reads=True, spec=True) -> str:
        wrong = "Chance.number (Drawn.Wrong run.part D) l"
        other = (
            f" ∨ Chance.Pr (shots draws.draw {n}) (fun l => {a} ≤ {wrong}) ≤ 1 / {side}"
            f" ∨ Chance.Pr (shots draws.draw {n}) (fun l => {wrong} ≤ {b}) ≤ 1 / {side}"
        )
        first = "(reads : ∀ s, D s = D (s &&& run.part.touched))" if reads else ""
        second = "(h : MinWeight run.graph D)" if spec else ""
        proof = f"draws.decoder {'reads' if reads else '(fun _ => rfl)'} {'h' if spec else '(fun _ _ => ⟨_, _, rfl⟩)'}"
        return (
            f"example (D : Nat → Nat) {first} {second} : ({low} / {below} ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ "
            f"{high} / {above}){other} := {proof}\n"
        )

    (folder / "Right.lean").write_text(head + claim(), encoding="utf8")
    lean.compile_file(folder, "Right")
    wrong = [
        claim(low=low + 1),
        claim(high=high - 1),
        claim(n=4001),
        claim(a=k - 1),
        claim(b=k + 1),
        claim(side=201),
        claim(reads=False),
        claim(spec=False),
    ]
    for i, text in enumerate(wrong):
        (folder / f"Wrong{i}.lean").write_text(head + text, encoding="utf8")
        with pytest.raises(LeanError, match="line 4: "):
            lean.compile_file(folder, f"Wrong{i}")


def test_chain_least_in_lean(library, tmp_path):
    """On a circuit with ties: the theorem about ``Graph.least`` has no hypothesis, its limits
    contain the exact rate, and those of all decoders are far apart. Wrong claims about it are
    refused.
    """
    circuit = stim.Circuit(TIES)
    base = certify(circuit, route="chain", shots=0, directory=tmp_path, tell=lambda _: None)
    out = base.drawn(20_000, 0.99, 1)
    assert set(out.axioms) == AXIOMS
    law, look = all_runs(circuit), sampler_for(circuit).c.strip.detectors
    assert len(look) == circuit.num_detectors
    # the weights of all sets of edges, once more
    graph = matching_graph(error_model(circuit)[0])
    best: dict[tuple[int, int], int] = {}
    for chosen in itertools.product((0, 1), repeat=len(graph)):
        key, w = [0, 0], 0
        for e in itertools.compress(graph, chosen):
            w += e.weight
            key[0] ^= sum(1 << d for d in e.detectors)
            key[1] ^= len(e.observables)
        best[tuple(key)] = min(w, best.get(tuple(key), w))
    exact = Fraction(0)
    for effect, mu in law.items():
        s, a = effect & 63, effect >> 6
        answer = 0 if best.get((s, 0), math.inf) <= best.get((s, 1), math.inf) else 1
        exact += mu * (answer != a)
    claims = {c.theorem: c for c in out.claims}
    least = claims["least_limits"]
    assert least.lower <= exact <= least.upper < Fraction(12, 10) * least.lower
    assert out.size["sure"] < out.size["least"] < out.size["possible"]
    assert out.lower_limit < least.lower and least.upper < out.limit
    said = (tmp_path / "Drawn1Claim.lean").read_text(encoding="utf8")
    assert " ".join(said.split()).count("The draws were made with the bound U = ") == 2
    a, b, c, d = map(
        int,
        re.search(
            r"theorem least_limits : \(\((\d+) : Rat\) / (\d+) ≤ .*? ≤ \((\d+) : Rat\) / (\d+)\)",
            said,
            re.DOTALL,
        ).groups(),
    )
    k = out.size["least"]

    def claim(low=a, high=c, n=20_000, k=k, graph="run.graph", part="run.part") -> str:
        wrong = f"Chance.number (Drawn.Wrong run.part {part}.least) l"
        return (
            f"example : ({low} / {b} ≤ run.circuit.ler {graph}.least ∧ run.circuit.ler {graph}.least ≤ {high} / {d}) ∨ "
            f"Chance.Pr (shots draws.draw {n}) (fun l => {k} ≤ {wrong}) ≤ 1 / 200 ∨ "
            f"Chance.Pr (shots draws.draw {n}) (fun l => {wrong} ≤ {k}) ≤ 1 / 200 := draws.least\n"
        )

    head = "import Drawn1Proof\nopen DecoderProof LerProof\nset_option maxHeartbeats 5000\n"
    keeps = "example : ∀ s, run.part.leastOn s = run.part.leastOn (s &&& run.part.touched) := run.part.leastOn_reads\n"
    (tmp_path / "Right.lean").write_text(head + claim() + keeps, encoding="utf8")
    lean.compile_file(tmp_path, "Right")
    for i, text in enumerate(
        [
            claim(low=a + 1),
            claim(high=c - 1),
            claim(n=20_001),
            claim(k=k + 1),
            claim(graph="run.rest"),
        ]
    ):
        (tmp_path / f"Wrong{i}.lean").write_text(head + text, encoding="utf8")
        with pytest.raises(LeanError, match="line 4: "):
            lean.compile_file(tmp_path, f"Wrong{i}")


# ---------------------------------------------------------------- the operations in the law, as
# Lean evaluates them


def altered(ops) -> dict[str, list[list[tuple[Fraction, int]]]]:
    """A list of operations with one mistake of each kind."""
    ops = [list(op) for op in ops]
    k = next(k for k in range(1, len(ops)) if ops[k][0][1] != ops[0][0][1])
    (p, i), (q, j) = ops[0][0], ops[k][0]
    return {
        "probability": [[(p + Fraction(1, 10**9), i), *ops[0][1:]], *ops[1:]],
        "symptom": [[(p, j), *ops[0][1:]], *ops[1:k], [(q, i), *ops[k][1:]], *ops[k + 1 :]],
        "nothing": [[(p, -1), *ops[0][1:]], *ops[1:]],
        "grouping": [ops[0] + ops[1], *ops[2:]],
        "order": [ops[k], *ops[1:k], ops[0], *ops[k + 1 :]],
        "missing": ops[:-1],
        "twice": [*ops, ops[-1]],
    }


REFUSED = "the draws do not come from the operations in the theorems"


def no_result(folder, name) -> bool:
    """Whether a refused run has left no file: each of them has the limits or numbers for them."""
    return not list(folder.glob(f"{name}[!0-9]*"))


def test_cluster_operations_compared(small, monkeypatch):
    """The program compares the list that Lean prints with the one that its sampler has used, and
    reports no limits if the sampler has used another one, or tables that do not belong to it.
    """
    circuit, base = small
    name = next_name(base.directory)
    out = base.drawn(300, 0.9, 5, memory=1150)
    graph = cluster.cluster_graph(circuit)
    ops = dc.operations(circuit, graph)
    text = base.directory / f"{name}operations.txt"
    assert lean.read_operations(text)[1] == ops
    assert (
        sum(
            "was not checked by the kernel" in note and f"its {len(ops)} operations" in note
            for note in out.notes
        )
        == 1
    )
    sampler = dc.Sampler(
        circuit,
        dc.cover(
            graph,
            cluster.symmetries(graph),
            base.size["searched"],
            None,
            parity=False,
            own_prices=False,
        ),
    )
    assert not dc.noise_differences(text, sampler)
    right = sampler.noise
    for kind, wrong in altered(ops).items():
        sampler.noise = replace(right, ops=wrong)
        assert dc.noise_differences(text, sampler), kind
    for table in ("chance", "share", "mark", "first", "price", "odds"):
        changed = getattr(right, table).copy()
        changed[-1] += 1
        sampler.noise = replace(right, **{table: changed})
        assert dc.noise_differences(text, sampler) == [
            f"the table {table!r} of the sampler does not belong to its operations"
        ]
    sampler.noise = replace(right, sources=right.sources[::-1])
    assert len(dc.noise_differences(text, sampler)) == 1
    # the whole way: a sampler that takes the faults of two symptoms for each other
    before = dc.operations
    monkeypatch.setattr(dc, "operations", lambda *a: altered(before(*a))["symptom"])
    name = next_name(base.directory)
    with pytest.raises(LeanError, match=REFUSED):
        base.drawn(300, 0.9, 5, memory=1150)
    assert no_result(base.directory, name)


@pytest.mark.parametrize("weaker", [False, True], ids=["same", "weaker"])
def test_chain_operations_compared(library, tmp_path, monkeypatch, weaker):
    """The same for the chain route, also for a circuit with weaker noise."""
    circuit = stim.Circuit(TIES)
    other = stim.Circuit(TIES.replace("0.0625", "0.03125")) if weaker else None
    base = certify(circuit, route="chain", shots=0, directory=tmp_path, tell=lambda _: None)
    out = base.drawn(300, 0.9, 5, circuit=other)
    program = read_circuit(other or circuit)
    c = drawn.read_tables((tmp_path / "certificate.txt").read_text(encoding="utf8"))
    ops = drawn.channels(program, c.strip)
    text = tmp_path / "Drawn1operations.txt"
    assert lean.read_operations(text)[1] == ops
    listed = "weaker.circuit.channels run.part" if weaker else "run.circuit.channels run.part"
    assert (
        sum("was not checked by the kernel" in note and listed in note for note in out.notes) == 1
    )
    ratio = drawn.strength(program, read_circuit(circuit))
    sampler = drawn.Sampler(c, program, ratio, 0)
    assert not drawn.noise_differences(text, sampler)
    right, tables = sampler.noise, sampler.tables
    for kind, wrong in altered(ops).items():
        sampler.noise = wrong
        assert drawn.noise_differences(text, sampler), kind
    sampler.noise = right
    for table in ("source", "source_op", "source_share", "op", "op_edge", "op_chance", "clock"):
        changed = getattr(tables, table).copy()
        changed[-1] += 1
        sampler.tables = tables._replace(**{table: changed})
        assert drawn.noise_differences(text, sampler) == [
            f"the table {table!r} of the sampler does not belong to its operations"
        ]
    before = drawn.channels
    monkeypatch.setattr(drawn, "channels", lambda *a: altered(before(*a))["order"])
    with pytest.raises(LeanError, match=REFUSED):
        base.drawn(300, 0.9, 5, circuit=other)
    assert no_result(tmp_path, "Drawn2")


def test_cluster_list_with_sets_in_two_parts(library, tmp_path, monkeypatch):
    """On a torus the search also lists sets that fall into two cycles, each of them once, and the
    certificate counts such a set only for the marks from which the search finds it. So the list is
    longer than the number in the theorems. The draws are taken all the same, none with such a set
    is accepted, and the limits agree with those of a search that stops before the first of these
    sets.
    """
    from scalerqec.certify import families

    code, place = families.toric(4)
    circuit = codes.capacity(*code, 0.02, place=place)
    graph = cluster.cluster_graph(circuit)
    moves = cluster.symmetries(graph)
    limits = {}
    for size in (6, 8):
        monkeypatch.setattr(
            cluster,
            "choose_size",
            lambda g, m, factors=(), size=size, **_: cluster.search(g, m, size, 10**6),
        )
        base = certify(
            circuit,
            "lightest",
            route="cluster",
            shots=0,
            factors=(),
            directory=tmp_path / str(size),
            tell=lambda _: None,
        )
        list_ = dc.cover(graph, moves, base.size["searched"], None, parity=False, own_prices=False)
        assert base.size["searched"] == size
        rows = list_.operators[size].tolist()
        whole = sum(dc._whole(graph, z) for z in rows)
        if size == 6:
            assert whole == len(rows) == list_.forest.count(size)
        else:
            assert whole < list_.forest.count(size) < len(rows)
        out = base.drawn(20000, 0.99, 5, decoder=[], specification="least", memory=1150)
        limits[size] = tuple(Fraction(x) for x in out.summary()["decoder_limits"]["Graph.least"])
    (a, b), (c, d) = limits[6], limits[8]
    assert a < b and c < d and max(a, c) < min(b, d)


def test_cluster_list_compared(small, monkeypatch):
    """The program compares the numbers behind the theorems with the list that its sampler draws
    from: each number that a draw uses is changed once. After a refusal no file of the run is left.
    """
    circuit, base = small
    name = next_name(base.directory)
    base.drawn(300, 0.9, 5, memory=1150)
    text = base.directory / f"{name}list.txt"
    graph = cluster.cluster_graph(circuit)

    def fresh() -> dc.Sampler:
        list_ = dc.cover(
            graph,
            cluster.symmetries(graph),
            base.size["searched"],
            None,
            parity=False,
            own_prices=False,
        )
        return dc.Sampler(circuit, list_)

    sampler = fresh()
    assert not dc.list_differences(text, sampler)
    c = sampler.cover
    known, unknown = min(c.operators), max(c.slots)

    def of_cover(**changes) -> Callable[[dc.Sampler], None]:
        return lambda s: setattr(s, "cover", replace(c, **changes))

    def of_graph(**changes) -> Callable[[dc.Sampler], None]:
        return lambda s: setattr(s, "graph", replace(graph, **changes))

    def larger(s: dc.Sampler) -> None:
        s.largest *= 1.5

    def uneven_shares(s: dc.Sampler) -> None:
        s._share[known] = s._share[known] ** 2

    def own(s: dc.Sampler) -> None:
        s._own = True

    first = c.operators[known]
    prices = [graph.prices[0] * Fraction(3, 2), *graph.prices[1:]]
    mistakes: dict[str, Callable[[dc.Sampler], None]] = {
        "the price in step 2": larger,
        "always the same operator": of_cover(
            operators={**c.operators, known: first[:1].repeat(len(first), 0)}
        ),
        "an operator is missing": of_cover(operators={**c.operators, known: first[:-1]}),
        "the share of an operator": uneven_shares,
        "one more slot": of_cover(slots={**c.slots, unknown: c.slots[unknown] + 1}),
        "the weight of a size that is listed": of_cover(
            listed={**c.listed, known: c.listed[known] * 2}
        ),
        "the weight of a size that is not": of_cover(
            crude={**c.crude, unknown: c.crude[unknown] / 2}
        ),
        "a size is missing": of_cover(top=c.top - 1),
        "a price of its own for each mark": own,
        "the price of one mark": of_graph(prices=prices),
        "the prices of the noise": lambda s: setattr(
            s, "noise", replace(s.noise, price=s.noise.price * 1.5)
        ),
        "a start edge": of_cover(
            moves=replace(c.moves, starts=[(e + 1, f) for e, f in c.moves.starts])
        ),
        "how many marks a start edge stands for": of_cover(
            forest=replace(c.forest, weights=[2 * n for n in c.forest.weights])
        ),
    }
    for kind, change in mistakes.items():
        sampler = fresh()
        change(sampler)
        assert dc.list_differences(text, sampler), kind
    (base.directory / "other.txt").write_text(
        text.read_text(encoding="utf8").replace("largest", "least"), encoding="utf8"
    )
    with pytest.raises(LeanError, match="not the numbers of a list"):
        dc.list_differences(base.directory / "other.txt", fresh())

    # the whole way
    before = dc.Sampler.__init__
    for change in (mistakes["the price in step 2"], mistakes["always the same operator"]):

        def init(self, *a, _change=change, **k):
            before(self, *a, **k)
            _change(self)

        monkeypatch.setattr(dc.Sampler, "__init__", init)
        name = next_name(base.directory)
        with pytest.raises(LeanError, match="the draws do not come from the list in the theorems"):
            base.drawn(300, 0.9, 5, memory=1150)
        assert no_result(base.directory, name)


def test_cluster_limit_at_most_one(library, tmp_path):
    """The bound of the draws is above one here, and so are the limits that few draws lead to. They
    are replaced by one, and the theorems hold all the same.
    """
    base = certify(
        small_circuit(p=0.04),
        "lightest",
        route="cluster",
        shots=0,
        directory=tmp_path,
        tell=lambda _: None,
    )
    # even without an accepted draw the limit would be 0.52 times the bound
    out = base.drawn(4, 0.9, 1, memory=1150)
    assert (
        Fraction(
            *map(int, dict(x.split(" ", 1) for x in numbers_of(base, "Drawn1"))["bound"].split())
        )
        > 2
    )
    assert (
        set(out.axioms) == AXIOMS and out.limit == 1 and out.decoder_limits["Graph.least"][1] == 1
    )
    assert (
        "so few draws give no better upper limit than one for all decoders within the contract"
        in out.notes
    )
    said = " ".join((tmp_path / "Drawn1Claim.lean").read_text(encoding="utf8").split())
    assert (
        said.count("run.circuit.ler D ≤ (1 : Rat) / 1") == 2
        and "run.circuit.ler run.graph.least ≤ (1 : Rat) / 1" in said
    )
    more = base.drawn(2000, 0.9, 1, memory=1150)
    assert more.limit < 1 and more.lower_limit > 0


@pytest.mark.parametrize("weaker", [False, True], ids=["same", "weaker"])
def test_chain_search_compared(library, tmp_path, monkeypatch, weaker):
    """The program compares the search that Lean prints with the one that its sampler draws from.
    Each table of the sampler is changed once, and so is each number of the certificate.
    """
    circuit = stim.Circuit(TIES)
    other = (
        stim.Circuit(TIES.replace("0.03125", "0.015625").replace("0.0625", "0.03125"))
        if weaker
        else None
    )
    base = certify(circuit, route="chain", shots=0, directory=tmp_path, tell=lambda _: None)
    base.drawn(300, 0.9, 5, circuit=other)
    program = read_circuit(other or circuit)
    ratio, least = drawn.strength(program, read_circuit(circuit)), base.faults if weaker else 0
    assert ratio == (Fraction(1, 2) if weaker else 1)
    file = tmp_path / "certificate.txt"
    honest = file.read_text(encoding="utf8")
    search, noise = tmp_path / "Drawn1search.txt", tmp_path / "Drawn1operations.txt"

    def compared(s: drawn.Sampler) -> list[str]:
        return drawn.search_differences(search, s, ratio, least) + drawn.noise_differences(noise, s)

    sampler = drawn.Sampler(drawn.read_tables(honest), program, ratio, least)
    assert not compared(sampler)
    right = sampler.tables

    def one_more(x):
        if not isinstance(x, np.ndarray):
            return x + 1
        x = x.copy()
        x.flat[-1] = not x.flat[-1] if x.dtype == bool else x.flat[-1] + 1
        return x

    for table in right._fields:  # every table that a draw uses
        value = getattr(right, table)
        parts = value._fields if isinstance(value, drawn.Moves) else [None]
        for part in parts:
            new = (
                one_more(value)
                if part is None
                else value._replace(**{part: one_more(getattr(value, part))})
            )
            sampler.tables = right._replace(**{table: new})
            assert compared(sampler), (table, part)
    sampler.tables = right
    for what, value in (
        ("bound", sampler.bound * 2),
        ("ratio", ratio / 2),
        ("weight", sampler.weight + 1),
    ):
        before = getattr(sampler, what)
        setattr(sampler, what, value)
        assert drawn.search_differences(search, sampler, ratio, least), what
        setattr(sampler, what, before)
    assert not compared(sampler)
    if weaker:  # nothing is thinned out
        assert compared(drawn.Sampler(drawn.read_tables(honest), program, Fraction(1), least))
        assert compared(drawn.Sampler(drawn.read_tables(honest), program, ratio, 0))

    # Each number of certificate.txt that the program reads for its draws, with the proof as before:
    # refused, by the reader or by the comparison. The others do not change what is drawn.
    c = drawn.read_tables(honest)
    seen = Counter()
    lines = honest.split("\n")
    for k, line in enumerate(lines):
        for j, word in enumerate(line.split(" ")):
            if not re.fullmatch("[0-9a-f]+", word):
                continue
            words = line.split(" ")
            words[j] = f"{int(word, 16) + 1:0{len(word)}x}"
            try:
                changed = drawn.Sampler(
                    drawn.read_tables("\n".join([*lines[:k], " ".join(words), *lines[k + 1 :]])),
                    program,
                    ratio,
                    least,
                )
            except (Unsupported, ValueError, IndexError, ArithmeticError):
                seen["not read"] += 1
                continue
            differs = drawn.search_differences(
                search, changed, ratio, least
            ) or drawn.noise_differences(noise, changed)
            same = changed.bound == sampler.bound and changed.c.price == c.price
            # the edges outside the part are not drawn
            for part in ("links", "edges", "detectors", "side"):
                same = same and getattr(changed.c.strip, part) == getattr(c.strip, part)
            for name in right._fields:
                a, b = getattr(right, name), getattr(changed.tables, name)
                for x, y in zip(a, b) if isinstance(a, drawn.Moves) else [(a, b)]:
                    same = same and np.array_equal(x, y)
            assert differs or same, (k, line, j)
            seen["refused" if differs else "same"] += 1
    assert seen["refused"] > 20

    # the whole way: prices that are too large by a half in certificate.txt
    links = [f"{u:x} {v:x} {w:x} " for u, v, w in c.strip.links]
    changed = list(lines)
    for start in links:
        (k,) = [
            k for k, line in enumerate(lines) if line.startswith(start) and line.count(" ") == 3
        ]
        changed[k] = f"{start}{int(lines[k].split()[3], 16) * 3 // 2:x}"
    file.write_text("\n".join(changed), encoding="utf8", newline="\n")
    with pytest.raises(
        LeanError,
        match="the draws do not come from the search in the theorems: the price of edge 0",
    ):
        base.drawn(300, 0.9, 5, circuit=other)
    assert no_result(tmp_path, "Drawn2")
    file.write_text(honest, encoding="utf8", newline="\n")
    # and a sampler that does not thin out, or that has other prices of the gaps
    first = drawn.Sampler.__init__

    def init(self, *a, **k):
        first(self, *a, **k)
        gaps = self.tables.gaps
        self.tables = (
            self.tables._replace(gaps=gaps._replace(price=gaps.price / 2))
            if not weaker
            else self.tables._replace(ratio=1.0)
        )

    monkeypatch.setattr(drawn.Sampler, "__init__", init)
    with pytest.raises(LeanError, match="does not belong to the search"):
        base.drawn(300, 0.9, 5, circuit=other)
    assert no_result(tmp_path, "Drawn2")


def test_only_the_files_of_the_run_are_removed(tmp_path):
    """Other runs keep their files, also one whose number begins with the same digits."""
    for old in ("Drawn1.txt", "Drawn10.txt", "Drawn10Proof.lean", "Proof.lean"):
        (tmp_path / old).write_text("", encoding="utf8")
    with new_files(tmp_path, "Drawn") as name:
        assert name == "Drawn2"
        (tmp_path / "Drawn2Proof.lean").write_text("", encoding="utf8")
    for error in (LeanError("no"), KeyboardInterrupt()):
        before = sorted(tmp_path.iterdir())
        with pytest.raises(type(error)), new_files(tmp_path, "Drawn") as name:
            assert name == "Drawn3"
            (tmp_path / "Drawn3Proof.lean").write_text("", encoding="utf8")
            raise error
        assert sorted(tmp_path.iterdir()) == before


def test_printed_operations(library, tmp_path):
    """The commands print what the kernel finds for the definitions, also for faults that flip
    nothing, for faults that exclude each other and for all gates. The text is read strictly.
    """
    circuit = """⟨100, [.R 0, .R 1, .R 2, .noise [⟨1, [0], [], []⟩, ⟨2, [0], [0], []⟩, ⟨3, [], [0], []⟩], .H 1, .noise [⟨4, [1], [], []⟩],
    .CZ 0 1, .S 1, .noise [⟨5, [0, 1], [1], []⟩, ⟨0, [0], [], []⟩, ⟨6, [], [1], []⟩], .H 1, .CX 0 2, .noise [⟨7, [], [2], []⟩], .M 0 0,
    .M 1 1, .noise [⟨8, [], [], [1]⟩], .M 2 2], [[0, 1], [1]], [[2]]⟩"""
    graph = "[⟨1, [0, 1], []⟩, ⟨1, [0], [0]⟩, ⟨1, [1], [0]⟩, ⟨1, [0], []⟩]"
    part = "[⟨1, [1], []⟩, ⟨1, [1], [0]⟩, ⟨1, [], [0]⟩]"
    head = "import LerProof.ShowOperations\nopen DecoderProof LerProof\n"
    text = f"def C : Circuit := {circuit}\ndef G : Graph := {graph}\ndef P : Graph := {part}\n"
    commands = 'show_symptom_operations C G "all.txt"\nshow_part_operations C P "part.txt"\n'
    (tmp_path / "Shown.lean").write_text(head + text + commands, encoding="utf8")
    lean.compile_file(tmp_path, "Shown")
    lines = "import Shown\nopen DecoderProof LerProof\n"
    some = 0
    for file, what in (("all", "C.symptomChannels G"), ("part", "C.channels P")):
        shown = (tmp_path / f"{file}.txt").read_text(encoding="utf8").splitlines()
        rows = [
            [x.split() for x in s.removeprefix("operation ").split(" ; ")]
            for s in shown
            if s.startswith("operation")
        ]
        some += sum(i != "none" for op in rows for _, i in op)
        listed = [[f"({p}, {i if i == 'none' else 'some ' + i})" for p, i in op] for op in rows]
        lines += f"example : {what} = [{', '.join('[' + ', '.join(op) + ']' for op in listed)}] := by decide +kernel\n"
        assert [len(op) for op in rows] == [3, 1, 3, 1, 1]
    assert 0 < some < 18  # some faults have a mark, and some have none
    (tmp_path / "Equal.lean").write_text(lines, encoding="utf8")
    lean.compile_file(tmp_path, "Equal")

    marks, ops = lean.read_operations(tmp_path / "all.txt")
    assert marks == [((0, 1), ()), ((0,), (0,)), ((1,), (0,)), ((0,), ())] and [
        len(op) for op in ops
    ] == [3, 1, 2, 1, 1]
    assert not lean.operation_differences(tmp_path / "all.txt", marks, ops)
    assert lean.operation_differences(tmp_path / "all.txt", [marks[1], marks[0], *marks[2:]], ops)
    assert lean.operation_differences(tmp_path / "all.txt", marks[:-1], ops)
    (tmp_path / "bad.txt").write_text("unit 3\noperation 1 0\nmark 1 |\n", encoding="utf8")
    with pytest.raises(LeanError, match="not a line"):
        lean.read_operations(tmp_path / "bad.txt")
