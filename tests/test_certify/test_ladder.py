"""The intervals of specifications against the same intervals, computed here with ordinary numbers
and other algorithms.
"""

import heapq
import re
from fractions import Fraction
from itertools import pairwise

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.certify import BpOsdProgram, Unsupported, ViterbiProgram, lean
from scalerqec.certify.decoders import OtherWeights
from scalerqec.certify.exact import every_syndrome, read_table
from scalerqec.certify.ladder import climb, only, symptom_edges
from scalerqec.certify.model import error_graph, error_model

from .test_certify import careless, data_errors, distribution, rate, strip_of, surface, uneven

EXACT = Fraction(1, 10**9)


def repetition(distance, rounds, p):
    return stim.Circuit.generated(
        "repetition_code:memory",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=2 * p,
    )


def reached(circuit, t):
    """Which pairs of a syndrome and a flip of the observable at most ``t`` faults cause.

    Two faults of the same noisy operation have the same effect as one fault or none, so the faults
    can be combined freely.
    """
    n = circuit.num_detectors
    single = set()
    for e in circuit.detector_error_model(approximate_disjoint_errors=True):
        if e.type == "error":
            single.add(
                sum(1 << (n if x.is_logical_observable_id() else x.val) for x in e.targets_copy())
            )
    found = {0}
    for _ in range(t):
        found |= {a ^ b for a in found for b in single}
    out = np.zeros(2 ** (n + 1), dtype=bool)
    out[list(found)] = True
    return out.reshape(2, -1).T


def lightest(circuit):
    """The weights of the lightest sets of errors without and with a flip of the observable, with
    Dijkstra's algorithm.
    """
    n = circuit.num_detectors
    errors = [
        (e.weight, sum(1 << d for d in e.detectors) | len(e.observables) << n)
        for e in error_graph(error_model(circuit)[0])
    ]
    best, queue = {}, [(0, 0)]
    while queue:
        weight, view = heapq.heappop(queue)
        if view not in best:
            best[view] = weight
            for w, mask in errors:
                heapq.heappush(queue, (weight + w, view ^ mask))
    return np.array([[best[s | b << n] for b in (0, 1)] for s in range(2**n)])


def allowed(circuit, rung, errors):
    """For each syndrome, whether the specification allows the answers 0 and 1."""
    out = np.ones((2**circuit.num_detectors, 2), dtype=bool)
    words = rung.split()
    for name, number in pairwise(words):
        if name in ("cheapest", "approx"):
            if errors:
                weights = lightest(circuit)
            else:
                weights = OtherWeights(strip_of(circuit))(every_syndrome(circuit.num_detectors))
            best, factor = weights.min(1, keepdims=True), Fraction(number)
            if name == "cheapest":
                out &= weights <= best + int(number)
            else:
                out &= factor.denominator * weights <= factor.numerator * best
        elif name == "corrects":
            out &= ~reached(circuit, int(number))[:, ::-1]
    return out


def interval(circuit, rung, errors):
    """The least and the greatest logical error rate."""
    mass, may = distribution(circuit, range(circuit.num_detectors)), allowed(circuit, rung, errors)
    assert may.any(1).all()
    return 1 - np.where(may, mass, -1).max(1).sum(), 1 - np.where(may, mass, 2).min(1).sum()


def check(circuit, ladder, errors=False):
    """Compare all rungs. ``errors`` says that corrections consist of errors of the model, not of
    PyMatching's edges.
    """
    for r in ladder.rungs:
        (a, a_), (b_, b) = r.low, r.high
        assert a <= a_ <= b and b_ <= b and a_ - a <= EXACT and b - b_ <= EXACT
        if r.name.startswith("just "):
            answers = read_table(
                (ladder.directory / f"{r.name[5:]}.table").read_text(), circuit.num_detectors
            )[:, 0]
            low = high = rate(circuit, range(circuit.num_detectors), answers)
        else:
            rung = re.sub(r"(?<=cheapest )[a-z]\w*", lambda m: str(ladder.tolerance[m[0]]), r.name)
            rung = re.sub(r"(?<=approx )[a-z]\w*", lambda m: str(ladder.factor[m[0]]), rung)
            low, high = interval(circuit, rung, errors)
        if r.name == "anything":  # answers that are no bits are always wrong
            assert b_ == b == 1
            high = 1
        assert a - EXACT <= low <= a_ + EXACT and b_ - EXACT <= high <= b + EXACT, r.name


class TestWithoutLean:
    @pytest.mark.parametrize(
        "rung",
        [
            "nonsense",
            "corrects",
            "cheapest best",
            "just best",
            "corrects 1 cheapest 0",
            "just matching 1",
            "cheapest 1.5",
        ]
        + [
            "approx",
            "approx best",
            "approx 1/0",
            "approx 0.9",
            "approx 3 2",
            "approx 2 cheapest 0",
        ],
    )
    def test_names(self, rung, tmp_path):
        with pytest.raises(ValueError, match="no specification with the name"):
            climb(repetition(3, 1, 0.01), {"matching": "pymatching"}, [rung], directory=tmp_path)

    @pytest.mark.parametrize("name", ["run", "anything", "Matching", "a b", "3"])
    def test_names_of_decoders(self, name, tmp_path):
        with pytest.raises(ValueError, match="for a decoder should consist of small letters"):
            climb(repetition(3, 1, 0.01), {name: "pymatching"}, directory=tmp_path)

    def test_no_factor(self, tmp_path):
        """The first decoder finds an error where nothing has happened, and there the lightest
        correction weighs nothing. The second one contradicts PyMatching elsewhere, and there the
        lightest correction may weigh almost nothing.
        """
        with pytest.raises(Unsupported, match="no factor is enough for careless"):
            climb(
                repetition(3, 1, 0.01),
                {"careless": careless},
                ["approx careless"],
                directory=tmp_path,
            )

        def contrary(model):
            matching = pymatching.Matching.from_detector_error_model(model)
            return lambda x: matching.decode_batch(x) ^ x.any(1, keepdims=True)

        coin = stim.Circuit("""
            X_ERROR(0.4999) 0
            X_ERROR(0.001) 1 2
            M 0 1 2
            DETECTOR rec[-3] rec[-2]
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-3]
        """)
        with pytest.raises(Unsupported, match="no factor is enough for contrary"):
            climb(coin, {"contrary": contrary}, ["approx contrary"], directory=tmp_path)

    def test_too_large(self, tmp_path):
        with pytest.raises(Unsupported, match="at most 16"):
            climb(surface(4), directory=tmp_path)
        with pytest.raises(Unsupported, match="at most 16"):
            climb(surface(3), directory=tmp_path, everything=True)

    def test_fewer_detectors(self):
        """A decoder that ignores some detectors has the same rate for the circuit without them."""
        circuit = surface(2).flattened()
        look = strip_of(circuit).detectors
        small = only(circuit, look)
        assert small.num_detectors == len(look) == 12 < circuit.num_detectors
        assert np.allclose(distribution(small, range(12)), distribution(circuit, look), atol=1e-14)


@pytest.mark.usefixtures("library")
class TestWithLean:
    def test_repetition_code(self, tmp_path):
        circuit = repetition(3, 2, 0.02)
        rungs = [
            "anything",
            "corrects 1",
            "corrects 2",
            "cheapest careless",
            "cheapest careless corrects 1",
            "cheapest 0",
        ]
        rungs += [
            "just careless",
            "just matching",
            "cheapest 12345",
            "cheapest 0 corrects 1",
            "approx 1",
            "approx matching",
        ]
        rungs += ["approx 1.5", "approx 5/2", "approx 5/2 corrects 1"]
        out = climb(
            circuit, {"matching": "pymatching", "careless": careless}, rungs, directory=tmp_path
        )
        check(circuit, out)
        assert (
            out.impossible == ["corrects 2"]
            and not reached(circuit, 1).all(1).any()
            and reached(circuit, 2).all(1).any()
        )
        assert out.tolerance["matching"] == 0 < out.tolerance["careless"] and out.factor == {
            "matching": 1
        }
        assert out.axioms == sorted(lean.AXIOMS)
        # a smarter specification has a smaller interval, and matching is not the best decoder here
        assert out["corrects 1"].high < out["cheapest careless"].high < out["anything"].high
        assert (
            out["cheapest 0"].high
            == out["approx 1"].high
            == out["approx matching"].high
            < out["approx 1.5"].high
        )
        assert out["approx 1.5"].high < out["approx 5/2 corrects 1"].high < out["approx 5/2"].high
        assert out["anything"].low[1] < out["cheapest 0"].low[0]
        assert "corrects 2: impossible" in str(out)
        self.rejected(tmp_path)

    @staticmethod
    def rejected(folder):
        """Lean does not accept other numbers or other tables, and the commands say what is
        wrong.
        """
        text = (folder / "Ladder.lean").read_text(encoding="utf8")
        layout = (folder / "layout.txt").read_text().split("\n")
        # the decoder does not look at the last detector
        layout[1] = " ".join(layout[1].split()[:-1])
        (folder / "part.txt").write_text(
            "\n".join([*layout[:3], "0", "0", " ".join("0" for _ in layout[1].split()), ""])
        )
        messages = lean.compile_file(folder, "Ladder").messages
        report = next(m for m in messages if m.startswith("interval of cheapest0:"))
        a, ten, a_, b_, b = map(
            int, re.search(r"(\d+)/(\d+) and (\d+)/\d+, .* (\d+)/\d+ and (\d+)/", report).groups()
        )
        rung, sizes = "run.cheapest0", "run.layout run.table1"
        wrong = f"""
open DecoderProof LerProof LerProof.Exact
def ten : Nat := {ten}
-- these are the four checks, and none of them holds with the next number
example : choiceOk {sizes} {rung}.allowed {rung}.best {a} {a_} ten = true := by decide +kernel
example : choiceOk {sizes} {rung}.allowed {rung}.best {a} {a} ten = false := by decide +kernel
example : choiceOk {sizes} {rung}.allowed {rung}.worst {b_} {b} ten = true := by decide +kernel
example : choiceOk {sizes} {rung}.allowed {rung}.worst {b} {b} ten = false := by decide +kernel
example : everyOk {sizes} (Weigh.swap run.layout.n {rung}.allowed) {rung}.wrong {a} ten = true := by decide +kernel
example : everyOk {sizes} (Weigh.swap run.layout.n {rung}.allowed) {rung}.wrong {a_} ten = false := by decide +kernel
example : everyOk {sizes} {rung}.allowed {rung}.right (ten - {b}) ten = true := by decide +kernel
example : everyOk {sizes} {rung}.allowed {rung}.right (ten - {b_}) ten = false := by decide +kernel
-- a decoder that gives a forbidden answer, and a table with more than the least probability
example : choiceOk {sizes} {rung}.allowed run.anything.worst 0 ten ten = false := by decide +kernel
example : everyOk {sizes} {rung}.allowed ({rung}.right + 1) 0 ten = false := by decide +kernel
-- the outcomes of one fault: one is missing, and one is too many
example : fewOk run.circuit run.sweep 1 1 run.corrects1.views = true := by decide +kernel
example : fewOk run.circuit run.sweep 1 1 (run.corrects1.views - 1) = false := by decide +kernel
example : fewOk run.circuit run.sweep 1 1 (run.corrects1.views + run.anything.allowed / 2 + 1) = false := by decide +kernel
-- the answers that are too heavy for the factor 3/2: this is the table, and then one entry is wrong or the lanes are too narrow
example : Weigh.ratioOk run.layout.n 48 3 2 (2 ^ 40) run.matching0.weights run.approx3_2.marks = true := by decide +kernel
example : Weigh.ratioOk run.layout.n 48 3 2 (2 ^ 40) run.matching0.weights (run.approx3_2.marks ^^^ 1) = false := by
  decide +kernel
example : Weigh.ratioOk run.layout.n 48 3 2 (2 ^ 46) run.matching0.weights run.approx3_2.marks = false := by decide +kernel
example : Weigh.ratioOk run.layout.n 48 3 2 (2 ^ 9) run.matching0.weights run.approx3_2.marks = false := by decide +kernel
"""
        for command, message in {
            "exact_tolerance run matching 7": "the decoder needs less than this",
            "exact_tolerance run careless 0": "the decoder needs more than this",
            "exact_factor run matching 3 2": "the decoder needs less than this",
            "exact_factor run careless 100 1": "the decoder needs more than this",
            "exact_interval run approx 1 2": "the factor should be one or more",
            "exact_interval run approx 10000000 1": "the lanes of the weights are too narrow for this factor",
            f"exact_interval run cheapest {2**46}": "the lanes of the weights are too narrow for this tolerance",
            "exact_interval run just nobody": "no decoder with this name",
            "exact_interval run cheapest 0 cheapest 1": "only corrects t can follow another demand, cheapest κ or approx a b",
            "exact_interval run cheapest 0 corrects 1 corrects 1": "too many demands",
        }.items():
            wrong += f"/-- error: {message} -/\n#guard_msgs in {command}\n"
        (folder / "Wrong.lean").write_text(text + wrong, encoding="utf8")
        lean.compile_file(folder, "Wrong")
        part = 'exact_circuit part "circuit.stim" "part.txt"\nexact_interval part anything\n'
        (folder / "Part.lean").write_text(
            text[: text.index("exact_circuit")] + part, encoding="utf8"
        )
        with pytest.raises(lean.LeanError, match="needs a decoder that looks at all detectors"):
            lean.compile_file(folder, "Part")
        claims = (folder / "Claim.lean").read_text(encoding="utf8")
        assert (
            "/-- All decoders that answer with a bit and give the right answer after every run"
            in claims
        )
        TestWithLean.nothing_left(folder, text[: text.index("exact_circuit")])

    @staticmethod
    def nothing_left(folder, imports):
        """After an error no command announces an interval, and no theorem with a gap remains."""
        layout = (folder / "layout.txt").read_text().split("\n")
        # no room for the weights
        (folder / "narrow.txt").write_text("\n".join([*layout[:2], "78 3c 3b 8", *layout[3:]]))
        silent = (
            (folder / "circuit.stim")
            .read_text()
            .replace("OBSERVABLE_INCLUDE", "DETECTOR\nOBSERVABLE_INCLUDE", 1)
        )
        (folder / "silent.stim").write_text(silent)  # one more detector, which never fires
        number = len(layout[1].split())
        (folder / "silent.txt").write_text(
            "\n".join([layout[0], f"{layout[1]} {number:x}", *layout[2:]])
        )
        text = 'exact_circuit narrow "circuit.stim" "narrow.txt"\n'
        text += (
            "/-- error: the weights are wrong -/\n#guard_msgs in exact_interval narrow cheapest 0\n"
            * 2
        )
        text += 'exact_circuit silent "silent.stim" "silent.txt"\nexact_interval silent anything\n'
        for demand in ("corrects 1", "cheapest 0", "approx 3 2", "cheapest 0 corrects 1"):
            text += "/-- error: some detectors never fire; declare the others only -/\n"
            text += f"#guard_msgs in exact_interval silent {demand}\n"
        text += """
run_cmd do
  for n in [`narrow.cheapest0.marks, `narrow.cheapest0.interval, `narrow.matching0.weights, `silent.corrects1.allowed] do
    if (← Lean.getEnv).contains n then throwError "{n} is still there"
"""
        (folder / "Left.lean").write_text(imports + text, encoding="utf8")
        lean.compile_file(folder, "Left")

    def test_surface_code(self, tmp_path):
        """Every operation has another strength. Two decoders are programs."""
        circuit = uneven(surface(1, 8e-3), 4, (0.2, 0.6, 1))
        decoders = {
            "matching": "pymatching",
            "viterbi": ViterbiProgram(),
            "bposd": BpOsdProgram(iterations=4),
        }
        out = climb(circuit, decoders, directory=tmp_path)
        assert out.tolerance["matching"] == out.tolerance["viterbi"] == 0 < out.tolerance["bposd"]
        assert out.factor["matching"] == out.factor["viterbi"] == 1 < out.factor["bposd"]
        names = [r.name for r in out.rungs]
        assert names[:3] == ["anything", "corrects 1", "cheapest 0"]
        assert names[3:6] == ["cheapest bposd", "approx bposd", "just bposd"]
        assert set(names[6:]) == {"just matching", "just viterbi"}
        answers = pymatching.Matching(
            circuit.detector_error_model(decompose_errors=True)
        ).decode_batch(every_syndrome(8))
        true = rate(circuit, range(8), answers[:, 0])
        assert out["just matching"].low[0] - EXACT <= true <= out["just matching"].high[1] + EXACT
        # they have no tables
        out.rungs = [r for r in out.rungs if r.name not in ("just viterbi", "just bposd")]
        check(circuit, out)

    def test_silent_detectors(self, tmp_path):
        """Half of the detectors never fire."""
        circuit = data_errors()
        look = strip_of(circuit).detectors
        out = climb(
            circuit,
            {"matching": "pymatching"},
            ["anything", "corrects 1", "cheapest 0", "just matching"],
            directory=tmp_path,
        )
        assert any(f"the decoders see {len(look)} of" in n for n in out.notes)
        check(only(circuit, look), out)

    def test_all_errors(self, tmp_path):
        """A most likely error is another specification than a matching, and it does not need a
        matching graph.
        """
        circuit = surface(1, 8e-3)
        rungs = ["anything", "cheapest 0", "cheapest matching", "approx matching", "just matching"]
        out = climb(
            circuit, {"matching": "pymatching"}, rungs, directory=tmp_path / "a", graph="errors"
        )
        check(circuit, out, errors=True)
        assert (
            out.tolerance["matching"] > 0
            and out["cheapest 0"].high[1] < out["just matching"].low[0]
        )
        assert out.factor["matching"] > 1
        color = stim.Circuit.generated(
            "color_code:memory_xyz", distance=3, rounds=2, after_clifford_depolarization=1e-3
        )
        with pytest.raises(Unsupported):
            climb(color, directory=tmp_path / "b")
        rungs = ["anything", "corrects 1", "cheapest 0 corrects 1", "cheapest 0"]
        out = climb(color, None, rungs, directory=tmp_path / "b", everything=True, graph="errors")
        check(color.flattened(), out, errors=True)
        assert (
            out.impossible == ["corrects 1", "cheapest 0 corrects 1"]
            and reached(color, 1).all(1).any()
        )


@pytest.mark.usefixtures("library")
def test_weights_from_the_noise(tmp_path):
    """The rungs "fewest symptoms" and "least weight, with weights from the noise" on three qubits
    with unequal error rates: Lean's intervals are the exact ones, and it proves which weights the
    graph has. Other weights are refused.
    """
    lines = ["R 0 1 2", "X_ERROR(0.001) 0", "X_ERROR(0.2) 1", "X_ERROR(0.3) 2", "M 0 1 2"]
    lines += [
        "DETECTOR rec[-3] rec[-2]",
        "DETECTOR rec[-2] rec[-1]",
        "OBSERVABLE_INCLUDE(0) rec[-3]",
    ]
    circuit = stim.Circuit("\n".join(lines))
    highs = {}
    for label, weights in (("unit", "unit"), ("fine", Fraction(9, 10))):
        edges, rates = symptom_edges(circuit, weights)
        # two detectors, the observable
        effect = [sum(1 << d for d in e.detectors) | len(e.observables) << 2 for e in edges]
        assert dict(zip(effect, rates)) == {
            0b101: Fraction(1, 1000),
            0b011: Fraction(1, 5),
            0b010: Fraction(3, 10),
        }
        if label == "fine":  # the logarithms of the odds to the base 9/10, rounded
            assert {x: e.weight for x, e in zip(effect, edges)} == {0b101: 66, 0b011: 13, 0b010: 8}
        mass = np.zeros((4, 2))
        for errors in range(8):
            flips = np.bitwise_xor.reduce([effect[i] for i in range(3) if errors >> i & 1] + [0])
            mass[flips & 3, flips >> 2] += float(
                np.prod([p if errors >> i & 1 else 1 - p for i, p in enumerate(rates)])
            )
        least = np.full((4, 2), 10**6)
        for errors in range(8):
            flips = np.bitwise_xor.reduce([effect[i] for i in range(3) if errors >> i & 1] + [0])
            weight = sum(edges[i].weight for i in range(3) if errors >> i & 1)
            least[flips & 3, flips >> 2] = min(least[flips & 3, flips >> 2], weight)
        folder = tmp_path / label
        out = climb(
            circuit,
            rungs=["anything", "cheapest 0", "cheapest 3"],
            directory=folder,
            everything=True,
            graph="errors",
            weights=weights,
        )
        assert out.axioms == sorted(lean.AXIOMS)
        for rung, slack in (("anything", 10**7), ("cheapest 0", 0), ("cheapest 3", 3)):
            may = least <= least.min(1, keepdims=True) + slack
            low, high = (
                1 - np.where(may, mass, -1).max(1).sum(),
                1 - np.where(may, mass, 2).min(1).sum(),
            )
            assert out[rung].low[0] - 1e-12 <= low <= out[rung].low[1] + 1e-12
            if rung != "anything":  # for this rung the upper end is not computed
                assert out[rung].high[0] - 1e-12 <= high <= out[rung].high[1] + 1e-12
        highs[label] = float(out["cheapest 0"].high[1])
        claim = (folder / "Claim.lean").read_text(encoding="utf8")
        assert (
            "fewest_symptoms" if label == "unit" else "follows_noise"
        ) in claim and "theorem symptoms" in claim
        # another weight for the first symptom, another base, a symptom less: Lean refuses the
        # claims about the graph
        layout = (folder / "layout.txt").read_text().split("\n")
        first = next(i for i, line in enumerate(layout) if i > 2 and len(line.split()) == 3)
        weight, dets, obs = layout[first].split()
        for change in ("weight", "base", "symptom"):
            other = list(layout)
            if change == "weight":
                other[first] = f"{int(weight, 16) + 1:x} {dets} {obs}"
            elif change == "symptom":
                other[first - 1], other[first] = f"{int(layout[first - 1], 16) - 1:x}", ""
            (folder / "layout.txt").write_text(
                "\n".join(x for i, x in enumerate(other) if x or i != first)
            )
            (folder / "Claim.lean").write_text(
                claim.replace("(u := 9)", "(u := 8)") if change == "base" else claim,
                encoding="utf8",
            )
            if change == "base" and label == "unit":
                continue
            with pytest.raises(lean.LeanError):
                lean.compile_file(folder, "Ladder")
                lean.compile_file(folder, "Claim")
    # the noise-aware specification excludes the unlikely answers
    assert highs["fine"] < highs["unit"]
