"""Bounds from ``certify`` against the exact logical error rate, which is computed here in another
way.
"""

from fractions import Fraction

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.certify import (
    BpOsdProgram,
    Certificate,
    ContractBroken,
    LeanError,
    RelayBpProgram,
    Unsupported,
    ViterbiProgram,
    certify,
    lean,
)
from scalerqec.certify.__main__ import main
from scalerqec.certify.certificate import Claim
from scalerqec.certify.chain import edge_prices, find_strip, search, thresholds
from scalerqec.certify.decoders import (
    ClassWeights,
    OtherWeights,
    compile_decoder,
    conformance,
    guarded,
    matchable,
)
from scalerqec.certify.estimates import estimate
from scalerqec.certify.exact import every_syndrome, explained, possible, read_table, table_text
from scalerqec.certify.faults import Faults, strip_model, visible_model
from scalerqec.certify.model import error_model, matching_graph, read_circuit
from scalerqec.certify.programs import Checks
from scalerqec.certify.routes import fingerprints


def surface(rounds, p=1e-3, distance=3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def distribution(circuit, look):
    """Row ``s``: the probabilities of the syndrome ``s`` on the detectors ``look`` without and with
    a logical flip.

    Stim turns depolarizing noise into independent mechanisms without any approximation. For other
    channels on two qubits, the probabilities are wrong by terms of the second order.
    """
    bit = {d: i for i, d in enumerate(look)}
    out = np.zeros(2 ** (len(look) + 1))
    out[0] = 1
    index = np.arange(len(out))
    for e in circuit.detector_error_model(approximate_disjoint_errors=True):
        if e.type == "error":
            mask = 0
            for t in e.targets_copy():
                if t.is_logical_observable_id():
                    mask ^= 1 << len(look)
                elif t.val in bit:
                    mask ^= 1 << bit[t.val]
            p = e.args_copy()[0]
            out = (1 - p) * out + p * out[index ^ mask]
    return out.reshape(2, -1).T


def rate(circuit, look, answers):
    return distribution(circuit, look)[np.arange(2 ** len(look)), 1 - answers.astype(int)].sum()


def strip_of(circuit):
    return find_strip(matching_graph(error_model(circuit)[0]))


def everywhere(circuit, look):
    """All syndromes on the detectors ``look``, with zeros elsewhere."""
    full = np.zeros((2 ** len(look), circuit.num_detectors), dtype=np.uint8)
    full[:, look] = every_syndrome(len(look))
    return full


def matching_answers(circuit, look):
    model = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    matching = pymatching.Matching.from_detector_error_model(model)
    return matching.decode_batch(everywhere(circuit, look))[:, 0]


def uneven(circuit, seed=1, shares=(0, 0.1, 0.4, 0.8)):
    """The same circuit, but every noisy operation has its own strength, a random share of the
    original one.
    """
    rng = np.random.default_rng(seed)
    out = stim.Circuit()
    for ins in circuit.flattened():
        pair = 2 if ins.name == "DEPOLARIZE2" else 1
        if ins.name in ("DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR"):
            for group in zip(*[iter(ins.targets_copy())] * pair):
                p = rng.choice(shares) * ins.gate_args_copy()[0]
                out.append(ins.name, group, round(p, 6))
        else:
            out.append(ins)
    return out


def careless(model):
    """PyMatching, but every seventh answer is wrong."""
    matching = pymatching.Matching.from_detector_error_model(model)

    def predict(x):
        answers = matching.decode_batch(x)
        answers[::7] ^= 1
        return answers

    return predict


def data_errors(p=0.01):
    """Only bit flips of the data qubits, so half of the detectors never fire."""
    text = str(stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=2))
    return stim.Circuit(text.replace("TICK", f"X_ERROR({p}) 1 3 5 8 10 12 15 17 19\nTICK", 1))


# Two observables: the parity of three bits that are read twice.
PAIR = stim.Circuit("""
    R 0 1 2
    X_ERROR(0.1) 0 1 2
    M(0.05) 0 1 2
    DETECTOR rec[-3] rec[-2]
    DETECTOR rec[-2] rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-1]
    OBSERVABLE_INCLUDE(1) rec[-1] rec[-2] rec[-3]
""")


class TestWithoutLean:
    @pytest.mark.parametrize("distance, noise", [(3, 1e-3), (3, 6e-3)])
    def test_estimate(self, distance, noise):
        circuit = surface(3, noise, distance)
        strip = strip_of(circuit)
        true = rate(circuit, strip.detectors, matching_answers(circuit, strip.detectors))
        model, _ = error_model(circuit)
        table = search(strip, edge_prices(strip, read_circuit(circuit)))
        matching = pymatching.Matching.from_detector_error_model(model)
        found = estimate(table, model, matching.decode_batch, 1500, seed=3)
        assert abs(found.value - true) < 4 * found.error < 0.2 * true
        assert found.low < true < found.high
        assert found.kept and found.near.shots == found.ordinary.shots == 1500
        assert true < table.bound < 1.8 * true
        assert thresholds(table).faults == 2

    def test_weights_without_pymatching(self):
        for circuit in (surface(3, 8e-3, 5), surface(4, 1e-2)):
            strip = strip_of(circuit)
            events = circuit.compile_detector_sampler(seed=2).sample(300)
            assert events[:, strip.detectors].sum(1).max() >= 7
            assert (OtherWeights(strip)(events) == ClassWeights(strip)(events)).all()

    def test_estimate_for_other_weights(self):
        """The decoder has the weights for one circuit, and the errors come from another one."""
        circuit, model = surface(3, 2e-3), error_model(uneven(surface(3, 6e-3), 5, (0.1, 0.8)))[0]
        strip = find_strip(matching_graph(model))
        matching = pymatching.Matching.from_detector_error_model(model)
        answers = matching.decode_batch(everywhere(circuit, strip.detectors))[:, 0]
        true = rate(circuit, strip.detectors, answers)
        table = search(strip, edge_prices(strip, read_circuit(circuit)))
        found = estimate(table, circuit.detector_error_model(), matching.decode_batch, 1500, seed=3)
        assert found.kept and abs(found.value - true) < 4 * found.error < 0.2 * true < table.bound

    @pytest.mark.parametrize("rounds", [1, 2])
    def test_viterbi_program(self, rounds):
        circuit = surface(rounds)
        strip = strip_of(circuit)
        number = {d: i for i, d in enumerate(strip.detectors)}
        columns = [sum(1 << number[d] for d in e.detectors) for e in strip.edges]
        flips = [len(e.observables) for e in strip.edges]
        weights = [e.weight for e in strip.edges]
        problem = Checks(
            strip.n, columns, flips, Faults(error_model(circuit)[0], strip).odd, weights
        )
        answers = ViterbiProgram().program(problem)(every_syndrome(strip.n))
        both = ClassWeights(strip)(everywhere(circuit, strip.detectors))
        assert (both[np.arange(len(both)), answers.astype(int)] == both.min(1)).all()

    def test_programs_with_large_numbers(self):
        checks = Checks(1, [1], [1], [0.1], [1])
        for decoder in (BpOsdProgram(fraction_bits=30), RelayBpProgram(fraction_bits=30)):
            with pytest.raises(ValueError, match="32 bits"):
                decoder.program(checks)

    def test_broken_contract(self, tmp_path):
        def nothing(model):
            return lambda x: np.zeros((len(x), model.num_observables), dtype=np.uint8)

        with pytest.raises(ContractBroken, match="near a failure"):
            certify(surface(3), nothing, route="chain", directory=tmp_path, seed=1)

    def test_shortcut(self, tmp_path):
        """A decoder is found out as well if it only errs where a failure is far away."""
        part = strip_of(surface(3)).detectors

        def shortcut(model):
            matching = pymatching.Matching.from_detector_error_model(model)

            def predict(x):
                elsewhere = (x.sum(1) == 1) & ~x[:, part].any(1)
                return matching.decode_batch(x) ^ elsewhere[:, None]

            return predict

        with pytest.raises(ContractBroken, match="from the error model"):
            certify(surface(3), shortcut, route="chain", directory=tmp_path, seed=1)

    def test_compile_decoder(self):
        model = error_model(surface(1))[0]
        events = every_syndrome(8)

        def vandal(_):
            def predict(x):
                x[:] = 1
                return np.zeros(len(x))

            return predict

        assert compile_decoder(vandal, model)(events).shape == (256, 1)
        assert (events == every_syndrome(8)).all()
        for answer in (lambda x: np.full(len(x), 2), lambda x: np.zeros((len(x), 3))):
            with pytest.raises(ValueError, match="answered"):
                compile_decoder(lambda _, a=answer: a, model)(events)
        with pytest.raises(ValueError, match="unknown decoder"):
            compile_decoder("fusion", model)

    def test_part_of_a_model(self):
        """A decoder that only sees one side gets the errors on this side, and PyMatching gets the
        same graph.
        """
        circuit = surface(3)
        model, _ = error_model(circuit)
        strip = strip_of(circuit)
        part = strip_model(model, strip)
        assert part.num_detectors == strip.n == 16 and "^" in str(part)
        errors = [str(ins).split(") ")[1] for ins in part if ins.type == "error"]
        assert (
            len(set(errors)) == len(errors) < sum(ins.type == "error" for ins in model.flattened())
        )
        mine = {(e.detectors, e.observables): e.weight for e in matching_graph(part)}
        number = {d: i for i, d in enumerate(strip.detectors)}
        for e in strip.edges:
            key = tuple(number[d] for d in e.detectors), e.observables
            assert abs(mine.pop(key) - e.weight) <= 1
        assert not mine
        seen = visible_model(model, strip.detectors)
        assert seen.num_detectors == 16 and seen.num_observables == 1

    def test_syndromes(self):
        assert explained([3, 6], 3).nonzero()[0].tolist() == [0, 3, 5, 6]
        assert possible(read_circuit(PAIR), [1, 0]).all()
        answers = np.random.default_rng(1).integers(0, 2, (32, 2), dtype=np.uint8)
        assert (read_table(table_text(answers), 5) == answers).all()
        chain = stim.DetectorErrorModel(
            "error(0.1) D0 D1\nerror(0.1) D1 D2 D3\nerror(0.1) D3 L0\ndetector D4"
        )
        good = matchable(chain, every_syndrome(5))
        assert good.nonzero()[0].tolist() == [0, 3, 8, 11]

    def test_guard(self):
        circuit = surface(2)
        strip = strip_of(circuit)
        model = error_model(circuit)[0]
        events = everywhere(circuit, strip.detectors)
        weights = ClassWeights(strip)(events)
        raw = compile_decoder(careless, model)
        assert not conformance(weights, raw(events)).kept
        assert conformance(weights, guarded(raw, strip)(events)).kept
        assert conformance(weights, guarded(raw, strip, 10)(events), 10).kept

    def test_rounding(self):
        """The numbers in the report are rounded, but a bound stays true."""
        claim = Claim("name", "A decoder", Fraction(2, 3), Fraction(2, 3))
        assert str(claim) == "A decoder: at least 0.666666 and at most 0.666667"
        assert str(Claim("name", "A", None, Fraction(1, 10**7), 2)) == "A: at most r^2 * 1e-07"

    @pytest.mark.parametrize(
        "options",
        [
            {"route": "fast"},
            {"tolerance": -1},
            {"shots": -5},
            {"resolution": 0},
            {"look": [0, 0]},
            {"look": [99]},
            {"look": [0], "route": "chain"},
            {"weights_from": surface(2)},
        ],
    )
    def test_options(self, options):
        with pytest.raises(ValueError):
            certify(surface(1), **options)

    def test_unsupported(self, monkeypatch):
        no_observable = stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
        with pytest.raises(Unsupported, match="observable"):
            certify(no_observable)
        color = stim.Circuit.generated(
            "color_code:memory_xyz", distance=5, rounds=5, after_clifford_depolarization=1e-3
        )
        with pytest.raises(Unsupported, match="too many for exact"):
            certify(color)
        small = stim.Circuit.generated(
            "color_code:memory_xyz", distance=3, rounds=2, after_clifford_depolarization=1e-3
        )
        with pytest.raises(Unsupported, match="route='exact' is possible"):
            certify(small, route="chain")
        with pytest.raises(Unsupported, match="guard"):
            certify(PAIR, guard=True, route="exact")
        with pytest.raises(Unsupported, match="exactly one observable"):
            certify(PAIR, ViterbiProgram())
        with pytest.raises(Unsupported, match="random|non-deterministic"):
            certify(
                stim.Circuit(
                    "RX 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
                )
            )
        monkeypatch.setenv("SCALERQEC_NANODA", "missing")
        with pytest.raises(LeanError, match="second kernel"):
            certify(surface(1), second_kernel=True)


@pytest.mark.usefixtures("library")
class TestWithLean:
    @pytest.mark.parametrize(
        "decoder", ["pymatching", ViterbiProgram(), BpOsdProgram(iterations=4)]
    )
    def test_exact(self, decoder, tmp_path):
        circuit = surface(1)
        out = certify(circuit, decoder, route="exact", directory=tmp_path)
        claims = {c.theorem: c for c in out.claims}
        look = strip_of(circuit).detectors
        table = int((tmp_path / "decoder.table").read_text(), 16)
        answers = np.array([table >> s & 1 for s in range(2 ** len(look))])
        assert (
            claims["decoder_rate"].lower - Fraction(1, 10**10)
            <= rate(circuit, look, answers)
            <= claims["decoder_rate"].upper + Fraction(1, 10**10)
        )
        least = distribution(circuit, look).min(1).sum()
        assert 0 <= least - float(claims["any_decoder"].lower) < 1e-9
        assert ("decoder_contract" in claims) == (not isinstance(decoder, BpOsdProgram))
        assert (out.running_time is None) == (decoder == "pymatching")
        assert out.axioms == sorted(lean.AXIOMS)
        assert "run.layout" not in (tmp_path / "Claim.lean").read_text(encoding="utf8")
        same = fingerprints(circuit)
        assert out.fingerprints == {k: same[k] for k in ("circuit", "matching graph")}

    def test_relay(self, tmp_path):
        circuit = surface(1)
        out = certify(circuit, RelayBpProgram(iterations=(4, 4)), directory=tmp_path)
        assert out.route == "exact"
        assert out.running_time > 0
        assert out.claims[0].lower < out.claims[0].upper

    def test_silent_detectors(self, tmp_path):
        out = certify(data_errors(), directory=tmp_path)
        assert [c.theorem for c in out.claims] == [
            "decoder_rate",
            "matching_rate",
            "decoder_contract",
            "any_decoder",
        ]
        look = strip_of(data_errors()).detectors
        true = rate(data_errors(), look, matching_answers(data_errors(), look))
        assert abs(float(out.bound) - true) < 1e-7

    def test_several_observables(self, tmp_path):
        """With PyMatching's answers for both observables, and with any decoder that sees one
        detector only.
        """
        out = certify(PAIR, directory=tmp_path / "a", route="exact")
        assert [c.theorem for c in out.claims] == ["decoder_rate", "any_decoder"]
        assert any("exactly one observable" in n for n in out.notes)
        model = PAIR.detector_error_model(decompose_errors=True)
        x, flipped = PAIR.compile_detector_sampler(seed=1).sample(
            200_000, separate_observables=True
        )
        wrong = (
            (pymatching.Matching.from_detector_error_model(model).decode_batch(x) != flipped)
            .any(1)
            .mean()
        )
        assert abs(float(out.bound) - wrong) < 0.005
        # the best answer without the first detector: the second observable flips if the other
        # detector fires
        out = certify(
            PAIR, lambda m: lambda x: np.hstack([0 * x, x]), directory=tmp_path / "b", look=[1]
        )
        assert "sees only the detectors 1" in out.claims[-1].text
        assert out.fingerprints.keys() == {"circuit"} and "about the circuit in the" in str(out)
        assert out.claims[0].lower == out.claims[-1].lower
        assert abs(float(out.bound) - 0.2604) < 3e-6

    def test_no_noise(self, tmp_path):
        circuit = stim.Circuit(
            "R 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        out = certify(circuit, lambda m: lambda x: np.zeros(len(x)), directory=tmp_path)
        assert out.bound == 0 and out.claims[0].lower == 0

    def test_function_and_guard(self, tmp_path):
        out = certify(surface(1), careless, guard=True, route="exact", directory=tmp_path)
        assert "decoder_contract" in [c.theorem for c in out.claims]
        assert any(n.startswith("the guard replaced") for n in out.notes)

    def test_chain(self, tmp_path):
        circuit = surface(3)
        out = certify(circuit, route="chain", directory=tmp_path, seed=1)
        look = strip_of(circuit).detectors
        true = rate(circuit, look, matching_answers(circuit, look))
        assert true < out.bound < 1.3 * true
        assert out.faults == 2
        assert [c.theorem for c in out.claims] == [
            "matching_bound",
            "lightest_bound",
            "weaker_noise",
            "faults_corrected",
        ]
        assert "r^2" in str(out) and "for ordinary noise" in str(out)
        self.weaker(circuit, out, tmp_path)
        self.forge(tmp_path)

    @staticmethod
    def weaker(circuit, certificate, folder):
        """The bound carries over to a circuit whose operations all have their own, smaller
        noise.
        """
        other = uneven(circuit)
        out = Certificate.load(folder).weaker(other)
        look = strip_of(circuit).detectors
        true = rate(other, look, matching_answers(circuit, look))
        assert true < out.bound
        assert abs(out.bound / certificate.bound - Fraction(16, 25)) < 1e-5
        assert out.axioms == sorted(lean.AXIOMS)
        assert certificate.weaker(circuit).bound == certificate.bound
        with pytest.raises(Unsupported, match="a fault is 2/1 times as likely"):
            certificate.weaker(surface(3, 2e-3))
        with pytest.raises(Unsupported, match="the circuits differ at operation"):
            certificate.weaker(surface(4))
        # the comparison is with the circuit of the certificate, whatever the file says
        (folder / "circuit.stim").write_text(str(surface(3, 5e-3)))
        with pytest.raises(LeanError, match="is another circuit"):
            certificate.weaker(surface(3, 2e-3))
        (folder / "circuit.stim").write_text(str(circuit))

    @staticmethod
    def forge(folder):
        """No change of the numbers in the certificate that makes the bound smaller is accepted."""
        path = folder / "certificate.txt"
        good = path.read_text()
        lines = good.split("\n")
        widest = max(range(len(lines)), key=lambda i: len(lines[i]))
        words = lines[widest].split(" ")
        longest = max(range(len(words)), key=lambda i: len(words[i]))
        words[longest] = "%x" % (int(words[longest], 16) >> 1)
        lines[widest] = " ".join(words)
        path.write_text("\n".join(lines))
        with pytest.raises(LeanError):
            lean.compile_file(folder, "Proof")
        path.write_text(good)

    def test_guard_in_the_chain_route(self, tmp_path):
        circuit = surface(2)
        with pytest.raises(ContractBroken):
            certify(circuit, careless, route="chain", directory=tmp_path / "a", seed=1)
        out = certify(
            circuit,
            careless,
            route="chain",
            guard=True,
            tolerance=10,
            directory=tmp_path / "b",
            seed=1,
        )
        assert out.claims[1].theorem == "guarded_bound"
        assert "MinWeight run.graph D 10" in (tmp_path / "b/Claim.lean").read_text(encoding="utf8")

    def test_command_line(self, tmp_path, capsys):
        files = {name: tmp_path / f"{name}.stim" for name in ("own", "assumed", "better", "worse")}
        for name, p in {"own": 2e-3, "assumed": 9e-3, "better": 1e-3, "worse": 3e-3}.items():
            files[name].write_text(str(surface(2, p)))
        proof = str(tmp_path / "proof")
        options = [
            "--weights-from",
            str(files["assumed"]),
            "--route",
            "chain",
            "--seed",
            "1",
            "--directory",
            proof,
        ]
        assert main(["prove", str(files["own"]), *options]) == 0
        shown = capsys.readouterr().out
        assert "PyMatching's graph for weights.stim: at most" in shown
        assert main(["weaker", proof, str(files["better"])]) == 0
        weaker = capsys.readouterr().out
        assert "on the circuit Weaker1.stim: at most" in weaker
        # what the theorems are about is said there and in the Lean files, with these numbers
        marks = {}
        for name in ("own", "assumed", "better"):
            assert main(["fingerprint", str(files[name])]) == 0
            marks[name] = dict(x.split(": ") for x in capsys.readouterr().out.splitlines())
        graph = f"the graph is PyMatching's for weights.stim: {marks['assumed']['matching graph']}"
        for name, file, text, which in [
            ("Claim", "circuit.stim", shown, "own"),
            ("Weaker1Claim", "Weaker1.stim", weaker, "better"),
        ]:
            circuit = f"the circuit is that of {file}, as Stim reads it: {marks[which]['circuit']}"
            claim = (tmp_path / "proof" / f"{name}.lean").read_text(encoding="utf8")
            for said in (text, claim):
                assert circuit in said and graph in said
        assert main(["weaker", proof, str(files["worse"])]) == 2
        assert "a fault is 3/2 times as likely" in capsys.readouterr().err

    def test_weights_from_another_circuit(self, tmp_path):
        """The bound is about the weights for the first circuit and the noise of the second one."""
        first, second = uneven(surface(2, 9e-3), 5, (0.1, 0.8)), surface(2, 2e-3)
        out = certify(second, weights_from=first, route="chain", directory=tmp_path, seed=1)
        look = strip_of(first).detectors
        true = rate(second, look, matching_answers(first, look))
        assert true < out.bound < 1.5 * true
        assert "for weights.stim" in out.claims[0].text
        own = certify(second, route="exact", directory=tmp_path / "own")
        mixed = certify(second, weights_from=first, route="exact", directory=tmp_path / "mixed")
        assert own.claims[0].upper < mixed.claims[0].lower
        assert (
            mixed.claims[0].lower - Fraction(1, 10**10)
            <= true
            <= mixed.claims[0].upper + Fraction(1, 10**10)
        )
        with pytest.raises(Unsupported, match="chain route"):
            own.weaker(second)

    def test_all_digits(self, tmp_path):
        """The theorem is about the circuit with all digits of its probabilities, and the decoder
        need not run.
        """
        circuit = surface(2, 0.001 / 3)
        out = certify(circuit, route="chain", directory=tmp_path, shots=0)
        assert out.estimate is None and any("not run" in n for n in out.notes)
        first = (tmp_path / "statement.txt").read_text().split("\n", 1)[0]
        assert int(first.removeprefix("den ")) >= 10 ** len(
            repr(0.001 / 3).split(".")[1].split("e")[0]
        )
