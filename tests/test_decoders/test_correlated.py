"""Matching in two passes with a proof for each answer: the answers are those that the specification
allows, and the program refuses everything else.
"""

import pickle

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import CertifiedCorrelated, CertifiedMatching, Decoder, _engine, certified, decoders
from scalerqec.matching import Edge, Rule, Unsupported, correlated_graph, matching_graph
from tests.test_decoders.in_lean import replay_correlated, said
from tests.test_decoders.small import every_row, surface


def packed(syndromes: np.ndarray) -> np.ndarray:
    return np.packbits(syndromes, axis=-1, bitorder="little")


def random_graph(rng: np.random.Generator, n: int, m: int) -> CertifiedCorrelated:
    """Small weights, so that there are many ties, and any rules, also of the weight zero."""
    edges = []
    for _ in range(m):
        ends = rng.choice(n, size=min(n, rng.choice([1, 2, 2])), replace=False)
        flips = tuple(np.flatnonzero(rng.random(3) < 0.4).tolist())
        edges.append(Edge(int(rng.integers(1, 7)), tuple(sorted(ends.tolist())), flips))
    rules = [
        Rule(*(int(x) for x in (*rng.integers(m, size=2), rng.integers(7)))) for _ in range(2 * m)
    ]
    model = stim.DetectorErrorModel(f"detector D{n - 1}\nlogical_observable L2")
    return CertifiedCorrelated(model, graph=(edges, rules))


def allowed(decoder: CertifiedCorrelated) -> list[set[int]]:
    """``TwoPass`` for every syndrome, by going through all corrections."""
    n, edges = decoder.num_detectors, decoder.edges
    chosen = (np.arange(2 ** len(edges))[:, None] >> np.arange(len(edges))) & 1
    syndromes, flips = (
        np.bitwise_xor.reduce(chosen * [sum(1 << x for x in e[k]) for e in edges], axis=1)
        for k in (1, 2)
    )
    out: list[set[int]] = []
    for s in range(2**n):
        rows = np.flatnonzero(syndromes == s)
        found: set[int] = set()
        for first in lightest(chosen, rows, [e.weight for e in edges]):
            weights = [e.weight for e in edges]
            for r in decoder.rules:
                if chosen[first, r.cause]:
                    weights[r.edge] = min(weights[r.edge], r.weight)
            found.update(flips[lightest(chosen, rows, weights)].tolist())
        out.append(found)
    return out


def lightest(chosen: np.ndarray, rows: np.ndarray, weights: list[int]) -> np.ndarray:
    total = chosen[rows] @ np.array(weights)
    return rows[total == total.min(initial=0 if not len(rows) else total[0])]


@pytest.mark.parametrize("seed", range(20))
def test_every_syndrome_of_a_small_graph(seed):
    """The answers are among those of the specification, and there is one whenever some errors
    explain the syndrome.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 7))
    decoder = random_graph(rng, n, int(rng.integers(1, 11)))
    for s, good in enumerate(allowed(decoder)):
        row = (np.array([[s]]) >> np.arange(n) & 1).astype(np.uint8)
        if good:
            assert int(decoder.decode_batch(row)[0] @ [1, 2, 4]) in good
        else:
            with pytest.raises(ValueError, match="no errors of the model explain"):
                decoder.decode_batch(row)


@pytest.mark.parametrize("seed", range(4))
def test_wrong_proposals(seed):
    """Whatever is proposed for the two passes, the program refuses it, or the specification allows
    the answer.
    """
    rng = np.random.default_rng(seed)
    n = 6
    decoder = random_graph(rng, n, 11)
    good, processor = allowed(decoder), _engine.Processor(decoder.code)
    syndromes = [s for s in range(2**n) if good[s]]
    accepted, runs = 0, 1000
    for _ in range(runs):
        s, t = (int(x) for x in rng.choice(syndromes, 2))
        det, other = (packed((x >> np.arange(n)) & 1) for x in (s, t))
        words = [w.copy() for w in decoder._engine.propose(det)]
        pass_ = rng.integers(2)
        if rng.random() < 0.2:  # the proof for another syndrome
            words[pass_] = decoder._engine.propose(other)[pass_]
        for k in rng.integers(len(words[pass_]), size=rng.integers(1, 3)):
            old = int(words[pass_][k])
            words[pass_][k] = rng.choice([rng.integers(12), (old + 1) % 2**32, old ^ 1, 2**32 - 1])
        end, registers, _, _ = processor.run(decoder._engine.image(det, *words), 10**7)
        assert end == "stopped"
        accepted += registers[1]
        assert registers[1] == 0 or (registers[1] == 1 and registers[24] in good[s])
    assert 0 < accepted < 0.5 * runs


@pytest.mark.parametrize("d, p, shots", [(3, 0.01, 50_000), (5, 0.008, 10_000)])
def test_the_answers_of_pymatching(d, p, shots):
    """The rules are those of PyMatching: the answers only differ in ties, which are rare."""
    circuit = surface(d, d, p, before_round_data_depolarization=p, after_reset_flip_probability=p)
    model = circuit.detector_error_model(decompose_errors=True)
    det, obs = circuit.compile_detector_sampler(seed=3).sample(shots, separate_observables=True)
    theirs = pymatching.Matching.from_detector_error_model(model, enable_correlations=True)
    ours = CertifiedCorrelated(model).decode_batch(det)
    assert (ours != theirs.decode_batch(det, enable_correlations=True)).mean() <= 0.001
    one_pass = CertifiedMatching(model).decode_batch(det)
    assert (ours != obs).sum() < (one_pass != obs).sum()


def test_every_answer_of_pymatching_is_allowed():
    """The rules are those of PyMatching: for all syndromes of two small circuits its answer is one
    that the specification allows, also if several corrections have the same weight.
    """
    noisy = surface(2, 3, 0.01).detector_error_model(decompose_errors=True)
    # noise on the data qubits only, with many ties
    qubits = " ".join(map(str, range(9)))
    rows = [((0, 1, 3, 4), "Z"), ((4, 5, 7, 8), "Z"), ((2, 5), "Z"), ((3, 6), "Z")]
    rows += [((1, 2, 4, 5), "X"), ((3, 4, 6, 7), "X"), ((0, 1), "X"), ((7, 8), "X")]
    checks = "MPP " + " ".join("*".join(f"{kind}{q}" for q in row) for row, kind in rows)
    perfect = stim.Circuit(f"R {qubits}\n{checks}\nDEPOLARIZE1(0.01) {qubits}\n{checks}\nM 0 1 2")
    for k in range(8):
        perfect.append("DETECTOR", [stim.target_rec(k - 11), stim.target_rec(k - 19)])
    perfect.append("OBSERVABLE_INCLUDE", [stim.target_rec(k - 3) for k in range(3)], 0)
    choices = []
    for model in (noisy, perfect.detector_error_model(decompose_errors=True)):
        good = allowed(Decoder(model, CertifiedCorrelated)._decoder)
        answers = Decoder(model, "correlated")._decoder.decode_batch(every_row(8))
        assert all(int(a) in g for (a,), g in zip(answers, good, strict=True))
        choices.append(sum(len(g) > 1 for g in good))
    assert choices == [0, 118]


def test_the_rules():
    """The weight of a rule is that of the probability of both parts, given the first one."""
    model = stim.DetectorErrorModel("""
        error(0.01) D0 ^ D1
        error(0.03) D0
        error(0.02) D1 L0
        error(0.4) D2
    """)
    edges, rules = correlated_graph(model)
    assert edges == matching_graph(model)
    first = 0.01 + 0.03 - 2 * 0.01 * 0.03
    unit = edges[2].weight / np.log(0.6 / 0.4)
    assert [(r.cause, r.edge) for r in rules] == [(0, 1), (1, 0)]
    assert rules[0].weight == pytest.approx(unit * np.log(first / 0.01 - 1), abs=1)
    with pytest.raises(Unsupported, match="a part that is no edge"):
        correlated_graph(stim.DetectorErrorModel("error(0.1) D0 D1 D2 ^ D3\nerror(0.1) D0"))


def test_in_the_package():
    """It works wherever a decoder is wanted, also in other processes and threads."""
    circuit = surface(3, 3, 0.01)
    ours, theirs = Decoder(circuit, CertifiedCorrelated), Decoder(circuit, "correlated")
    det = packed(circuit.compile_detector_sampler(seed=5).sample(3000))
    assert (ours(det) != theirs(det)).mean() < 0.01
    assert ours.name == "certified correlated matching"
    assert (ours.sees == theirs.sees).all()
    decoder = ours._decoder
    assert isinstance(decoder, CertifiedCorrelated)
    again = pickle.loads(pickle.dumps(decoder))
    options = dict(bit_packed_shots=True, bit_packed_predictions=True)
    for other in (dict(threads=1), dict(threads=3)):
        assert (again.decode_batch(det, **options, **other) == ours(det)).all()
    assert decoder.replay(det[:5], bit_packed_shots=True) > 0
    assert "a bound for the weight of the answer" in decoder.specified.review


@pytest.mark.parametrize("by_basis", [False, True])
def test_both_kinds_of_parts(by_basis):
    """The parts are those of the matching with the same name, and the answers too, but for ties."""
    circuit = surface(3, 3, 0.01)
    ours = Decoder(circuit, decoders.two_passes(by_basis=by_basis))
    theirs = Decoder(circuit, "correlated" + "_by_basis" * by_basis)
    assert ours._model == theirs._model and ours.reason == theirs.reason
    det = packed(circuit.compile_detector_sampler(seed=5).sample(3000))
    assert (ours(det) != theirs(det)).mean() < 0.01
    assert ours.specified.given is type(ours._decoder)
    assert pickle.loads(pickle.dumps(ours)).reason == ours.reason
    said = [w for w in ours.warnings if "decoder=decoders.two_passes(by_basis=True)" in w]
    assert len(said) == (not by_basis)


def test_what_it_refuses(monkeypatch):
    with pytest.raises(Unsupported, match="at most 32 observables"):
        CertifiedCorrelated(stim.DetectorErrorModel("error(0.1) D0 L32"))
    never = np.array([0x00000093], dtype=np.uint32)  # x1 = 0: this program refuses everything
    monkeypatch.setattr(certified, "machine_code", lambda name: never)
    decoder = CertifiedCorrelated(stim.DetectorErrorModel("error(0.1) D0 ^ D1 L0"))
    with pytest.raises(certified.Refused, match="shot 0.*seed.*fired: 0 1$"):
        decoder.decode_batch(np.ones((2, 2), dtype=bool))


def lean_term(decoder: CertifiedCorrelated) -> str:
    edges = ", ".join(f"⟨{e.weight}, {[*e.detectors]}, {[*e.observables]}⟩" for e in decoder.edges)
    rules = ", ".join(f"⟨{r.cause}, {r.edge}, {r.weight}⟩" for r in decoder.rules)
    return f"[{edges}] {decoder.num_detectors} [{rules}]"


def test_the_machine_code_and_its_memory_are_those_in_lean(library, tmp_path):
    """The file with the machine code, the memory at the start and the end of the program."""
    decoder = CertifiedCorrelated(surface(3, 3, 0.01).detector_error_model(decompose_errors=True))
    assert replay_correlated(library, decoder, tmp_path, 1, 10) == 10
    found = [line.split()[0] for line in (tmp_path / "Again.read").read_text().splitlines()[1:]]
    assert found == ["1", "1", "1", "1", "0"] * 2
    rng = np.random.default_rng(3)
    text, expected = "import DecoderProof.Correlated\nopen DecoderProof Checker\n", []
    for _ in range(6):
        n = int(rng.integers(1, 7))
        decoder = random_graph(rng, n, int(rng.integers(1, 12)))
        det = [k for k in range(n) if rng.random() < 0.4]
        first, second = (rng.integers(9, size=rng.integers(5)).tolist() for _ in range(2))
        text += f"#eval both {lean_term(decoder)} 6 {sum(1 << k for k in det)} {first} {second}\n"
        text += f"#eval if readyTwice {lean_term(decoder)} {decoder.longest} then 1 else 0\n"
        expected += [decoder._both(det, first, second, 6), 1]
    assert said(library, tmp_path, text) == expected
