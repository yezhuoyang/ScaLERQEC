"""The proved program that checks answers on hypergraphs: it accepts the answers of the search, and
nothing that is wrong. Lean makes the same machine code and the same memory.
"""

import itertools
import pickle
from functools import partial

import numpy as np
import pytest
import stim

pytest.importorskip("numba")

from scalerqec import Decoder, SD6NoiseModel, codes, decoders
from scalerqec.certified import Refused
from scalerqec.hypergraph import Hypergraph
from scalerqec.matching import Unsupported
from scalerqec.searched import CertifiedHypergraph
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import replay_searched
from tests.test_decoders.small import steane


def random_model(rng: np.random.Generator, detectors: int, edges: int) -> stim.DetectorErrorModel:
    """Errors that flip up to five detectors, with all kinds of probabilities."""
    lines = []
    for _ in range(edges):
        size = int(rng.integers(1, min(detectors, 5) + 1))
        targets = [f"D{d}" for d in rng.choice(detectors, size, replace=False)]
        targets += [f"L{k}" for k in range(3) if rng.random() < 0.3]
        lines.append(f"error({float(np.exp(rng.uniform(-9, -1)))!r}) {' '.join(targets)}")
    lines += [f"detector D{detectors - 1}", "logical_observable L2"]
    return stim.DetectorErrorModel("\n".join(lines))


def every_answer(graph: Hypergraph) -> dict[tuple, tuple[int, set]]:
    """For each syndrome the smallest weight of an explanation, and what those with it flip."""
    choices = np.array(list(itertools.product((0, 1), repeat=len(graph.edges))), dtype=np.uint8)
    weights, best = choices @ np.array([w for w, _, _ in graph.edges]), {}
    for syndrome, flips, weight in zip(*map(np.ndarray.tolist, graph.outcomes(choices)), weights):
        least, answers = best.get(tuple(syndrome), (weight, set()))
        if weight < least:
            least, answers = weight, set()
        best[tuple(syndrome)] = least, answers | ({tuple(flips)} if weight == least else set())
    return best


@pytest.mark.parametrize("seed", range(12))
def test_every_syndrome_of_a_small_graph(seed):
    """With the weight 1 for all edges, and with weights that follow the probabilities."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 7))
    decoder = CertifiedHypergraph(
        random_model(rng, n, int(rng.integers(1, 11))), steps=None if seed % 2 else 3
    )
    best = every_answer(decoder.graph)
    for syndrome in itertools.product((0, 1), repeat=n):
        if syndrome in best:
            answer = decoder.decode_batch(np.array([syndrome], dtype=bool))[0]
            assert tuple(answer.tolist()) in best[syndrome][1]
        else:
            with pytest.raises(ValueError, match="no errors of the model explain"):
                decoder.decode_batch(np.array([syndrome], dtype=bool))
    assert decoder.shots == len(best) and decoder.steps > 0


@pytest.mark.parametrize("seed", range(8))
def test_wrong_proposals(seed):
    """Whatever the words are: if the program accepts them, the answer has minimum weight."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 7))
    decoder = CertifiedHypergraph(random_model(rng, n, 10), steps=None if seed % 2 else 2)
    best = every_answer(decoder.graph)
    accepted = refused = 0
    for syndrome in list(best) * 3:
        bits = np.array(syndrome, dtype=np.uint8)
        words = decoder.propose(bits[None])[0]
        for kind in range(12):
            new = words.copy()
            k = int(rng.integers(len(new)))
            if kind < 6:
                new[k] += rng.choice([1, 2, -1, -2, 7])
            elif kind < 8:
                new = np.delete(new, k)
            elif kind < 10:
                new = np.insert(new, k, rng.integers(12))
            else:  # another correction, with a proof that is right for it
                x = (rng.random(len(decoder.graph.edges)) < 0.4).astype(np.uint8)
                new = decoder.graph.proof(decoder.graph.outcomes(x[None])[0][0], x, 10000)
            end, registers, _, _ = decoder._processor.run(decoder._start(bits, new))
            assert end == "stopped"
            if registers[1]:
                answer = tuple(int(registers[24]) >> i & 1 for i in range(3))
                assert answer in best[syndrome][1]
                accepted += 1
            else:
                refused += 1
    assert accepted > 0 and refused > accepted


def test_each_part_of_a_proof_is_needed():
    """Three errors of which two explain the syndrome, and what the program says about the proof."""
    model = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0\nerror(0.1) D0 D1\nerror(0.1) D2 L1")
    decoder = CertifiedHypergraph(model)
    det = np.array([1, 1, 1], dtype=np.uint8)
    edges = [d for _, d, _ in decoder.graph.edges]
    single, pair, end = edges.index((0, 1, 2)), edges.index((0, 1)), edges.index((2,))

    def says(syndrome, *words: int) -> int | None:
        run = decoder._processor.run(decoder._start(syndrome, np.array(words, dtype=np.uint32)))
        assert run[0] == "stopped"
        return int(run[1][24]) if run[1][1] else None

    scale = decoder.graph.scale
    assert decoder.graph.edges[single][2] == (0,)
    # the first detector alone pays one part, and this shows that nothing explains the syndrome
    assert says(det, 1, 0, 1, 0, 1, 1, single) == 1
    assert says(det, 1, 0, 1, 0, 1, 2, pair, end) is None  # two errors, and one is possible
    assert says(det, scale + 1, 0, 1, 0, scale + 1, 2, pair, end) is None  # it pays too much
    assert says(det, scale + 1, 0, 2, 0, scale, 2, 1, 2, pair, end) is None  # together, too
    assert says(det, 0, 0, 0, 1, single) is None  # nothing is shown
    assert says(det, 1, 0, 0, 1, single) is None  # nobody pays for it
    assert says(det, 1, 0, 1, 0, 1, 1, pair) is None  # another syndrome
    assert says(det, 1, 0, 1, 0, 1, 1, 7) is None  # no such edge
    assert says(det, 1, 0, 1, 9, 1, 1, single) is None  # no such detector
    assert says(det, 1, 0, 1, 0, 1, 3, single, single, single) is None  # an edge counts three times
    # without the single error two are needed; with it, too few are left to explain the rest
    assert says(det, scale + 1, single + 1, 0, 0) is None  # one branch is missing
    zero = np.zeros(3, dtype=np.uint8)
    assert says(zero, 0, 0, 0, 0) == 0 and says(zero, 0, 0, 0) is None


def test_questions():
    """If payments are not enough, the proof asks for edges."""
    rng = np.random.default_rng(0)
    triples = list(itertools.combinations(range(9), 3))
    lines = [
        f"error(0.01) {' '.join(f'D{d}' for d in triples[k])} L{i % 3}"
        for i, k in enumerate(rng.choice(len(triples), 14, replace=False))
    ]
    decoder = CertifiedHypergraph(stim.DetectorErrorModel("\n".join(lines)))
    best = every_answer(decoder.graph)
    det = np.array(sorted(best), dtype=np.uint8)
    asks = np.array([words[1] > 0 for words in decoder.propose(det)])
    assert asks.any() and not asks.all()
    for syndrome, answer in zip(det.tolist(), decoder.decode_batch(det).tolist()):
        assert tuple(answer) in best[tuple(syndrome)][1]


def circuit(code=None, rounds: int = 2, p: float = 0.002) -> stim.Circuit:
    return SD6NoiseModel(p).apply((code or codes.surface_code(3)).memory(rounds, "Z"))


def test_real_circuits():
    """The rate is close to the one with weights, and all shots get an answer."""
    noisy = circuit()
    model = noisy.detector_error_model(approximate_disjoint_errors=True)
    det, obs = noisy.compile_detector_sampler(seed=3).sample(20000, separate_observables=True)
    decoder, weighted = CertifiedHypergraph(model), CertifiedHypergraph(model, steps=16)
    first = decoder.graph.lightest_batch(det, ties=False)
    wrong = [
        (x != obs).any(axis=1).sum()
        for x in (
            decoder.decode_batch(det),
            weighted.decode_batch(det),
            decoder.graph.outcomes(first.corrections)[1],
        )
    ]
    assert wrong[0] <= 1.05 * wrong[1] and wrong[2] > 1.2 * wrong[1] > 30
    assert decoder.specified is decoders.search()
    assert decoder.replay(det[np.argsort(-det.sum(axis=1))[:5]]) > 5000


def test_the_name_in_the_package():
    """``decoder="certified"`` takes matching where it can, and the search for larger errors."""
    noisy = steane(0.05)
    decoder = Decoder(noisy, "certified")
    assert decoder.name == "certified search"
    assert Decoder(circuit(), "certified").name == "certified matching"
    larger = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0\nerror(0.1) D3")  # it has no parts
    assert Decoder(larger, "certified").name == "certified search"
    det = np.packbits(noisy.compile_detector_sampler(seed=1).sample(50), axis=1, bitorder="little")
    alone = CertifiedHypergraph(noisy.detector_error_model(approximate_disjoint_errors=True))
    assert (decoder(det)[:, 0] == alone.decode_batch(det, bit_packed_shots=True)[:, 0]).all()


def own_decoder(syndromes: np.ndarray, answers: dict[tuple, list[int]], edges: int) -> np.ndarray:
    out = np.zeros((len(syndromes), edges), dtype=np.uint8)
    for row, syndrome in zip(out, syndromes.tolist()):
        row[answers[tuple(syndrome)]] = 1
    return out


def test_a_decoder_of_your_own():
    """Its answers are kept if they have the fewest errors, and replaced otherwise."""
    model = stim.DetectorErrorModel(
        "error(0.3) D0 L0\nerror(0.1) D0 L1\nerror(0.1) D1\nerror(0.1) D0 D1 L2"
    )
    place = {(d, o): k for k, (_, d, o) in enumerate(CertifiedHypergraph(model).graph.edges)}
    answers = {
        (1, 0): [place[(0,), (1,)]],  # less likely, but also a single error
        (1, 1): [place[(0,), (0,)], place[(1,), ()]],  # one error too many
        (0, 0): [0, 1, 2],  # and this explains another syndrome
    }
    det = np.array(list(answers), dtype=bool)
    decoder = CertifiedHypergraph(model, partial(own_decoder, answers=answers, edges=4))
    expected = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    assert decoder.decode_batch(det).tolist() == expected
    assert pickle.loads(pickle.dumps(decoder)).decode_batch(det).tolist() == expected
    assert CertifiedHypergraph(model).decode_batch(det).tolist()[0] == [1, 0, 0]


def test_what_it_refuses(monkeypatch):
    with pytest.raises(Unsupported, match="at most 32 observables, not 33"):
        CertifiedHypergraph(stim.DetectorErrorModel("error(0.1) D0 L32"))
    noisy = circuit(p=0.02)
    decoder = CertifiedHypergraph(noisy.detector_error_model(approximate_disjoint_errors=True))
    det = noisy.compile_detector_sampler(seed=1).sample(200)
    sizes = [len(words) for words in decoder.propose(det)]
    shot = int(np.argmax(sizes))
    assert decoder.decode_batch(det[shot : shot + 1]).shape == (1, 1)
    monkeypatch.setattr(decoder, "longest", sizes[shot] - 1)
    with pytest.raises(
        Refused, match=f"no proof for shot {shot} .* at most {sizes[shot] - 1} words"
    ):
        decoder.decode_batch(det)
    assert decoder.shots == 1


# ---------------------------------------------------------------- the same in Lean


def test_the_machine_code_and_its_memory_are_those_in_lean(library, tmp_path):
    """Lean runs the program for random graphs, with right and wrong proposals."""
    rng = np.random.default_rng(7)
    for seed in range(4):
        n = int(rng.integers(2, 12))
        decoder = CertifiedHypergraph(random_model(rng, n, 14), steps=None if seed % 2 else 5)
        assert replay_searched(library, decoder, tmp_path, seed) == 100


def test_replay_finds_an_error(library, tmp_path, monkeypatch):
    decoder = CertifiedHypergraph(circuit().detector_error_model(approximate_disjoint_errors=True))
    monkeypatch.setattr(
        decoder, "_tables", decoder._tables + (np.arange(len(decoder._tables)) == 2)
    )
    with pytest.raises(NotAccepted, match="differs from the one in the theorem"):
        replay_searched(library, decoder, tmp_path, 1, 5)
