"""The decoder "certified": its answers have minimum weight, its program refuses everything else, and
the C++ engine does what the definitions in Lean say.
"""

import pickle

import numpy as np
import pytest
import stim

from scalerqec import CertifiedMatching, Decoder, _engine, certified, riscv
from scalerqec.certified import machine_code
from scalerqec.matching import Edge, Unsupported
from tests.test_decoders.in_lean import Refused, random_syndromes, replay_matching, said
from tests.test_decoders.small import surface


def random_graph(rng: np.random.Generator, n: int, m: int, observables: int, top: int):
    """A decoder for a graph with small weights, so that there are many ties, parallel edges, and
    detectors that no path connects with the boundary.
    """
    edges = []
    for _ in range(m):
        size = min(n, rng.choice([1, 2, 2, 2]))
        ends = tuple(sorted(rng.choice(n, size=size, replace=False).tolist()))
        flips = tuple(np.flatnonzero(rng.random(observables) < 0.4).tolist())
        edges.append(Edge(int(rng.integers(1, top + 1)), ends, flips))
    model = stim.DetectorErrorModel(f"detector D{n - 1}\nlogical_observable L{observables - 1}")
    return CertifiedMatching(model, edges=edges)


def packed(syndromes: np.ndarray) -> np.ndarray:
    return np.packbits(syndromes, axis=-1, bitorder="little")


def all_answers(decoder: CertifiedMatching) -> list[set[int]]:
    """For every syndrome, the flips of the observables of all corrections of minimum weight."""
    n = decoder.num_detectors
    best: list[tuple[float, set[int]]] = [(0, {0})] + [(np.inf, set()) for _ in range(2**n - 1)]
    for e in decoder.edges:
        d, o = sum(1 << a for a in e.detectors), sum(1 << k for k in e.observables)
        old = [(w, set(s)) for w, s in best]
        for s, (w, flips) in enumerate(old):
            if w + e.weight < best[s ^ d][0]:
                best[s ^ d] = w + e.weight, {f ^ o for f in flips}
            elif w + e.weight == best[s ^ d][0] < np.inf:
                best[s ^ d][1].update(f ^ o for f in flips)
    return [flips for _, flips in best]


def as_number(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.int64) @ (1 << np.arange(np.shape(bits)[-1], dtype=np.int64))


@pytest.mark.parametrize("seed", range(40))
def test_every_syndrome_of_a_small_graph(seed):
    """The answers are among those of an exhaustive search, and there is one whenever some errors
    explain the syndrome.
    """
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 9))
    decoder = random_graph(rng, n, int(rng.integers(1, 3 * n + 2)), 3, int(rng.choice([1, 3, 50])))
    good = all_answers(decoder)
    syndromes = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    possible = np.array([bool(answers) for answers in good])
    predicted = as_number(decoder.decode_batch(syndromes[possible]))
    assert all(p in answers for p, answers in zip(predicted, filter(None, good), strict=True))
    for s in syndromes[~possible]:
        with pytest.raises(ValueError, match="no errors of the model explain"):
            decoder.decode_batch(s[None])


@pytest.mark.parametrize("seed", range(6))
def test_wrong_proposals(seed):
    """Whatever is proposed, the program refuses it, or the answer has minimum weight."""
    rng = np.random.default_rng(seed)
    n = 8
    decoder = random_graph(rng, n, 20, 3, 5)
    good, processor = all_answers(decoder), _engine.Processor(decoder.code)
    syndromes = [s for s in range(2**n) if good[s]]
    accepted, runs = 0, 1500
    for _ in range(runs):
        s, t = (int(x) for x in rng.choice(syndromes, 2))
        det = packed((s >> np.arange(n)) & 1)
        # the proof for another syndrome, or one with a wrong number in one or two places
        words = decoder._engine.propose(
            packed((t >> np.arange(n)) & 1) if rng.random() < 0.2 else det
        )
        for k in rng.integers(len(words), size=rng.integers(1, 3)):
            old = int(words[k])
            words[k] = rng.choice([rng.integers(12), (old + 1) % 2**32, old ^ 1, 2**32 - 1])
        if rng.random() < 0.1:
            words = words[: rng.integers(len(words))]
        end, registers, _, _ = processor.run(decoder._engine.image(det, words), 10**7)
        assert end == "stopped"
        accepted += registers[1] == 1
        assert registers[1] in (0, 1)
        assert registers[1] == 0 or registers[24] in good[s]
    assert 0 < accepted < 0.5 * runs


def test_close_to_a_failure():
    """Half of a logical operator is the hardest case. PyMatching finds the same weight."""
    model = surface(5, 5, 0.003).detector_error_model(decompose_errors=True)
    decoder = CertifiedMatching(model)
    crossing = [
        [t.val for t in error.targets_copy() if t.is_relative_detector_id()]
        for error in model.shortest_graphlike_error()
    ]
    rng = np.random.default_rng(1)
    x = (rng.random((2000, model.num_detectors)) < 0.02).astype(np.uint8)
    for row in x:
        for k in rng.permutation(len(crossing))[: (len(crossing) + 1) // 2]:
            row[crossing[k]] ^= 1
    theirs = Decoder(model, "pymatching")
    differ = decoder.decode_batch(x) != np.unpackbits(
        theirs(packed(x)), axis=1, count=1, bitorder="little"
    )
    assert differ.mean() < 0.01  # only for ties, which 24 bits for a weight make rare
    assert decoder.shots == 2000


def test_in_the_package():
    """It works under its name wherever a decoder is wanted, and knows what matching knows."""
    circuit = surface(3, 3, 0.01)
    ours, theirs = Decoder(circuit, "certified"), Decoder(circuit, "pymatching")
    det, obs = circuit.compile_detector_sampler(seed=5).sample(
        3000, separate_observables=True, bit_packed=True
    )
    assert ours.name == "certified matching"
    assert ours.warnings == theirs.warnings
    assert abs(int(ours.failures(det, obs).sum()) - int(theirs.failures(det, obs).sum())) < 20
    assert (ours.sees == theirs.sees).all()
    assert np.allclose(ours.gap(det[:200]), theirs.gap(det[:200]))
    again = pickle.loads(pickle.dumps(ours._decoder))
    assert (
        again.decode_batch(det, bit_packed_shots=True, threads=2)
        == ours._decoder.decode_batch(det, bit_packed_shots=True)
    ).all()
    assert ours._decoder.specified.name == "Matching"


def test_what_it_refuses():
    with pytest.raises(Unsupported, match="32 observables"):
        CertifiedMatching(stim.DetectorErrorModel("error(0.1) D0 L32"))
    with pytest.raises(TypeError, match="stim.DetectorErrorModel"):
        CertifiedMatching(surface(3, 1, 0.01))
    decoder = CertifiedMatching(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D1"))
    with pytest.raises(ValueError, match="shape"):
        decoder.decode_batch(np.zeros((1, 3), dtype=bool))


def test_a_refused_shot(monkeypatch):
    """The message has what is needed to repeat it."""
    never = np.array([0x00000093], dtype=np.uint32)  # x1 = 0: this program refuses everything
    monkeypatch.setattr(certified, "machine_code", lambda name: never)
    decoder = CertifiedMatching(stim.DetectorErrorModel("error(0.1) D0 D9 L0\nerror(0.1) D1"))
    shots = np.zeros((3, 10), dtype=bool)
    shots[:, [0, 9]] = True
    with pytest.raises(certified.Refused, match="shot 0.*seed.*fired: 0 9$"):
        decoder.decode_batch(shots)


# ---------------------------------------------------------------- the same in Lean


OUTCOME = """import DecoderProof.Certified
import DecoderProof.Emulate
open DecoderProof DecoderProof.Checker
open DecoderProof.Machine (boot)

def outcome (code memory : List Nat) (limit : Nat) : List Nat :=
  match Machine.run code memory.length limit (boot memory) with
  | none => []
  | some c => (List.range 31).map (fun r => c.reg (r + 1)) ++ (List.range memory.length).map c.mem
"""


def outcome(processor: "_engine.Processor", memory: np.ndarray, limit: int) -> list[int]:
    end, registers, after, _ = processor.run(np.asarray(memory, dtype=np.uint32), limit)
    return [*registers[1:].tolist(), *after.tolist()] if end == "stopped" else []


def random_program(rng: np.random.Generator, size: int, room: int) -> list[int]:
    """Instructions of all kinds. Most of the addresses are in the memory."""
    code = [19 | int(r) << 7 | int(4 * rng.integers(room)) << 20 for r in range(1, 5)]
    for i in range(4, size):
        d, a, b = (int(x) for x in rng.integers(0, 12, 3))
        f, k = int(rng.integers(8)), int(rng.choice([rng.integers(4096), 4 * rng.integers(8)]))
        kind = rng.choice(
            ["op", "opi", "lui", "lw", "sw", "beq", "jump", "any"],
            p=[0.3, 0.25, 0.05, 0.14, 0.14, 0.08, 0.03, 0.01],
        )
        if kind == "op":
            f, u = ((0, 1), (0, 32), (5, 32), (f, 0))[rng.integers(4)]
            w = 51 | d << 7 | f << 12 | a << 15 | b << 20 | u << 25
        elif kind == "opi":
            k = k % 32 | int(rng.choice([0, 1024 * (f == 5)])) if f in (1, 5) else k
            w = 19 | d << 7 | f << 12 | a << 15 | k << 20
        elif kind == "lui":
            w = 55 | d << 7 | int(rng.integers(2**20)) << 12
        elif kind == "lw":
            w = 3 | (5 + d) << 7 | 2 << 12 | a % 5 << 15 | 4 * int(rng.integers(6)) << 20
        elif kind == "sw":
            w = 35 | 4 * int(rng.integers(6)) << 7 | 2 << 12 | a % 5 << 15 | b << 20
        elif kind == "beq":
            step = 4 * int(rng.integers(max(-i, -6), min(size - i, 8)))
            t = step % 8192
            w = (
                99
                | (t >> 11 & 1) << 7
                | (t >> 1 & 15) << 8
                | a << 15
                | b << 20
                | (t >> 5 & 63) << 25
                | (t >> 12) << 31
            )
        elif kind == "jump":
            t = 4 * int(rng.integers(max(-i, -3), size - i)) % 2**21
            w = (
                111
                | (t >> 12 & 255) << 12
                | (t >> 11 & 1) << 20
                | (t >> 1 & 1023) << 21
                | (t >> 20) << 31
            )
        else:
            w = int(rng.integers(2**32))
        code.append(w)
    return [*code, 0x00100073]


def random_programs(rng: np.random.Generator, count: int) -> list[tuple[list[int], list[int]]]:
    """Programs with a memory for each."""
    cases = []
    for _ in range(count):
        room = int(rng.integers(40, 80))
        code = random_program(rng, int(rng.integers(6, 40)), room)
        cases.append((code, rng.integers(2**32, size=room).tolist()))
    return cases


def test_the_processor_is_the_one_in_lean(library, tmp_path):
    """Random programs do the same in C++ and in Lean, or fail in both. In Lean this is so for the
    definition in the theorems and for the quick one.
    """
    limit, cases = 300, random_programs(np.random.default_rng(7), 400)
    text = OUTCOME + "".join(
        f"#eval outcome {c} {m} {limit}\n"
        f"#eval match Machine.start {c} {m} {limit} with | none => [] | some r => r.1.toList ++ [r.2]\n"
        for c, m in cases
    )
    ours = [outcome(_engine.Processor(c), m, limit) for c, m in cases]
    found = said(library, tmp_path, text)
    assert found[::2] == ours
    for (code, memory), quick in zip(cases, found[1::2], strict=True):
        end, registers, _, steps = _engine.Processor(code).run(memory, limit)
        assert quick == ([*registers.tolist(), steps] if end == "stopped" else [])
    ended = sum(map(bool, ours))
    assert 100 < ended < 390  # both ends occur


def test_both_processors_agree():
    """Random programs do the same in C++ and in Python, or fail in both."""
    limit, ended = 300, 0
    for code, memory in random_programs(np.random.default_rng(8), 3000):
        end, registers, after, steps = _engine.Processor(code).run(memory, limit)
        try:
            found = riscv.run(code, memory, limit)
        except riscv.Fault:
            assert end != "stopped"
            continue
        assert (end, registers.tolist(), after.tolist(), steps) == (
            "stopped",
            found[0],
            memory,
            found[1],
        )
        ended += 1
    assert 800 < ended < 2900


@pytest.mark.parametrize("seed", range(4))
def test_replay(seed):
    """The slow processor repeats everything, with a memory that Python has made."""
    rng = np.random.default_rng(seed)
    decoder = random_graph(rng, 40, 120, 3, 9)
    det = rng.random((60, 40)) < 0.15
    solved = [len(decoder._engine.propose(packed(row))) > 0 for row in det]
    decoded = det[solved]
    assert len(decoded) > 20
    steps = decoder.replay(decoded)
    decoder.decode_batch(decoded)
    assert steps == decoder.steps
    row = packed(decoded[0])
    words = decoder._engine.propose(row)
    assert decoder._memory(row) == decoder._engine.image(row, words).tolist()


def test_replay_finds_an_error(monkeypatch):
    decoder = CertifiedMatching(surface(3, 1, 0.01).detector_error_model(decompose_errors=True))
    det = np.eye(8, dtype=bool)[:2]
    assert decoder.replay(det) > 0
    real = riscv.run

    def wrong(code, memory):
        registers, steps = real(code, memory)
        return registers, steps + 1

    monkeypatch.setattr(riscv, "run", wrong)
    with pytest.raises(RuntimeError, match="disagree about the syndrome 0:"):
        decoder.replay(det)


def lean_graph(edges: list[Edge]) -> str:
    return (
        "[" + ", ".join(f"⟨{e.weight}, {[*e.detectors]}, {[*e.observables]}⟩" for e in edges) + "]"
    )


def test_the_machine_code_and_its_memory_are_those_in_lean(library, tmp_path):
    """The file with the machine code, the memory at the start and the end of the program."""
    rng = np.random.default_rng(3)
    text = OUTCOME + "#eval program.words\n"
    expected: list = [machine_code("Matching").tolist()]
    for _ in range(12):
        n = int(rng.integers(1, 12))
        decoder = random_graph(rng, n, int(rng.integers(1, 25)), 4, 9)
        processor = _engine.Processor(decoder.code)
        while True:
            det = rng.random(n) < 0.4
            words = decoder._engine.propose(packed(det))
            if len(words):
                break
        if rng.random() < 0.4:  # this will be refused
            words[rng.integers(len(words))] += 1
        memory = decoder._engine.image(packed(det), words)
        text += (
            f"#eval image {lean_graph(decoder.edges)} {n} {as_number(det)} {words.tolist()}\n"
            f"#eval outcome program.words (image {lean_graph(decoder.edges)} {n} {as_number(det)} {words.tolist()}) 100000\n"
            f"#eval if ready {lean_graph(decoder.edges)} {n} {decoder.longest} then 1 else 0\n"
        )
        expected += [memory.tolist(), outcome(processor, memory, 100000), 1]
    assert said(library, tmp_path, text) == expected
    assert {run[0] for run in expected[2::3]} == {0, 1}  # accepted and refused


def test_lean_runs_the_same_shots(library, tmp_path):
    """And a memory in another order is noticed."""
    model = surface(3, 3, 0.01).detector_error_model(decompose_errors=True)
    decoder = CertifiedMatching(model)
    assert replay_matching(library, decoder, tmp_path, 1, 5) == 5
    decoder.edges = [*decoder.edges[1:], decoder.edges[0]]
    with pytest.raises(Refused, match="differs from the one in the theorem in shot 0"):
        replay_matching(library, decoder, tmp_path, 1, 5)


def test_random_syndromes():
    """The syndromes for these tests are those of errors."""
    det = random_syndromes([(0, 1), (1, 2)], 3, 200, np.random.default_rng(1))
    assert set(det[:, 0].tolist()) == {0, 0b011, 0b110, 0b101}
