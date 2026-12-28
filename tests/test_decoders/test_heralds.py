"""decoders.with_heralds: decoders that use heralds, which say where an error is likely."""

import pickle
from itertools import combinations, product

import numpy as np
import pytest
import stim

from scalerqec import Decoder, decoders
from scalerqec.codes import surface_code
from scalerqec.decoder_language import Graph

from .small import surface, tried

CODE = surface_code(3)
LX, LZ = (np.asarray(rows)[0] for rows in CODE.logicals)
SPLIT = {"decompose_errors": True, "approximate_disjoint_errors": True}
PACKED = {"bit_packed_shots": True, "bit_packed_predictions": True}
WITH = decoders.with_heralds(decoders.union_find())


def erasures(p: float, q: float = 0.0, pairs: list[tuple[int, int]] | None = None) -> stim.Circuit:
    """Each data qubit of a surface code is erased with probability `p`, and has a Pauli error with
    probability `q`. All checks and both logical operators are measured before and after, without
    errors. The first detectors are the heralds, and only they have the first coordinate 1. With
    `pairs`, two qubits are erased together and have one herald.
    """
    n = CODE.n
    rows = [("X", row) for row in CODE.hx] + [("Z", row) for row in CODE.hz]
    checks = ["*".join(f"{kind}{k}" for k in np.flatnonzero(row)) for kind, row in rows]
    # with one more qubit, the logical operators commute, and both can be measured
    both = [
        "*".join(f"{a}{k}" for k in [*np.flatnonzero(row), n]) for a, row in (("X", LX), ("Z", LZ))
    ]
    lines = [measure := "MPP " + " ".join(checks + both)]
    heralds = n if pairs is None else len(pairs)
    if pairs is None:
        lines.append(f"HERALDED_ERASE({p}) " + " ".join(map(str, range(n))))
    for k, pair in enumerate(pairs or ()):
        for i, paulis in enumerate(product("IXYZ", repeat=2)):
            some = [f"{pauli}{at}" for pauli, at in zip(paulis, pair, strict=True) if pauli != "I"]
            name = "ELSE_CORRELATED_ERROR" if i else "CORRELATED_ERROR"
            lines.append(f"{name}({p / 16 / (1 - i * p / 16)}) X{n + 1 + k} " + " ".join(some))
    if pairs:
        lines.append("M " + " ".join(str(n + 1 + k) for k in range(heralds)))
    lines += [f"DETECTOR(1, {k}) rec[{k - heralds}]" for k in range(heralds)]
    lines += [f"DEPOLARIZE1({q}) " + " ".join(map(str, range(n)))] * bool(q) + [measure]
    for k in range(m := len(checks) + 2):
        kind = f"DETECTOR(0, {k})" if k < m - 2 else f"OBSERVABLE_INCLUDE({k - m + 2})"
        lines.append(f"{kind} rec[{k - m}] rec[{k - 2 * m - heralds}]")
    return stim.Circuit("\n".join(lines))


def every_error(erased: list[tuple[int, tuple[int, ...]]], heralds: int) -> tuple:
    """The packed detectors and observables for all errors on erased qubits: each time the heralds
    that fire, as bits, and the qubits.
    """
    fired, flipped = [], []
    for told, qubits in erased:
        for paulis in product("IXYZ", repeat=len(qubits)):
            x, z = np.zeros((2, CODE.n), int)
            for qubit, pauli in zip(qubits, paulis, strict=True):
                x[qubit], z[qubit] = pauli in "XY", pauli in "ZY"
            fired.append([*(told >> k & 1 for k in range(heralds)), *CODE.hx @ z, *CODE.hz @ x])
            flipped.append([LX @ z, LZ @ x])
    return tuple(np.packbits(np.array(a) % 2, axis=1, bitorder="little") for a in (fired, flipped))


def test_every_error_on_two_erased_qubits():
    """If the places are known, d - 1 errors can be corrected, and not only (d - 1)/2."""
    det, obs = every_error([(1 << a | 1 << b, (a, b)) for a, b in combinations(range(9), 2)], 9)
    model = erasures(0.1).detector_error_model(**SPLIT)
    program = WITH(model)
    assert program.heralds.tolist() == list(range(9)) and len(det) == 36 * 16
    assert np.array_equal(program.decode_batch(det, **PACKED), obs)
    assert np.array_equal(pickle.loads(pickle.dumps(program)).decode_batch(det, **PACKED), obs)
    assert (decoders.union_find()(model).decode_batch(det, **PACKED) != obs).mean() > 0.1
    # the slow processor in Python does the same with the weights of each shot
    assert program.replay(det[:40], bit_packed_shots=True) > 0


def test_heralds_by_their_coordinates():
    """One herald for two qubits: Stim finds no edges for these errors. With `heralds`, they are left
    out before the errors are split.
    """
    pairs = [(0, 1), (3, 4), (2, 5), (6, 7), (4, 8)]
    circuit = erasures(0.05, pairs=pairs)
    det, obs = every_error([(1 << k, pair) for k, pair in enumerate(pairs)], len(pairs))
    with pytest.raises(ValueError, match=r"no detector is a herald.*heralds="):
        Decoder(circuit, WITH)
    tagged = stim.Circuit(str(circuit).replace("DETECTOR(1,", "DETECTOR[herald](1,"))
    assert np.array_equal(Decoder(tagged, WITH)(det), obs)
    for heralds in (lambda at: at[0] == 1, range(5)):
        ours = Decoder(circuit, decoders.with_heralds(decoders.union_find(), heralds))
        assert np.array_equal(ours(det), obs)


def test_the_weights_of_a_shot():
    """Without a herald, the weights are those of the circuit without erasures. With one, its edges
    have the least weight, and all others are as before.
    """
    program = WITH(erasures(0.02, 0.03).detector_error_model(**SPLIT))
    plain = Graph.of(erasures(0, 0.03).detector_error_model(**SPLIT))
    edges = [edge[:2] for edge in program.graph.edges]
    heralds = [((h,), 0) for h in range(9)]
    usual = dict(zip(edges, program.weights([]).tolist(), strict=True))
    assert all(usual.pop(h) > 1000 for h in heralds)  # it does not happen
    assert usual == {(ends, flips): weight for ends, flips, weight in plain.edges}
    for h in heralds:
        now = dict(zip(edges, program.weights(h[0]).tolist(), strict=True))
        changed = {edge: w for edge, w in now.items() if w != usual.get(edge)}
        assert now[h] == 1 and set(changed.values()) - {
            w for w in changed.values() if w > 1000
        } == {1}
        assert sum(w == 1 for w in changed.values()) == 3  # the herald, an X and a Z error


def failures(circuit: stim.Circuit, decoder, shots: int = 20_000) -> int:
    det, obs = circuit.compile_detector_sampler(seed=3).sample(
        shots, separate_observables=True, bit_packed=True
    )
    return int((Decoder(circuit, decoder)(det) != obs).any(axis=1).sum())


def test_fewer_failures():
    """Hardly more than with BP+OSD, which knows whole errors and not only edges."""
    circuit = erasures(0.15, 0.005)
    ours = failures(circuit, WITH)
    assert ours < 0.5 * failures(circuit, decoders.union_find())
    assert ours < 1.15 * failures(circuit, "bposd")


def test_the_distance_is_that_of_a_shot():
    """Because it is a sum of weights."""
    review = Decoder(erasures(0.02, 0.03), WITH).review
    assert "every shot has weights of its own here, and so a g.distance of its own" in review


@pytest.mark.parametrize("heralds", [None, [], lambda at: False])
def test_no_heralds(heralds):
    model = surface(3, 2, 0.01).detector_error_model(**SPLIT)
    with pytest.raises(ValueError, match="no detector is a herald"):
        decoders.with_heralds(decoders.union_find(), heralds)(model)


def test_what_it_does_not_take():
    with pytest.raises(TypeError, match="takes a decoder in the language"):
        decoders.with_heralds("pymatching")
    model = stim.DetectorErrorModel("error(0.1) D0 D1 D2 D3 L0\nerror(0.1) D1")
    with pytest.raises(ValueError, match=r"\(1, 2, 3\) cannot be split into edges"):
        decoders.with_heralds(decoders.union_find(), [0])(model)
    model = erasures(0.1).detector_error_model(**SPLIT)
    text = "decoder Nothing (g : Graph₂, s : Syndrome) ≔ { return s[0] & 0 }"
    with pytest.raises(ValueError, match="Nothing does not read g.weight, and heralds change noth"):
        decoders.with_heralds(tried(text))(model)
    whole = "decoder Whole (g : Graph, s : Syndrome) ≔ { return s[0] & g.weight[0] }"
    with pytest.raises(ValueError, match=r"\(g : Graph₂, ...\) for this"):
        decoders.with_heralds(tried(whole))(model)
    program = WITH(model)
    with pytest.raises(ValueError, match="weights of its own"):
        _ = program.proof
