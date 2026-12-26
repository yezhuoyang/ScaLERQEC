"""A stim.Circuit has T gates as S[T], and Stim ignores the tag. No function may give the numbers of
the circuit with S gates for it.
"""

import pytest
import stim

import scalerqec
from scalerqec import SD6NoiseModel, codes, qepg, rare
from scalerqec.Clifford.stimparser import rewrite_stim_code
from scalerqec.logical import cost
from scalerqec.Monte.noise_model_parser import extract_noise_model
from scalerqec.QEC import circuit_distance, distance_bounds
from scalerqec.sampling import clifford_circuit

# With T, the error of the first qubit flips the observable in half of the cases: 0.05. With S it
# always does: 0.1.
TURNED = stim.Circuit("""
    RX 0
    R 1
    S[T] 0
    X_ERROR(0.1) 0
    S_DAG[T] 0
    X_ERROR(0.01) 1
    MX 0
    M 1
    DETECTOR rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-2]
""")
PLAIN = stim.Circuit(str(TURNED).replace("[T]", ""))
TEXTS = {
    "circuit": TURNED,
    "text with tags": str(TURNED),
    "text with T": str(TURNED).replace("S[T]", "T").replace("S_DAG[T]", "T_DAG"),
    "leakage": str(PLAIN).replace("X_ERROR(0.1)", "LEAKAGE(0.1)"),
}
FUNCTIONS = {
    "LinearNoiseModel": lambda c: scalerqec.LinearNoiseModel(c, 0.1),
    "same_experiment": lambda c: scalerqec.same_experiment(c, PLAIN),
    "same_experiment, second": lambda c: scalerqec.same_experiment(PLAIN, c),
    "protects": lambda c: scalerqec.protects(c, codes.surface_code(3)),
    "circuit_distance": circuit_distance,
    "distance_bounds": distance_bounds,
    "FaultModel": scalerqec.FaultModel,
    "CompiledDetectorSampler": scalerqec.CompiledDetectorSampler,
    "Decoder": scalerqec.Decoder,
    "Experiment": rare.Experiment,
    "MonteLERcalc": lambda c: scalerqec.MonteLERcalc(1000).calculate_LER_from_stim_circuit(c),
    "SymbolicLERcalc": lambda c: scalerqec.SymbolicLERcalc().calculate_LER_from_stim_circuit(c),
    "CliffordCircuit": lambda c: scalerqec.CliffordCircuit(2).compile_from_noisy_stim_circuit_str(
        str(c)
    ),
    "CliffordCircuit.stimcircuit": lambda c: setattr(
        scalerqec.CliffordCircuit(2), "stimcircuit", str(c)
    ),
    "rewrite_stim_code": rewrite_stim_code,
    "extract_noise_model": lambda c: extract_noise_model(str(c)),
}


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("form", TEXTS)
def test_functions_for_clifford_circuits_refuse_others(name, form):
    with pytest.raises(ValueError, match="needs a Clifford circuit, and this one has T gates"):
        FUNCTIONS[name](TEXTS[form])


def test_the_older_core_refuses_the_tag():
    for text in ("S[T] 0", "s_dag[t] 0", "SQRT_Z[T ideal] 0", "REPEAT 2 {\nSQRT_Z_DAG[T] 0\n}"):
        with pytest.raises(ValueError, match="is a T gate, which is no Clifford gate"):
            qepg.compile_QEPG(f"R 0\n{text}\nM 0")
    qepg.compile_QEPG("R 0\nS[Tag] 0\nS[a T] 0\nH[T] 0\nM 0")


def test_what_is_read_correctly():
    assert scalerqec.logical_error_rate(TURNED, seconds=2).high < 0.08
    assert scalerqec.logical_error_rate(PLAIN, seconds=2).low > 0.08
    assert cost(TURNED) == cost(TEXTS["text with T"]) == cost(PLAIN)
    noisy = SD6NoiseModel(0.001).apply(TURNED.without_noise())
    assert "S[T] 0" in str(noisy) and "S_DAG[T] 0" in str(noisy)
    # another tag means nothing, and a Clifford circuit comes back as it is
    tagged = stim.Circuit("S[Tag] 0\nM 0")
    assert clifford_circuit(tagged, "a test") is tagged
    assert clifford_circuit(str(PLAIN), "a test") == PLAIN
    with pytest.raises(ValueError, match="line 2: unknown instruction FOO"):
        clifford_circuit("R 0\nFOO 0", "a test")


def test_gates_and_schemes_of_your_own():
    """What is proved about them would be proved about S gates."""
    p = scalerqec.Program()
    a = p.block(codes.color_code(3), "0")
    p.apply("S 0 1 2 3 4 5 6", a)
    for gates in "S[T] 0 1 2 3 4 5 6", "T 0 1 2 3 4 5 6":
        with pytest.raises(ValueError, match=r"Program\.apply needs a Clifford circuit"):
            p.apply(gates, a)

    def scheme(w):
        return (
            f"RX {w}\nS[T] {w}\nS_DAG[T] {w}\nCX "
            + " ".join(f"{w} {q}" for q in range(w))
            + f"\nMX {w}"
        )

    with pytest.raises(ValueError, match="a scheme needs a Clifford circuit"):
        codes.surface_code(3).memory(1, scheme=scheme)

    def layer(t, products):
        pairs = " ".join("*".join(f"{x}{q}" for q, x in m) for m in products)
        return f"MPP {pairs}\nS[T] 0\nS_DAG[T] 0"

    with pytest.raises(ValueError, match=r"MeasurementCode\.memory needs a Clifford circuit"):
        codes.MeasurementCode([["Z0*Z1", "Z2*Z3"], ["Z1*Z2"]]).memory(4, extraction=layer)
