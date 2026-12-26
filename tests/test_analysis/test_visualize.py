"""LaTeX drawings of a circuit with a coloured box for every fault site."""

from scalerqec.Analysis.visualize import labeled_circuit_latex, noise_summary_table
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.noiselabel import NoiseLabelMap
from scalerqec.QEC.autolabel import auto_label_from_circuit


def example():
    """Qubit 0 is a data qubit and qubit 1 an ancilla."""
    circuit = CliffordCircuit(2)
    circuit.compile_from_noisy_stim_circuit_str(
        "R 0 1\nDEPOLARIZE1(0.1) 0 1\nCX 0 1\nX_ERROR(0.1) 1\nM(0.2) 1\nS 0\nM 0"
    )
    return circuit


def test_boxes_are_in_the_colours_of_their_labels():
    circuit = example()
    label_map = auto_label_from_circuit(circuit, 1)
    lines = labeled_circuit_latex(circuit, label_map).splitlines()
    start = lines.index("% -- Circuit Operations --")
    assert lines[start + 1 : lines.index("\\end{yquant}")] == [
        "init {$\\ket0$} q[0];",
        "init {$\\ket0$} q[1];",
        "[fill=orange!70]",
        "box {$0$} q[0];",
        "[fill=red!80]",
        "box {$II$} q[1];",
        "cnot q[1] | q[0];",
        "[fill=blue!60]",
        "box {$III$} q[1];",
        "measure q[1];",
        "cnot c[0] | q[1];",
        "discard q[1];",
        "[fill=blue!60]",
        "box {$III$} c[0];",  # M(0.2) flips the result, not the qubit
        "box {$S$} q[0];",
        "measure q[0];",
        "cnot c[1] | q[0];",
        "discard q[0];",
        "",
    ]
    assert lines[-3:] == [
        "\\colorbox{orange!70}{\\small $0$} = data qubit error (1)\\quad",
        "\\colorbox{red!80}{\\small $II$} = hook error (1)\\quad",
        "\\colorbox{blue!60}{\\small $III$} = measurement error (2)\\quad",
    ]


def test_other_labels():
    label_map = NoiseLabelMap()
    label_map.add(0, "leakage_error")
    label_map.add(1, "lost_erasure")
    label_map.add(2, "hook_error")
    options = dict(category_colors={"hook_error": "black"}, show_legend=False)
    text = labeled_circuit_latex(example(), label_map, **options)
    assert text.endswith("\\end{yquant}")
    # site 3 has no label
    for color, box in [
        ("teal!60", "LE"),
        ("magenta!50", "LE1"),
        ("black", "II"),
        ("red!80", "n_{3}"),
    ]:
        assert f"[fill={color}]\nbox {{${box}$}}" in text
    text = labeled_circuit_latex(example(), label_map, show_noise_index=True, **options)
    assert [f"box {{${i}$}}" in text for i in range(4)] == [True, True, True, False]


def test_summary_table():
    circuit = example()
    rows = [
        line.split()
        for line in noise_summary_table(auto_label_from_circuit(circuit, 1)).splitlines()
    ]
    assert rows[2:5] == [
        ["measurement_error", "2", "50.0%"],
        ["data_qubit_error", "1", "25.0%"],
        ["hook_error", "1", "25.0%"],
    ]
    assert rows[-1] == ["TOTAL", "4", "100.0%"]
    assert noise_summary_table(NoiseLabelMap()).splitlines()[-1].split() == ["TOTAL", "0", "100.0%"]
