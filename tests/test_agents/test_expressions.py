"""Texts for codes, programs and noise models: what they mean, and that nothing else is ever run."""

import numpy as np
import pytest
import stim

from scalerqec import (
    CustomNoiseModel,
    EM3NoiseModel,
    NoiseModel,
    Program,
    SD6NoiseModel,
    SI1000NoiseModel,
    codes,
    gap_below,
    more_than,
)
from scalerqec.expressions import (
    NOISE,
    CompleteError,
    functions,
    is_expression,
    methods,
    read,
    read_circuit,
    read_noise,
    signature,
)

CNOT = """from scalerqec import Program, codes
p = Program()
a, b = p.block(codes.surface_code(3)), p.block(surface_code(3), name='b')
p.idle(3)
p.cx(a, b)
p.idle(3)
"""


def test_a_text_means_the_same_as_in_python():
    (x,) = codes.cyclic(31).generators
    group = codes.two_block_code(1 + x + x**3, 1 + x**5 + x**7)
    for text, wanted in {
        "surface_code(5)": codes.surface_code(5),
        "codes.surface_code(3, width=5)": codes.surface_code(3, width=5),
        "bicycle_code('[[72,12,6]]')": codes.bicycle_code("[[72,12,6]]"),
        "x, = cyclic(31).generators\ntwo_block_code(1 + x + x**3, 1 + x**5 + x**7)": group,
        "g = cyclic(31); two_block_code(g('1 + x + x^3'), g('1 + x^5 + x^7'))": group,
        "g = cyclic(31)\nx = g.element(1)\ntwo_block_code(g.one + x + x**3, 1 + x**5 + x**7)": group,
        "CheckMatrices([[1, 1, 1, 1]], [[1, 1, 1, 1]])": codes.CheckMatrices(
            np.ones((1, 4), int), np.ones((1, 4), int)
        ),
    }.items():
        found = read(text)
        assert (found.hx == wanted.hx).all() and (found.hz == wanted.hz).all(), text
        assert is_expression(text)
    assert read("surface_code(d)", d=7).n == 49
    assert read(
        "toric_code(3).code_capacity(f'X_ERROR({p})', basis='Z')", p=0.1
    ) == codes.toric_code(3).code_capacity("X_ERROR(0.1)", basis="Z")
    assert (
        read("-2 + 3 * 4 - +1") == 9
        and read("7 // 2 / 2") == 1.5
        and read("{'a': [1, None], 2: (True,)}") == {"a": [1, None], 2: (True,)}
    )
    assert read("a = [1, 2, 3]\na[2]") == 3


def test_a_schedule_can_be_a_list():
    code = codes.surface_code(3)
    swap = np.array([0, 1, 3, 2, 4])
    other = tuple(swap[s] for s in code.schedule)
    lists = [s.tolist() for s in other]
    assert read(f"surface_code(3).memory(2, schedule={lists})") == code.memory(2, schedule=other)
    whole = f"CheckMatrices({code.hx.tolist()}, {code.hz.tolist()}, {lists}).memory(2)"
    assert read(whole).without_noise().num_detectors == code.memory(2).num_detectors
    with pytest.raises(ValueError, match="a schedule is a pair of matrices"):
        read("surface_code(3).memory(3, schedule=[[[1, 2], [1]], [[1]]])")
    with pytest.raises(ValueError, match="rows of the same length"):
        read("CheckMatrices([[1, 1], [1]], [[1, 1]])")


def test_a_program_is_the_value_if_the_last_line_has_none():
    source = read(CNOT)
    assert isinstance(source, Program) and [b.name for b in source.blocks] == ["q0", "b"]
    circuit, rounds, what = read_circuit(CNOT)
    assert circuit == source.circuit() and rounds is None and isinstance(what, Program)
    # the last value is a block
    assert isinstance(read("p = Program()\na = p.block(surface_code(3))"), Program)
    logical = (
        "p = Program()\na, b = p.block(surface_code(3)), "
        "p.block(surface_code(3))\np.idle(1)\np.surgery('ZZ', a[0], b[0], rounds=3)\np.idle(1)"
    )
    assert read(logical).circuit().num_observables > 0


def test_a_program_may_cultivate_and_distill():
    state = read("from scalerqec import Program, cultivate\np = Program()\ncultivate(p, (3,), 'S')")
    assert (
        isinstance(state, Program)
        and state.selected(state.circuit()) == (*range(17),)
        and state.cost().qubits == 15
    )
    text = (
        "p = Program()\na = cultivate(p, (3,), 'S', "
        "postselect=False)\np.postselect('detectors')\np.grow(a, "
        "color_code(5))\np.idle(1)\np.postselect(gap_below(20), more_than(3, 'round:1'))"
    )
    assert [x.name for x in read(text).postselected[-2:]] == [
        gap_below(20).name,
        more_than(3, "round:1").name,
    ]
    factory = read("p = Program()\ndistill(p, '7-to-1', surface_code(3), rounds=1)")
    assert (
        isinstance(factory, Program)
        and [b.name for b in factory.blocks] == ["out"]
        and factory.circuit().num_detectors > 0
    )


def test_a_code_becomes_a_memory_and_the_rounds_are_known():
    code = codes.surface_code(3)
    assert read_circuit("surface_code(3)", 4)[:2] == (code.memory(4), 4)
    assert read_circuit("surface_code(3)", 4, "X")[0] == code.memory(4, "X")
    assert read_circuit("surface_code(3).memory(rounds=2)")[:2] == (code.memory(2), 2)
    assert read_circuit("with_cz(surface_code(3).memory(5))")[:2] == (
        codes.with_cz(code.memory(5)),
        5,
    )
    assert read_circuit("planar_honeycomb_code(4, 6).memory(steps=12)")[1] is None
    for text, more, wrong in [
        ("surface_code(3)", {}, "needs a number of rounds"),
        ("planar_honeycomb_code(4, 6)", {"rounds": 3}, "sequence of layers"),
        ("cyclic(3)", {"rounds": 3}, "is no code"),
        ("surface_code(3).memory(3)", {"rounds": 3}, "is a complete circuit already"),
    ]:
        with pytest.raises(ValueError, match=wrong):
            read_circuit(text, **more)
    with pytest.raises(CompleteError):
        read_circuit(CNOT, basis="X")


FORBIDDEN = [
    "__import__('os').system('echo hi')",
    "open('x')",
    "eval('1')",
    "exec('1')",
    "print(1)",
    "os.system('x')",
    "import os",
    "from os import path",
    "from scalerqec import codes as c",
    "surface_code.__globals__",
    "surface_code(3).__class__",
    "surface_code(3).hx",
    "surface_code(3).memory",
    "surface_code(3)._replace(hx=1)",
    "surface_code(3).memory.__func__(1)",
    "codes.np.fromfile('x')",
    "codes.__loader__()",
    "().__class__.__bases__[0]",
    "'{0.__class__}'.format(1)",
    "f'{surface_code(3).__class__}'",
    "f'{open}'",
    "(lambda: 1)()",
    "[x for x in (1, 2)]",
    "x if 1 else 2",
    "1 < 2",
    "not 1",
    "b'abc'",
    "1j",
    "...",
    "[*(1, 2)]",
    "{**{}}",
    "surface_code(*[3])",
    "surface_code(**{'d': 3})",
    "def f(): pass",
    "class A: pass",
    "while True: pass",
    "for i in (1,): pass",
    "del x",
    "x += 1",
    "a = b = 3",
    "with open('x') as f: pass",
    "surface_code = 3",
    "_x = 3",
    "a.b = 3",
    "a[0] = 3",
    "p = Program()\np._lines",
    "p = Program()\np._tick()",
    "p = Program()\np.blocks",
    "p = Program()\np.__init__()",
    "Program().circuit().to_file('x')",
    "surface_code(3).memory(1).to_file('x')",
    "cyclic(3).table",
    "Program",
    "surface_code",
    "nothing",
    "x, y = 1",
    "x, y = (1, 2, 3)",
    "'a' * 1000000000",
    "[0] * 1000000000",
    "9**9**9",
    "10**10000",
    "2.0**5000",
    "1 / 0",
    "9**65",
    "20000**2",
    "surface_code(501)",
    "surface_code(-501)",
    "surface_code(d=501)",
    "cyclic(1001)",
    "symmetric(9)",
    "regular_checks(1000, 3, 4)",
    "(1, 2)[5]",
    "(1, 2)['a']",
    "3[0]",
    "surface_code(3)[0]",
    "surface_code('5')",
    "surface_code(5, foo=1)",
    "surface_code(5",
    "",
    "x = ",
    "\0",
    "p = Program()\np.block(surface_code(3))[5]",
    # small texts that would need much time or memory
    "a = 'xxxxxxxxxx'\n" + "a = f'{a}{a}'\n" * 40,
    "a = [1, 1]\n" + "a = [a, a]\n" * 60,
    "x = 9999 * 9999\n" + "x = x * x\n" * 13,
    "x = -1.5e300",
    "direct_product(cyclic(100, 'x'), cyclic(100, 'y'))",
    "permutation_group({'a': [1, 2, 3, 4, 5, 6, 7, 0], 'b': [1, 0, 2, 3, 4, 5, 6, 7]})",
    "p = Program()\na = p.block(surface_code(3))\np.idle(10**9)",
    "surface_code(3).memory(10**9)",
    "surface_code(3).memory(rounds=10**9)",
    "-" * 5000 + "1",
    "-" * 50_000 + "1",
    "(" * 50_000 + "1",
    # what Python would do with a value in braces
    "f'{0.123:.1f}'",
    "f'{1!r}'",
    "f'{[1, 2]}'",
]


@pytest.mark.parametrize("text", FORBIDDEN, ids=lambda text: text[:40])
def test_everything_else_is_refused_with_a_sentence(text, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert is_expression(text) in (True, False)  # nor does this raise anything
    with pytest.raises(ValueError) as refused:
        read(text)
    said = str(refused.value)
    assert 10 < len(said) < 1000 and "Traceback" not in said and "\n" not in said.strip()
    assert not [*tmp_path.iterdir()] and capsys.readouterr().out == ""


def test_the_python_functions_eval_and_exec_are_never_called(monkeypatch):
    import builtins

    def forbidden(*_, **__):
        raise AssertionError("a text was run as Python")

    read(CNOT).circuit()  # imports what it needs, for which Python itself calls exec
    monkeypatch.setattr(builtins, "eval", forbidden)
    monkeypatch.setattr(builtins, "exec", forbidden)
    monkeypatch.setattr(builtins, "__import__", builtins.__import__)
    assert read(CNOT).circuit().num_observables == 4 and read_noise(
        "NoiseModel(p, p_idle=p/10)", 0.01
    )


def test_what_is_an_expression_and_what_is_not():
    for text in "surface_code(5)", CNOT, "surface_code(5", "codes.surface_code(3)", "open('x')":
        assert is_expression(text), text
    for text in (
        "my.stim",
        "H 0\nCX 0 1",
        "TICK",
        "error(0.1) D0 L0",
        "X_ERROR(0.1) 0\nM 0",
        "folder/a b.stim",
        "",
        "R 0 1 2",
    ):
        assert not is_expression(text), text


def test_noise_models_have_names_or_rates():
    ideal = codes.surface_code(3).memory(1, common_readout=True)
    for text, wanted in {
        "SD6": SD6NoiseModel(0.01),
        " si1000 ": SI1000NoiseModel(0.01),
        "SD6NoiseModel": SD6NoiseModel(0.01),
        "SI1000(p, p_meas=p)": SI1000NoiseModel(0.01, p_meas=0.01),
        "NoiseModel(p, p_idle=p/10)": NoiseModel(0.01, p_idle=0.001),
        "CustomNoiseModel(after={'two-qubit gate': f'DEPOLARIZE2[a]({p})', 'reset': '', 'one-qubit gate': ''}, before={'measurement': f'FLIP({5*p})'})": CustomNoiseModel(
            after={"two-qubit gate": "DEPOLARIZE2[a](0.01)", "reset": "", "one-qubit gate": ""},
            before={"measurement": "FLIP(0.05)"},
        ),
    }.items():
        assert read_noise(text, 0.01).apply(ideal) == wanted.apply(ideal), text
    for text, wrong in {
        "SD7": "the names are SD6, SI1000, EM3, SID",
        "p * 2": "the names are",
        "NoiseModel(p, q=1)": "cannot be used like this",
        "surface_code(3)": "unknown function",
        "NoiseModel(p).apply(1)": "cannot call",
        "f'{p}' (": "cannot read",
        "(p, 2)": "is no noise model",
    }.items():
        with pytest.raises(ValueError, match=wrong):
            read_noise(text, 0.01)
    pairs = stim.Circuit("MPP X0*X1\nTICK\nMPP Z0*Z1")
    assert read_noise("EM3", 0.01).apply(pairs) == EM3NoiseModel(0.01).apply(pairs)
    assert {*NOISE} == {"SD6", "SI1000", "EM3", "SID"}


def test_all_that_may_be_called_is_public():
    assert (
        "surface_code" in functions()
        and "Program" in functions()
        and not [
            name for name in functions() if name.startswith("_") or not callable(functions()[name])
        ]
    )
    assert {"block", "idle", "cx", "surgery", "measure", "postselect"} <= {
        *methods(Program)
    } and not [name for name in methods(Program) if name.startswith("_")]
    assert (
        methods(int) == []
        and methods(stim.Circuit) == []
        and methods(codes.CheckMatrices)[0] == "memory"
    )
    assert signature(codes.surface_code) == "(d, width=None)"
