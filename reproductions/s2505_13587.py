"""Fast correlated decoding of transversal logical algorithms (Cain et al. 2025): 14 layers of
random gates on ten logical qubits.

Ten patches of the surface code that is not rotated. Odd layers are CNOTs of five random pairs, even
layers H or S on every patch, and each layer is followed by one round of checks. Every one of ten
observables is decoded by itself, by matching with the checks that are near it. The random gates and
the observables are those of the authors' files. They are the same for all distances.
"""

import numpy as np
import stim
from compare import Item, Ours, Study
from s2505_13599 import ObservableMatching
from s2604_21472 import on_grid

from scalerqec import CustomNoiseModel, Program, logical_error_rate

ORDER = [(1, 0), (0, -1), (0, 1), (-1, 0)]  # in which every check has gates with its neighbours
PLUS = 1, 2, 4, 5, 9  # these patches begin in the state +, the others in 0
LAYERS = """03 89 17 42 65, HSSSSHHHHS, 98 02 64 73 51, SSSHHHSHSH, 37 25 90 61 84, SSHSSHSHHH, 60 15 74 32 89, HSSHHHSSSH,
    45 32 61 79 08, HSSHHHSSHS, 40 92 57 86 13, SHHSSHHHSS, 73 25 14 86 90, SHSHHSHSHS"""
OBSERVABLES = [
    "X__Y__ZXX_",
    "X_ZXYZZYXZ",
    "ZXZ_X__YX_",
    "XZYZZYZYXZ",
    "Z_ZZZYX_YZ",
    "_Z__ZYZ_X_",
    "X_Z_ZXZZZ_",
    "ZXZ_YYZZXX",
    "X___ZY__X_",
    "_XZZY_XYYY",
]


def algorithm(d, line=0):
    """The circuit without noise.

    A detector has the coordinates (patch, kind of the check, round). The logical operators are on
    the row and the column with this number: in the files on those in the middle, here on those at
    the edge, because this is where the decoder looks for them. The failures are the same.
    """
    places = [(x, y) for x in range(2 * d - 1) for y in range(2 * d - 1)]
    data = [place for place in places if sum(place) % 2 == 0]
    code = on_grid(
        data, [("XZ"[y % 2], x, y) for x, y in places if (x + y) % 2], dict.fromkeys("XZ", ORDER)
    )
    x, y = np.array(data).T / 2
    mirror = [data.index((b, a)) for a, b in data]
    turned = f"H {' '.join(map(str, range(code.n)))}\nSWAP " + " ".join(
        f"{q} {m}" for q, m in enumerate(mirror) if q < m
    )
    program = Program(common_readout=True)
    blocks = [program.block(code, "+" if i in PLUS else "0") for i in range(10)]
    for layer in LAYERS.split(","):
        if len(gates := layer.split()) == 5:
            for a, b in gates:
                program.cx(blocks[int(a)], blocks[int(b)])
        else:
            for block, gate in zip(blocks, gates[0]):
                program.s(block, mirror) if gate == "S" else program.apply(turned, block)
        program.idle(1)
    size, circuit = code.n + len(code.hx) + len(code.hz), stim.Circuit()
    for op in program.circuit().flattened():
        if op.name == "DETECTOR":
            ancilla, time, kind = op.gate_args_copy()
            circuit.append("DETECTOR", op.targets_copy(), (ancilla // size, kind, time))
        elif op.name != "OBSERVABLE_INCLUDE":
            circuit.append(op)
    rows = np.flatnonzero(y == line), np.flatnonzero(x == line)
    lines = dict(zip("XZ", rows if not (code.hz[:, rows[0]].sum(axis=1) % 2).any() else rows[::-1]))
    for k, letters in enumerate(OBSERVABLES):
        product = []
        for block, letter in zip(blocks, letters):
            kinds = {"_": "", "Y": "XZ"}.get(letter, letter)
            for q in range(code.n):
                mine = [kind for kind in kinds if q in lines[kind]]
                if mine:
                    product.append(f"{'Y' if len(mine) == 2 else mine[0]}{block.qubits[q]}")
        circuit += stim.Circuit(f"MPP[ideal] {'*'.join(product)}\nOBSERVABLE_INCLUDE({k}) rec[-1]")
    return circuit


def noisy(d, p, line=0):
    channel = f"DEPOLARIZE1({p})"
    noise = CustomNoiseModel(
        after={
            "reset": channel,
            "one-qubit gate": "",
            "two-qubit gate": f"DEPOLARIZE2({p})",
            "SWAP": "",
        },
        before={"measurement": channel},
    )
    return noise.apply(algorithm(d, line))


def layer_rate(p, d, rel_err=0.02, seconds=60, workers=1, seed=0):
    """The failures of all ten observables, per layer as in the paper."""
    answer = logical_error_rate(
        noisy(d, p),
        decoder=ObservableMatching,
        rel_err=rel_err,
        seconds=seconds,
        workers=workers,
        seed=seed,
    )
    most = 1 - 2**-10
    return Ours(
        *(
            most * (1 - (1 - min(x / most, 1)) ** (1 / 14))
            for x in (answer.ler, answer.low, answer.high)
        ),
        answer.method,
    )


study = Study(
    paper="2505.13587",
    title="Fast correlated decoding of transversal logical algorithms",
    authors="M. Cain, D. Bluvstein, C. Zhao, S. Gu, N. Maskara, M. Kalinowski, A. A. Geim, A. Kubica, M. D. Lukin, H. Zhou",
    journal="arXiv (2025)",
    drawn=("Ten patches for d = 3", lambda: algorithm(3)),
    items=[
        Item("Ten logical qubits, 14 layers of random gates", measure=layer_rate, counted=noisy)
    ],
)
