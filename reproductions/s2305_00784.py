"""Flag error correction with shorter sequences of checks (Bhatnagar et al., arXiv:2305.00784).

Measured again: the pseudothresholds of the codes with 5 and 7 data qubits and two ancillas, for the
protocol of Chao and Reichardt (arXiv:1705.02329) and for a shorter one. The pseudothreshold is the p
at which the logical error rate is p.

This is a dynamic circuit. The checks are measured with a flag qubit, one after the other. At the
first result that is not the usual one, some checks are measured again without a flag, and then an
error is corrected. In the shorter protocols, the results of these checks say which one comes next.

Every gate with two qubits is followed by one of its 15 errors with probability p. A qubit is
prepared in the wrong state with probability 4 p / 15, and a result is wrong with the same
probability. Nothing else has errors.

The state is made ready again as in the program of the authors: if an ancilla has given 1, it is
flipped. So after a wrong result it is in the wrong state, too.
"""

from collections import defaultdict

import stim
from compare import Item, Study
from s2208_05601 import crossing

from scalerqec import codes
from scalerqec.feedback import dynamic

FIVE = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
STEANE = ["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"]
SIX = ["IZZXXYY", "XIXYZYZ", "ZXYYXZI"]

# What the shorter protocols measure after a flag: the same check, another one on the same qubits, and
# one that depends on a result. This is the second result for 5 qubits (usually 1, because it is
# -YXXYI that is a product of checks), and the first one for 7. The two last names are for 0 and for 1.
OTHER = {
    "XZZXI": ("YXXYI", "ZIZYY", "XIXZZ"),
    "IXZZX": ("IYXXY", "YZIZY", "ZXIXZ"),
    "XIXZZ": ("YIYXX", "YZIZY", "ZXIXZ"),
    "ZXIXZ": ("YZIZY", "YIYXX", "XIXZZ"),
    "IIIXXXX": ("IIIZZZZ", "ZIZIZIZ", "XIXIXIX"),
    "IXXIIXX": ("IZZIIZZ", "ZIZIZIZ", "XIXIXIX"),
    "XIXIXIX": ("ZIZIZIZ", "IZZIIZZ", "IXXIIXX"),
    "IIIZZZZ": ("IIIXXXX", "XIXIXIX", "ZIZIZIZ"),
    "IZZIIZZ": ("IXXIIXX", "XIXIXIX", "ZIZIZIZ"),
    "ZIZIZIZ": ("XIXIXIX", "IXXIIXX", "IZZIIZZ"),
}


def spread(check):
    """What a wrong gate between those of the flag leaves on the data: any error on its own qubit,
    and the rest of the check on the later ones.
    """
    inner = [q for q, x in enumerate(check) if x != "I"][1:-1]
    return ["I" * q + x + check[q + 1 :] for q in inner for x in "IXYZ"]


def single(check, kinds="XYZ"):
    """No error, or one on a qubit of the check."""
    n = len(check)
    errors = ["I" * q + x + "I" * (n - q - 1) for q in range(n) if check[q] != "I" for x in kinds]
    return ["I" * n, *errors]


def apart(xs, zs):
    """The X part of one error together with the Z part of another one."""
    xs = {e.translate({ord("Y"): "X", ord("Z"): "I"}) for e in xs}
    zs = {e.translate({ord("Y"): "Z", ord("X"): "I"}) for e in zs}
    both = {"II": "I", "XI": "X", "IZ": "Z", "XZ": "Y"}
    return ["".join(both[a + b] for a, b in zip(x, z)) for x in xs for z in zs]


# A protocol says what comes after an unusual result of a check: a function that measures the other
# checks one by one, and the errors that are corrected.


def all_checks(check, fired):
    """The protocol of Chao and Reichardt."""
    if len(check) == 5:
        errors = spread(check) if fired else single("XXXXX")
        return lambda measure: [measure(x) for x in FIVE], errors
    xs, zs = (spread(check) if fired and x in check else single("XXXXXXX") for x in "XZ")
    return lambda measure: [measure(x) for x in STEANE], apart(xs, zs)


def shorter(check, fired):
    n, (other, *last) = len(check), OTHER[check]
    if fired:

        def three(measure):
            results = [measure(check), measure(other)]
            return [*results, measure(last[1] if results[n == 5] else last[0])]

        return three, spread(check)
    if n == 5:
        return all_checks(check, fired)
    kind, conjugate = "XZ" if "X" in check else "ZX"
    four = [*(x for x in STEANE if kind in x), other]
    errors = single("XXXXXXX", conjugate) + single(check, "Y")
    return lambda measure: [measure(x) for x in four], errors


PROTOCOLS = {
    ("[[5,1,3]]", "unmodified"): (FIVE, all_checks),
    ("[[5,1,3]]", "f = 1 reduction"): (FIVE, shorter),
    ("Steane", "unmodified"): (STEANE, all_checks),
    ("Steane", "f = 1 and s = 1 reductions"): (STEANE, shorter),
    ("Steane", "first subround reduction"): (SIX, all_checks),
}


class Code:
    """A logical qubit that is entangled with a perfect one."""

    def __init__(self, checks):
        self.n = len(checks[0])
        pairs = [stim.PauliString(x + "I") for x in checks]
        pairs += [stim.PauliString(x * (self.n + 1)) for x in "XZ"]
        self.start = stim.Tableau.from_stabilizers(pairs).to_circuit()

    def result(self, check, error=""):
        """What the measurement of the check gives after the error."""
        state = stim.TableauSimulator()
        state.do(self.start)
        state.do(stim.PauliString(error))
        return state.peek_observable_expectation(stim.PauliString(check)) < 0

    def table(self, follow, errors):
        """The X and Z errors for the results. If none of the errors gives them, nothing is
        corrected.
        """
        table = defaultdict(lambda: [0] * 2 * self.n)
        for error in errors:
            results = tuple(map(int, follow(lambda check: self.result(check, error))))
            table.setdefault(results, [int(x in y) for y in ("XY", "ZY") for x in error])
        return table


def circuit(check, flagged, p):
    """Measures a check. The first ancilla gets the result, and the second one is the flag."""
    a, f = len(check) + 1, len(check) + 2
    gates = [(f"{x}CX", q) for q, x in enumerate(check) if x != "I"]
    if flagged:
        gates = [gates[0], ("ZCX", f), *gates[1:-1], ("ZCX", f), gates[-1]]
    lines = [f"{gate} {q} {a}\nDEPOLARIZE2({p}) {q} {a}" for gate, q in gates]
    return "\n".join([*lines, f"M({4 * p / 15}) {a}", f"MX({4 * p / 15}) {f}" * flagged])


def error_correction(code, protocol, p, reset=False):
    """One error correction, and then the same without noise. A shot fails if there is a logical X, Y
    or Z error. With `reset`, no ancilla is in the wrong state because of a wrong result.
    """
    first, protocol = PROTOCOLS[code, protocol]
    pair = Code(FIVE if code == "[[5,1,3]]" else STEANE)
    n, usual, after = pair.n, {x: pair.result(x) for x in first}, {}
    a, f = n + 1, n + 2
    for key in ((x, fired) for x in first for fired in (False, True)):
        follow, errors = protocol(*key)
        after[key] = follow, pair.table(follow, errors)

    @dynamic
    def program(c):
        def again(qubit, result, p):
            """Makes an ancilla ready for the next check."""
            flip, basis = ("X", "Z") if qubit == a else ("Z", "X")
            if reset:
                c(f"R{basis} {qubit}")
            else:
                (c.x if flip == "X" else c.z)(qubit, when=result)
            c(f"{flip}_ERROR({4 * p / 15}) {qubit}")

        def measure(check, p):
            result = c(circuit(check, False, p))
            again(a, result, p)
            return result

        def correct(p):
            for check in first:
                result, fired = c(circuit(check, True, p))
                again(a, result, p)
                again(f, fired, p)
                if fired or result ^ usual[check]:
                    follow, table = after[check, bool(fired)]
                    flips = c.compute(table, *follow(lambda x: measure(x, p)))
                    c.x(range(n), when=flips[:n])
                    c.z(range(n), when=flips[n:])
                    return

        c(pair.start)
        c(f"RZ {a}\nRX {f}\nX_ERROR({4 * p / 15}) {a}\nZ_ERROR({4 * p / 15}) {f}")
        correct(p)
        correct(0)
        for number, basis in enumerate("XZ"):
            c.observable(number, c("MPP " + "*".join(f"{basis}{q}" for q in range(n + 1))))

    return program


def pseudothreshold(code, protocol, **options):
    """The p at which the logical error rate is p."""
    return crossing(lambda p: error_correction(code, protocol, p), 1, 1, 3e-3, **options)


study = Study(
    paper="2305.00784",
    title="Low-depth flag-style syndrome extraction for small quantum error-correction codes",
    authors="D. Bhatnagar, M. Steinberg, D. Elkouss, C. G. Almudever, S. Feld",
    journal="IEEE QCE 2023, 63-69",
    drawn=(
        "The code with 7 qubits, one of the two of the paper. The checks use the same two ancillas",
        lambda: codes.color_code(3),
    ),
    others=2,
    differs="The two others are protocols with flags for the code with 7 qubits: there, our pseudothresholds are 33 % higher.\n"
    "ScaLERQEC finds 3.22e-3 for the one that is shorter after a flag and after a syndrome, where the paper has 2.43e-3, and 3.14e-3 for the one with three checks "
    "of weight 6, where it has 2.36e-3. In the figure of the paper, the logical error rate of the last one falls about like p "
    "at low noise. Ours falls like p^2.",
    notes="With perfect resets, the three pseudothresholds are 4 to 7 % larger.",
    items=[
        Item(
            "Pseudothresholds",
            measure=pseudothreshold,
            quick={"code": "[[5,1,3]]", "protocol": "unmodified"},
        )
    ],
)
