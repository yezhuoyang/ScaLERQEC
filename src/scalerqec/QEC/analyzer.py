"""Checks of a stabilizer code: commutation, logical operators, transversal gates, distance.

Every answer is computed. A check that was not done says so and never counts as passed.
"""

from __future__ import annotations

from functools import reduce
from itertools import combinations, product
from operator import xor

import stim

from scalerqec.util import commute

from .distance import distance_bounds
from .extraction import code_tableau, independent
from .qeccircuit import StabCode


def _clash(stabilizers):
    """The first pair of checks that do not commute, or None."""
    for i, j in combinations(range(len(stabilizers)), 2):
        if not commute(stabilizers[i], stabilizers[j]):
            return i, j
    return None


def gate_problem(gate, stabilizers, logical_x, logical_z, wanted) -> str | None:
    """Why a physical circuit does not act as a logical circuit on a code; None if it does.

    The gate must map every check to a product of checks, and the logical operators as
    ``wanted`` says, with the right signs.

    Args:
        gate: A ``stim.Circuit`` of unitary Clifford gates on the qubits of the code.
        stabilizers: The checks as Pauli strings.
        logical_x: The logical X operators, one for each logical qubit.
        logical_z: The logical Z operators.
        wanted: A ``stim.Circuit`` on the logical qubits.
    """
    n, k = len(stabilizers[0]), len(logical_z)
    tableau, rank = code_tableau(stabilizers, logical_z, n)
    decode = tableau.inverse()
    physical = (stim.Circuit(f"I {n - 1}") + gate).to_tableau()
    logical = (stim.Circuit(f"I {k - 1}") + wanted).to_tableau()
    xs, zs = map(stim.PauliString, logical_x), map(stim.PauliString, logical_z)
    generators = list(zip(xs, zs))

    def lift(pauli):
        """An operator of the logical qubits as an operator of the physical qubits."""
        result = stim.PauliString(n) * pauli.sign
        for letter, (x, z) in zip(pauli, generators):
            result *= [stim.PauliString(n), x, 1j * x * z, z][letter]
        return result

    def is_one(pauli):
        """Is this operator +1 on all states of the code?"""
        if pauli.sign not in (1, -1):
            return False
        image = decode(pauli)
        return image.sign == 1 and all(
            p == 0 or (p == 3 and i < rank) for i, p in enumerate(image)
        )

    for check in map(tableau.z_output, range(rank)):
        image = physical(check)
        if not is_one(image):
            return (
                f"it maps the check {_text(check)} to {_text(image)}, "
                "which is not a product of checks"
            )
    for j in range(k):
        for letter in "XZ":
            before = stim.PauliString(k)
            before[j] = letter
            if not is_one(physical(lift(before)) * lift(logical(before))):
                return (
                    f"it does not map logical {letter}{j} to {_text(logical(before))}"
                )
    return None


def _text(pauli) -> str:
    return str(pauli).replace("_", "I").removeprefix("+")


class StabilizerAnalyzer:
    """Commutation of the checks of a code."""

    def __init__(self, code: StabCode):
        self.code = code

    def verify_commutation(self) -> bool:
        """Whether all checks commute with each other."""
        return _clash(self.code.stabilizers) is None


class DistanceAnalyzer:
    """The distance of a code and of a circuit, compared with the declared ``code.d``.

    The distance of the code is the smallest weight of a logical operator: a Pauli operator
    that commutes with all checks and is not a product of checks.

    Args:
        code: The code.
        method: Only ``"bruteforce"``.
    """

    supported_methods = {"bruteforce"}

    def __init__(self, code: StabCode, method: str = "bruteforce"):
        if method not in self.supported_methods:
            raise ValueError(
                f"Unsupported method '{method}'. Supported methods are: {self.supported_methods}"
            )
        self.code = code
        self.method = method

    def compute_distance_bruteforce(self, max_weight: int | None = None) -> int:
        """Try all Pauli operators of weight 1, 2, 3, ...

        Weight w has C(n, w) 3^w operators, so this is for small codes, up to n = 15.

        Args:
            max_weight: Where to stop. Default: ``n``.

        Returns:
            The distance, or ``n + 1`` if there is no logical operator up to *max_weight*.
        """
        n = self.code.n
        checks = [stim.PauliString(s) for s in independent(self.code.stabilizers)]
        if not checks:
            return 1
        tableau = stim.Tableau.from_stabilizers(checks, allow_underconstrained=True)
        logicals = [
            f(j)
            for j in range(len(checks), n)
            for f in (tableau.x_output, tableau.z_output)
        ]
        # What anticommutes with a single X, Y or Z: a bit for every check, and above them a
        # bit for every logical operator. The bits of a product are the XOR.
        bits = [
            [
                sum(
                    1 << i
                    for i, s in enumerate(checks + logicals)
                    if s[q] not in (0, p)
                )
                for p in (1, 2, 3)
            ]
            for q in range(n)
        ]
        syndrome = (1 << len(checks)) - 1
        for weight in range(1, (n if max_weight is None else max_weight) + 1):
            for qubits in combinations(range(n), weight):
                for parts in product(*(bits[q] for q in qubits)):
                    seen = reduce(xor, parts)
                    if seen and not seen & syndrome:
                        return weight
        return n + 1

    def verify_code_distance(self) -> bool:
        """Whether the distance of the code is the declared one."""
        return self.compute_distance_bruteforce() == self.code.d

    def verify_circuit_level_code_distance(self, circuit: stim.Circuit) -> bool:
        """Whether a logical error of a noisy circuit takes at least ``code.d`` faults.

        Raises:
            RuntimeError: If the bounds of ``distance_bounds(circuit)`` leave it open.
        """
        lower, upper = distance_bounds(circuit)
        if lower >= self.code.d:
            return True
        if upper is not None and upper < self.code.d:
            return False
        raise RuntimeError(
            f"Not decided: the circuit distance is at least {lower} and "
            f"{'has no known upper bound' if upper is None else f'at most {upper}'}, "
            f"the declared distance is {self.code.d}."
        )


class IRAnalyzer:
    """Checks to run on a code before its circuit is used.

    The single checks return ``(ok, message)``. ``ok`` is None if the check was not done.
    """

    def __init__(self, code: StabCode) -> None:
        self.code = code

    def verify_commutation(self) -> tuple[bool, str]:
        """All checks commute with each other."""
        stabs, clash = self.code.stabilizers, _clash(self.code.stabilizers)
        if clash is None:
            return True, ""
        i, j = clash
        return (
            False,
            f"Stabilizers {i} ({stabs[i]}) and {j} ({stabs[j]}) do not commute.",
        )

    def verify_logical_operators(self) -> tuple[bool, str]:
        """There are k valid logical Z operators, and the logical X operators fit to them."""
        problem = LogicalOperatorAnalyzer(self.code).find_problem()
        return problem is None, problem or ""

    def verify_sufficient_rounds(self) -> tuple[bool, str]:
        """There are at least d rounds.

        With fewer rounds, wrong outcomes of the same check in all rounds cost less than d
        faults. They are no logical error of a memory experiment, but they are one as soon
        as the outcomes are used, for example in lattice surgery.
        """
        rounds, d = self.code.rounds, self.code.d
        if rounds < d:
            return False, f"Rounds ({rounds}) < distance ({d})."
        return True, ""

    def verify_code_distance(self, max_n: int = 15) -> tuple[bool | None, str]:
        """The declared distance is right. Not done for more than *max_n* qubits."""
        if self.code.n > max_n:
            return None, f"not checked, n = {self.code.n} > {max_n}"
        if _clash(self.code.stabilizers):
            return None, "not checked, the stabilizers do not commute"
        computed = DistanceAnalyzer(self.code).compute_distance_bruteforce()
        if computed != self.code.d:
            return (
                False,
                f"Computed distance {computed} != declared distance {self.code.d}.",
            )
        return True, ""

    def validate(self, check_distance: bool = True) -> tuple[bool, list[str]]:
        """Run all checks.

        Args:
            check_distance: Whether to compute the distance, see :meth:`verify_code_distance`.

        Returns:
            Whether no check failed, and one line per check: ``[PASS]``, ``[FAIL]``,
            ``[WARN]`` (too few rounds) or ``[SKIP]`` (not checked).
        """
        checks = [
            ("FAIL", "Commutation", self.verify_commutation),
            ("FAIL", "Logical operators", self.verify_logical_operators),
            ("WARN", "Rounds", self.verify_sufficient_rounds),
        ]
        if check_distance:
            checks.append(("FAIL", "Distance", self.verify_code_distance))
        all_pass, lines = True, []
        for on_failure, name, check in checks:
            ok, message = check()
            status = "SKIP" if ok is None else "PASS" if ok else on_failure
            all_pass &= status != "FAIL"
            lines.append(f"[{status}] {name}{': ' * bool(message)}{message}")
        return all_pass, lines


class LogicalOperatorAnalyzer:
    """Logical operators and transversal logical gates of a code.

    Pauli operators are strings without a sign, as in the code. Gates are checked with
    their signs and returned as circuits on the data qubits.
    """

    def __init__(self, code: StabCode):
        self.code = code

    def is_logical_operator(self, opstring: str) -> bool:
        """Whether an operator commutes with all checks and is not a product of them."""
        if len(opstring) != self.code.n:
            raise ValueError(
                f"Operator length {len(opstring)} does not match code length {self.code.n}."
            )
        stabs = self.code.stabilizers
        return all(commute(opstring, s) for s in stabs) and len(
            independent([*stabs, opstring])
        ) > len(independent(stabs))

    def find_problem(self) -> str | None:
        """What is wrong with the declared logical operators, or None."""
        xs, zs = self.code._logicalX, self.code._logicalZ
        missing = [j for j in range(self.code.k) if j not in zs]
        if missing:
            return f"Logical Z is not defined for logical qubit {', '.join(map(str, missing))}."
        for kind, table in ("Z", zs), ("X", xs):
            for j, op in table.items():
                name = f"Logical {kind}[{j}] = {op}"
                for s in self.code.stabilizers:
                    if not commute(op, s):
                        return f"{name} does not commute with stabilizer {s}."
                if not self.is_logical_operator(op):
                    return f"{name} is a product of stabilizers."
            for i, j in combinations(sorted(table), 2):
                if not commute(table[i], table[j]):
                    return (
                        f"Logical {kind}[{i}] and logical {kind}[{j}] do not commute."
                    )
        for i, x in xs.items():
            for j, z in zs.items():
                if commute(x, z) == (i == j):
                    verb = "commutes" if i == j else "does not commute"
                    return f"Logical X[{i}] {verb} with logical Z[{j}]."
        try:
            code_tableau(
                self.code.stabilizers, [zs[j] for j in range(self.code.k)], self.code.n
            )
        except ValueError as error:  # dependent operators, or a wrong number of checks
            return str(error)
        return None

    def verify_logical_Z(self) -> bool:
        """Whether k logical Z operators are declared and valid."""
        return self.find_problem() is None

    def _check_index(self, k: int) -> None:
        if k not in range(self.code.k):
            raise ValueError(f"logical qubit index {k} out of range (k={self.code.k}).")

    def determine_logical_X(self, k: int) -> str:
        """The logical X operator of logical qubit k.

        It anticommutes with logical Z of qubit k and commutes with all checks and all other
        logical Z operators. If ``set_logical_X`` declared one, it is that one.

        Raises:
            ValueError: If the declared logical operators are not valid or incomplete.
        """
        self._check_index(k)
        problem = self.find_problem()
        if problem:
            raise ValueError(problem)
        return self.code.logical_X(k)

    def _transversal(self, k, wanted, gates) -> stim.Circuit:
        """The first of the gates that acts on logical qubit k as wanted if all qubits get it."""
        self._check_index(k)
        logical_x = [self.determine_logical_X(j) for j in range(self.code.k)]
        logical_z = [self.code._logicalZ[j] for j in range(self.code.k)]
        problems = []
        for gate in gates:
            circuit = stim.Circuit()
            circuit.append(gate, range(self.code.n))
            action = stim.Circuit(f"{wanted} {k}")
            problem = gate_problem(
                circuit, self.code.stabilizers, logical_x, logical_z, action
            )
            if problem is None:
                return circuit
            problems.append(f"{gate} on every qubit: {problem}")
        raise NotImplementedError(
            f"No logical {wanted} is known for this code. " + "; ".join(problems) + "."
        )

    def determine_logical_H(self, k: int) -> stim.Circuit:
        """A logical H of logical qubit k: H on every data qubit, if that is one.

        It swaps logical X and Z, up to checks, and leaves the other logical qubits alone.

        Raises:
            NotImplementedError: If H on every qubit does something else.
        """
        return self._transversal(k, "H", ["H"])

    def determine_logical_S(self, k: int) -> stim.Circuit:
        """A logical S of logical qubit k: S or S_DAG on every data qubit, if that is one.

        It maps logical X to Y = iXZ. Steane's code needs S_DAG on every qubit.

        Raises:
            NotImplementedError: If both do something else.
        """
        return self._transversal(k, "S", ["S", "S_DAG"])
