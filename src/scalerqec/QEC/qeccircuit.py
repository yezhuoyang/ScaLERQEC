"""Stabilizer codes and their memory experiments.

:class:`StabCode` turns stabilizers and logical operators into a Stim circuit in two steps:

1. The *memory IR*: which checks are measured in which round, and which parities of the
   outcomes are detectors and observables. ``show_IR()`` prints it.
2. The circuit: ``extraction.py`` lowers the IR with one of four schemes (:class:`SCHEME`),
   in time steps that are separated by TICKs. ``schedule.py`` plans the two-qubit gates.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import stim
from numpy.typing import NDArray

from scalerqec._drawn import Drawn
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.noiselabel import NoiseLabelMap
from scalerqec.QEC.noisemodel import NoiseModel
from scalerqec.QEC.schedule import build_schedule, support, verify_schedule
from scalerqec.util import commute

if TYPE_CHECKING:
    from qiskit import QuantumCircuit


class SCHEME(Enum):
    """How the checks of a round are measured.

    Attributes:
        STANDARD: One bare ancilla per check.
        SHOR: One cat state per check, decoded instead of verified (no post-selection).
        KNILL: Teleportation through Bell pairs, encoded by checks on one half of them.
        FLAG: One ancilla and one flag qubit per check.
    """

    STANDARD = 0
    SHOR = 1
    KNILL = 2
    FLAG = 3


class IRInstruction:
    """Base class of the instructions of the memory IR."""


class StabPropInstruction(IRInstruction):
    """Measurement of one stabilizer.

    Args:
        round: Round of the syndrome extraction, from 0.
        stabindex: Index of the stabilizer in the code.
        dest: Name of the outcome, for example ``"c0"``.
        stab: The stabilizer as a Pauli string.
    """

    def __init__(self, round: int, stabindex: int, dest: str, stab: str) -> None:
        self.round = round
        self.stabindex = stabindex
        self.dest = dest
        self.stab = stab

    def get_stabindex(self) -> int:
        """The number of the check that is measured."""
        return self.stabindex

    def __str__(self) -> str:
        return f"{self.dest} = Prop[r={self.round}, s={self.stabindex}] {self.stab}"


class ParityInstruction(IRInstruction):
    """The parity of named measurement outcomes."""

    def __init__(self, dest: str, args: list[str]) -> None:
        self.dest = dest
        self.args = args

    def __str__(self) -> str:
        return f"{self.dest} = Parity {' '.join(self.args)}"


class DetectorInstruction(ParityInstruction):
    """A parity that is 0 without faults (``d0``, ``d1``, ...)."""


class ObservableInstruction(ParityInstruction):
    """The parity that gives a logical operator (``o0``, ``o1``, ...)."""


class DataMeasureInstruction(IRInstruction):
    """Measurement of all data qubits, with outcomes ``m0``, ``m1``, ...

    Args:
        basis: ``"Z"`` or ``"X"``.
    """

    def __init__(self, basis: str = "Z") -> None:
        self.basis = basis

    def __str__(self) -> str:
        return f"DataMeasure {self.basis}"


class KnillTeleportInstruction(IRInstruction):
    """One round of Knill's scheme: teleport the block through an encoded Bell pair."""

    def __init__(self, round: int) -> None:
        self.round = round

    def __str__(self) -> str:
        return f"Teleport[r={self.round}] encoded Bell; track logical Pauli frame"


class StabCode(Drawn):
    """A stabilizer code and its memory experiment.

    The experiment prepares all data qubits in the ``basis`` state 0, measures all checks
    ``rounds`` times, measures the data qubits in the same basis and asks for the logical
    operators of that basis::

        code = StabCode(n=3, k=1, d=3)
        code.add_stab("ZZI")
        code.add_stab("IZZ")
        code.set_logical_Z(0, "ZII")
        code.rounds = 3
        code.scheme = "Standard"
        code.noisemodel = SD6NoiseModel(0.001)
        code.construct_circuit()
        print(code.stimcirc)

    The data qubits have the indices ``0 ... n-1`` and the ancilla of check ``s`` has
    ``n + s``; the extra ancillas of the Flag and Shor schemes follow. Every change of the
    code, the schedule or the noise model discards the compiled circuit.

    Args:
        n: Number of data qubits.
        k: Number of logical qubits.
        d: Declared code distance. It is not computed. ``circuit_distance`` in
            ``scalerqec.QEC`` finds the distance of the compiled circuit.
    """

    def __init__(self, n: int, k: int, d: int) -> None:
        self._n: int = n
        self._k: int = k
        self._d: int = d
        self._stabs: list[str] = []
        self._orders: list[list[int] | None] = []
        self._logicalZ: dict[int, str] = {}
        self._logicalX: dict[int, str] = {}
        self._qubit_coords: dict[int, tuple[float, float]] = {}
        self._cx_schedule: list[list[tuple[int, int]]] | None = None
        self._scheme: SCHEME = SCHEME.STANDARD
        self._basis: str = "Z"
        self._separate_reset: bool = False
        self._rounds: int = 3 * d
        self._noisemodel: NoiseModel | None = None
        self._invalidate()

    def _invalidate(self) -> None:
        """Discard what was compiled, after a change of the code or its settings."""
        self._IRList: list[IRInstruction] = []
        self._IR_compiled = False
        self._circuit_compiled = False
        self._ideal_stimcirc: stim.Circuit | None = None
        self._stimcirc: stim.Circuit | None = None
        self._legacy: tuple[CliffordCircuit | None, str | None] | None = None

    # ------------------------------------------------------------------ the code

    @property
    def n(self) -> int:
        """Number of data qubits."""
        return self._n

    @property
    def k(self) -> int:
        """Number of logical qubits."""
        return self._k

    @property
    def d(self) -> int:
        """Declared code distance."""
        return self._d

    @property
    def stabilizers(self) -> tuple[str, ...]:
        """The checks as Pauli strings. Use :meth:`add_stab` to add one."""
        return tuple(self._stabs)

    def _check_pauli(self, name: str, pauli: str) -> list[int]:
        """Refuse strings that are not a Pauli operator on n qubits; return its support."""
        if len(pauli) != self._n or set(pauli) - set("IXYZ"):
            raise ValueError(
                f"{name} must be a string of {self._n} letters I, X, Y, Z, not {pauli!r}."
            )
        if set(pauli) <= {"I"}:
            raise ValueError(f"{name} must act on at least one qubit.")
        return support(pauli)

    def add_stab(self, stab: str, order: Iterable[int] | None = None) -> None:
        """Add a check.

        Args:
            stab: Pauli string of length ``n``.
            order: The data qubits of the check in the order in which its ancilla meets
                them. The order decides which errors a single fault on the ancilla can
                spread to, and so the distance of the circuit. Without it the scheduler
                takes the first qubit that is free.

        Raises:
            ValueError: If the string is not a Pauli operator on ``n`` qubits, or if
                ``order`` does not list its qubits.
        """
        qubits = self._check_pauli("A stabilizer", stab)
        if order is not None:
            order = list(order)
            if sorted(order) != qubits:
                raise ValueError(f"The order {order} does not list the qubits {qubits} of {stab}.")
        self._stabs.append(stab)
        self._orders.append(order)
        self._cx_schedule = None
        self._invalidate()

    def _set_logical(self, table: dict[int, str], index: int, pauli: str) -> None:
        if index not in range(self._k):
            raise ValueError(f"There is no logical qubit {index}: k is {self._k}.")
        self._check_pauli("A logical operator", pauli)
        table[index] = pauli
        self._invalidate()

    def set_logical_Z(self, index: int, logicalZ: str) -> None:
        """Set the logical Z operator of logical qubit ``index`` (from 0).

        Raises:
            ValueError: If the index or the Pauli string is not valid.
        """
        self._set_logical(self._logicalZ, index, logicalZ)

    def set_logical_X(self, index: int, logicalX: str) -> None:
        """Set the logical X operator of logical qubit ``index`` (from 0).

        It is only used with ``basis = "X"``. For a CSS code it can be left out: it then
        follows from the logical Z operators.

        Raises:
            ValueError: If the index or the Pauli string is not valid.
        """
        self._set_logical(self._logicalX, index, logicalX)

    def logical_X(self, index: int) -> str:
        """The logical X operator of logical qubit ``index``.

        If :meth:`set_logical_X` did not set it, it is derived. It anticommutes with logical Z
        of this qubit and commutes with all checks and all other logical Z operators. That
        leaves a choice; for a CSS code the result consists of X only.

        Raises:
            ValueError: If the checks and the logical Z operators do not define a code.
        """
        from .extraction import code_tableau

        if index in self._logicalX:
            return self._logicalX[index]
        missing = [j for j in range(self._k) if j not in self._logicalZ]
        if index not in range(self._k) or missing:
            raise ValueError(f"Logical X {index} needs all k = {self._k} logical Z operators.")
        logical_z = [self._logicalZ[j] for j in range(self._k)]
        tableau, rank = code_tableau(self._stabs, logical_z, self._n)
        partner = str(tableau.x_output(rank + index))[1:].replace("_", "I")
        if self._is_css():
            # The Z part commutes with all logical Z and does nothing here.
            partner = partner.replace("Z", "I").replace("Y", "X")
        return partner

    def init_by_parity_check_matrix(self, paritymatrix: NDArray[np.int_]) -> None:
        """Take the checks from a binary matrix ``[X | Z]`` with ``2 n`` columns.

        Row ``s`` has a 1 in column ``q`` if check ``s`` acts on qubit ``q`` with X or Y,
        and a 1 in column ``n + q`` if it acts with Z or Y. This replaces the checks, sets
        ``n`` and ``k`` and discards the logical operators.

        Raises:
            ValueError: If this is not a binary matrix with an even number of columns, or
                if two rows do not commute.
        """
        from .extraction import independent

        matrix = np.asarray(paritymatrix)
        if matrix.ndim != 2 or matrix.shape[1] % 2 or not np.isin(matrix, (0, 1)).all():
            raise ValueError(
                "The parity check matrix must be a binary matrix [X | Z] with 2n columns. "
                "For the two classical matrices of a CSS code use cssCode."
            )
        n = matrix.shape[1] // 2
        xs, zs = matrix[:, :n].astype(int), matrix[:, n:].astype(int)
        clash = np.argwhere((xs @ zs.T + zs @ xs.T) % 2)
        if len(clash):
            raise ValueError(f"Rows {clash[0][0]} and {clash[0][1]} do not commute.")
        stabs = ["".join("IXZY"[p] for p in row) for row in xs + 2 * zs]
        self._n, self._k = n, n - len(independent(stabs))
        self._stabs, self._orders = [], []
        self._logicalZ, self._logicalX, self._qubit_coords = {}, {}, {}
        self._invalidate()  # `add_stab` does it, too, but there may be no check
        for stab in stabs:
            self.add_stab(stab)

    def get_parity_check_matrix(self) -> NDArray[np.int_]:
        """The checks as a binary matrix ``[X | Z]`` with ``2 n`` columns."""
        letters = np.array([list(s) for s in self._stabs]).reshape(-1, self._n)
        return np.hstack([np.isin(letters, list("XY")), np.isin(letters, list("ZY"))]) * 1

    construct_parity_check_matrix = get_parity_check_matrix

    # ------------------------------------------------------------------ the experiment

    @property
    def rounds(self) -> int:
        """Number of rounds of syndrome extraction."""
        return self._rounds

    @rounds.setter
    def rounds(self, rounds: int) -> None:
        whole = isinstance(rounds, (int, np.integer)) and not isinstance(rounds, bool)
        if not whole or rounds < 1:
            raise ValueError("rounds must be a positive integer.")
        self._rounds = int(rounds)
        self._invalidate()

    @property
    def scheme(self) -> SCHEME:
        """The scheme. Set it to "Standard", "Flag", "Shor" or "Knill"."""
        return self._scheme

    @scheme.setter
    def scheme(self, scheme: str | SCHEME) -> None:
        if not isinstance(scheme, SCHEME):
            schemes = {member.name.title(): member for member in SCHEME}
            if scheme not in schemes:
                raise ValueError(f"Unknown scheme: {scheme}")
            scheme = schemes[scheme]
        self._scheme = scheme
        self._invalidate()

    @property
    def basis(self) -> str:
        """Basis of preparation and readout of the data qubits, "Z" (default) or "X"."""
        return self._basis

    @basis.setter
    def basis(self, basis: str) -> None:
        if basis not in ("Z", "X"):
            raise ValueError(f"The basis must be 'Z' or 'X', not {basis!r}.")
        self._basis = basis
        self._invalidate()

    @property
    def separate_reset(self) -> bool:
        """Whether the ancillas are reset in a time step of their own.

        By default they are measured and reset in one step (MR), as in Stim's generated
        circuits. With True every round begins with the reset and ends with the measurement.
        For the surface code these are the 8 steps of arXiv:2108.10457. The data qubits then
        wait twice in each round, which counts under SI1000.
        """
        return self._separate_reset

    @separate_reset.setter
    def separate_reset(self, separate_reset: bool) -> None:
        self._separate_reset = bool(separate_reset)
        self._invalidate()

    @property
    def noisemodel(self) -> NoiseModel | None:
        """The noise model that :meth:`construct_circuit` applies, or None."""
        return self._noisemodel

    @noisemodel.setter
    def noisemodel(self, noisemodel: NoiseModel | None) -> None:
        self._noisemodel = noisemodel
        self._invalidate()

    def _logicals(self) -> list[str]:
        """The logical operators that the final readout measures, checked."""
        found = dict(self._logicalZ if self._basis == "Z" else self._logicalX)
        if self._basis == "X" and self._is_css() and len(self._logicalZ) == self._k:
            found = {j: self.logical_X(j) for j in range(self._k)}
        for j in range(self._k):
            if j not in found:
                raise ValueError(
                    f"Logical {self._basis} operator for logical qubit {j} not defined. "
                    f"Use set_logical_{self._basis}({j}, '<Pauli string>')."
                )
            if set(found[j]) - {"I", self._basis}:
                raise ValueError(
                    f"The memory experiment reads the data qubits in the {self._basis} "
                    f"basis and needs {self._basis}-type logical {self._basis} operators, "
                    f"not {found[j]}."
                )
        return [found[j] for j in range(self._k)]

    def _is_css(self) -> bool:
        """Whether all checks are of pure X or pure Z type and all logical Z of Z type."""
        checks = all(set(s) - {"I"} in ({"X"}, {"Z"}) for s in self._stabs)
        return checks and all(set(z) <= {"I", "Z"} for z in self._logicalZ.values())

    def _visible(self) -> list[int]:
        """The checks whose value the preparation and the final readout give, too."""
        return [s for s, p in enumerate(self._stabs) if set(p) <= {"I", self._basis}]

    def _validate_memory_code(self) -> None:
        """Refuse codes whose memory experiment is undefined or says nothing."""
        from .extraction import code_tableau

        if self._rounds < 1:
            raise ValueError("Set code.rounds to a positive integer.")
        if not self._stabs:
            raise ValueError("The code has no checks. Use add_stab().")
        for i, x in self._logicalX.items():
            for j, z in self._logicalZ.items():
                if commute(x, z) == (i == j):
                    verb = "commutes" if i == j else "does not commute"
                    raise ValueError(f"Logical X {i} ({x}) {verb} with logical Z {j} ({z}).")
        logicals = self._logicals()
        code_tableau(self._stabs, logicals, self._n)
        covered = {q for s in self._visible() for q in support(self._stabs[s])}
        for j, logical in enumerate(logicals):
            bare = [q for q in support(logical) if q not in covered]
            if bare and self._d >= 2:
                b = self._basis
                pure = any(set(s) - {"I"} in ({"X"}, {"Z"}) for s in self._stabs)
                other = (
                    "Use another basis or a CSS code"
                    if pure
                    else "All its checks mix X, Y and Z, so no basis helps: write the circuit in Stim"
                )
                raise ValueError(
                    f"The {b} memory experiment says nothing about this code. Data qubit "
                    f"{bare[0]} belongs to logical {b} {j}, but to no check of pure {b} "
                    f"type. One error in its readout flips the logical outcome unnoticed, "
                    f"for a declared distance of {self._d}. {other}, or declare d = 1 if you "
                    "want this experiment."
                )

    # ------------------------------------------------------------------ compilation

    def construct_circuit(self) -> None:
        """Compile the experiment and add the noise of :attr:`noisemodel`, if there is one.

        The circuit is then in :attr:`stimcirc`. The schemes are fixed circuits: flag and
        cat-state outcomes are detectors for the decoder, and nothing is post-selected.

        Raises:
            ValueError: If the checks or logical operators do not define a code, or if the
                memory experiment says nothing about it.
        """
        if self._scheme is SCHEME.KNILL:
            self.construct_IR_knill_scheme()
        else:
            self.construct_IR_standard_scheme()
        self._compile()
        if self._noisemodel is not None:
            self._stimcirc = self._noisemodel.apply(self._ideal_stimcirc)
            self._legacy = None

    def construct_IR_standard_scheme(self) -> None:
        """Build the memory IR of the Standard, Flag and Shor schemes.

        A check of pure ``basis`` type has a known value after the preparation, and again
        from the data qubits at the end, so it gives a detector in the first round and one
        after the last round. All checks give a detector for every pair of rounds.
        """
        self._validate_memory_code()
        if self._IR_compiled:
            return
        visible, ir = set(self._visible()), self._IRList
        num_checks, detectors = len(self._stabs), 0

        def detector(*args):
            nonlocal detectors
            ir.append(DetectorInstruction(f"d{detectors}", list(args)))
            detectors += 1

        for r in range(self._rounds):
            for s, stab in enumerate(self._stabs):
                now = r * num_checks + s
                ir.append(StabPropInstruction(r, s, f"c{now}", stab))
                if r:
                    detector(f"c{now - num_checks}", f"c{now}")
                elif s in visible:
                    detector(f"c{now}")
        ir.append(DataMeasureInstruction(self._basis))
        for s in sorted(visible):
            last = (self._rounds - 1) * num_checks + s
            detector(f"c{last}", *(f"m{q}" for q in support(self._stabs[s])))
        for j, logical in enumerate(self._logicals()):
            ir.append(ObservableInstruction(f"o{j}", [f"m{q}" for q in support(logical)]))
        self._IR_compiled = True

    def construct_IR_flag_scheme(self) -> None:
        """Select the Flag scheme and build the memory IR."""
        self.scheme = "Flag"
        self.construct_IR_standard_scheme()

    def construct_IR_shor_scheme(self) -> None:
        """Select the Shor scheme and build the memory IR."""
        self.scheme = "Shor"
        self.construct_IR_standard_scheme()

    def construct_IR_knill_scheme(self) -> None:
        """Select the Knill scheme and build its IR: one teleportation per round."""
        if self._scheme is not SCHEME.KNILL:
            self.scheme = "Knill"
        self._validate_memory_code()
        if not self._IR_compiled:
            self._IRList = [KnillTeleportInstruction(r) for r in range(self._rounds)]
            self._IR_compiled = True

    def _compile(self) -> str:
        """Lower the IR with the selected scheme and return the text of the circuit."""
        from .extraction import compile_knill, compile_memory

        if not self._IR_compiled:
            raise RuntimeError("IR not compiled yet.")
        if not self._circuit_compiled:
            if self._cx_schedule is None:
                self._build_cx_schedule()
            assert self._cx_schedule is not None  # it is set now
            verify_schedule(self._stabs, self._cx_schedule)
            knill = self._scheme is SCHEME.KNILL
            self._ideal_stimcirc = (compile_knill if knill else compile_memory)(self)
            self._stimcirc = self._ideal_stimcirc
            self._circuit_compiled = True
        return str(self._stimcirc)

    # One lowering for all schemes. The names say which IR they expect.
    compile_stim_circuit_from_IR_standard = _compile
    compile_stim_circuit_from_flag = _compile
    compile_stim_circuit_from_shor = _compile
    compile_stim_circuit_from_shor_standard = _compile
    compile_stim_circuit_from_knill = _compile

    def _build_cx_schedule(self) -> None:
        """Plan the time steps of the two-qubit gates of a round.

        Sets ``self._cx_schedule``: a list of layers, each a list of ``(control, target)``.
        Subclasses that know a better schedule override this method.
        """
        self._cx_schedule = build_schedule(self._stabs, self._orders)

    def is_IR_compiled(self) -> bool:
        """Whether the memory IR is up to date."""
        return self._IR_compiled

    def is_circuit_compiled(self) -> bool:
        """Whether the circuit is up to date."""
        return self._circuit_compiled

    def show_IR(self) -> None:
        """Print the memory IR, one instruction per line."""
        for instruction in self._IRList:
            print(instruction)

    # ------------------------------------------------------------------ results

    @property
    def stimcirc(self) -> stim.Circuit | None:
        """The compiled Stim circuit, or None.

        It has the noise that :attr:`noisemodel` had when :meth:`construct_circuit` was
        called. After ``code.noisemodel.error_rate = ...`` call that method again.
        """
        return self._stimcirc

    def _legacy_circuit(self) -> tuple[CliffordCircuit | None, str | None]:
        """The circuit for the old C++ core and, if there is none, the reason."""
        if self._legacy is None and self._stimcirc is not None:
            circuit = CliffordCircuit(self._stimcirc.num_qubits)
            if self._stimcirc is self._ideal_stimcirc:
                # Without noise there is a noise source wherever the SID model has one.
                read = circuit.compile_from_stim_circuit_str
            else:
                read = circuit.compile_from_noisy_stim_circuit_str
            try:
                read(str(self._stimcirc))
                self._legacy = circuit, None
            except ValueError as error:
                self._legacy = None, str(error)
        return self._legacy or (None, None)

    @property
    def circuit(self) -> CliffordCircuit | None:
        """The circuit in the form of the old C++ core, or None.

        ``legacy_backend_error`` says why there is none. :attr:`stimcirc` always works.
        """
        return self._legacy_circuit()[0]

    @property
    def legacy_backend_error(self) -> str | None:
        """Why :attr:`circuit` is None for a compiled code."""
        return self._legacy_circuit()[1]

    def label_noise(self) -> NoiseLabelMap:
        """Say for every noise source of :attr:`circuit` what kind of error it is.

        Returns:
            A map from noise sources to labels (data, hook, measurement error, ...) with
            round and stabilizer.

        Raises:
            ValueError: If the circuit is not compiled, or not supported by the old core.
        """
        from .autolabel import auto_label_from_stabcode

        return auto_label_from_stabcode(self)

    def to_qiskit(self) -> QuantumCircuit:
        """The compiled circuit, without noise, as a Qiskit circuit.

        It has the registers ``data``, ``anc`` and ``c``; see ``qiskitIRcompiler.py``.

        Raises:
            ImportError: If the package ``qiskit`` is not installed.
        """
        from .qiskitIRcompiler import qiskitIRCompiler

        return qiskitIRCompiler().compile_IR_to_qiskit(self)
