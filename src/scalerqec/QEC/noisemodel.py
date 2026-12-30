"""Circuit-level noise models for Stim circuits.

A model is a table "class of operation -> channel". :meth:`NoiseModel.apply` writes the channels
next to the operations of a circuit:

==================  ==========================  =======================================
class               operations                  channel
==================  ==========================  =======================================
one-qubit gate      H, S, C_XYZ, ...            DEPOLARIZE1(p_1q) after it
two-qubit gate      CX, CZ, ISWAP, ...          DEPOLARIZE2(p_2q) after it
reset               R, RX, RY                   flip(p_reset) after it
measurement         M, MX, MY                   flip(p_meas) before it
measure-reset       MR, MRX, MRY                flip(p_meas) before, flip(p_reset) after
parity measurement  MPP, MXX, MYY, MZZ          result reported wrongly with p_meas
idle qubit          none in this time step      DEPOLARIZE1(p_idle)
waiting qubit       not measured or reset in a  DEPOLARIZE1(p_resonator_idle), on top
                    step in which others are    of the idle noise
==================  ==========================  =======================================

``flip`` is the Pauli that the operation notices: Z in the X basis, X in the Z and Y
bases. A *time step* is what lies between two TICKs of the executed circuit.

Published models: :class:`SD6NoiseModel`, :class:`SI1000NoiseModel` and
:class:`EM3NoiseModel` (arXiv:2108.10457, tables 1 and 2). :class:`SIDNoiseModel` is
uniform depolarizing noise. :class:`CustomNoiseModel` takes any channels, for example biased
ones. ``docs/noise_models.md`` has the exact rules and examples.

Each of these models is a name for a text in the language of `scalerqec.logicalq`: ``model.written``. It has the
rules, and says what they promise. The rates are exact there, and each number of the noisy circuit is the double
that is nearest to the exact one.

An instruction with the tag "ideal", such as ``R[ideal] 0 1``, gets no noise from any model. A tag
can have several words. Its qubits are not idle, and a time step with nothing else has no idle
noise. A qubit with nothing but such instructions is a perfect reference: it never has idle noise.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Collection, Iterable
from fractions import Fraction
from functools import lru_cache
from itertools import product
from numbers import Real
from typing import Any

import stim

from .._drawn import Drawn
from ..Clifford.clifford import CliffordCircuit
from ..language.reader import tokens
from ..logicalq._noise import Noise, Rate, warn
from ..logicalq._noise_rules import NoRule, exact
from ..logicalq._noise_syntax import NoiseReader
from ..logicalq._walk import (
    GATE1,
    GATE2,
    MEASURE,
    MEASURE_RESET,
    NOISE,
    NOTE,  # noqa: F401 - for those who look at _CLASS
    PARITY,
    RESET,
    ROTATION,
    walk,
)
from ..logicalq._walk import KINDS as _CLASS
from ..sampling import closed

# What disable_error accepts besides MEASUREMENT and RESET, and the gates it stands for.
_GATES = {"CNOT": ["CX"], "CZ": ["CZ"], "H": ["H"], "P": ["S", "S_DAG"]}
_GATES.update({pauli: [pauli] for pauli in "XYZ"})


@lru_cache(maxsize=200)
def _model(text: str) -> Noise:
    """The noise model with this text."""
    reader = NoiseReader(text)
    reader.need("noise", "")
    return Noise.of(reader.noise(reader.all[0].place))


def said(noise: Any) -> str:
    """How results name a noise model, also one of the user: that only needs a method ``apply``."""
    rate = getattr(noise, "error_rate", None)
    name = type(noise).__name__ + ("" if rate is None else f", p = {rate:g}")
    return getattr(noise, "said", name)


class _Model(Drawn):
    """A name for a written noise model."""

    __slots__ = ("__weakref__", "_disturbed")

    @property
    def written(self) -> Noise:
        """The same model as a text, with the values of its rates."""
        raise NotImplementedError

    @property
    def doubt(self) -> str:
        """Why a promise of the published model is not proved for these rates, or "". Lean is not started for this answer."""
        return ""

    @property
    def said(self) -> str:
        """How results name this noise. They say so if a promise is not proved."""
        rate = getattr(self, "error_rate", None)
        strength = "" if rate is None else f", p = {rate:g}"
        unproved = f", SPECIFICATION NOT PROVED: {self.doubt}" if self.doubt else ""
        return type(self).__name__ + strength + unproved

    def _missing(self, error: NoRule) -> str:
        """What to say if there is no rule for an operation."""
        return str(error)

    def apply(
        self,
        circuit: stim.Circuit,
        *,
        idle_qubits: Iterable[int] | None = None,
        waiting: Collection[int] = (),
    ) -> stim.Circuit:
        """Return a noisy copy of a Stim circuit; the input is not changed.

        Noise that is already in the circuit is kept and is not counted as an operation, so
        apply a model once, to a circuit without noise. Loops stay loops.

        Args:
            circuit: The circuit without noise.
            idle_qubits: The qubits that have idle noise in the time steps in which they
                wait. By default all that the circuit uses. Leave out reference qubits, or
                all but the data qubits if a paper lets only these wait with noise.
            waiting: If this is only a part of a circuit: the qubits of the other parts. They
                have idle noise too.

        Raises:
            ValueError: If the model has no rule for an operation of the circuit.
        """
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("NoiseModel.apply expects a stim.Circuit.")
        try:
            noisy, reused, self._disturbed = walk(circuit, self.written.rules, idle_qubits, waiting)
        except NoRule as error:
            raise ValueError(self._missing(error)) from None
        warn(reused)
        return noisy


class NoiseModel(_Model):
    """Noise model with one rate for every class of operation.

    Args:
        error_rate: Error rate *p*. A rate that is not given comes from the table of the
            model. In this class ``p_1q = p_2q = p_meas = p_reset = p`` and there is no
            idle noise.
        p_1q: Depolarization after a one-qubit gate.
        p_2q: Depolarization after a two-qubit gate.
        p_meas: Flip before a measurement. For a parity measurement: probability that its
            result is reported wrongly.
        p_reset: Flip after a reset.
        p_idle: Depolarization of a qubit without an operation in a time step.
        p_resonator_idle: Depolarization of a qubit that is not measured or reset in a time
            step in which another qubit is. It comes on top of ``p_idle``.
        p_after_meas: Switches to the measurement of arXiv:2302.02192: the result is
            reported wrongly with ``p_meas``, and the measured qubits are depolarized with
            ``p_after_meas`` afterwards. Without it (arXiv:2108.10457) the qubit is flipped
            just before it is measured. The difference matters only if a measured qubit is
            used again without a reset.

    Idle noise needs TICKs. It is written in front of the TICK that ends the time step. The
    last step of a circuit gets none, because nothing is measured after it. If a qubit has
    two operations in one time step, its idle time is not defined, and you get a warning.
    You also get one if ``p_resonator_idle`` is larger than ``p_idle`` and some qubits have
    gates while others are measured or reset.
    """

    # so that `noise.p_meas = 0.1` is refused: only `error_rate` can be changed
    __slots__ = ("_disabled", "_error_rate", "_overrides")

    def __init__(
        self,
        error_rate: float,
        *,
        p_1q: float | None = None,
        p_2q: float | None = None,
        p_meas: float | None = None,
        p_reset: float | None = None,
        p_idle: float | None = None,
        p_resonator_idle: float | None = None,
        p_after_meas: float | None = None,
    ) -> None:
        given = {
            "p_1q": p_1q,
            "p_2q": p_2q,
            "p_meas": p_meas,
            "p_reset": p_reset,
            "p_idle": p_idle,
            "p_resonator_idle": p_resonator_idle,
            "p_after_meas": p_after_meas,
        }
        self._overrides = {k: float(v) for k, v in given.items() if v is not None}
        self._disabled: set[str] = set()
        self.error_rate = error_rate

    @staticmethod
    def _table(p: Any) -> dict[str, Any]:
        """The rates of the model at error rate *p*, a number or the name p."""
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=0, p_resonator_idle=0)

    @property
    def error_rate(self) -> float:
        """The error rate *p*. Setting it changes every rate that was not given by hand."""
        return self._error_rate

    @error_rate.setter
    def error_rate(self, value: float) -> None:
        p = float(value)
        for name, rate in {
            "error_rate": p,
            **(self._table(exact(p)) if math.isfinite(p) else {}),
            **self._overrides,
        }.items():
            if not (math.isfinite(rate) and 0 <= rate <= 1):
                raise ValueError(
                    f"{name} must be a finite probability in [0, 1], not {float(rate)}."
                )
        self._error_rate = p

    @property
    def rates(self) -> dict[str, float]:
        """The rates in use, by parameter name."""
        return {name: float(rate) for name, rate in self._exact().items()}

    def _exact(self) -> dict[str, Fraction]:
        """The rates as fractions, without those that are switched off."""
        rates = {**self._table(exact(self._error_rate)), **self._overrides}
        off = []
        if "MEASUREMENT" in self._disabled:
            off += ["p_meas", "p_after_meas", "p_parity"]
        if "RESET" in self._disabled:
            off += ["p_reset"]
        return {name: Fraction(0) if name in off else exact(rate) for name, rate in rates.items()}

    def disable_error(self, error_type: str) -> None:
        """Switch off the noise of one kind of operation.

        Args:
            error_type: ``"MEASUREMENT"``, ``"RESET"``, ``"CNOT"``, ``"CZ"``, ``"H"``,
                ``"P"`` (S and S_DAG), ``"X"``, ``"Y"`` or ``"Z"``.
        """
        if error_type not in ("MEASUREMENT", "RESET", *_GATES):
            raise ValueError(f"Unknown error type: {error_type}")
        self._disabled.add(error_type)

    _title = "NoiseModel"
    _most, _each = Fraction(3, 4), "p"
    """Up to this p, every number of the model is a probability, and something happens at a place with this probability at most."""
    _exactly = "gate₁, gate₂, reset, measure, joint = p"
    """How likely it is that something happens at each kind of place: exactly, so that a rule with too little noise is found."""

    @property
    def doubt(self) -> str:
        """Why a promise of the published model is not proved for these rates, or "". Lean is not started for this answer.

        With rates of your own, a model has other rules and promises nothing.
        """
        if self._overrides or self._disabled or not self._error_rate:
            return ""
        if self._error_rate > self._most:
            return f"p = {self._error_rate:g} is not in the range p ≤ {self._most}"
        return "" if self.written.proof.recorded else "there is no record of the proof"

    @property
    def written(self) -> Noise:
        """The same model as a text, with the values of its rates.

        The rates of the table are multiples of p there. Those that were given by hand are numbers with their own names.
        Without such rates, the model has a specification.
        """
        rate, values = {**self._table(Rate("p")), **self._overrides}, self._exact()
        own = [name for name in rate if name in self._overrides]
        text = {name: "p" if isinstance(x, Rate) else "0" for name, x in rate.items()}
        text.update({name: str(x.expression) for name, x in rate.items() if isinstance(x, Rate)})
        text.update({name: name for name in own})
        text.update({name: "0" for name, x in values.items() if not x and self._error_rate})
        rules = [
            f"{gate} ↦ nothing" for kind in sorted(self._disabled) for gate in _GATES.get(kind, ())
        ]
        rules += self._lines(text, values)
        used = {token.text for token in tokens(" ".join(rules))}
        names = [n for n in ("p", *own) if n in used]
        given = {n: values.get(n, exact(self._error_rate)) for n in names}
        head = f" ({' '.join(names)} : ℝ)" if names else ""
        if not own and not self._disabled and 0 < self._error_rate <= self._most:
            head += (
                f" ⊨ p ≤ {self._most}, independent, local, each ≤ {self._each}, "
                f"Pauli, ideal if p = 0, {self._exactly}"
            )
        return _model(f"noise {self._title}{head} ≔ {' ; '.join(rules)}")(**given)

    def _lines(self, p: dict[str, str], values: dict[str, Fraction]) -> list[str]:
        """The rules, with these texts for the rates."""
        rules = [
            f"gate₁ ↦ {_put('depolarize', p['p_1q'], 'after')}",
            f"gate₂ ↦ {_put('depolarize₂', p['p_2q'], 'after')}",
            f"reset ↦ {_put('flip', p['p_reset'], 'after')}",
        ]
        if (
            not values["p_1q"] + values["p_2q"]
        ):  # else a large rotation has the noise of the gates that replace it
            rules.insert(0, "SPP, SPP_DAG ↦ nothing")
        wrong = _put("flip_result", p["p_meas"])
        if "p_after_meas" in p:
            after = p["p_after_meas"]
            both = [_put("flip", p["p_meas"], "before"), _put("flip", p["p_reset"], "after")]
            both = [x for x in both if x != "nothing"] or ["nothing"]
            rules.insert(0, f"MR, MRX, MRY ↦ {', '.join(both)}")
            one, two = (_put(kind, after, "after") for kind in ("depolarize", "depolarize₂"))
            rules += [f"measure ↦ {_all(wrong, one)}", f"joint(a) ↦ {_all(wrong, one)}"]
            rules += [f"joint(a, b) ↦ {_all(wrong, two)}"]
            rules += [] if values["p_after_meas"] else [f"joint ↦ {wrong}"]
        else:
            rules += [f"measure ↦ {_put('flip', p['p_meas'], 'before')}", f"joint ↦ {wrong}"]
        return rules + self._waiting(p)

    @staticmethod
    def _waiting(p: dict[str, str]) -> list[str]:
        """The rules for qubits without an operation, and for those that wait for a measurement."""
        found = [("idle", p["p_idle"]), ("wait", p["p_resonator_idle"])]
        return [f"{where} ↦ depolarize({rate})" for where, rate in found if rate != "0"]

    def _missing(self, error: NoRule) -> str:
        if self._overrides.get("p_after_meas") and error.kind == PARITY:
            return (
                f"p_after_meas has no meaning for {error.name} on so many qubits: only one- and two-qubit "
                "measurements are defined."
            )
        return (
            f"{type(self).__name__} has no {error.kind} ({error.name}): the published "
            "gate set does not contain it. Use NoiseModel to choose a rate."
        )

    def apply(
        self,
        circuit: stim.Circuit,
        *,
        idle_qubits: Iterable[int] | None = None,
        waiting: Collection[int] = (),
    ) -> stim.Circuit:
        """Return a noisy copy of a Stim circuit; the input is not changed.

        Noise that is already in the circuit is kept, so apply a model once, to a circuit
        without noise. A warning tells you if gates happen while others are measured, and
        `p_resonator_idle` hits them.

        Args:
            circuit: The circuit without noise.
            idle_qubits: The qubits that have idle noise in the time steps in which they
                wait. By default all that the circuit uses.
            waiting: If this is only a part of a circuit: the qubits of the other parts. They
                have idle noise too.

        Raises:
            ValueError: If the model has no rule for an operation of the circuit.
        """
        noisy = super().apply(circuit, idle_qubits=idle_qubits, waiting=waiting)
        rate = self.rates
        if self._disturbed and rate["p_resonator_idle"] > rate["p_idle"]:
            warnings.warn(
                f"Qubits have gates (for example qubit {min(self._disturbed)}) while others "
                f"are measured or reset, and p_resonator_idle = "
                f"{rate['p_resonator_idle']:g} hits them each time. "
                "A circuit that measures and resets in time steps of their own has less of "
                "this noise: memory(..., common_readout=True), Program(common_readout=True) or, "
                "on the command line, --common-readout writes such a one.",
                stacklevel=2,
            )
        return noisy

    def inject_noise(self, circuit: stim.Circuit) -> stim.Circuit:
        """Older name of :meth:`apply`."""
        return self.apply(circuit)

    def reconstruct_clifford_circuit(self, clifford_circuit: CliffordCircuit) -> CliffordCircuit:
        """Apply the model to a CliffordCircuit (deprecated; use :meth:`apply`)."""
        noisy = self.apply(clifford_circuit.stimcircuit)
        result = CliffordCircuit(noisy.num_qubits)
        result.compile_from_noisy_stim_circuit_str(str(noisy))
        return result


def _put(channel: str, rate: str, side: str = "") -> str:
    """A channel as text, or that there is none."""
    return "nothing" if rate == "0" else f"{channel}({rate}) {side}".strip()


def _all(*channels: str) -> str:
    """Several channels as text."""
    return ", ".join(c for c in channels if c != "nothing") or "nothing"


class SD6NoiseModel(NoiseModel):
    """Standard depolarizing noise, SD6 (arXiv:2108.10457, table 2).

    Everything fails with the same rate: CX(p), AnyClifford1(p), InitZ(p), MZ(p), Idle(p).
    The 6 is the length of the honeycomb code's cycle in time steps, not a number of noise
    locations. The paper has no parity measurement in this gate set, so one is refused.

    Args:
        p: Error rate.
    """

    __slots__ = ()

    def __init__(self, p: float) -> None:
        super().__init__(p)

    @staticmethod
    def _table(p):
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=p, p_resonator_idle=0)

    _title = "SD6"
    _exactly = "gate₁, gate₂, reset, measure = p, idle = p"

    def _lines(self, p: dict[str, str], values: dict[str, Fraction]) -> list[str]:
        return [line for line in super()._lines(p, values) if not line.startswith("joint")]


class SI1000NoiseModel(NoiseModel):
    """Superconducting-inspired noise with a cycle of about 1000 ns, SI1000.

    Table 2 of arXiv:2108.10457: CZ(p), AnyClifford1(p/10), InitZ(2p), MZ(5p), Idle(p/10),
    ResonatorIdle(2p). Every two-qubit gate gets the noise of a CZ; the circuit is not
    recompiled to CZ gates. With ``p_after_meas=p`` this is the version of arXiv:2302.02192
    (table D.2), which also has parity measurements: MZ(p, 5p), MZZ(p, 5p).

    Args:
        p: Error rate of a two-qubit gate.
        p_reset: Flip after a reset. Default ``2p``.
        p_meas: Flip before a measurement. Default ``5p``.
        p_1q: Depolarization after a one-qubit gate. Default ``p/10``.
        p_2q: Depolarization after a two-qubit gate. Default ``p``.
        p_idle: Depolarization of a qubit without an operation. Default ``p/10``.
        p_resonator_idle: Depolarization of a qubit that waits while others are measured or
            reset. Default ``2p``.
        p_after_meas: See :class:`NoiseModel`.
    """

    __slots__ = ()

    def __init__(
        self,
        p: float,
        p_reset: float | None = None,
        p_meas: float | None = None,
        p_1q: float | None = None,
        p_2q: float | None = None,
        p_idle: float | None = None,
        p_resonator_idle: float | None = None,
        p_after_meas: float | None = None,
    ) -> None:
        super().__init__(
            p,
            p_1q=p_1q,
            p_2q=p_2q,
            p_meas=p_meas,
            p_reset=p_reset,
            p_idle=p_idle,
            p_resonator_idle=p_resonator_idle,
            p_after_meas=p_after_meas,
        )

    @staticmethod
    def _table(p):
        return dict(
            p_1q=p / 10,
            p_2q=p,
            p_meas=5 * p,
            p_reset=2 * p,
            p_idle=p / 10,
            p_resonator_idle=2 * p,
        )

    _title = "SI1000"
    _most, _each = Fraction(1, 5), "5·p"
    _exactly = (
        "gate₂ = p, gate₁ = p/10, reset = 2·p, measure = 5·p, "
        "idle and wait = 1 − (1 − p/10)·(1 − 2·p), idle = p/10, wait = 2·p"
    )

    def _lines(self, p: dict[str, str], values: dict[str, Fraction]) -> list[str]:
        lines = super()._lines(p, values)
        return [x for x in lines if "p_after_meas" in p or not x.startswith("joint")]


class EM3NoiseModel(NoiseModel):
    """Entangling measurements, EM3 (arXiv:2108.10457, table 2).

    MPP(p), AnyClifford1(p), InitZ(p), MZ(p), Idle(p). A parity measurement of a pair fails
    with probability p; then one of the 32 errors {I,X,Y,Z}^2 x {right, wrong result},
    all equally likely, happens. A one-qubit MPP target has the 8 errors {I,X,Y,Z} x
    {right, wrong} (arXiv:2202.11845). Two-qubit gates are not in this gate set.

    Stim has no channel that correlates a Pauli error with a wrong result. The noisy circuit
    therefore measures ``P1*P2*Z_a`` with one extra noiseless qubit ``a``, freshly reset to
    0: an X on ``a`` makes the result wrong. The 31 nontrivial errors are written as
    independent ones with the probability (1 - (1-p)^(1/16)) / 2 each, which gives exactly
    the distribution above (appendix B of the paper). The extra qubit has the first index
    that the circuit does not use, so apply the model to the complete circuit.

    Args:
        p: Error rate.
        p_reset: Flip after a reset. Default ``p``; arXiv:2202.11845 uses ``p/2``.
        p_meas: Flip before a one-qubit measurement. Default ``p``; arXiv:2202.11845
            uses ``p/2``.
    """

    __slots__ = ()

    def __init__(
        self, p: float, *, p_reset: float | None = None, p_meas: float | None = None
    ) -> None:
        super().__init__(p, p_reset=p_reset, p_meas=p_meas)

    @staticmethod
    def _table(p):
        return dict(
            p_1q=p,
            p_2q=0,
            p_parity=p,
            p_meas=p,
            p_reset=p,
            p_idle=p,
            p_resonator_idle=0,
        )

    _title = "EM3"
    _exactly = "joint(a) = 7/8·p, joint(a, b) = 31/32·p, gate₁, reset, measure = p, idle = p"

    def _lines(self, p: dict[str, str], values: dict[str, Fraction]) -> list[str]:
        lines = super()._lines(p, values)
        uniform = [f"joint{n} ↦ uniform({p['p_parity']})" for n in ("(a)", "(a, b)")]
        joint = ["joint ↦ nothing"] if p["p_parity"] == "0" else uniform
        return joint + [x for x in lines if not x.startswith(("joint", "gate₂"))]

    def _missing(self, error: NoRule) -> str:
        if error.kind == PARITY:
            return f"EM3 has no rule for this {error.name}: it measures one or two qubits."
        return super()._missing(error)


class SIDNoiseModel(NoiseModel):
    """Single-qubit independent depolarizing noise, the same everywhere.

    ``DEPOLARIZE1(p)`` on every qubit of a gate or measurement, before the operation. Resets
    get none: an error in front of them would change nothing. Neither do qubits without an
    operation. This is less noise than in the usual circuit-level models, so do not compare
    its numbers with theirs.

    Args:
        p: Error rate.
    """

    __slots__ = ()

    def __init__(self, p: float) -> None:
        super().__init__(p)

    @staticmethod
    def _table(p):
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=0, p_idle=0, p_resonator_idle=0)

    _title = "SID"
    _each = "w·p"
    _exactly = "SPP, SPP_DAG, gate₁, gate₂, measure, joint = 1 − (1 − p)^w, reset = 0"

    def _lines(self, p: dict[str, str], values: dict[str, Fraction]) -> list[str]:
        gates, measured = (_put("depolarize", p[name], "before") for name in ("p_1q", "p_meas"))
        return [
            f"SPP, SPP_DAG, gate₁, gate₂ ↦ {gates}",
            "reset ↦ nothing",
            f"measure, joint ↦ {measured}",
        ]


class CustomNoiseModel(_Model):
    """Any noise that Stim can write, chosen for every kind of operation.

    ::

        def biased(p, eta=100):     # any error with p, and eta = p_Z / (p_X + p_Y)
            z, other = p * eta / (1 + eta), p / (2 * (1 + eta))
            pairs = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()
            two = [z / 3 if pair in ("IZ", "ZI", "ZZ") else other / 6 for pair in pairs]
            return CustomNoiseModel(
                after={
                    "two-qubit gate": f"PAULI_CHANNEL_2{tuple(two)}",
                    "one-qubit gate": "",       # no noise, on purpose
                    "R": f"X_ERROR({2 * other})",
                    "RX": f"Z_ERROR({z + other})",
                },
                before={"M": f"X_ERROR({2 * other})", "MX": f"Z_ERROR({z + other})"},
                idle=f"PAULI_CHANNEL_1({other}, {other}, {z})",
            )

        noisy = biased(0.001).apply(circuit)

    The keys are names of Stim's gates, such as "CX" or "MR", or the classes "one-qubit
    gate", "two-qubit gate", "reset", "measurement" and "parity measurement" (MPP, MXX, MYY,
    MZZ). A name goes before its class. A measure-reset such as MR is a measurement and a
    reset: it has the rules ``before`` and ``wrong`` of the first and ``after`` of the
    second, and needs a rule for both, or one for its name. An operation of the circuit
    without any rule is an error, so that none is forgotten: write "" if it has no noise.

    A channel is the text of a Stim instruction without targets, or a list of several. One
    for a single qubit hits every qubit of the operation. One for two qubits, such as
    DEPOLARIZE2, needs an operation on two. "FLIP(p)" is the Pauli that a reset or
    measurement notices: Z_ERROR(p) in the X basis, else X_ERROR(p). Heralded errors add
    results to the circuit, so they cannot be here.

    Args:
        after: Channels after the operations.
        before: Channels before them.
        wrong: The probability that a measurement reports the wrong result.
        idle: The channel for qubits without an operation in a time step, as for
            :class:`NoiseModel`. It may depend on what others do in this step, because
            operations take different times: with ``{"measurement": "DEPOLARIZE1(0.02)",
            "any": "DEPOLARIZE1(0.001)"}`` the first key counts that fits.

    Raises:
        ValueError: If a key is no operation, a channel cannot be read, or a probability is
            none. From `apply`, if an operation has no rule.
        TypeError: If the rules are no dictionaries.
    """

    __slots__ = ("_after", "_before", "_idle", "_wrong")

    def __init__(
        self,
        after: dict[str, str | list[str]] | None = None,
        *,
        before: dict[str, str | list[str]] | None = None,
        wrong: dict[str, float] | None = None,
        idle: str | list[str] | dict[str, str | list[str]] = "",
    ) -> None:
        known = {*_CLASS, GATE1, GATE2, RESET, MEASURE, PARITY}
        for name, rules in ("after", after), ("before", before), ("wrong", wrong):
            if rules is not None and not isinstance(rules, dict):
                raise TypeError(
                    f'{name} must be a dictionary such as {{"M": ...}}, with a rule for each kind of '
                    f"operation, not {rules!r}"
                )
        self._after, self._before = (
            {key: self._read(channels) for key, channels in (rules or {}).items()}
            for rules in (after, before)
        )
        self._wrong = dict(wrong or {})
        idle = idle if isinstance(idle, dict) else {"any": idle}
        self._idle = {key: self._read(channels) for key, channels in idle.items()}
        for key in [*self._after, *self._before, *self._wrong, *({*self._idle} - {"any"})]:
            if key not in known:
                raise ValueError(
                    f"{key!r} is no gate of Stim, and none of the classes "
                    f'"{GATE1}", "{GATE2}", "{RESET}", "{MEASURE}" and "{PARITY}"'
                )
        for key, p in self._wrong.items():
            if not isinstance(p, Real) or not 0 <= p <= 1:
                raise ValueError(f"wrong[{key!r}] must be a probability, not {p!r}")
        for channels in self._idle.values():
            for channel, size in channels:
                if size != 1 or channel.startswith("FLIP"):
                    raise ValueError(f"{channel} is no channel for an idle qubit")

    @staticmethod
    def _read(channels):
        """Pairs of a text and the number of qubits that the channel takes, 1 or 2."""
        result = []
        channels = [channels] if isinstance(channels, str) else channels
        if not isinstance(channels, (list, tuple)) or not all(isinstance(x, str) for x in channels):
            raise ValueError(
                'a channel is a text such as "DEPOLARIZE1(0.001)", or a list of several, not '
                f"{channels!r}"
            )
        for text in channels:
            text = text.strip()
            if not text:
                continue
            for size in 1, 2:
                try:
                    (op,) = stim.Circuit(
                        closed(text.replace("FLIP", "X_ERROR", 1) + " 0 1"[: 2 * size])
                    )
                except (ValueError, TypeError):
                    continue
                if stim.gate_data(op.name).produces_measurements:
                    raise ValueError(
                        f"{op.name} adds results of its own, and then the detectors of the circuit "
                        "would point to other measurements. Write it as a text with erase(p), which "
                        "counts them again: docs/noise.md"
                    )
                if _CLASS.get(op.name) == NOISE and len(op.targets_copy()) == size:
                    result.append((text, size))
                    break
            else:
                raise ValueError(
                    f"{text!r} is no channel: write a noise instruction of Stim without "
                    'its targets, such as "DEPOLARIZE1(0.001)"'
                )
        return result

    @property
    def written(self) -> Noise:
        """The same model as a text. The numbers of the channels are in it."""
        return _model(self._text())

    def _text(self) -> str:
        """A rule for every name, and after them one for every class."""
        keys = dict.fromkeys([*self._before, *self._wrong, *self._after])
        classes = [key for key in keys if key in _WORDS]
        names = [key for key in keys if key not in _WORDS]
        for both in (n for n, kind in _CLASS.items() if kind == MEASURE_RESET):
            # M ↦ ... would also be for the measurement of MR, and here it is only for M
            halves = ("M" + both[2:], both[1:])
            # and what is between the two is no noise of MR here
            own = (
                any(h in names for h in halves)
                or self._after.get(MEASURE)
                or self._before.get(RESET)
            )
            if own and both not in names and self._halves(both) == "":
                names.append(both)
        rules = []
        for name in sorted(names, key=lambda n: _CLASS[n] != MEASURE_RESET):
            kind = _CLASS[name]
            sizes = (
                ((GATE1, "(a)"), (GATE2, "(a, b)"), (GATE2, ""))
                if kind == ROTATION
                else ((kind, ""),)
            )
            for own, qubits in sizes:
                if own == GATE1 != kind and any(
                    size == 2 for r in (self._before, self._after) for _, size in r.get(name, ())
                ):
                    continue  # a rotation of one qubit cannot have this rule
                measure, reset = {MEASURE_RESET: (MEASURE, RESET)}.get(own, (own, own))
                rules.append(self._line(name, own, qubits, (name, measure), (name, reset)))
        rules += [self._line(_WORDS[kind], kind, "", (kind,), (kind,)) for kind in classes]
        idle = sorted(self._idle, key=lambda key: key == "any")  # it counts if no other key fits
        for k, key in enumerate(idle):
            kinds = {MEASURE_RESET: (MEASURE, RESET)}.get(
                _CLASS.get(key, ""), (_CLASS.get(key, ""),)
            )
            if any(kind in idle[:k] for kind in kinds):
                continue  # its class comes first, so it never counts
            during = "" if key == "any" else f" during {_WORDS.get(key, key)}"
            texts = [_text(text, size, "") for text, size in self._idle[key]]
            rules.append(f"idle{during} ↦ {', '.join(texts) or 'nothing'}")
        rules = rules[: len(rules) - rules[-1:].count("idle ↦ nothing")]
        text = " ; ".join(dict.fromkeys(r for r in rules if r))
        return f"noise Custom ≔ {text or 'wait ↦ nothing'}"

    def _line(
        self, where: str, kind: str, qubits: str, first: tuple[str, ...], last: tuple[str, ...]
    ) -> str:
        """The rule for a name or a class: its own channels, or else those of the class."""

        def of(rules: dict[str, Any], keys: tuple[str, ...]) -> Any:
            return next((rules[key] for key in keys if key in rules), None)

        before, wrong, after = (
            of(self._before, first),
            of(self._wrong, first),
            of(self._after, last),
        )
        channels = [*(before or ()), *(after or ())]
        flips = [text for text, _ in channels if text.startswith("FLIP")]
        if flips and (kind in (GATE1, GATE2) or where == "MPP"):
            raise ValueError(_flip(flips[0], where))
        if flips and kind == PARITY and where == "joint":
            where = "MXX, MYY, MZZ"
        two = any(size == 2 for _, size in channels)
        if two and kind not in (GATE2, PARITY):
            text = next(text for text, size in channels if size == 2)
            raise ValueError(f"{text} needs an operation on two qubits, and {where} is a {kind}")
        if any(text.startswith(("PAULI_CHANNEL_2", "II_ERROR")) for text, _ in channels):
            qubits = "(a, b)"
        if kind == PARITY and two and not qubits:
            qubits = "(a, b)"
        parts = [_text(text, size, "before") for text, size in before or ()]
        parts += [f"flip_result({_plain(wrong)})"] if wrong else []
        parts += [_text(text, size, "after") for text, size in after or ()]
        return f"{where}{qubits} ↦ {', '.join(parts) or 'nothing'}"

    def _halves(self, name: str) -> str:
        """Which half of a measure-reset has no rule, or "" if both have one."""
        rules = {*self._before, *self._wrong, *self._after}
        return next(
            (half for half in (MEASURE, RESET) if name not in rules and half not in rules), ""
        )

    def _missing(self, error: NoRule) -> str:
        name, kind = error.name, error.kind
        if kind == MEASURE_RESET:
            half = self._halves(name)
            where = "before" if half == MEASURE else "after"
            return (
                f"{name} is a measurement and a reset, and there is no rule for the {half}. If "
                f'it has no noise, say so: {where}={{"{half}": ""}}'
            )
        for rules in self._before, self._after:
            for text, size in rules.get(name, rules.get(kind, ())):
                if text.startswith("FLIP"):
                    return _flip(text, name)
                if size == 2:
                    return f"{text} needs an operation on two qubits, not {name} on another number"
        return (
            f"there is no rule for {name}, which is a {kind}. If it has no "
            f'noise, say so: after={{"{name}": ""}}'
        )


_WORDS = {GATE1: "gate₁", GATE2: "gate₂", RESET: "reset", MEASURE: "measure", PARITY: "joint"}


def _flip(channel: str, name: str) -> str:
    return (
        f"{channel} is the Pauli that a reset or a measurement in one basis notices, "
        f"and {name} is none: name the Pauli, such as Z_ERROR(0.01)"
    )


def _plain(p: float) -> str:
    """A number as the language writes it: 0.00001 and not 1e-05."""
    return str(Rate(exact(p)).expression)


def _text(channel: str, size: int, side: str) -> str:
    """An instruction of Stim, or FLIP, in the language of noise models."""
    flip = channel.startswith("FLIP")
    (op,) = stim.Circuit(closed(channel.replace("FLIP", "X_ERROR", 1) + " 0 1"[: 2 * size]))
    rates = [_plain(p) for p in op.gate_args_copy()] or ["0"]
    tag = f"[{op.tag}]" if op.tag else ""
    if flip or op.name.startswith("DEPOLARIZE"):
        kind = "flip" if flip else {1: "depolarize", 2: "depolarize₂"}[size]
        return f"{kind}{tag}({rates[0]}) {side}".strip()
    if size == 1:
        letters = op.name[0] if op.name.endswith("_ERROR") else "XYZ"
        parts = [f"{x} : {p}" for x, p in zip(letters, rates)]
    else:
        pairs = ["".join(pair) for pair in product("IXYZ", repeat=2)]
        pairs = pairs[:1] if op.name == "II_ERROR" else pairs[1:]
        parts = [
            f"{'·'.join(f'{x}({q})' for x, q in zip(pair, 'ab') if x != 'I') or 'I(a)'} : {p}"
            for pair, p in zip(pairs, rates)
        ]
    return f"{{{', '.join(parts)}}}{tag} {side}".strip()
