"""Stratified sampling without a curve, with a given number of shots."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np

from ..auto import experiment
from ..rare.estimate import Estimate
from ..rare.experiment import Experiment
from ..rare.stratified import stratified
from .fitting import mean_of, not_too_many, without_effect


class StratifiedLERcalc:
    """The logical error rate from shots with 0, 1, 2, ... faults, each number sampled for itself
    (strata).

    The logical error rate is the sum over n of P(n faults) times the fraction of failures among the
    shots with n faults. Few faults are common but fail rarely, many faults are rare but fail often.
    The shots are distributed so that the error of the sum is as small as possible, after a pilot
    run with 15 % of them. Nothing is assumed about strata without failures: they make the interval
    wider.

    This is :func:`scalerqec.rare.stratified` with the interface of older versions. Where failures
    are very rare it finds none, and then the rate is only known to be probably below `high`: use
    :class:`~scalerqec.Stratified.Scaler`.

    Args:
        error_rate: Strength of uniform depolarizing noise (``SIDNoiseModel``), for calls without a
            ``pvalue``. 0 means the noise that is written in the circuit.
        sampleBudget: Number of shots in one run.
        num_subspace: Without effect; the program finds the strata that matter by itself.
        decoder: See :class:`scalerqec.decoding.Decoder`.
        seed: Makes the results reproducible.

    Attributes:
        estimate: The last result, with its 95 % interval ``[low, high]`` and the ``strata``.
    """

    def __init__(
        self,
        error_rate: float = 0,
        sampleBudget: int = 10000,
        num_subspace: int | None = None,
        decoder: Any = None,
        *,
        seed: int | None = None,
    ) -> None:
        without_effect(num_subspace=num_subspace)
        if not (isinstance(error_rate, Real) and 0 <= error_rate <= 1):
            raise ValueError(f"error_rate must be a probability, not {error_rate!r}")
        if not (isinstance(sampleBudget, Integral) and sampleBudget >= 1):
            raise ValueError(
                f"sampleBudget must be a positive number of shots, not {sampleBudget!r}"
            )
        self._error_rate, self._budget, self._decoder = error_rate, int(sampleBudget), decoder
        self._seeds = np.random.SeedSequence(seed)
        self.estimate: Estimate | None = None

    def calculate_LER_from_file(
        self, filepath: Any, pvalue: float | None = None, repeat: int = 1
    ) -> float:
        """The logical error rate of a circuit.

        Args:
            filepath: A file, or anything else that :func:`scalerqec.auto.experiment` accepts.
            pvalue: Strength of uniform depolarizing noise. It replaces noise that is written in the
                circuit. None takes the ``error_rate`` of the constructor or, if that is 0, the
                noise in the circuit.
            repeat: Number of independent runs. The result is their mean.
        """
        return self._calculate(
            experiment(
                filepath,
                self._error_rate or None if pvalue is None else pvalue,
                decoder=self._decoder,
            ),
            repeat,
        )

    def calculate_LER_from_StabCode(self, qeccirc: Any, noise_model: Any, repeat: int = 1) -> float:
        """The logical error rate of the memory experiment of a code with exactly this noise.

        A noise model that is attached to the code is not added to it.
        """
        return self._calculate(
            experiment(qeccirc, noise=noise_model, decoder=self._decoder), repeat
        )

    def _calculate(self, e: Experiment, repeat: int) -> float:
        if repeat < 1:
            raise ValueError("repeat must be at least 1")
        not_too_many(e.total_rate)
        print(
            f"stratified sampling of {e.noise}, decoder {e.decoder.name}: {repeat} x "
            f"{self._budget} shots",
            flush=True,
        )
        runs = [
            stratified(e, shots=self._budget, seed=int(s))
            for s in self._seeds.spawn(1)[0].generate_state(repeat)
        ]
        self.estimate = runs[0] if repeat == 1 else mean_of(runs)
        print("  " + str(self.estimate).removeprefix("stratified: "))
        if repeat > 1:
            print(
                "  standard deviation of the single runs: "
                f"{np.std([run.ler for run in runs], ddof=1):.2e}"
            )
        self._ler = self.estimate.ler
        return self._ler
