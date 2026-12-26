"""ScaLER with a given number of shots instead of a given time."""

from __future__ import annotations

from dataclasses import fields
from numbers import Integral
from typing import Any

from ..auto import Answer
from ..rare.estimate import Estimate
from ..rare.ladder import ladder
from ..rare.stratified import stratified
from .fitting import not_too_many, without_effect
from .Scaler import Scaler


class StratifiedScurveLERcalc(Scaler):
    """The logical error rate and the S-curve of a circuit, with a given number of shots.

    The strata (shots with the same number of faults) are measured step by step by
    :func:`scalerqec.rare.ladder`, down to the smallest number of faults that can fail, or sampled
    directly if this is not possible. Earlier versions extrapolated the curve instead.
    :class:`Scaler` does more: it also considers the other methods and checks the result, within a
    given time.

    Args:
        error_rate: Strength of uniform depolarizing noise (``SIDNoiseModel``), for calls without a
            ``pvalue``. 0 means the noise that is written in the circuit.
        sampleBudget: Number of shots in one run. The ladder needs some thousands, so it exceeds a
            smaller budget. What it took is printed.
        k_range, beta: Without effect.
        num_subspace: Number of strata between the sweet spot and saturation that are sampled for
            the curve.
        decoder: See :class:`scalerqec.decoding.Decoder`.
        seed: Makes the logical error rates reproducible. The strata for the curve depend on the
            time, too.
    """

    def __init__(
        self,
        error_rate: float = 0.0,
        sampleBudget: int = 10000,
        k_range: int | None = None,
        num_subspace: int = 12,
        beta: float | None = None,
        decoder: Any = None,
        *,
        seed: int | None = None,
    ) -> None:
        without_effect(k_range=k_range, beta=beta)
        if not (isinstance(sampleBudget, Integral) and sampleBudget >= 1):
            raise ValueError(
                f"sampleBudget must be a positive number of shots, not {sampleBudget!r}"
            )
        super().__init__(error_rate, num_subspaces_phase2=num_subspace, decoder=decoder, seed=seed)
        self._budget = int(sampleBudget)

    def calculate_LER_from_StabCode(
        self,
        qeccirc: Any,
        noise_model: Any,
        figname: str | None = None,
        titlename: str | None = None,
        savefigure: bool = False,
        repeat: int = 1,
    ) -> float:
        """The logical error rate of the memory experiment of a code with exactly this noise.

        Args:
            qeccirc: The code.
            noise_model: Any noise model. One that is attached to the code is not added to it.
            figname: Beginning of the names of the files, if ``savefigure`` is true.
            titlename: Title of the figures.
            savefigure: Whether to save the figures. Else they are shown on the screen, or in the
                notebook.
            repeat: Number of independent runs.
        """
        if savefigure and figname is None:
            raise ValueError("give a figname, the beginning of the names of the files")
        ler = super().calculate_LER_from_StabCode(
            qeccirc, noise_model, figname if savefigure else None, titlename, repeat
        )
        if not savefigure:
            import matplotlib.pyplot as plt

            figures = self._draw(plt.figure, titlename)
            plt.show()
            for figure in figures:
                plt.close(figure)
        return ler

    def _measure(self, seconds: float, method: str = "ladder", **options: Any) -> Answer:
        not_too_many(max(options.get("scales", (1.0,))) * self._experiment.total_rate)
        try:  # up to a third of the shots goes into strata above the ladder
            run = ladder(
                self._experiment,
                shots=max(1, 2 * self._budget // 3),
                seed=self._new_seed(),
                **options,
            )
        except ValueError:  # this circuit has no ladder, or there are too few shots for it
            run = stratified(self._experiment, shots=self._budget, seed=self._new_seed(), **options)
        values = {f.name: getattr(run, f.name) for f in fields(Estimate)} | {
            "details": run.details | {"seconds": {"pilots": 0.0, "main run": run.seconds}}
        }
        noise = getattr(self._experiment, "noise", "that of the experiment")
        return Answer(
            **values,
            reason=f"It took {run.shots} shots, and {self._budget} were allowed.",
            noise=noise,
            decoder=self._experiment.decoder.name,
        )

    def _sample_strata(self, known: Estimate, seconds: float) -> None:
        super()._sample_strata(known, max(0.2, 0.3 * known.seconds))
