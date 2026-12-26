"""ScaLER: the logical error rate of a circuit, and the S-curve behind it.

Sort the shots of a circuit by the number n of faults. The noise decides only how often n faults
occur. How many of these shots fail, f(n) = P(failure | n faults), depends on the circuit and the
decoder. So

    logical error rate = sum over n of P(n faults) f(n),

and for all but the smallest n, f(n) is easy to measure, however rare failures are. Over n it is an
S-shaped curve.

:class:`Scaler` gives both. The number comes from :func:`scalerqec.auto.logical_error_rate`, which
tries plain Monte Carlo and the methods for rare failures on the circuit at hand, and lets the best
one run. One of them is the *ladder*: it measures f(n - 1) / f(n) step by step, from the n where
failures are frequent down to the smallest n that can fail. The curve is fitted to all strata (shots
with the same n) that were measured, and it is only a picture of them: nothing in the logical error
rate is extrapolated.

For comparison, the value that the curve gives if it is fitted only from the *sweet spot* upwards,
where about one shot in a hundred fails, is printed next to the other one. It can be wrong by a
large factor although the curve fits with R^2 = 0.99.

n counts the fault *events* that the decoder or an observable can notice. In a surface code that is
decoded by matching this is about half of all faults. (Two events can also hit the same place.)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from importlib.metadata import version
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import stim

from ..auto import MANY, Answer, _duration, experiment, logical_error_rate
from ..QEC.noisemodel import SIDNoiseModel
from ..rare.ansatz import _observables
from ..rare.classes import part_of
from ..rare.estimate import Estimate, poisson_weights
from ..rare.experiment import Experiment
from ..rare.strata import Run
from ..sampling import circuit_text
from .fitting import (
    NO_GRAPH,
    UNCOUNTED,
    Strata,
    count_chains,
    extrapolate,
    half_distance,
    is_graphlike,
    mean_of,
    not_measured,
    not_too_many,
    sample_strata,
)
from .profile import UNSURE, LERCurve, LERProfile, noise_factor, strength
from .scurve import ScurveModel

FOR_THE_CURVE = 0.1  # share of the time for strata that only the curve needs
# detectors and observables: for up to 1024 patterns of them, a profile is computed exactly
SMALL = 10


class Scaler:
    """The logical error rate of a circuit within a given time, and its S-curve.

    .. code-block:: python

        from scalerqec import Scaler, SurfaceCode, SI1000NoiseModel

        scaler = Scaler(time_budget=2)
        scaler.calculate_LER_from_StabCode(SurfaceCode(3), SI1000NoiseModel(0.001))
        print(scaler.estimate.low, scaler.estimate.high)

    The circuit can be anything that :func:`scalerqec.auto.experiment` accepts: a file, the text of
    a circuit, a stim.Circuit, an error model, a StabCode, or an Experiment with post-selection. The
    noise can be any noise.

    Args:
        error_rate: Strength p of uniform depolarizing noise (``SIDNoiseModel``), for calls that
            name no other. 0 means the noise that is written in the circuit.
        time_budget: Seconds for one call. A tenth is for the curve, the rest for the logical error
            rate: more time gives a smaller interval. To compile the circuit and to draw come on
            top.
        gamma: Where the sweet spot is, from which on strata are sampled for the curve: where 1 % /
            gamma of the shots fail.
        num_subspaces_phase2: Number of these strata, between the sweet spot and saturation.
        decoder: None takes PyMatching if it suits the circuit (with correlations if there are
            heralds, as for erasures), and BP+OSD otherwise. See
            :class:`scalerqec.decoding.Decoder`, also for everything else that is accepted.
        seed: Makes the random numbers of all calls reproducible. How many of them are used still
            depends on the time.
        workers: Number of processes. To start them can take some seconds, which come on top, too.

    Attributes:
        estimate: The last result, a :class:`scalerqec.auto.Answer`: the logical error rate with its
            95 % interval ``[low, high]``, the method and why it was chosen, the checks, and where
            the time went.
        extrapolation: What the curve would give if only the strata from the sweet spot upwards were
            known. None if there are too few of them for a fit.
    """

    def __init__(
        self,
        error_rate: float = 0.0,
        time_budget: float = 30,
        gamma: float = 1,
        num_subspaces_phase2: int = 12,
        decoder: Any = None,
        *,
        seed: int | None = None,
        workers: int = 1,
    ) -> None:
        if not (isinstance(error_rate, Real) and 0 <= error_rate <= 1):
            raise ValueError(f"error_rate must be a probability, not {error_rate!r}")
        if not (isinstance(time_budget, Real) and 0 < time_budget < np.inf):
            raise ValueError(
                f"time_budget must be a positive number of seconds, not {time_budget!r}"
            )
        if not (isinstance(num_subspaces_phase2, Integral) and num_subspaces_phase2 >= 1):
            raise ValueError(
                f"num_subspaces_phase2 must be a positive integer, not {num_subspaces_phase2!r}"
            )
        self._time_budget: float
        self._error_rate, self._time_budget, self._num_subspaces, self._decoder = (
            float(error_rate),
            float(time_budget),
            int(num_subspaces_phase2),
            decoder,
        )
        self._seeds, self._workers = np.random.SeedSequence(seed), workers
        self._gamma = 1.0
        self._forget()
        self.set_gamma(gamma)

    # Logical error rates

    def calculate_LER_from_file(
        self,
        filepath: Any,
        pvalue: float | None = None,
        codedistance: int | None = None,
        figname: str | None = None,
        titlename: str | None = None,
        repeat: int = 1,
        *,
        noise: Any = None,
    ) -> float:
        """The logical error rate of a circuit in a file, or given in any other way.

        It prints the result with its interval, and leaves it in ``estimate``.

        Args:
            filepath: The circuit.
            pvalue: Strength of uniform depolarizing noise. It *replaces* noise that is written in
                the circuit. None takes the ``error_rate`` of the constructor, or if that is 0, the
                noise in the circuit.
            codedistance: For titles, for a remark if fewer faults than expected can cause a
                failure, and for the beginning of the curve if the strata do not tell it. The
                logical error rate never depends on it.
            figname: Beginning of the names of three files: ``...final.pdf`` shows log(a / f - 1)
                over n, where a is the value at which f saturates, ``...final_Scurve.pdf`` shows
                f(n), and ``...iteration_log.json`` contains the numbers.
            titlename: Title of the figures.
            repeat: Number of independent runs, which share the time. The result is their mean, and
                their standard deviation is printed. The curve and the profile are those of the
                first run that measured strata.
            noise: A noise model such as SI1000NoiseModel(0.001), instead of ``pvalue``.
        """
        p = self._error_rate or None if pvalue is None and noise is None else pvalue
        return self._calculate(
            self._prepare(filepath, p, noise, codedistance), figname, titlename, repeat
        )

    def calculate_LER_from_StabCode(
        self,
        qeccirc: Any,
        noise_model: Any,
        figname: str | None = None,
        titlename: str | None = None,
        repeat: int = 1,
    ) -> float:
        """The logical error rate of the memory experiment of a stabilizer code.

        Args:
            qeccirc: The code. Its circuit is compiled and gets the noise of ``noise_model``, once:
                a noise model that is attached to the code is not added to it.
            noise_model: Any noise model with a method ``apply``.
            figname, titlename, repeat: As in :meth:`calculate_LER_from_file`.
        """
        return self._calculate(
            self._prepare(qeccirc, None, noise_model, getattr(qeccirc, "d", None) or None),
            figname,
            titlename,
            repeat,
        )

    def calculate_LER_curve_from_file(
        self,
        filepath: Any,
        p_values: Any,
        codedistance: int | None = None,
        *,
        decoder_reference_p: float = 0.001,
    ) -> LERCurve:
        """The logical error rates for uniform depolarizing noise of many strengths p, with
        intervals, from one measurement.

        It is :meth:`profile_from_file` for just these p. For other noise, use that method and
        ``curve(scale=...)``.
        """
        if decoder_reference_p is None:
            raise ValueError(
                "p_values mean uniform depolarizing noise, and its strength in the measurement is "
                "needed. For the noise in the circuit use profile_from_file(...).curve(scale=...)"
            )
        factors = noise_factor(p_values, self._reference(decoder_reference_p))
        return self._profile(filepath, codedistance, decoder_reference_p, None, factors).curve(
            p_values
        )

    def profile_from_file(
        self,
        filepath: Any,
        codedistance: int | None = None,
        *,
        decoder_reference_p: float | None = 0.001,
        noise: Any = None,
    ) -> LERProfile:
        """Measure f(n) well enough for noise from a hundredth to twenty times the strength in the
        measurement. (At most 4000 faults per shot: this is a limit for very large circuits.) A
        large code needs minutes for that. If the time is too short, an error says how much it
        takes.

        The decoder is made for the noise in the measurement and stays the same for every other
        strength. Far from it, a decoder that is made for the right strength can be better.

        Args:
            filepath: The circuit.
            codedistance: As in :meth:`calculate_LER_from_file`.
            decoder_reference_p: Strength p of uniform depolarizing noise in the measurement. It
                replaces noise that is written in the circuit. The profile then gives the logical
                error rate for every p. With None, the noise in the circuit is taken, and the
                profile gives it for every ``scale``, a factor for all rates.
            noise: A noise model, instead of ``decoder_reference_p``. The profile then knows
                ``scale``, too.
        """
        p = None if noise is not None else self._reference(decoder_reference_p)
        return self._profile(filepath, codedistance, p, noise)

    def get_profile(self) -> LERProfile:
        """The f(n) behind the last logical error rate, which give it for weaker and stronger noise,
        too.

        They were measured for one strength, so far from it the intervals are wide:
        :meth:`profile_from_file` measures for many. Where nothing was measured, the values are
        those of the curve, and the profile says so. Monte Carlo does not know f(n): if it gave the
        last logical error rate, the profile has the strata for the curve, which were measured in a
        tenth of the time, and its own, wider interval. For uniform noise the strength is given as
        p, for other noise as ``scale``, a factor for all rates.
        """
        if self._run is None:
            raise RuntimeError(
                "there is no profile before a measurement or a successful fit: call "
                "calculate_LER_from_file first"
            )
        return self._profile_of(self._run)

    # The S-curve

    def get_model(self) -> ScurveModel:
        """The curve.

        ``predict(n)`` gives f(n), and ``interval(n)`` its errors, if ``is_fitted``.
        """
        return self._model

    def set_gamma(self, gamma: float) -> None:
        """Move the sweet spot to the n where 1 % / gamma of the shots fail."""
        if not (isinstance(gamma, Real) and 0 < gamma < np.inf):
            raise ValueError(f"gamma must be a positive number, not {gamma!r}")
        self._gamma = float(gamma)
        self._fit()

    def get_iteration_log(self) -> list[dict]:
        """What the last run did, step by step, and how long it took."""
        return self._log

    # Single strata

    def parse_from_file(self, filepath: Any) -> None:
        """Compile a circuit with the noise ``error_rate`` for
        :meth:`calc_logical_error_rate_with_fixed_w`. The other methods do this by themselves.
        """
        self._prepare(filepath, self._error_rate or None, None)

    def calc_logical_error_rate_with_fixed_w(self, shots: int, w: int) -> float:
        """The fraction of failures among so many shots with exactly w faults that the decoder or an
        observable can notice.
        """
        if self._experiment is None:
            raise RuntimeError("call parse_from_file first")
        if not (isinstance(shots, Integral) and shots >= 1 and isinstance(w, Integral) and w >= 0):
            raise ValueError(
                f"shots must be a positive integer and w at least 0, not {shots!r} and {w!r}"
            )
        failures = Run(self._experiment, self._new_seed()).count(
            np.where(np.arange(w + 1) == w, shots, 0)
        )
        if self._mine:
            self._experiment.close()
        return float(failures[w] / shots)

    # How it works

    def _forget(self) -> None:
        self.estimate: Answer | None = None
        self._experiment: Experiment | None = None
        self._run: Answer | None = None  # the one with a spectrum, if there were several
        self._strata, self._saturation, self._graphlike = Strata(()), 0.5, True
        self._onsets: list[int] = []  # where the curve may begin
        self._expected: tuple[float, float] | None = None  # what is known about f there
        self._more: Estimate | None = None  # strata for the curve
        self._log: list[dict] = []
        self._fit()

    def _new_seed(self) -> int:
        return int(self._seeds.spawn(1)[0].generate_state(1)[0])

    def _prepare(
        self, source: Any, p: float | None, noise: Any, distance: int | None = None
    ) -> Experiment:
        """Compile a circuit, and forget the last one."""
        self._forget()
        if distance is not None and not (isinstance(distance, Integral) and distance >= 1):
            raise ValueError(f"codedistance must be a positive integer, not {distance!r}")
        self._distance = distance
        e = self._experiment = experiment(
            source, p, noise=noise, decoder=self._decoder, workers=self._workers
        )
        self._mine, self._p = e is not source, p  # an Experiment of the caller stays open
        if (
            isinstance(noise, SIDNoiseModel)
            and circuit_text(
                noise.__class__(noise.error_rate).apply(stim.Circuit(e.text).without_noise())
            )
            == e.text
        ):
            self._p = noise.error_rate
        self._num_detector, self._num_noise, self._silent = (
            e.model.num_detectors,
            _places(e.text),
            0,
        )
        if e.total_rate and e.cancels:  # with leakage, there is no table of what a fault flips
            flipped = np.unique(np.concatenate([e.table.bits, e.table.coin_bits, e.table.constant]))
            self._silent = e.table.observables - int((flipped >= e.table.detectors).sum())
        return e

    def _calculate(
        self, e: Experiment, figname: str | None, title: str | None, repeat: int
    ) -> float:
        if not (isinstance(repeat, Integral) and repeat >= 1):
            raise ValueError(f"repeat must be a positive integer, not {repeat!r}")
        # whatever is wrong with the name must be said before the run, not after it
        if figname is not None:
            figname = os.fspath(figname)
            log = Path(figname + "iteration_log.json")
            log.parent.mkdir(parents=True, exist_ok=True)
            is_new = not log.exists()
            log.open("a").close()
            if is_new:
                log.unlink()
        try:
            runs = [
                self._run_once((1 - FOR_THE_CURVE) * self._time_budget / repeat)
                for _ in range(repeat)
            ]
            # the most precise one would often be one with too many failures
            one = next((run for run in runs if run.spectrum is not None), runs[0])
            if one.method != "exact" and not e.postselect and e.total_rate:
                self._sample_strata(one, FOR_THE_CURVE * self._time_budget)
        finally:
            if self._mine:
                e.close()  # ends the worker processes
        self._learn(one)
        self.estimate = one if repeat == 1 else mean_of(runs)
        print(self._report(runs), flush=True)
        if figname is not None:
            self._save(figname, title)
        return self.estimate.ler

    def _measure(self, seconds: float, **options: Any) -> Answer:
        return logical_error_rate(
            self._experiment, rel_err=None, seconds=seconds, seed=self._new_seed(), **options
        )

    def _run_once(self, seconds: float, **options: Any) -> Answer:
        run = self._measure(seconds, **options)
        if self._silent:
            run.warnings += (
                f"no fault can flip {self._silent} of the "
                f"{self._experiment.model.num_observables} observables: this is the error rate of "
                "the others only",
            )
        if (missing := not_measured(run)) > UNSURE * run.ler > 0 and not any(
            "before all strata were measured" in w for w in run.warnings
        ):
            run.warnings += (
                "the time was over before all strata were measured: the others can add up to "
                f"{missing:.1e}, which is in the upper limit but not in the value",
            )
        self._log.append(
            {
                "step": "logical error rate",
                "method": run.method,
                "ler": run.ler,
                "low": run.low,
                "high": run.high,
                "shots": run.shots,
                "seconds": run.seconds,
                "seconds_for_pilots": run.details["seconds"]["pilots"],
            }
        )
        return run

    def _sample_strata(self, known: Estimate, seconds: float) -> None:
        """More strata, for the curve only. They never enter the logical error rate."""
        e = self._experiment
        self._saturation = 1 - 0.5 ** _observables(e)
        x = sample_strata(
            e, self._num_subspaces, self._often, self._saturation, seconds, self._new_seed(), known
        )
        self._more = x if any(s.shots for s in x.strata) else None  # there can be no time for any
        self._log.append(
            {
                "step": "strata for the curve",
                "faults": [s.n for s in x.strata if s.shots],
                "shots": [s.shots for s in x.strata if s.shots],
                "failures": [s.failures for s in x.strata if s.shots],
                "seconds": x.seconds,
            }
        )

    @property
    def _often(self) -> float:
        """The f(n) at the sweet spot."""
        return min(0.01 / self._gamma, self._saturation / 2)

    def _learn(self, run: Answer) -> None:
        """Fit the curve to everything that was measured."""
        e, self._run, distance = self._experiment, run, self._distance
        assert e is not None  # it has just been measured
        strata = self._strata = Strata.collect(run, self._more.strata if self._more else ())
        self._saturation = 1 - 0.5 ** _observables(e)
        if min(strata.failing, default=0) and not e.postselect:
            # without rare faults: if one is dangerous, that is another matter
            half = min(half_distance(part_of(e)), (distance + 1) // 2 if distance else NO_GRAPH)
            self._graphlike = is_graphlike(e)
            self._onsets = strata.onsets(half, self._graphlike)
            if self._graphlike:  # mostly the tables for that are there already
                self._expected = count_chains(e, self._onsets, 0.05 * self._time_budget)
        counted = [s for s in strata.direct_from(0).strata if s.shots]
        self._subspace_sample_used, self._subspace_LE_count = (
            {s.n: s.shots for s in counted},
            {s.n: s.failures for s in counted},
        )
        self._estimated_subspaceLER = {n: s.f for n, s in strata.best.items()}
        self._fit()

    def _start(self) -> int:
        """The first stratum that a curve is fitted to if it is to be extrapolated."""
        return self._strata.first_with(self._often) or 0

    def _no_curve(self) -> str:
        if self._experiment.postselect:
            return "with post-selection, f(n) falls again for many faults"
        if not self._strata.strata:
            return "f(n) was not measured"
        if not (failing := self._strata.failing):
            return "no failure was seen"
        if 0 in failing:
            return "shots without any fault fail, too"
        shots = sum(s.shots for s in self._strata.direct_from(0).strata)
        return (
            f"as far as it was measured{f', with {shots} shots' if shots else ''}, f(n) does not "
            "rise gradually from rare failures to saturation"
        )

    def _fit(self) -> None:
        """The curve, and the logical error rate that it would give if only the strata from the
        sweet spot upwards were known.
        """
        self._model = ScurveModel(gamma=self._gamma)
        self.extrapolation: Estimate | None = None
        if self._onsets:
            start, how = (
                self._start(),
                (self._onsets, self._gamma, self._saturation, self._graphlike, self._expected),
            )
            upper, self._model = self._strata.direct_from(start).fit(*how), self._strata.fit(*how)
            if upper.is_fitted:  # with a warning if that contradicts the measurement
                self.extrapolation = extrapolate(
                    upper, self._experiment.total_rate, self._strata.zeros, start, self._run
                )
                if self._graphlike and self._expected is None:
                    self.extrapolation.warnings += (UNCOUNTED,)
        self._sweet_spot = self._model.calculate_sweet_spot() if self._model.is_fitted else 0
        if self._run is not None:
            self._log = [step for step in self._log if step["step"] != "fit"]
            self._log.append(
                {
                    "step": "fit",
                    "is_fitted": self._model.is_fitted,
                    "parameters": self._model.get_params(),
                    "onset": self._model.t + 1,
                    "other_onsets": sorted(curve.t + 1 for curve in self._model.rivals),
                    "r_squared": self._model.r_squared,
                    "misfit": self._model.misfit,
                }
            )

    def _report(self, runs: list[Answer]) -> str:
        lines, curve, x = [str(self.estimate)], self._model, self.extrapolation
        if len(runs) > 1:
            lines.append(
                f"{len(runs)} runs, standard deviation "
                f"{np.std([run.ler for run in runs], ddof=1):.2g}"
            )
        few = [
            s
            for s in self._strata.strata
            if 0 < s.n < ((self._distance or 0) + 1) // 2 and s.low > 0
        ]
        if few:
            lines.append(
                f"note: {few[0].n} fault{'s' if few[0].n > 1 else ''} can cause a failure, in "
                f"{few[0].f:.2g} of the cases: fewer than one would expect for distance "
                f"{self._distance}"
            )
        if curve.is_fitted:
            others = sorted(x.t + 1 for x in (curve, *curve.rivals))
            range_ = f" ({others[0]} to {others[-1]} are possible)" if curve.rivals else ""
            lines.append(
                f"S-curve: onset n0 = {curve.t + 1}{range_}, sweet spot n = {self._sweet_spot}, "
                f"R^2 = {curve.r_squared:.4f}"
            )
        else:
            lines.append(f"no S-curve: {self._no_curve()}")
        if x is not None:
            more = "".join(f"; {w}" for w in x.warnings[1:])
            lines.append(
                f"for comparison only, extrapolated from the strata with n >= {self._start()}: "
                f"{x.ler:.2e} [{x.low:.1e}, {x.high:.1e}]{more}"
            )
        spent = [
            _duration(sum(step.get("seconds", 0) for step in self._log if step["step"] == name))
            for name in ("logical error rate", "strata for the curve")
        ]
        return "\n  ".join(
            [*lines, f"time: {spent[0]} for the logical error rate, {spent[1]} for the curve"]
        )

    # Profiles

    @staticmethod
    def _reference(p: float | None) -> float | None:
        if p is not None and not (isinstance(p, Real) and 0 < p < 0.75):
            raise ValueError(f"decoder_reference_p must lie between 0 and 3/4, not {p!r}")
        return p

    def _profile(
        self, source: Any, distance: int | None, p: float | None, noise: Any, factors: Any = None
    ) -> LERProfile:
        """Measure f(n) for noise with rates between the smallest and the largest of these factors.

        None is the range of `profile_from_file`.
        """
        e = self._prepare(source, p, noise, distance)
        not_too_many(e.total_rate)
        if factors is None:
            factors = np.minimum(
                (0.01, 20) if p is None else noise_factor((0.01 * p, min(20 * p, 0.7)), p),
                0.99 * MANY / max(e.total_rate, 1),
            )
        factors = [1.0, *(s for s in np.ravel(factors) if s > 0)]
        scales = tuple(dict.fromkeys([1.0, *np.geomspace(max(factors), min(factors), 5).tolist()]))
        methods = ["ladder", "stratified"]
        if e.sees.sum() + e.model.num_observables <= SMALL:
            methods.insert(0, "exact")
        end, refusals = time.perf_counter() + self._time_budget, []
        try:
            if e.postselect:
                raise ValueError(
                    "a profile cannot describe post-selection: use calculate_LER_from_file"
                )
            for method in methods:
                try:
                    run = self._run_once(
                        max(end - time.perf_counter(), 0.3 * self._time_budget),
                        scales=scales,
                        method=method,
                    )
                    break
                except ValueError as error:
                    refusals.append(str(error))
            else:
                raise ValueError(f"no profile was measured: {'; '.join(refusals)}")
        finally:
            if self._mine:
                e.close()
        self._learn(run)
        self.estimate = run
        needed = next((c.seconds for c in run.plan if c.method == "ladder" and c.refusal), None)
        if needed and not self._strata.failing:
            raise ValueError(
                "no failure was seen in this time, so a profile would say nothing: give a "
                f"time_budget of about {1.3 * needed:.0f} s"
            )
        print(self._report([run]))
        for s in sorted(scales):
            x, there = (
                f"scale = {s:.3g}" if self._p is None else f"p = {strength(s, self._p):.3g}",
                run.at(s),
            )
            print(f"  {x}: LER = {there.ler:.3g} [{there.low:.2g}, {there.high:.2g}]", flush=True)
        return self._profile_of(run)

    def _profile_of(self, run: Answer) -> LERProfile:
        e, curve = self._experiment, self._model
        about = {
            "noise": run.noise,
            "decoder": run.decoder,
            "decoder_reference_p": self._p,
            "decoder_policy": "fixed",
            "method": run.method,
            "warnings": list(run.warnings),
            "circuit_sha256": hashlib.sha256(e.text.encode()).hexdigest(),
            "num_detectors": self._num_detector,
            "num_noise": self._num_noise,
            "code_distance": self._distance,
            "model_parameters": curve.get_params(),
            "model_fitted": curve.is_fitted,
            "scalerqec_version": version("scalerqec"),
        }
        if e.postselect:
            raise ValueError("a profile cannot describe post-selection")
        # Monte Carlo does not know f(n), so only the strata for the curve are left
        source = run if run.spectrum is not None else self._more
        if source is None:
            raise ValueError(
                f"{run.method} does not measure f(n), so there is no profile: use profile_from_file"
            )
        reference = self._p if self._p and self._p < 0.75 else None
        return LERProfile.from_estimate(
            source, curve=curve if curve.is_fitted else None, reference_p=reference, metadata=about
        )

    # Files

    def _critical(self) -> tuple[int, int] | None:
        """The numbers of faults that 95 % of the logical errors come from, as far as f(n) is known."""
        if self._experiment.postselect or self._run.spectrum is None and self._more is None:
            return None
        profile = self.get_profile()
        share = np.cumsum(
            poisson_weights(self._experiment.total_rate, profile.num_noise)
            * profile.conditional_ler
        )
        return (
            tuple(np.searchsorted(share, share[-1] * np.array([0.025, 0.975])).tolist())
            if share[-1]
            else None
        )

    def _draw(self, new_figure: Callable, title: str | None) -> list:
        """The two figures: log(a / f - 1), and f."""
        from .figures import draw_scurve

        run, critical = self.estimate, self._critical()
        text = (
            f"logical error rate {run.ler:.3g} [{run.low:.2g}, {run.high:.2g}] by "
            f"{run.method}\n{run.noise}; {run.decoder}"
        )
        figures = [new_figure(figsize=(6.4, 4.8), layout="constrained") for _ in range(2)]
        for figure, logarithmic in zip(figures, (True, False)):
            draw_scurve(
                figure.subplots(),
                self._strata.best.values(),
                self._model,
                logarithmic=logarithmic,
                saturation=self._saturation,
                critical=critical,
                title=title or (f"d = {self._distance}" if self._distance else ""),
                text=text,
            )
        return figures

    def _save(self, figname: str, title: str | None) -> None:
        from matplotlib.figure import Figure  # it takes a second to load

        for figure, name in zip(self._draw(Figure, title), ("final.pdf", "final_Scurve.pdf")):
            figure.savefig(figname + name)
        run, critical, failing, curve = (
            self.estimate,
            self._critical(),
            self._strata.failing,
            self._model,
        )
        n = np.arange(1, 10_000)
        full = (
            curve.predict(n) >= 0.98 * self._saturation
            if curve.is_fitted
            else np.zeros(len(n), bool)
        )
        log = {
            "circuit_info": {
                "code_distance": self._distance,
                "error_rate": self._p,
                "noise": run.noise,
                "num_noise": self._num_noise,
                "num_detector": self._num_detector,
                "t": curve.t,
                "w_err": min(failing, default=None),
                "w_sat": int(n[np.argmax(full)]) if full.any() else None,
                "w_min": critical and critical[0],
                "w_max": critical and critical[1],
            },
            "model_info": {"gamma": self._gamma, "parameters": curve.get_params()},
            "final_results": {
                "ler": run.ler,
                "low": run.low,
                "high": run.high,
                "method": run.method,
                "warnings": run.warnings,
                "r_squared": curve.r_squared,
                "sweet_spot": self._sweet_spot,
                "extrapolated_ler": self.extrapolation and self.extrapolation.ler,
                "total_samples": run.shots,
            },
            "final_weight_distribution": {
                n: {
                    "samples": s.shots,
                    "le_count": s.failures,
                    "p_w": s.f,
                    "low": s.low,
                    "high": s.high,
                    "source": s.source,
                }
                for n, s in self._strata.best.items()
            },
            "iterations": self._log,
        }
        Path(figname + "iteration_log.json").write_text(
            json.dumps(log, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"  saved {figname}final.pdf, {figname}final_Scurve.pdf and {figname}iteration_log.json"
        )


def _places(text: str) -> int:
    """In how many places the noise acts. 0 if Stim cannot read the circuit."""

    def count(circuit: stim.Circuit) -> int:
        places = 0
        for x in circuit:
            if isinstance(x, stim.CircuitRepeatBlock):
                places += x.repeat_count * count(x.body_copy())
            elif x.gate_args_copy() and stim.gate_data(x.name).is_noisy_gate:
                places += len(x.target_groups())
        return places

    try:
        return count(stim.Circuit(text))
    except ValueError:
        return 0
