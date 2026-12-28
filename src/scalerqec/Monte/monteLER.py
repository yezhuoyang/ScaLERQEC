"""Logical error rates by plain Monte Carlo sampling.

Slow for rare failures, but it assumes nothing: use it to check the other methods. Shots come from
the exact sampler in :mod:`scalerqec.sampling` and are decoded by
:class:`scalerqec.decoding.Decoder`. A shot fails if any observable is predicted wrongly.

**Which noise is simulated.** Without a ``pvalue``, the noise that is written in the circuit; a
circuit without noise is refused. With a ``pvalue``, the uniform model
:class:`~scalerqec.QEC.noisemodel.SIDNoiseModel`: DEPOLARIZE1(pvalue) in front of every gate and
measurement, on each of its qubits. Noise that is written in the circuit is then *replaced*, and the
output says so.

**When sampling stops.** At the logical error number K = ``MIN_NUM_LE_EVENT``, or when a budget is
used up, whichever comes first. If this error happens in shot N, the estimate is (K - 1) / (N - 1):
the plain ratio K / N would be too large on average, by about 1 / K. If a budget ends the run, it is
errors / shots. Both are unbiased; with a time limit, as long as shots that fail do not take longer
to decode. The 95 % intervals are exact (Clopper-Pearson, or its counterpart for a fixed number of
errors), also when no error was seen.
"""

from __future__ import annotations

import os
import time
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import sinter
import stim
from scipy.special import betaincinv

from ..decoding import Decoder
from ..QEC.noisemodel import NoiseModel, SIDNoiseModel, said
from ..QEC.qeccircuit import StabCode
from ..rare.estimate import Z95, Estimate, binomial_interval, doubts
from ..rare.experiment import Experiment
from ..rare.monte_carlo import monte_carlo
from ..sampling import CircuitLike, circuit_text, clifford_circuit


def with_noise(circuit: CircuitLike, pvalue: float | None) -> tuple[CircuitLike, str]:
    """The circuit to simulate and a description of its noise, by the rules at the top of this
    module.
    """
    text = circuit_text(circuit)
    written = clifford_circuit(text, "MonteLERcalc")
    noiseless = written.without_noise()
    if pvalue is None:
        if noiseless == written:
            raise ValueError(
                "the circuit contains no noise: give a pvalue, the strength of SIDNoiseModel"
            )
        return text, "the noise in the circuit"
    instead = "" if noiseless == written else ", INSTEAD of the noise in the circuit"
    noise = SIDNoiseModel(pvalue)
    return noise.apply(noiseless), noise.said + instead


def _whole(name: str, value: Any, least: int) -> int:
    """A number of shots or errors, also if it is written as 1e6."""
    if not (isinstance(value, Real) and value >= least and value % 1 == 0):
        raise ValueError(f"{name} must be a whole number and at least {least}, not {value!r}")
    return int(value)


def count_logical_errors(
    circuit: CircuitLike, num_shots: int, decoder: Any = None, *, seed: int | None = None
) -> int:
    """The number of shots, out of ``num_shots``, in which any observable is predicted wrongly.

    Args:
        circuit: A circuit with noise, detectors and observables.
        num_shots: Number of shots to sample.
        decoder: What :class:`scalerqec.decoding.Decoder` accepts. None: PyMatching if it suits the
            circuit, otherwise BP+OSD.
        seed: Makes the result reproducible.
    """
    if not (shots := _whole("num_shots", num_shots, 0)):
        return 0
    fresh = int(np.random.SeedSequence(seed).generate_state(1, np.uint64)[0])
    return int(
        monte_carlo(Experiment(circuit, decoder), shots=shots, seed=fresh).details["failures"]
    )


class MonteLERcalc:
    """Monte Carlo estimates of logical error rates, for circuits, files and stabilizer codes.

    Every method returns the logical error rate, prints a summary, and leaves the whole result in
    ``estimate``: an :class:`~scalerqec.rare.estimate.Estimate` with the 95 % interval ``[low,
    high]``, the number of shots, warnings, and in ``details`` the numbers behind the estimate.

    With ``repeat=r`` the whole estimate is made r times with fresh random numbers, so it costs r
    times as much. The logical error rate is then the mean over the runs, the interval belongs to
    all their shots together, and ``estimate.details["spread"]`` is the standard deviation of the
    single runs.

    Args:
        time_budget: Seconds of sampling for one call, shared equally by its repeated runs. No limit
            by default.
        samplebudget: Largest number of shots in one run.
        MIN_NUM_LE_EVENT: A run stops at this logical error; at least 3.
        decoder: By default PyMatching if it suits the circuit, otherwise BP+OSD. Or one of the
            names "pymatching", "correlated", "correlated_by_basis", "bposd" and "certified", a
            function that builds a decoder from a stim.DetectorErrorModel, a sinter.Decoder, or an
            object with ``decode_batch``; see :class:`scalerqec.decoding.Decoder`.
        seed: Makes every call reproducible. Calls with the same seed use the same random numbers,
            so their errors are not independent: a curve of points with one seed can lie too high or
            too low as a whole.
        workers: Number of processes. One by default, except that ``calculate_LER_from_file_sinter``
            then uses all cores. Scripts that call this method, or that define the decoder
            themselves, must be protected by ``if __name__ == "__main__":``, as for all of Python's
            multiprocessing.
    """

    def __init__(
        self,
        time_budget: float | None = None,
        samplebudget: int = 100000,
        MIN_NUM_LE_EVENT: int = 20,
        decoder: Any = None,
        *,
        seed: int | None = None,
        workers: int | None = None,
    ) -> None:
        if time_budget is not None and not time_budget > 0:
            raise ValueError("time_budget must be positive")
        self._time_budget = time_budget
        self._samplebudget = _whole("samplebudget", samplebudget, 1)
        # one or two say almost nothing about their rate
        self._errors_wanted = _whole("MIN_NUM_LE_EVENT", MIN_NUM_LE_EVENT, 3)
        self._decoder = decoder
        self._seed = seed
        self._workers = workers
        self.estimate: Estimate | None = None

    def calculate_LER_from_file(
        self,
        samplebudget: int | None,
        filepath: str | os.PathLike[str],
        pvalue: float | None = None,
        repeat: int = 1,
    ) -> float:
        """The logical error rate of a circuit in a Stim file.

        Args:
            samplebudget: Largest number of shots in one run; None takes the value given to the
                constructor.
            filepath: The file.
            pvalue: Strength of the noise (``SIDNoiseModel``). It replaces noise that is written in
                the file. None simulates the file as it is.
            repeat: Number of independent runs.
        """
        return self._sample(
            *with_noise(Path(filepath), pvalue),
            self._budget(samplebudget),
            repeat,
            self._time_budget,
        )

    # The older name of a second implementation. Both use the same sampler now.
    calculate_LER_from_my_random_sampler = calculate_LER_from_file

    def calculate_LER_from_stim_circuit(
        self, stim_circuit_str: CircuitLike, samplebudget: int | None = None, repeat: int = 1
    ) -> float:
        """The logical error rate of a circuit with the noise that is written in it: any noise that
        Stim knows.

        Args:
            stim_circuit_str: The text of the circuit, or a stim.Circuit.
            samplebudget: Largest number of shots in one run; None takes the value given to the
                constructor.
            repeat: Number of independent runs.
        """
        return self._sample(
            *with_noise(stim_circuit_str, None),
            self._budget(samplebudget),
            repeat,
            self._time_budget,
        )

    def calculate_LER_from_StabCode(
        self, qeccirc: StabCode, noise_model: NoiseModel | None = None, repeat: int = 1
    ) -> float:
        """The logical error rate of the memory experiment of a stabilizer code.

        Args:
            qeccirc: The code. Its circuit is compiled and gets the noise of ``noise_model``, once:
                a noise model that is attached to the code is not added to it.
            noise_model: Any noise model with a method ``apply``; None takes the one attached to the
                code.
            repeat: Number of independent runs.
        """
        noise_model = qeccirc.noisemodel if noise_model is None else noise_model
        if noise_model is None:
            raise ValueError("give a noise_model, or attach one to the code")
        qeccirc.construct_circuit()
        assert qeccirc.stimcirc is not None
        noisy = noise_model.apply(qeccirc.stimcirc.without_noise())
        noise = said(noise_model)
        return self._sample(noisy, noise, self._budget(None), repeat, self._time_budget)

    def calculate_LER_with_time_budget(
        self, time_budget: float, filepath: str | os.PathLike[str], pvalue: float | None = None
    ) -> dict[str, Any]:
        """The best estimate that a given time allows, for a circuit in a file.

        ``samplebudget`` does not apply.

        Args:
            time_budget: Seconds of sampling. The set-up comes on top, and the batch of shots that
                is running when the time is over is completed.
            filepath: The file.
            pvalue: As in :meth:`calculate_LER_from_file`.

        Returns:
            A dictionary with ``ler``, its 95 % interval ``low`` and ``high``, ``le_count`` (logical
            errors), ``samples_used`` (shots), ``time_elapsed``, and ``budget_exhausted``: True if
            the time ran out before ``MIN_NUM_LE_EVENT`` logical errors were seen.
        """
        if not time_budget > 0:
            raise ValueError("time_budget must be positive")
        ler = self._sample(*with_noise(Path(filepath), pvalue), None, 1, time_budget)
        result = self._result()
        errors, shots = result.details["failures"], result.details["kept"]
        return {
            "ler": ler,
            "low": result.low,
            "high": result.high,
            "le_count": errors,
            "samples_used": shots,
            "time_elapsed": result.seconds,
            "budget_exhausted": errors < self._errors_wanted,
        }

    def calculate_LER_from_file_sinter(
        self,
        samplebudget: int | None,
        filepath: str | os.PathLike[str],
        pvalue: float | None = None,
        repeat: int = 1,
    ) -> float:
        """The same estimate as :meth:`calculate_LER_from_file` with the sampler of Stim and the
        processes of sinter.

        This is an independent check of the sampler. sinter stops near a number of errors, but not
        exactly at it, which would bias the estimate. Therefore a short run of our own sampler
        chooses the number of shots, enough for about ``MIN_NUM_LE_EVENT`` logical errors and at
        most ``samplebudget``, and sinter takes exactly this number, ``repeat`` times. The arguments
        are those of :meth:`calculate_LER_from_file`.
        """
        if self._time_budget is not None:
            raise ValueError(
                "sinter has no time limit: use calculate_LER_from_file, or no time_budget"
            )
        budget = self._budget(samplebudget)
        circuit, noise = with_noise(Path(filepath), pvalue)
        experiment = Experiment(circuit, self._decoder)
        self._announce(noise, experiment.decoder, budget, repeat, None)
        pilot = monte_carlo(
            experiment,
            failures=max(3, self._errors_wanted // 4),
            shots=budget,
            seed=int(self._seeds(1)[0]),
        )
        shots = (
            budget if pilot.ler == 0 else min(budget, int(np.ceil(self._errors_wanted / pilot.ler)))
        )
        start, text = time.perf_counter(), stim.Circuit(experiment.text)
        results = sinter.collect(
            num_workers=self._workers or os.cpu_count() or 1,
            tasks=[
                sinter.Task(circuit=text, decoder="scalerqec", json_metadata={"run": run})
                for run in range(repeat)
            ],
            max_shots=shots,
            custom_decoders={"scalerqec": _ForSinter(experiment.decoder)},
        )
        seconds = time.perf_counter() - start
        runs = []
        for r in results:
            wrong = r.errors + r.discards  # `_ForSinter` discards the shots without an answer
            experiment.decoder.counts.update(shots=r.shots, silent=r.discards)
            runs.append(
                Estimate(
                    wrong / r.shots,
                    *binomial_interval(wrong, r.shots),
                    method="sinter",
                    shots=r.shots,
                    decodes=r.shots,
                    details={"failures": wrong, "kept": r.shots},
                )
            )
        return self._finish(runs, noise, experiment, seconds)

    def calculate_standard_error(self) -> float:
        """The standard error of the last logical error rate: half the width of its 95 % interval,
        divided by 1.96.

        With many logical errors this is the usual sqrt(p (1 - p) / shots). Unlike the usual formula
        it does not become zero when no error was seen. If `repeat` runs ended after a few logical
        errors each, their mean scatters more than that, and the standard error is the one of this
        mean.
        """
        return self._result().std_err

    def get_sample_used(self) -> int:
        """The number of shots behind the last estimate, over all repeated runs."""
        return int(self._result().details["kept"])

    def _result(self) -> Estimate:
        if self.estimate is None:
            raise RuntimeError("nothing has been sampled yet")
        return self.estimate

    def _seeds(self, runs: int) -> np.ndarray:
        return np.random.SeedSequence(self._seed).generate_state(runs, np.uint64)

    def _budget(self, samplebudget: int | None) -> int:
        return (
            self._samplebudget if samplebudget is None else _whole("samplebudget", samplebudget, 1)
        )

    def _announce(
        self, noise: str, decoder: Decoder, budget: int | None, repeat: int, seconds: float | None
    ) -> None:
        if repeat < 1:
            raise ValueError("repeat must be at least 1")
        limits = [f"{self._errors_wanted} logical errors"]
        limits += [] if budget is None else [f"{budget} shots"]
        limits += [] if seconds is None else [f"{seconds:g} s"]
        runs = f"{repeat} runs, each" if repeat > 1 else "one run"
        print(
            f"Monte Carlo of {noise}, decoder {decoder.name}: {runs} up to {' or '.join(limits)}",
            flush=True,
        )

    def _sample(
        self,
        circuit: CircuitLike,
        noise: str,
        budget: int | None,
        repeat: int,
        time_budget: float | None,
    ) -> float:
        wanted, runs = self._errors_wanted, []
        with Experiment(circuit, self._decoder, workers=self._workers or 1) as experiment:
            seconds = None if time_budget is None else time_budget / max(1, repeat)
            self._announce(noise, experiment.decoder, budget, repeat, seconds)
            start = time.perf_counter()
            for seed in self._seeds(repeat):
                run = monte_carlo(
                    experiment, failures=wanted, shots=budget, seconds=seconds, seed=int(seed)
                )
                # count up to the last logical error, not to the end of its batch
                if "stopped_at" in run.details:
                    run.details = {
                        "failures": run.details["stopped_after"],
                        "kept": run.details["stopped_at"],
                    }
                runs.append(run)
            return self._finish(runs, noise, experiment, time.perf_counter() - start)

    def _finish(
        self, runs: list[Estimate], noise: str, experiment: Experiment, seconds: float
    ) -> float:
        """Combine the runs into `estimate` and print it."""
        errors, shots = (sum(run.details[key] for run in runs) for key in ("failures", "kept"))
        # the only average that is unbiased whatever ended the runs
        ler = float(np.mean([run.ler for run in runs]))
        low, high = binomial_interval(errors, shots)
        # the number of errors was fixed, not of shots
        fixed = runs[0].method == "monte_carlo" and errors == len(runs) * self._errors_wanted
        if fixed:
            high = float(betaincinv(errors, shots - errors, 0.975)) if shots > errors else 1.0
        # With MIN_NUM_LE_EVENT of only a few, the mean over runs can lie outside the interval of
        # the pooled counts.
        low, high = min(low, ler), max(high, ler)
        error = (high - low) / (2 * Z95)
        # the mean over runs scatters more than the pooled counts: the variance of a run is about
        # ler^2 (1 - ler) / (errors - 2)
        if fixed:
            error = max(
                error, float(ler * np.sqrt((1 - ler) / (len(runs) * (self._errors_wanted - 2))))
            )

        details: dict[str, Any] = {
            "failures": errors,
            "kept": shots,
            "noise": noise,
            "runs": [run.ler for run in runs],
        }
        print(
            f"  LER = {ler:.3e}, 95 % interval [{low:.2e}, {high:.2e}]: {errors} logical errors in "
            f"{shots} shots, {seconds:.1f} s"
        )
        if len(runs) > 1:
            details["spread"] = float(np.std(details["runs"], ddof=1))
            print(f"  standard deviation of the single runs: {details['spread']:.2e}")
        warnings = (
            []
            if errors
            else [
                "no logical error was seen: the rate is probably below `high`, and more is not known"
            ]
        )
        table, decoder = experiment.table, experiment.decoder
        which = f"of the {decoder.counts['shots']:,} shots that it had to decode"
        warnings += doubts(decoder, decoder.counts, which)
        if decoder.promised and runs[0].method == "sinter":
            warnings.append(
                f"nobody has looked whether {decoder.name} keeps its promises ({decoder.promised}): sinter "
                "runs it in other processes. The function monte_carlo does look"
            )
        flipped = np.unique(np.concatenate([table.bits, table.coin_bits, table.constant]))
        silent = table.observables - int((flipped >= table.detectors).sum())
        if silent == table.observables:
            warnings.append("no fault can flip an observable")
        elif silent:
            warnings.append(
                f"no fault can flip {silent} of the {table.observables} observables: this is the "
                "error rate of the others only"
            )
        for warning in warnings:
            print(f"  warning: {warning}")
        drawn, decodes = sum(run.shots for run in runs), sum(run.decodes for run in runs)
        self.estimate = Estimate(
            ler,
            low,
            high,
            runs[0].method,
            error,
            drawn,
            decodes,
            seconds,
            warnings=tuple(warnings),
            details=details,
        )
        return ler


class _ForSinter(sinter.Decoder, sinter.CompiledDecoder):
    """Lets the processes of sinter use the same decoder as the rest of this package."""

    def __init__(self, decoder: Decoder) -> None:
        self.decoder = decoder

    def compile_decoder_for_dem(self, *, dem: stim.DetectorErrorModel) -> _ForSinter:
        return self  # it is already compiled for the circuit

    def decode_shots_bit_packed(self, *, bit_packed_detection_event_data: np.ndarray) -> np.ndarray:
        predicted = self.decoder(bit_packed_detection_event_data)
        silent = self.decoder.silent(bit_packed_detection_event_data)
        # with one more byte, sinter discards the shots for which it is not zero
        return np.c_[predicted, silent.astype(np.uint8)] if silent.any() else predicted
