"""Any input: a file, a circuit, an error model, a code, a program with a specification, with noise of its own or of a
noise model.

`experiment` turns it into something that all methods of `scalerqec.rare` can work on, or refuses it
with a sentence that says what to do.
"""

from __future__ import annotations

import difflib
import inspect
import os
import re
import sys
import warnings
from collections import Counter
from collections.abc import Callable
from numbers import Real
from typing import TYPE_CHECKING, Any

import stim

from . import _engine
from .decoding import Decoder, error_model_circuit
from .logical import Program
from .postselection import listed, renumbered
from .promised import PromiseBroken
from .rare.experiment import Experiment
from .sampling import circuit_text, for_stim
from .specified import Specified

if TYPE_CHECKING:
    from .feedback.program import Dynamic
    from .logicalq import Trial

LARGEST = 2e7  # operations: 200 bytes each, so 4 GB, and 5 microseconds, so 100 s
FEWER = (
    "Use fewer rounds: the logical error rate per round does not change after a few times d of them"
)
# What other simulators take for leakage or rotations, and Stim for nothing. (S[T] is a T gate here,
# too.)
# I_ERROR[round] is a mark for noise models, and nobody expects noise there
TAGGED = re.compile(r"(?mi)^\s*(?!I_ERROR\[round\])(II?_ERROR(?:\[[^]]*\])?|I\[(?:R_|U)[^]]*\])")
# what only a program with decisions has, see `scalerqec.language.clifford`
DECIDES = re.compile(
    r"(?m)^\s*((IF|WHILE|LET|DECODE|CALL|COUNT|SYNDROME|FAIL|DISCARD)\b|[a-z_]\w*(\[[^]]*\])?\s*=\s*[A-Z])"
)


def experiment(
    source: Any,
    p: float | None = None,
    *,
    noise: Any = None,
    decoder: Any = None,
    postselect: Any = (),
    workers: int = 1,
    unproved: bool = False,
    **options: Any,
) -> Experiment:
    """A noisy circuit with a decoder, ready for every method of `scalerqec.rare`.

    Args:
        source: A file (.stim, .dem or any other name), the text of a circuit or of an error model,
            a stim.Circuit, a stim.DetectorErrorModel, a StabCode, a program with decisions (made by
            `scalerqec.dynamic`, or its text with IF and WHILE), a program of `scalerqec.logicalq` with a
            specification, or such a program that runs many times, as in ``program.memory(rounds=20)``,
            or an Experiment, which is returned as it is.
        p: Short for noise=SIDNoiseModel(p), uniform depolarizing noise: DEPOLARIZE1(p) on every
            qubit of a gate or measurement, before it, and none for resets and idle qubits. The
            usual circuit-level noise of strength p is more than that: with SD6NoiseModel(0.001), a
            surface code with d = 3 fails 3.5 times as often as with p=0.001.
        noise: A noise model such as SI1000NoiseModel(0.001), *instead of* the noise in the circuit.
            Without `p` and `noise` the circuit must bring its noise.
        decoder: See `scalerqec.decoding.Decoder`. None: PyMatching if it suits the circuit (with
            correlations if there are heralds of erasures), else BP+OSD, as for color codes and
            qLDPC codes.
        postselect: What discards a shot, one of these or a list: the number of a detector (in a
            list), if it fires; the tag of some detectors, such as "flag", if any of them fires;
            "detectors" for all of them (but those with the tag "herald", which only report an
            error); the name of an observable, such as "L2", if the decoder
            predicts it wrongly; a function of the detection events (bool array shots x detectors)
            that returns one bool for every shot, if it is True; or a condition of
            `scalerqec.postselection`, such as more_than(1, "flag") or gap_below(10), if the decoder
            is not sure enough. The logical error rate is that of the other shots, for the other
            observables, and `kept` in the answer is their share.
        workers: Number of processes; for a program with decisions, of threads.
        unproved: A program of `scalerqec.logicalq`, a noise model or a decoder that has a specification
            is refused if it is not proved. With True it is used in spite of this, and the answer says
            so.
        options: For circuits with leakage or gates such as T: `transitions`, `leaked_one` and
            `max_active`, see `scalerqec.leakage.experiment`. For the text of a program with
            decisions: `functions` and `wait`, see `scalerqec.dynamic`.

    Raises:
        Unproved: If a program, its noise or its decoder has a specification that is not proved, except with
            ``unproved=True``.

    The attribute `noise` of the result says which noise is simulated.
    """
    postselect = listed(postselect)
    if p is not None and not (isinstance(p, Real) and 0 <= p <= 1):
        shown = repr(p) if isinstance(p, (Real, str)) else f"a {type(p).__name__}"
        raise ValueError(
            f"p must be a probability between 0 and 1, not {shown}. A noise model goes into noise=..."
        )
    if isinstance(source, Experiment):
        if (p, noise, decoder, postselect, workers, options) != (None, None, None, (), 1, {}):
            raise ValueError(
                "an Experiment brings its noise, decoder, post-selection and workers with it: give "
                "them when you build it"
            )
        return source
    if isinstance(source, Program):
        program, source = source, source.circuit()
        if not source.num_observables:
            raise ValueError(
                "this program has nothing to test: it has no block, or all its outcomes are random, "
                "such as those of a block in the state 0 that is measured in the basis X"
            )
        postselect = program.selected(source, postselect)
    if unproved:
        noise, decoder = _anyway(noise), _anyway(decoder)
    if (trial := _trial(source, options, unproved)) is not None and trial.decides:
        model, said = _noise_of(trial, p, noise)
        e = _decisions(trial.dynamic(), None, model, decoder, postselect, workers)
        e.noise, e.lines = said, trial.lines
        _not_proved(trial)
        return e
    if trial is not None:
        circuit, said = _specified(trial, p, noise)
        e = experiment(circuit, decoder=decoder, postselect=postselect, workers=workers)
        e.noise, e.lines = said, trial.lines
        if e.decoder.about_others and not isinstance(decoder, Decoder):
            _without_the_end(e.decoder, decoder, trial, lambda t: _specified(t, p, noise)[0])
        return e
    if (decides := _program(source, options)) is not None:
        return _decisions(decides, p, noise, decoder, postselect, workers)
    source, hint = _read(source), ""
    model = isinstance(source, stim.DetectorErrorModel)
    if p is not None or noise is not None:
        if model:
            raise ValueError(
                "an error model contains its noise: p and noise can only be given with a circuit"
            )
        if isinstance(source, str):
            try:
                source = stim.Circuit(for_stim(source))
            except ValueError:
                raise ValueError(
                    "noise models know only T gates and the instructions of Stim: write the noise "
                    "into this circuit"
                ) from None
    if model:
        said, observables = "the errors of the model", source.num_observables
        # a detector needs 600 to 800 bytes
        size = max(_length(source), 4 * source.num_detectors, observables)
        if not source.num_errors:
            raise ValueError(
                "the error model contains no errors: add lines such as error(0.001) D0 D1 L0"
            )
    else:
        said = "the noise in the circuit"
        if isinstance(source, stim.Circuit):
            plain = source
            source, said = _with_noise(plain, p, noise)
            if source.num_detectors != plain.num_detectors:  # the noise reports some of its errors
                postselect = renumbered(postselect, str(plain), str(source))
        text = circuit_text(source)
        try:
            info = _engine.circuit_info(text)
        except ValueError as error:
            raise ValueError(
                f"{error}. {FEWER}" if "too large" in str(error) else str(error)
            ) from None
        size, observables = info["operations"], info["observables"]
        if not info["clifford"]:
            source = text
        if tagged := TAGGED.search(text):
            hint = (
                f"{tagged[1]} does only what Stim does with it, because this tag means nothing "
                "here: write LEAKAGE(p) or R_X(a) for leakage and rotations"
            )
    if not observables:
        raise ValueError(
            "there is no logical observable, so nothing can fail: "
            + (
                "add L0 to the errors that flip it"
                if model
                else "say with OBSERVABLE_INCLUDE which measurements give the logical outcome"
            )
        )
    if size > LARGEST:
        raise ValueError(
            f"without loops, this has the size of {size:.1e} operations: preparing it would take "
            f"about {_duration(5e-6 * size)} and {2e-7 * size:.0f} GB of memory. {FEWER}"
        )
    extended = isinstance(source, str) and (info["leakage"] or not info["clifford"])
    if options and not extended:
        raise TypeError(_unknown(next(iter(options))))
    try:
        if extended:
            e = _extended(source, decoder, postselect, workers, options)
        else:
            if model:
                # only the model says into which parts its errors split
                decoder = decoder if isinstance(decoder, Decoder) else Decoder(source, decoder)
                source = error_model_circuit(source)
            e = Experiment(source, decoder, postselect=postselect, workers=workers)
    except MemoryError as error:
        raise ValueError(
            f"there is not enough memory to prepare this circuit and its decoder. {FEWER}"
        ) from error
    except ValueError as error:
        if not hint:
            raise
        raise ValueError(f"{error}. By the way, {hint}") from error
    if hint:
        warnings.warn(hint, stacklevel=2)
    if not e.keeps_quiet:
        warnings.warn(
            "the post-selection discards a shot in which no fault happens. A condition says which "
            "shots are discarded, not which ones are kept",
            stacklevel=2,
        )
    # Stim takes channels below 1e-16 for nothing, and there may be hundreds of them in one fault
    if not model and 0 < e.rates.max(initial=0) < 1e-13:
        raise ValueError(
            "all faults are less likely than 1e-13, which is too little for the error model that "
            "Stim makes for the decoder: ask for stronger noise, and use answer.at(scale)"
        )
    e.noise = said
    return e


def _program(source: Any, options: dict[str, Any]) -> Dynamic | None:
    """The program, if this is one with decisions, or None."""
    if (module := sys.modules.get("scalerqec.feedback.program")) and isinstance(
        source, module.Dynamic
    ):
        if options:
            raise TypeError(_unknown(next(iter(options))))
        return source
    if isinstance(source, (str, os.PathLike)):
        try:
            text = circuit_text(source)
        except (OSError, ValueError):
            return None  # `_read` says what is wrong
        if DECIDES.search(text):
            from .feedback import dynamic

            if unknown := options.keys() - {"functions", "wait"}:
                raise TypeError(_unknown(min(unknown)))
            return dynamic(text, **options)
    return None


def _anyway(x: Any) -> Any:
    """The same noise model or decoder, which is not refused if it has a specification without a proof."""
    module = sys.modules.get("scalerqec.logicalq")
    written = (Specified,) if module is None else (Specified, module.Noise)
    return x.compile(unproved=True) if isinstance(x, written) else x


def _doubtful(said: str) -> None:
    """Warns if the noise has a specification without a proof, where no answer names the noise."""
    if "NOT PROVED" in said:
        warnings.warn(f"the noise is {said}", stacklevel=4)


def _trial(source: Any, options: dict[str, Any], unproved: bool = False) -> Trial | None:
    """The experiment for a program with a specification, if this is one, or None."""
    logicalq = sys.modules.get("scalerqec.logicalq")
    if logicalq is None or not isinstance(source, (logicalq.Program, logicalq.Trial)):
        return None
    if options:
        raise TypeError(_unknown(min(options)))
    trial = source if isinstance(source, logicalq.Trial) else source.trial()
    if unproved:
        trial = logicalq.Trial(
            trial.program, trial.repeat, trial.observables, True, trial.detectors
        )
    return trial


def _without_the_end(
    made: Decoder, decoder: Any, trial: Trial, circuit: Callable[[Trial], stim.Circuit]
) -> None:
    """If a promise of the decoder is about the results of the program only, and not about the perfect checks after it:
    says which trial this is.
    """
    if trial.repeat > 1:
        return
    for some in dict.fromkeys((trial.observables, "X", "Z")):
        other = type(trial)(trial.program, 1, some, trial.unproved, ())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # it was said already
                alone = Decoder(circuit(other), decoder)
        except (ValueError, PromiseBroken):
            continue
        more = made.num_detectors - alone.num_detectors
        if more > 0 and not alone.about_others:
            only = f"observables={some!r}, ".replace("'", '"') if some is not None else ""
            made.advise(
                made.about_others,
                f"{more} of the {made.num_detectors} detectors are the perfect checks at the end. "
                f"{trial.program.name}.trial({only}detectors=()) leaves them out"
                + f", and is only about {some}̄" * (some in ("X", "Z") and some != trial.observables)
                + ".",
            )
            return


def _noise_of(trial: Trial, p: float | None, noise: Any) -> tuple[Any, str]:
    """The noise for a program with a specification, and what it is."""
    if p is None and noise is None:
        raise ValueError(
            f"{trial.name} is a program without noise: give a noise model, such as "
            "noise=SI1000NoiseModel(0.001)"
        )
    return _model(p, _anyway(noise) if trial.unproved else noise)


def _specified(trial: Trial, p: float | None, noise: Any) -> tuple[stim.Circuit, str]:
    """The circuit for a program with a specification, and what its noise is. What is around the program has no noise."""
    noise, said = _noise_of(trial, p, noise)
    circuit = trial.circuit(noise)
    _not_proved(trial)
    return circuit, said


def _not_proved(trial: Trial) -> None:
    """Warns if the specification of the program has no proof."""
    if trial.unproved and (why := trial.program.proof.missing):
        warnings.warn(
            f"THE SPECIFICATION OF {trial.program.name} IS NOT PROVED: {why}", stacklevel=4
        )


def _decisions(
    program: Dynamic, p: float | None, noise: Any, decoder: Any, postselect: tuple, workers: int
) -> Experiment:
    """An experiment for a program with decisions."""
    from .feedback.experiment import ProgramExperiment

    if postselect:
        raise ValueError(
            "a program with decisions says itself which shots do not count, with c.discard(when=...), "
            "or DISCARD IF in a text"
        )
    said = "the noise in the program"
    if p is not None or noise is not None:
        noise, said = _model(p, noise)
    e = ProgramExperiment(program, noise, decoder, threads=workers)
    texts = e.counting.reading.texts.values()
    if noise is not None and any(text.replaced for text in texts):
        said += ", INSTEAD of the noise in the program"
    if not e.total_rate and not any(text.noisy for text in texts):
        raise ValueError(
            "the program contains no noise: give p=0.001 for DEPOLARIZE1(0.001) before every gate and "
            "measurement, or a noise model, such as noise=SI1000NoiseModel(0.001)"
        )
    e.noise = said
    return e


def _length(model: stim.DetectorErrorModel) -> int:
    """The number of instructions without loops."""
    return sum(
        line.repeat_count * _length(line.body_copy()) + 1
        if isinstance(line, stim.DemRepeatBlock)
        else 1
        for line in model
    )


def _unknown(option: str) -> str:
    """What to say about an option that nothing knows: perhaps it is misspelt."""
    from .auto import logical_error_rate

    names = [*inspect.signature(logical_error_rate).parameters][1:-1] + ["unproved"]
    if close := difflib.get_close_matches(option, names, 1):
        return f"unknown option {option!r}: did you mean {close[0]}?"
    return (
        f"unknown option {option!r}: options are for circuits with leakage or non-Clifford gates, and "
        "for texts with decisions"
    )


def _extended(
    circuit: str, decoder: Any, postselect: tuple, workers: int, options: dict[str, Any]
) -> Experiment:
    """An experiment for a circuit with leakage or rotations."""
    from . import leakage

    if unknown := options.keys() - {"transitions", "leaked_one", "max_active"}:
        raise TypeError(
            f"unknown option {min(unknown)!r}: there are transitions, leaked_one and max_active"
        )
    if (memory := _lists(circuit)) > 200 * LARGEST:
        raise ValueError(
            f"the rotations of this circuit would need about {1e-9 * memory:.0f} GB of memory. "
            f"{FEWER}"
        )
    e = leakage.experiment(circuit, decoder, postselect=postselect, workers=workers, **options)
    # LEAKAGE(0) and the like are noise, and so is a small rotation, but not T
    if e.total_rate == 0:
        ideal = leakage._without_small_rotations(leakage.noiseless(circuit))
        if [line[1:] for line in leakage._instructions(circuit)] == [
            line[1:] for line in leakage._instructions(ideal)
        ]:
            raise ValueError(
                "the circuit contains no noise: write it into the circuit, such as X_ERROR(0.001) "
                "or LEAKAGE(0.001), because noise models know only T gates and the instructions of "
                "Stim"
            )
    return e


def _lists(circuit: str) -> float:
    """Bytes for the lists that tell every fault which later rotations it turns around: about 30 for
    each pair of a fault and a rotation at the same qubit (20 with a single qubit, 35 in a surface
    code).
    """
    from .leakage import ROTATIONS, _instructions

    times, rotations, faults = [1], Counter(), Counter()
    for _, name, _, arguments, targets in _instructions(circuit):
        if name[-1] == "{":
            times.append(times[-1] * int(name.split()[1]))
        elif name == "}":
            times.pop()
        elif name in ROTATIONS or arguments:
            kind, each = (
                (rotations, 1)
                if name in ROTATIONS
                else (faults, {"DEPOLARIZE1": 3, "DEPOLARIZE2": 15}.get(name, len(arguments)))
            )
            for q in targets:
                kind[q.strip("!XYZ*")] += each * times[-1]
    return 30 * sum(count * faults[q] / 2 for q, count in rotations.items())


def _read(source: Any) -> stim.Circuit | stim.DetectorErrorModel | str:
    """The circuit or error model; as text if only our engine can read the circuit."""
    if isinstance(source, (stim.Circuit, stim.DetectorErrorModel)):
        return source
    if hasattr(source, "construct_circuit") and not isinstance(source, type):
        source.construct_circuit()
        return source.stimcirc
    if callable(getattr(source, "memory", None)):  # scalerqec.QEC.CheckMatrices
        raise TypeError(
            "a code that is given by its check matrices needs a number of rounds: pass "
            "code.memory(rounds=...)"
        )
    try:
        text = circuit_text(source)
    except TypeError:
        raise TypeError(
            f"expected a circuit, an error model, a code or a file, not {type(source).__name__}"
        ) from None
    except UnicodeDecodeError:
        raise ValueError(f"{source} is not a text file, or not saved as UTF-8") from None
    except OSError as error:
        if error.errno is None:  # it has a sentence of its own
            raise
        raise type(error)(f"cannot read {source}: {error.strerror}") from None
    if not re.search(r"(?m)^\s*[^#\s]", text):
        raise ValueError("the circuit is empty")
    try:
        info = _engine.circuit_info(text)
    except ValueError as error:
        try:
            return stim.DetectorErrorModel(text)
        except (ValueError, IndexError) as other:
            reason = str(other if re.search(r"(?m)^\s*error\s*[\[(]", text) else error)
        if text == source and "\n" not in text.strip():  # it may be meant as a file
            reason += f", and there is no file with this name in {os.getcwd()}"
        raise ValueError(reason) from None
    try:
        return stim.Circuit(text)
    except ValueError as error:
        if info["leakage"] or not info["clifford"]:
            return text
        raise ValueError(str(error).splitlines()[0]) from None


def _with_noise(circuit: stim.Circuit, p: float | None, noise: Any) -> tuple[stim.Circuit, str]:
    """The circuit with the noise that was asked for, exactly once, and a description of it."""
    ideal = circuit.without_noise()
    if noise is None and p is None:
        if circuit == ideal:
            raise ValueError(
                "the circuit contains no noise: give p=0.001 for DEPOLARIZE1(0.001) before every "
                "gate and measurement, or a noise model, such as noise=SI1000NoiseModel(0.001)"
            )
        return circuit, "the noise in the circuit"
    noise, said = _model(p, noise)
    return noise.apply(ideal), said + ", INSTEAD of the noise in the circuit" * (ideal != circuit)


def _model(p: float | None, noise: Any) -> tuple[Any, str]:
    """The noise model that was asked for, and its name for the answer."""
    from .QEC.noisemodel import SIDNoiseModel, said

    noise = SIDNoiseModel if noise is None else noise
    if isinstance(noise, type) and p is not None:
        noise, p = noise(p), None
    if p is not None:
        raise ValueError("the noise model has its own strength: give either p or noise")
    if isinstance(noise, type) or not hasattr(noise, "apply"):
        raise TypeError(
            "noise must be a noise model, such as SI1000NoiseModel(0.001), not "
            f"{getattr(noise, '__name__', type(noise).__name__)}"
        )
    return noise, said(noise)


def _duration(seconds: float) -> str:
    for size, name in (
        (365.25 * 86400, "years"),
        (86400, "days"),
        (3600, "hours"),
        (60, "minutes"),
    ):
        if seconds >= 2 * size:
            number = seconds / size
            return f"{number:.0f} {name}" if number < 1000 else f"{number:.0e} {name}"
    return f"{seconds:.0f} s" if seconds >= 9.5 else f"{seconds:.1g} s"
