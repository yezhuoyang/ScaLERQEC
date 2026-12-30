"""A test: a program, its noise and its decoder, and what is claimed about them.

    >>> memory = Test("Memory", circuit, SI1000NoiseModel(0.001), claims="P[fail] <= 1/100 by measure")
    >>> memory.measure(seconds=10)
    test Memory ⊨ ℙ[fail] ≤ 1/100 by measure   -- CONFIRMED: computed = 7.89·10⁻³
    -- fail ≔ L ≠ c: the observable L0 is not what the decoder answers, c
    -- .review says what was tested, print(…) shows the program

`Test.review` is one page for a person who has to decide whether to believe the number: what was tested, what counts as
a failure, how each number is known, and what one has to trust.

The same as a text, which `test` reads, and which ``print`` gives back::

    test Memory (d : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/100 for d ∈ {3, 5}, p = 1/1000 by measure ≔
      memory(surface_code(d), d)  |  SI1000(p)  |  pymatching

A claim is about one of these:

* ``ℙ[fail]``: the logical error rate. ``fail`` is ``L ≠ c``, an observable L at the end is not what the decoder answers, c. A program with
  ``if`` and ``while`` can also say it itself. Shots that are discarded do not count;
* ``ℙ[L ≠ x]``: another name for ``ℙ[fail]``, for a program with a specification in which ``(−1)^x ↦ (−1)^L`` is the only
  line that can fail. L is the result after the correction. It is refused for every other program;
* ``ℙ[kept]``: the share of the shots that are not discarded;
* ``ℙ[given up]``: the share of the shots in which a loop has reached its limit;
* ``𝔼[attempts]``: the mean of what the program counts with this name, over all shots, also the discarded ones;
* the value of a parameter at which ``ℙ[fail]`` is as large as something else, such as a pseudothreshold:
  ``ℙ[fail] = 2/3·p at p = 4·10⁻⁴ ± 5 %``.

It says ``≤``, ``≥``, ``lo ≤ … ≤ hi`` or ``= value ± error``. ``by measure`` says that a measurement is enough for it, and
``by paper [2208.05601, Table I]`` that a paper has published this number, with an error of 95 %. On a normal keyboard:
``P[fail] = 4e-5 +- 5% by measure``.

After a measurement, a claim is CONFIRMED if it is true for all of the measured 99.9 % interval, REFUTED if it is for none of
it, and else OPEN. None of these words is a proof: `theorem` is for that. All claims about one number can be decided at
once, also those that somebody makes after a look at it. The more
numbers a test has, and the more often it was measured, the wider this interval is: so all words that a `Test` ever says
are right together with a probability of 0.999.

`theorem` is for an assertion that you write yourself. For a memory, `forecast` says from samples how close both ends can be, and `memory_rate` finds them and the proof::

    rate = memory_rate(memory_program(SurfaceRound)(3, 3), SI1000, p="1/1000")
    rate.proof.check()   # Lean checks the code, the program, the noise, the decoder and the rate

`kept_rate` does the same for a program that prepares a state, and for the shots that are kept. `least_rate` finds a lower end for every decoder that reads the
results of the checks, also for one without a promise that gives an upper end, such as BP+OSD.
"""

from .forecasts import Forecast, forecast
from .run import Test, test
from .schemes.every_round import MemoryCurve, memory_curve
from .schemes.least import LeastRate, least_rate
from .schemes.memory import MemoryRate, memory_rate
from .schemes.preparation import KeptRate, kept_rate
from .syntax import Claim, Written
from .theorems import Theorem, theorem
from .words import CONFIRMED, OPEN, REFUTED, SURE, Outcome

__all__ = [
    "CONFIRMED",
    "OPEN",
    "REFUTED",
    "SURE",
    "Claim",
    "Forecast",
    "KeptRate",
    "LeastRate",
    "MemoryCurve",
    "MemoryRate",
    "Outcome",
    "Test",
    "Theorem",
    "Written",
    "forecast",
    "kept_rate",
    "least_rate",
    "memory_curve",
    "memory_rate",
    "test",
    "theorem",
]
