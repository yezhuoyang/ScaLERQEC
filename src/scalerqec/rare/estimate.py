"""Results with honest error bars."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

# scipy.stats would take a second to load
from scipy.special import betaincinv, gammaincinv, gammaln, ndtr, ndtri, pdtrc, stdtrit

if TYPE_CHECKING:
    from ..decoding import Decoder

Z95 = float(ndtri(0.975))
# of the logical error rate: so much of what was not measured can be in the upper limit alone. If it
# can be more, a warning says so
UNMEASURED = 0.1
NOTHING_SEEN = "no failure was seen: only the upper limit means something"  # a warning
# a tail of this shape (see `next_one`) makes the results of runs of the usual length unreliable
HEAVY = 0.7
# so many of the islands of the ladder should carry half of the result, see `carriers`
CARRIERS = 1.5


def poisson_tail(n: int | np.ndarray, rate: float) -> np.ndarray:
    """P(N > n) for a Poisson variable N with mean `rate`."""
    return pdtrc(n, rate) if rate > 0 else np.zeros(np.shape(n))


def sensible(scales: Sequence[float] = (1.0,), *, seed: int = 0, **limits: float | None) -> None:
    """Refuse nonsense that would end in a strange error or, because a time that is not a number is
    never over, not at all.
    """
    if not (isinstance(seed, (int, np.integer)) and seed >= 0):
        raise ValueError(f"seed must be an integer that is not negative, not {seed!r}")
    if not len(scales) or not all(0 < s < np.inf for s in scales):
        raise ValueError(
            "scales must be positive factors for all rates of the noise, at least one, not "
            f"{scales!r}"
        )
    for name, limit in limits.items():
        if limit is not None and not limit > 0:
            raise ValueError(f"{name} must be positive, not {limit!r}")


def poisson_weights(rate: float, top: int) -> np.ndarray:
    """P(N = n) for n = 0 ... top and a Poisson variable N with mean `rate`."""
    n = np.arange(top + 1)
    if rate == 0:
        return (n == 0).astype(float)
    return np.exp(n * np.log(rate) - rate - gammaln(n + 1))


def poisson_top(rate: float, mass: float) -> int:
    """The smallest n with P(N > n) <= mass, for mass >= 1e-300."""
    return int(
        np.argmax(
            poisson_tail(np.arange(int(rate + 40 * np.sqrt(rate) + 200)), rate) <= max(mass, 1e-300)
        )
    )


def binomial_interval(failures: int, shots: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval for a probability."""
    tail = (1 - level) / 2
    low = betaincinv(failures, shots - failures + 1, tail) if failures else 0.0
    high = betaincinv(failures + 1, shots - failures, 1 - tail) if failures < shots else 1.0
    return float(low), float(high)


def gamma_interval(
    mean: float, variance: float, more: float = 0.0, df: float = np.inf
) -> tuple[float, float]:
    """95 % interval for a sum of weighted counts (Fay and Feuer, Statistics in Medicine 16, 791,
    1997).

    `more` is what one more count could have added to the sum: it is all that is left when nothing
    was counted, and for equal weights the interval is the exact one for a Poisson variable. If the
    variance was itself estimated, from `df` + 1 groups, it is increased as in Student's t. Where a
    few of the groups carry the sum, only these tell how much it varies: their number is (sum of
    x)^2 / (sum of x^2).
    """
    if np.isfinite(df) and mean > 0:
        df = max(1.0, 1 / (1 / (df + 1) + variance / mean / mean) - 1)
    # so much are equal counts worth that give this mean and this variance
    equal = variance / mean if mean > 0 else np.inf
    variance = variance * (student(df) / Z95) ** 2
    # the variance may come from what could have been seen, and the mean from far less: then `equal`
    # says nothing
    more = max(more, min(equal, np.sqrt(variance)))
    low = (
        gammaincinv(mean**2 / variance, 0.025) * variance / mean
        if mean > 0 and variance > 0
        else mean
    )
    # `more` can be so large that its square is none of the floating-point numbers
    unit = max(mean, more) or 1.0
    mean, variance = (mean + more) / unit, variance / unit / unit + (more / unit) ** 2
    high = (
        gammaincinv(mean**2 / variance, 0.975) * variance / mean
        if mean > 0 and variance > 0
        else mean
    ) * unit
    return float(low), float(high)


def next_one(largest: np.ndarray, number: int) -> tuple[float, float]:
    """How large the next value is on average that exceeds all others, and the shape s of their
    tail: x^(-1 / s) values are larger than x.

    Given are the `largest` of `number` positive values. The mean logarithm of the largest ones over
    the next smaller one tells the shape (Hill's estimator). It is drawn towards 0.5, as if ten more
    values had shown that, and results are doubtful above about 0.7, as in Pareto smoothed
    importance sampling (Vehtari et al., arXiv:1507.02646). It counts as 0.9 at most, because no
    real tail goes on for ever.
    """
    x = np.sort(largest[largest > 0])[::-1]
    k = int(min(len(x) - 1, 0.2 * number, 3 * np.sqrt(number)))
    shape = (np.log(x[:k] / x[k]).sum() + 5) / (k + 10) if k > 0 else 0.5
    return (float(x[0] / (1 - min(shape, 0.9))) if len(x) else 0.0), float(shape)


def student(df: float) -> float:
    """Half the width of a 95 % interval in units of a standard error that has `df` degrees of
    freedom.
    """
    return float(stdtrit(df, 0.975)) if np.isfinite(df) else Z95


def two_digits(x: float) -> str:
    """The number with two digits, for a text: 120 and 0.034, and an exponent only from a million on
    or below 0.0001.
    """
    return f"{float(f'{x:.2g}'):g}"


class Share(float):
    """A probability with its 95 % interval [low, high].

    It is a number like any other, but shows its interval.
    """

    low: float
    high: float

    def __new__(cls, value: float, low: float, high: float) -> Share:
        """A float with the ends of its interval."""
        self = super().__new__(cls, value)
        self.low, self.high = float(low), float(high)
        return self

    def __getnewargs__(self) -> tuple[float, float, float]:
        return float(self), self.low, self.high

    def text(self, unit: float = 1.0, name: str = "") -> str:
        """With enough digits to see how wide the interval is, or how far an exact value is from 0
        and 1.
        """
        small = 10 * (self.high - self.low) or min(self, 1 - self) or 1.0
        digits = int(np.clip(2 - np.floor(np.log10(small * unit)), 0, 15))
        value, *ends = (f"{x * unit:.{digits}f}{name}" for x in (float(self), self.low, self.high))
        return f"{value} [{', '.join(ends)}]" if self.high > self.low else value

    __repr__ = __str__ = text


@dataclass(frozen=True)
class Stratum:
    """What is known about shots with n fault events."""

    n: int
    f: float  # P(failure | n events)
    low: float  # 95 % interval for f
    high: float
    shots: int = 0
    failures: int = 0
    source: str = ""  # "sampled", "enumerated", "ladder", ...


@dataclass(frozen=True, eq=False)
class Spectrum:
    """Estimates of f(n) = P(failure | n fault events) for n = 0 ... len(f) - 1, with joint errors.

    It gives the logical error rate at every noise scale: LER(scale) = sum over n of Pois(n; scale *
    total_rate) f(n).
    """

    total_rate: float
    f: np.ndarray  # nan where nothing is known
    cov: np.ndarray  # covariance matrix of the errors of f
    # what one more observed failure would have added to f(n); 0 where f(n) is exact
    more: np.ndarray
    df: float = np.inf  # degrees of freedom behind cov
    # if f is a mean over independent groups: what each of them (a row) adds to it
    groups: np.ndarray | None = None
    # what one more observation would have added to f(0), f(1), ... at once, if all of them follow
    # from the same ones
    joint: np.ndarray | None = None
    # the same for an observation of a kind of which nothing is known, not even that it exists: see
    # `possible`
    hidden: np.ndarray | None = None
    # how few faults such an unknown kind must at least have to be in `joint`. 0: it is where this
    # begins
    met: int = 0
    # if f is a mean over tries that differ much: the largest things that single ones have added to
    # f(n), a column for every n
    tops: np.ndarray | None = None
    tries: int = 0  # how many of them have added something

    def total(self, scale: float = 1.0, unit: float = 1.0) -> tuple[float, float, float, float]:
        """The weighted sum of the known f(n), its variance, the effect of one more failure, and the
        weight of all n of which nothing is known. The first three are in units of `unit` (the
        variance of its square).
        """
        w = poisson_weights(scale * self.total_rate, len(self.f) - 1)
        known = np.isfinite(self.f)
        unknown = float(poisson_tail(len(self.f) - 1, scale * self.total_rate) + w[~known].sum())
        w = np.where(known, w / unit, 0)
        more = max(
            float((w * self.more).max()), 0.0 if self.joint is None else float(w @ self.joint)
        )
        return float(w @ np.where(known, self.f, 0)), float(w @ self.cov @ w), more, unknown

    def after(self, times: float) -> Spectrum:
        """What so many times the work can be expected to give: the same values with smaller errors."""
        joint, hidden = (None if x is None else x / times for x in (self.joint, self.hidden))
        if self.groups is None:
            tops = None if self.tops is None else self.tops / times
            return replace(
                self,
                cov=self.cov / times,
                more=self.more / times,
                df=self.df * times,
                joint=joint,
                hidden=hidden,
                tops=tops,
            )
        # there will be so many times as many groups, and they will be larger by the same factor
        count = np.sqrt(times)
        return replace(
            self,
            cov=self.cov / times,
            more=self.more / count,
            df=self.df * count,
            groups=self.groups / count,
            joint=joint,
            hidden=hidden,
        )

    def unit(self, scale: float = 1.0) -> float:
        """The size of the weighted sum.

        In this unit its errors can be squared, even if it is below 1e-154.
        """
        value, _, more, _ = self.total(scale)
        return value + more if value + more > 1e-290 else 1.0

    def carriers(self, scale: float = 1.0) -> float:
        """How many of the `groups` are expected to give one half of what they give together.

        The logarithms of what the groups give have roughly a normal distribution. If s is its
        standard deviation, the groups that are more than s standard deviations above the middle
        give one half of the mean. If these are not even one or two, most runs miss them and find
        too little. The number is infinite if nothing depends on the groups.
        """
        if self.groups is None:
            return np.inf
        sums = self.groups @ poisson_weights(scale * self.total_rate, self.groups.shape[1] - 1)
        if sums.sum() <= UNMEASURED * self.total(scale)[0]:
            return np.inf
        logs = np.log(sums[sums > 0])
        return float(len(logs) * ndtr(-logs.std(ddof=1))) if len(logs) > 2 else 0.0

    def possible(self, scale: float = 1.0) -> float:
        """What kinds of failure could add of which nothing is known (`hidden`): the upper limit if
        one observation adds so much, and there was none.
        """
        return (
            0.0
            if self.hidden is None
            else gamma_interval(
                0.0,
                0.0,
                float(poisson_weights(scale * self.total_rate, len(self.hidden) - 1) @ self.hidden),
            )[1]
        )

    def interval(self, scale: float = 1.0) -> tuple[float, float, float]:
        """(value, low, high) of the weighted sum.

        The weight of unknown strata is added to `high`, and so is what is `possible`, but only if
        it is little.
        """
        unit = self.unit(scale)
        value, variance, more, unknown = self.total(scale, unit)
        w = poisson_weights(scale * self.total_rate, len(self.f) - 1) / unit
        exact = float(
            w @ np.where((np.diag(self.cov) == 0) & (self.more == 0), np.nan_to_num(self.f), 0)
        )
        # a few of them may miss the largest that are possible. If the tail falls like x^-2, what
        # lies beyond the largest one adds twice its share
        if self.groups is not None and len(self.groups):
            sums = self.groups @ w[: self.groups.shape[1]]
            more = max(more, 2 * float(sums.max() - sums.mean()))
        if self.tops is not None:
            more = max(more, next_one(self.tops * w, self.tries)[0])
        # of the measured part alone: it may rest on a few failures
        low, high = gamma_interval(value - exact, variance, more, self.df)
        possible = self.possible(scale)
        extra = unknown + (possible if possible <= UNMEASURED * value * unit else 0.0)
        return (
            value * unit,
            min(value, exact + low) * unit,
            min(1.0, max(value, exact + high) * unit + extra),
        )


class AtScale(str):
    """A warning that holds at certain noise scales only."""


class Doubt(str):
    """A warning about the decoder: it is not proved, or it had no answer for a shot, or one that breaks
    a promise.
    """


def doubts(
    decoder: Decoder, counts: Mapping[str, int], which: str, share: str = ""
) -> tuple[Doubt, ...]:
    """The warnings about the decoder, and about some shots or syndromes.

    Args:
        decoder: The decoder.
        counts: How many of them have each mark, see `scalerqec.decoding.MARKS`.
        which: Such as "of the 1,000 shots that it had to decode".
        share: How probable those without an answer are together, if this is known, such as
            "probability 0.1".
    """
    said = [Doubt(decoder.doubt)] if decoder.doubt else []
    if n := counts["silent"]:
        together = f" (together with {share})" if share else ""
        # so nobody takes a decoder that was stopped for one that decides wrongly
        said.append(
            Doubt(
                f"{decoder.name} had no answer for {n:,} {which}{together}, and these are counted as logical errors: "
                f"{decoder.why_silent}"
            )
        )
    if n := counts["nothing"]:
        said.append(
            Doubt(
                f"{decoder.name} had no answer for {n:,} of the {counts['asked']:,} questions in the middle "
                "of the program, which went on as if nothing had flipped"
            )
        )
    if n := counts["broken"]:
        said.append(
            Doubt(
                f"{decoder.name} BROKE A PROMISE ({decoder.promised}) for {n:,} {which}. They count "
                "like all others: as logical errors if the answer is not what the errors flip"
            )
        )
    if n := counts["unchecked"]:
        said.append(
            Doubt(
                f"nobody knows whether {decoder.name} kept its promises ({decoder.promised}) for {n:,} "
                f"{which}: the search took too long"
            )
        )
    return tuple(said)


def not_proved(answers: Iterable[Estimate]) -> list[str]:
    """What these results say about decoders without a proof, each sentence once."""
    said = (w for a in answers for w in a.warnings if "NOT PROVED" in w)
    return [*dict.fromkeys(said)]


# the other warnings of `doubts`, and the same in short
ABOUT_SHOTS = {
    "had no answer": "no answer",
    "BROKE A PROMISE": "BROKE A PROMISE",
    "nobody knows whether": "promises not checked",
}


def about_shots(answer: Estimate) -> list[str]:
    """What a result says about shots for which the decoder had no answer or broke a promise, also if the
    result was read from a file.
    """
    return [str(w) for w in answer.warnings if any(said in w for said in ABOUT_SHOTS)]


def in_short(warning: str) -> str:
    """One of `about_shots` for a table, such as "no answer for 632 of the 1,744 shots", or for an exact
    method "no answer for 2 of the 4 syndromes, probability 0.1".
    """
    kind = next(short for said, short in ABOUT_SHOTS.items() if said in warning)
    many = re.search(r" for [\d,]+ of the [\d,]+ \w+", warning)
    likely = re.search(r"together with (probability [-+.e\d]+)", warning)
    return kind + (many[0] if many else "") + (f", {likely[1]}" if likely else "")


def _share(short: str) -> float:
    """Which part of the shots that is, to find the worst one."""
    if likely := re.search(r"probability (.+)", short):
        return float(likely[1])
    some, every = (*(int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", short)), 0, 0)[:2]
    return some / max(every, 1)


def worst(doubts: Iterable[tuple[str, str]]) -> list[str]:
    """One sentence for each kind of `in_short`, from pairs of such a text and where it is so."""
    found: dict[str, list[tuple[str, str]]] = {}
    for short, where in doubts:
        found.setdefault(short.partition(" for ")[0], []).append((short, where))
    said = []
    for some in found.values():
        short, where = max(some, key=lambda one: _share(one[0]))
        said.append(
            f"Decoder: {short} {where}{f', the worst of {len(some)} points' * (len(some) > 1)}."
        )
    return said


def plain(x: Any) -> Any:
    """The same in numbers, texts, lists and dictionaries that are ready for `json.dumps`.

    What JSON does not know becomes a dictionary with one entry, which `restored` understands:
    infinity, a `Share` and a warning `AtScale`. Objects of other kinds become their fields or their
    text.
    """
    if isinstance(x, Share):
        return {"__share__": [plain(y) for y in (float(x), x.low, x.high)]}
    if isinstance(x, AtScale):
        return {"__at_scale__": str(x)}
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if np.isfinite(x) else {"__float__": str(x)}
    if x is None or isinstance(x, (int, str)):
        return x
    if isinstance(x, np.ndarray):
        easy = x.dtype.kind in "biu" or x.dtype.kind == "f" and np.isfinite(x).all()
        return x.tolist() if easy else [plain(y) for y in x.tolist()]
    if isinstance(x, dict):
        return {str(key): plain(y) for key, y in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(y) for y in x]
    if isinstance(x, Estimate) and x.curve:
        # without the curves of its estimates: the first of them can be x itself
        curve = [plain(replace(y, curve=())) for y in x.curve]
        return {**plain(replace(x, curve=())), "curve": curve}
    if is_dataclass(x):
        return {f.name: plain(getattr(x, f.name)) for f in fields(x)}
    return str(x)


def restored(x: Any) -> Any:
    """What `plain` had made of a number, a text, a list or a dictionary."""
    if isinstance(x, list):
        return [restored(y) for y in x]
    if not isinstance(x, dict):
        return x
    if x.keys() == {"__float__"}:
        return float(x["__float__"])
    if x.keys() == {"__at_scale__"}:
        return AtScale(x["__at_scale__"])
    if x.keys() == {"__share__"}:
        return Share(*restored(x["__share__"]))
    return {key: restored(y) for key, y in x.items()}


def _timeless(x: Any) -> Any:
    """What `plain` returned, without all running times."""
    if isinstance(x, list):
        return [_timeless(y) for y in x]
    if isinstance(x, dict):
        return {key: _timeless(y) for key, y in x.items() if key != "seconds"}
    return x


@dataclass(eq=False)
class Estimate:
    """A logical error rate with a 95 % interval [low, high].

    Two of them are equal if all of their numbers and texts are, but for the time that they took.
    """

    ler: float
    low: float
    high: float
    method: str
    # standard error of ler; with a spectrum, it allows for one failure more than was seen
    std_err: float = np.inf
    shots: int = 0  # shots drawn, or proposals made by a Markov chain
    decodes: int = 0  # syndromes given to the decoder
    seconds: float = 0.0
    strata: tuple[Stratum, ...] = ()
    warnings: tuple[str, ...] = ()
    details: dict = field(default_factory=dict, repr=False)
    spectrum: Spectrum | None = field(default=None, repr=False)  # of methods that know f(n)
    # P(shot is kept | n events), with post-selection
    acceptance: Spectrum | None = field(default=None, repr=False)
    scale: float = 1.0  # the noise scale that ler, low and high refer to
    max_scale: float = 1.0  # the largest noise scale for which the spectrum was measured
    # of methods without a spectrum: the results at all scales asked for
    curve: tuple[Estimate, ...] = field(default=(), repr=False)
    # what failures with fewer faults than all that were met could add, at most. If it is little,
    # `high` allows for it, else a warning names it
    possible: float = 0.0

    def __post_init__(self) -> None:
        # not NumPy's numbers, which Python shows as np.float64(0.1)
        for name in ("ler", "low", "high", "std_err", "scale", "possible"):
            setattr(self, name, float(getattr(self, name)))
        self.low, self.high = min(self.low, 1.0), min(self.high, 1.0)

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        return self is other or _timeless(plain(self)) == _timeless(plain(other))

    __hash__ = None  # type: ignore[assignment]  # it can be changed

    @property
    def kept(self) -> Share | None:
        """The share of the shots that the post-selection keeps at this scale, with its 95 %
        interval, if the method knows it.
        """
        if self.acceptance is not None:
            return Share(*self.acceptance.interval(self.scale))
        if "kept" not in self.details:
            return None
        kept = self.details["kept"]
        if isinstance(kept, Share):
            return kept
        # `exact` has no shots, but knows the share itself
        return (
            Share(kept / self.shots, *binomial_interval(kept, self.shots))
            if self.shots
            else Share(kept, kept, kept)
        )

    def at_most_one(self) -> Estimate:
        """The same, but not more than 1.

        The methods are unbiased, so they can find a little more if nearly every shot fails. (The
        parts of a result stay as they are: cut off, their sum would be too small on average.)
        """
        for e in (self, *self.curve):
            e.ler = min(e.ler, 1.0)
        return self

    @property
    def rel_err(self) -> float:
        """Relative standard error.

        If much may have been missed, `high` tells more: it allows for several more failures, not
        for one.
        """
        return self.std_err / self.ler if self.ler > 0 else np.inf

    def at(self, scale: float) -> Estimate:
        """The logical error rate when all fault rates are multiplied by `scale`, from the same
        data.

        The decoder stays the one of scale 1. Multiplying all rates is the same as multiplying the
        physical error rate p, up to relative corrections of order p. The warnings are those for
        this scale.
        """
        if not (isinstance(scale, Real) and 0 <= scale < np.inf):
            raise ValueError(f"scale must be a factor for the noise, such as 0.1, not {scale!r}")
        if self.spectrum is None:
            for other in (self, *self.curve):
                if abs(other.scale - scale) <= 1e-9 * scale:
                    return other
            known = ", ".join(
                f"{x:g}"
                for x in sorted({self.scale, *(other.scale for other in self.curve)}, reverse=True)
            )
            raise ValueError(
                f"{self.method} knows the logical error rate only at the noise scales that it was "
                f"asked for, as far as they gave a result: {known}"
            )
        if scale > self.max_scale * (1 + 1e-9):
            raise ValueError(f"the spectrum was measured for noise scales up to {self.max_scale:g}")
        value, low, high = self.spectrum.interval(scale)
        unit, possible = self.spectrum.unit(scale), self.spectrum.possible(scale)
        _, variance, more, unknown = self.spectrum.total(scale, unit)
        # without `more`, a stratum in which no failure was seen would seem to be known exactly
        error = np.hypot(unit * np.hypot(np.sqrt(variance), more), unknown)
        if self.acceptance is not None:
            accepted, spread = self.acceptance.total(scale)[:2]
            error = (
                np.hypot(error, value * np.sqrt(spread) / accepted) / accepted
                if accepted > 0
                else np.inf
            )
            value, low, high = divide((value, low, high), self.acceptance.interval(scale))
            possible = possible / accepted if accepted > 0 else 1.0
        warnings = tuple(w for w in self.warnings if not isinstance(w, AtScale)) + unmeasured(
            self.spectrum, (scale,), "parts" in self.details, self.acceptance
        )
        return replace(
            self,
            ler=value,
            low=low,
            high=high,
            std_err=float(error),
            scale=scale,
            possible=min(1.0, float(possible)),
            warnings=warnings,
        ).at_most_one()

    def __str__(self) -> str:
        width = (self.high - self.low) / self.high if self.high > 0 else 0.0
        # enough to see the width
        digits = int(np.clip(np.ceil(-np.log10(width)), 2, 5)) if width > 0 else 3
        # nobody needs to read that it is 1e-49, or what digits that has
        low = f"{self.low:.{digits}e}" if self.low > 1e-3 * self.ler else "0"
        text = (
            f"{self.method}: LER = {self.ler:.{max(3, digits)}e}, 95 % interval [{low}, "
            f"{self.high:.{digits}e}], {self.decodes} decodes, {self.seconds:.1f} s"
        )
        return "\n  ".join([text, *("warning: " + w for w in self.warnings)])


def divide(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    """The interval of a quotient of two independent estimates (value, low, high) with b > 0."""
    if b[0] <= 0:
        return np.nan, 0.0, 1.0
    value = a[0] / b[0]
    if a[0] <= 0:
        return value, a[1] / b[0], min(1.0, a[2] / b[1] if b[1] > 0 else 1.0)
    down, up = np.log(a[0] / a[1]) if a[1] > 0 else np.inf, np.log(a[2] / a[0])
    low = value * np.exp(-np.hypot(down, np.log(b[2] / b[0])))
    high = value * np.exp(np.hypot(up, np.log(b[0] / b[1]))) if b[1] > 0 else 1.0
    return float(value), float(low), float(min(1.0, high))


def unmeasured(
    spectrum: Spectrum,
    scales: Sequence[float],
    parts: bool = False,
    accepted: Spectrum | None = None,
) -> tuple[str, ...]:
    """Warnings if what was not seen can change the result at one of the scales: no failure at all,
    numbers of faults without a single shot, a kind of failure that is too rare among the shots, or
    one that needs fewer faults than all that were met (a sum over `parts` does not tell how many
    these were). With a post-selection, `accepted` tells which share of the shots is kept: the
    numbers in the text are for these.
    """
    if not (np.nan_to_num(spectrum.f) > 0).any():
        return (AtScale(NOTHING_SEEN),) if spectrum.total_rate else ()
    sums, heavy, apart = [], [], []
    for scale in scales:
        kept, (value, variance, more, missing) = (
            1.0 if accepted is None else accepted.total(scale)[0],
            spectrum.total(scale),
        )
        sums.append(
            (
                scale,
                value / kept,
                np.sqrt(variance) / kept,
                more / kept,
                missing / kept,
                spectrum.possible(scale) / kept,
            )
        )
        if spectrum.tops is not None:
            larger, shape = next_one(
                spectrum.tops * poisson_weights(scale * spectrum.total_rate, len(spectrum.f) - 1),
                spectrum.tries,
            )
            if shape > HEAVY and larger > UNMEASURED * value:
                heavy.append(f"{scale:g}")
        if not parts and spectrum.carriers(scale) < CARRIERS:  # islands of parts are not alike
            apart.append(f"{scale:g}")
    share, missing, scale = max(
        ((missing / value, missing, scale) for scale, value, _, _, missing, _ in sums if value > 0),
        default=(0.0, 0.0, 1.0),
    )
    said: tuple[str, ...] = ()
    if share > UNMEASURED:
        said += (
            AtScale(
                f"the run ended before all strata were measured: at noise scale {scale:g} the "
                f"others can add up to {min(missing, 1):.1e}, which is in the upper limit but not "
                "in the value"
            ),
        )
    if doubtful := [
        (scale, error / value) for scale, value, error, more, *_ in sums if more > value > 0
    ]:
        said += (not_met(*zip(*doubtful)),)
    if heavy:
        said += (
            AtScale(
                f"a few tries carry the result at noise scale {' and '.join(heavy)}, and larger "
                "ones may have been missed: only the upper limit allows for them"
            ),
        )
    if apart:
        said += (
            AtScale(
                f"the independent islands of this run differ by large factors at noise scale "
                f"{' and '.join(apart)}: the value is more likely too low than too high"
            ),
        )
    met = (
        0 if parts or spectrum.joint is None else spectrum.met or int(np.argmax(spectrum.joint > 0))
    )
    return said + never_met(met, scales, [x[-1] for x in sums], [x[1] for x in sums])


def never_met(
    met: int, scales: Sequence[float], most: Sequence[float], lers: Sequence[float]
) -> tuple[str, ...]:
    """The warning if failures with fewer faults than the smallest one that was `met` (0: unknown)
    could add that much, and this matters for some of the logical error rates.
    """
    if not (
        matters := [
            (scale, more)
            for scale, more, ler in zip(scales, most, lers)
            if more > UNMEASURED * ler > 0
        ]
    ):
        return ()
    at, much = (
        " and ".join(map(form, column))
        for form, column in zip(("{:g}".format, lambda x: f"{min(x, 1):.1e}"), zip(*matters))
    )
    these = f" ({met} or more)" if met else ""
    return (
        AtScale(
            f"nothing excludes failures with fewer faults than those that were met{these}: at "
            f"noise scale {at} they could add up to {much}, which is not in the interval"
        ),
    )


def not_met(scales: Sequence[float], errors: Sequence[float]) -> AtScale:
    """The warning if one more failure could have added more than the whole value.

    Often theory excludes what the run cannot, so it tells the other error, too.
    """
    at, error = " and ".join(f"{s:g}" for s in scales), " and ".join(f"{x:.2g}" for x in errors)
    return AtScale(
        f"kinds of failure that were not met may decide at noise scale {at}: only the upper limit "
        f"allows for them. If there are none, the relative error is {error}"
    )
