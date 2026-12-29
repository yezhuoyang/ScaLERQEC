"""Tests with claims: what a claim says, when it gets a word, and what the review tells."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy import special, stats

from scalerqec import Program, SD6NoiseModel, SI1000NoiseModel, Test, codes, dynamic
from scalerqec.claims import CONFIRMED, OPEN, REFUTED, SURE
from scalerqec.claims.review import PROVED
from scalerqec.claims.syntax import FAIL, check, read_claims
from scalerqec.claims.words import judged, number, surely
from scalerqec.decoding import Decoder
from scalerqec.language import LanguageError
from scalerqec.language.clifford import parse
from scalerqec.rare.estimate import Share, binomial_interval

from .fair import covers

ROOT = Path(__file__).parents[1]
TAIL = SURE / 2  # of the first run

# The text of a claim


def read(text):
    """The claims of a test without parameters."""
    claims = read_claims(text)
    check(claims)
    return claims


@pytest.mark.parametrize(
    "ascii, text, limits",
    [
        ("P[fail] <= 1/100", "ℙ[fail] ≤ 1/100", (-np.inf, 0.01)),
        ("P[kept] >= 1 - 10^-3", "ℙ[kept] ≥ 1 − 10⁻³", (0.999, np.inf)),
        ("P[accept] >= 1 - 10^-3", "ℙ[kept] ≥ 1 − 10⁻³", (0.999, np.inf)),  # as in 1.5
        ("1e-3 <= P[given up] <= 0.002", "10⁻³ ≤ ℙ[given up] ≤ 0.002", (0.001, 0.002)),
        ("P[fail] = 4e-5 +- 5%", "ℙ[fail] = 4·10⁻⁵ ± 5 %", (3.8e-5, 4.2e-5)),
        ("P[fail] = 4.0*10^-5 +- 2/10^6", "ℙ[fail] = 4.0·10⁻⁵ ± 2/10⁶", (3.8e-5, 4.2e-5)),
        ("P[fail] = 1/(4e+2) +- 50 %", "ℙ[fail] = 1/(4·10²) ± 50 %", (0.00125, 0.00375)),
        ("P[fail] = 1/4e2 +- 1/1000", "ℙ[fail] = 1/(4·10²) ± 1/1000", (0.0015, 0.0035)),
        ("P[fail] <= 1.1E+01", "ℙ[fail] ≤ 1.1·10¹", (-np.inf, 11)),
        ("E[attempts] <= 1.02", "𝔼[attempts] ≤ 1.02", (-np.inf, 1.02)),
        ("E[repair turns] = -2 +- 0.5", "𝔼[repair turns] = −2 ± 0.5", (-2.5, -1.5)),
    ],
)
def test_a_claim_is_printed_as_it_is_read(ascii, text, limits):
    for more in ("", " by measure"):
        (claim,) = read(ascii + more)
        assert str(claim) == text + more and claim.by == more[4:]
        assert (claim,) == read(str(claim))
        assert claim.limits == pytest.approx(limits, rel=1e-12)


def test_several_claims_in_one_text():
    first, second = read("P[fail] <= 1/100 by measure, E[turns] >= 1")
    assert (first.by, second.by) == ("measure", "")
    assert str(second.of) == "𝔼[turns]"


@pytest.mark.parametrize(
    "text, message",
    [
        ("P[fail] < 1/100", "line 1, column 9: expected ≤, ≥ or =, but there is '⟨'"),
        (
            "P[loss] <= 1/100",
            r"ℙ\[loss\] is not known: there are ℙ\[fail\], ℙ\[kept\], ℙ\[given up\]",
        ),
        ("P[] <= 1/100", "expected what it is about"),
        ("P[fail <= 1/100", r"expected '\]' after ℙ\[ and a name"),
        ("P[fail] <= p", "column 1: p is no parameter: this test has none"),
        ("P[fail] <= f(3)", r"column 12: f\(3\) is no number"),
        ("P[fail] <= 1/0", "1/0 is no number"),
        ("P[fail] <= 10^10000", "is no number"),
        ("P[fail] <= 2^(1/2)", "is no number"),
        ("P[fail] = 1/100", "expected '±' and how far from it"),
        ("P[fail] = 1/100 +- -1", "no number is between the limits"),
        ("2/100 <= P[fail] <= 1/100", "no number is between the limits"),
        ("1/100 <= P[fail]", "expected '≤' and the largest number that is claimed"),
        ("1/100 <= 2/100", r"expected ℙ\[fail\], ℙ\[kept\]"),
        ("P[fail] <= 1/100 by hand", "only 'by measure' or 'by paper"),
        ("P[fail] <= 1/100 for d = 3", "d is no parameter: this test has none"),
        ("P[fail] <= 1/100, P[fail] >= 0)", "expected the end of the claim"),
        ("P[fail] <= 1/100 P[fail] >= 0", "expected the end of the claim, but there is .≥"),
        ("", "expected a name, a number"),
    ],
)
def test_what_is_no_claim(text, message):
    with pytest.raises(LanguageError, match=message):
        read(text)


# The words. Counts with a known mean are what Monte Carlo gives for rare failures


def counted(k: int, shots: int = 10**9) -> Share:
    return Share(k / shots, *binomial_interval(k, shots))


def test_the_interval_of_counts_is_exact():
    k = np.array([0, 1, 2, 5, 30, 400, 10**5])
    for tail in (TAIL, SURE / 12, 0.1):
        low, high = np.array([surely(counted(x), tail) for x in k]).T * 1e9
        assert low[1:] == pytest.approx(special.gammaincinv(k[1:], tail), rel=2e-4)
        assert high == pytest.approx(special.gammaincinv(k + 1, 1 - tail), rel=2e-4)


@pytest.mark.parametrize("claim", ["P[fail] <= {} by measure", "P[fail] >= {} by measure"])
def test_a_limit_that_is_just_the_truth_hardly_ever_gets_a_word(claim):
    """The largest probability of each word, for counts with any mean. Added up, not sampled."""
    k = np.arange(120)
    shares = [counted(x) for x in k]
    worst = {CONFIRMED: 0.0, REFUTED: 0.0, OPEN: 0.0}
    for mean in np.geomspace(1e-3, 50, 100):
        (one,) = read(claim.format(f"{mean / 1e9:.17g}"))
        law = stats.poisson.pmf(k, mean)
        words = [judged(one, x, TAIL).word for x in shares]
        for word, before in worst.items():
            worst[word] = max(before, law[[w == word for w in words]].sum())
    assert 0.8 * TAIL < worst[CONFIRMED] < 1.001 * TAIL
    assert 0.8 * TAIL < worst[REFUTED] < 1.001 * TAIL


def test_nor_if_the_run_is_made_longer_again_and_again():
    """Ten looks, each with all counts until then: the limits of `Test` are for all of them together."""
    test, tries, looks = Test("T", None), 100_000, 10
    rng, claim = np.random.default_rng(0), read("P[fail] <= 0.00005 by measure")[0]
    counts = np.cumsum(rng.poisson(50, (tries, looks)), axis=1)
    fixed, wider = np.zeros(tries, bool), np.zeros(tries, bool)
    tails = []
    for look in range(looks):
        test.runs, shots = look + 1, 10**6 * (look + 1)
        tails.append(test.tail)
        seen = np.arange(counts[:, look].max() + 1)
        for found, tail in ((fixed, TAIL), (wider, test.tail)):
            word = [judged(claim, counted(k, shots), tail).word for k in seen]
            found |= (np.array(word) == CONFIRMED)[counts[:, look]]
    assert sum(tails) < SURE and tails[0] == TAIL
    # with the same interval in each run it would happen more often than promised
    assert wider.mean() < SURE < fixed.mean()


def test_an_error_that_comes_from_few_numbers():
    """The interval is the one of Student's t, which is wider."""
    for df in (3, 8, 31):
        error = 1e-3
        half = stats.t.ppf(0.975, df) * error
        for value, share in ((0.4, True), (0.6, True), (-1.4, False)):
            found = Share(value, value - half, value + half)
            low, high = surely(found, TAIL, df, share=share)
            right = stats.t.ppf(1 - TAIL, df) * error
            assert low < value - 0.95 * right and value + 0.95 * right < high
            assert (high - low) / 2 < 1.25 * right


def test_a_mean_of_which_nothing_was_seen():
    """Then `high` is the one of Poisson's law, also for a mean."""
    high = binomial_interval(0, 10**6)[1]
    assert surely(Share(0, -high, high), TAIL, 31, share=False)[1] == pytest.approx(
        -np.log(TAIL) / 1e6, rel=1e-4
    )


def test_a_share_near_one_counts_by_what_is_missing():
    found = Share(1 - 3e-6, *binomial_interval(10**6 - 3, 10**6))
    low, high = surely(found, TAIL)
    assert 1 - low == pytest.approx(special.gammaincinv(4, 1 - TAIL) / 1e6, rel=1e-3)
    assert 1 - high == pytest.approx(special.gammaincinv(3, TAIL) / 1e6, rel=1e-3)
    assert surely(Share(1, *binomial_interval(1000, 1000)), TAIL)[1] == 1


def test_what_was_computed_is_sure():
    exact = Share(0.1 + 0.2, 0.1 + 0.2, 0.1 + 0.2)  # 0.30000000000000004
    assert surely(exact, TAIL) == (0.1 + 0.2,) * 2
    for text, word in (
        ("P[fail] <= 3/10 by measure", CONFIRMED),
        ("P[fail] <= 3/10", OPEN),
        ("P[fail] >= 0.3000001", REFUTED),
    ):
        (claim,) = read(text)
        assert judged(claim, exact, TAIL).word == word


@pytest.mark.parametrize(
    "found, text",
    [
        (Share(7.894e-3, 7.894e-3, 7.894e-3), "= 7.89·10⁻³"),
        (Share(7.92e-3, 7.84e-3, 8.0e-3), "≈ 7.92·10⁻³ (7.84 to 8.00)"),
        (Share(1.01428, 1.0141, 1.01446), "≈ 1.01428 (1.01410 to 1.01446)"),
        (Share(0.99996, 0.99996, 0.99996), "= 0.999960"),
        (Share(1, 1, 1), "= 1"),
        (Share(0, 0, 0), "= 0"),
        (Share(0, 0, 1.8e-6), "≈ 0: nothing was seen, so it is probably below 1.80·10⁻⁶"),
        (Share(0, 0, 1), "is unknown: no shot was kept"),
        (Share(-2.5, -2.6, -2.4), "≈ -2.50 (-2.60 to -2.40)"),
        (Share(2.5e7, 2.4e7, 2.6e7), "≈ 2.50·10⁷ (2.40 to 2.60)"),
    ],
)
def test_numbers(found, text):
    assert number(found) == text


# A circuit


@pytest.fixture(scope="module")
def memory():
    return stim.Circuit.generated("repetition_code:memory", distance=3, rounds=2)


@pytest.fixture
def test(memory):
    return Test("Memory", memory, SD6NoiseModel(0.01), claims="P[fail] <= 1/100 by measure")


def words(test):
    return [x.word for x in test.outcomes]


def rows(test):
    """The review as a dictionary, without the breaks of the lines."""
    found, key = {}, ""
    for line in test.review.split("\n")[1:]:
        title, text = line[:20].strip(), line[20:]
        key = re.sub(r"^\d+\. ", "", title) or key
        found[key] = f"{found[key]} {text}" if key in found else text
    return found


def test_pytest_leaves_the_class_alone():
    assert Test.__test__ is False


def test_before_and_after(test):
    assert words(test) == [OPEN] and not test.confirmed
    assert rows(test)["ℙ[fail]"] == "nobody has measured it yet" and "Only tested" not in rows(test)
    assert ".measure(seconds=60) finds the numbers" in repr(test)
    assert test.measure(seconds=5) is test
    answer = test.answer
    assert answer.method == "exact" and test.runs == 0
    ler = answer.ler
    assert (
        test.confirmed
        and f" by measure   -- CONFIRMED: computed = {1000 * ler:.2f}·10⁻³" in repr(test)
    )
    assert answer.diagnose(seconds=1).answer.ler == ler  # the test keeps the circuit for it
    assert test.claim(f"P[fail] <= {ler / 2} by measure").word == REFUTED
    assert test.claim(f"P[fail] = {ler} +- 1%").why.endswith("the claim does not say 'by measure'")
    assert words(test) == [CONFIRMED, REFUTED, OPEN] and not test.confirmed
    with pytest.raises(ValueError, match="this adds one claim"):
        test.claim("P[fail] <= 1, P[fail] <= 2")
    assert "\n  {\n    R 0" in str(test) and "\n  }\n  |  SD6(0.01)" in str(test)
    page = test._repr_html_()  # the word has its color, and what is found is a note behind it
    assert (
        '<span class="note">--</span> <span class="good">CONFIRMED</span><span class="note">: computed = '
        in page
    )
    assert (
        '<span class="note">--</span> <span class="bad">REFUTED</span><span class="note">: computed = '
        in page
    )
    assert '<span class="note">-- OPEN: computed = ' in page


def test_a_test_has_one_noise(test):
    with pytest.raises(TypeError, match="a test has one noise"):
        test.measure(scales=(0.1,))
    assert test.answer is None and test.runs == 0


def test_measured_again(test, memory, clock):
    truth = test.measure(seconds=5).answer.ler
    test.claim(f"P[fail] <= {1.25 * truth} by measure")
    test.claim(f"P[fail] <= {truth} by measure")
    test.claim(f"P[fail] <= {truth / 1.25} by measure")
    levels = []
    for run in (1, 2):
        answer = test.measure(seconds=20, method="monte_carlo", rel_err=0.02, seed=run).answer
        assert test.runs == run and covers(answer, truth)
        assert words(test)[1:] == [CONFIRMED, OPEN, REFUTED]
        assert "times more shots can decide it" in test.outcomes[2].why
        review = rows(test)
        assert f"Monte Carlo: {answer.shots:,} shots, seed {run}, 20" in review["ℙ[fail]"]
        levels += re.findall(r"with the ([\d.]+) % interval", review["The claims"])
        assert ("This is run 2" in review["The claims"]) == (run == 2)
    assert levels == ["99.9", "99.97"]


def test_numbers_from_a_file(test):
    """Nobody has the answer any more, as with the published results: the review still says all that it knows."""
    test.found, test.how = {FAIL: Share(0.01, 0.009, 0.011)}, {FAIL: "Monte Carlo, 4,000 shots"}
    review = rows(test)
    assert review["ℙ[fail]"] == "≈ 0.0100 (0.0090 to 0.0110), Monte Carlo, 4,000 shots"
    assert review["Only tested"] == "the whole way to the numbers, which are from a file"
    assert review["Proved in Lean"] == "nothing about this way to the number"


@pytest.mark.parametrize(
    "method, proved, tested",
    [
        ("exact", "rates of the noise", "the sum"),
        ("monte_carlo", "the law of the shots, and the C code", "the random numbers"),
        ("stratified", "that stratified sampling is unbiased", "the random numbers"),
        ("ladder", "that the ladder is unbiased", "the random numbers"),
        ("importance", "that importance sampling is unbiased", "the random numbers"),
        ("splitting", "the law of the shots, and the C code", "the method, splitting"),
        ("min_weight", "rates of the noise", "the method, min_weight"),
    ],
)
def test_what_is_proved_depends_on_the_way(test, method, proved, tested):
    test.measure(seconds=3, method=method, check=False)
    review = rows(test)
    assert proved in review["Proved in Lean"] and tested in review["Only tested"]
    assert "certify.py" in review["Only tested"]
    if method in ("exact", "min_weight"):  # its chains of faults come from other code
        assert "the law of the shots" not in review["Proved in Lean"]
    assert "needs no trust" in review["Compared"]
    if method != "exact":
        assert "No second method was compared" in review["ℙ[fail]"]


def test_a_second_method_is_named(test):
    answer = test.measure(seconds=5, method="stratified").answer
    assert answer.checks and "Checked by " in rows(test)["ℙ[fail]"]
    test.answer = replace(answer, checks=(replace(answer.checks[0], z=99.0),))
    assert "⚠ A CHECK FAILED: " in rows(test)["ℙ[fail]"]


def test_discarded_shots(memory):
    test = Test(
        "Post selection",
        memory,
        p=0.01,
        postselect="detectors",
        claims="P[kept] >= 1/2 by measure",
    )
    assert "nobody has measured it yet. Without noise it is 1" in rows(test)["ℙ[kept]"]
    test.measure(seconds=5)
    assert test.confirmed and rows(test)["ℙ[kept]"].startswith("= 0.")
    assert "sum over the faults" in rows(test)["Proved in Lean"]
    everything = Test("Nothing", memory, p=0.01, postselect=lambda events: ~events.any(axis=1))
    assert "⚠ A test that discards everything can claim anything" in rows(everything)["ℙ[kept]"]


def test_the_remarks_are_at_the_end(memory):
    test = Test("Memory", codes.surface_code(3).memory(rounds=2), SI1000NoiseModel(0.001))
    test.measure(seconds=5)
    assert "⚠ 1 remark at the end of this page" in rows(test)["ℙ[fail]"]
    assert list(rows(test))[-1] == "⚠ Remark 1" and "common_readout" in rows(test)["⚠ Remark 1"]
    assert "The claims" not in rows(test) and "ℙ[fail] = " in repr(test)
    assert "PyMatching 2" in rows(test)["The decoder"] and " of the 1" in rows(test)["The decoder"]


def test_the_event_is_written_out(memory):
    event = "L ≠ c: an observable L at the end is not what the decoder answers, c"
    test = Test("Memory", memory, SD6NoiseModel(0.01), claims="P[fail] <= 1/10 by measure")
    assert f"-- fail ≔ {event}\n" in test.brief and f"-- fail ≔ {event}" in str(test)
    test.measure(seconds=1)  # now it is known how many observables there are
    now = "L ≠ c: the observable L0 is not what the decoder answers, c"
    assert f"-- fail ≔ {now}\n" in test.brief and rows(test)["A failure is"].startswith(now)
    assert test.answer.event == now
    assert "fail ≔" not in Test("Memory", memory, SD6NoiseModel(0.01)).brief
    test = Test("Loop", "M(0.1) 0\nIF rec[-1] {\n    FAIL\n}", claims="P[fail] <= 1/2 by measure")
    assert f"-- fail ≔ the program itself says so, or {event}\n" in test.brief


def test_a_decoder_that_was_made_before(memory):
    noisy = SD6NoiseModel(0.01).apply(memory)
    test = Test("Memory", noisy, decoder=Decoder(str(noisy))._matching)
    assert "It was made before: nobody here knows for which noise" in rows(test)["The decoder"]


def test_circuits_with_leakage():
    circuit = "R 0 1\nLEAKAGE(0.01) 0\nX_ERROR(0.02) 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    test = Test("Leakage", circuit)
    test.measure(seconds=3, check=False)
    assert rows(test)["Proved in Lean"] == "nothing about this way to the number"
    assert "leakage, T gates" in rows(test)["Only tested"]


def test_logical_operations():
    program = Program()
    program.block(codes.surface_code(3))
    program.idle(1)
    test = Test("Logical", program, p=0.001)
    assert test.program == str(program.circuit())
    assert (
        "2 observables" in rows(test)["The program"]
        and "at least one of the 2 observables L0, L1" in rows(test)["A failure is"]
    )


def test_the_words_of_the_readme():
    """The review does not claim more than the table "What is verified"."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    table = readme.partition("## What is verified")[2].partition("## Install")[0]
    assert "Stratified sampling, importance sampling and the ladder are unbiased" in table
    assert {k for k, v in PROVED.items() if any("unbiased" in x for x in v)} == {
        *("stratified", "importance", "ladder")
    }
    for words in (
        "The rates of the noise",
        "The shots",
        "The C code of the inner loops",
        "The sums",
    ):
        assert f"✅ {words}" in table


# Programs with if and while


@dynamic(most=3)
def cat(c):
    """Two qubits in a cat state, again until the check passes."""
    bad = True
    while bad:
        c.count("attempts")
        bad = c("R 0 1 2\nH 0\nCX 0 1\nCX 0 2 1 2\nM 2")
    c.fail(when=c("MPP[ideal] Z0*Z1"))


CLAIMS = "E[attempts] >= 1 by measure, P[given up] <= 1/1000 by measure, E[turns] <= 1, P[kept] >= 1 by measure"


def test_a_program():
    test = Test("Cat", cat, SD6NoiseModel(0.01), claims=CLAIMS)
    assert "a program that decides at 2 places" in rows(test)["The program"]
    exact = test.measure(seconds=10).answer
    assert exact.method == "exact" and test.runs == 0
    assert words(test) == [CONFIRMED, CONFIRMED, OPEN, CONFIRMED]
    assert test.outcomes[2].why == "the program counts attempts"
    computed = dict(test.found)
    assert "with if and while; the sum over all paths" in rows(test)["Only tested"]
    test.measure(seconds=10, method="monte_carlo", rel_err=0.03)
    assert test.found.keys() == computed.keys() and test.runs == 1
    assert all(covers(test.found[name], truth) for name, truth in computed.items())
    assert test.found["𝔼[attempts]"].high < 1.1 and test.found["ℙ[given up]"].high < 1e-3
    review = rows(test)
    assert (
        review["𝔼[attempts]"].startswith("≈ 1.0")
        and "with if and while; the random" in review["Only tested"]
    )
    assert "A loop gives up after 3 turns: then the shot fails" in review["A failure is"]
    assert "the program corrects itself" in review["The decoder"] and "Compared" not in review
    assert str(test.program).startswith(
        "@dynamic(most=3)\ndef cat(c):"
    ) and "\n-- cat is this:\n--   @dynamic(most=3)\n" in str(test)


def test_paths_that_are_too_unlikely_to_be_followed():
    test = Test("Patient", dynamic(cat.function, most=40), SD6NoiseModel(0.01))
    test.measure(seconds=10)
    again = test.found["𝔼[attempts]"] - 1  # nearly the probability of one more attempt
    assert test.answer.details["program"]["ends"]["limit"] == 0
    assert 0 < test.found["ℙ[given up]"] < 1e-39 and 0.01 < again < 0.1


TEXT = """
R 0 1
X_ERROR(0.1) 0
CX 0 1
bad = M 1
WHILE bad MAX 2 THEN DISCARD {
    R 0 1
    X_ERROR(0.1) 0
    CX 0 1
    bad = M 1
}
M 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_the_text_of_a_program(tmp_path):
    path = tmp_path / "cat.stim"
    path.write_text(TEXT)
    for source in (TEXT, path, dynamic(TEXT)):
        test = Test(
            "Text",
            source,
            claims="P[kept] = 0.999 +- 0 by measure, P[given up] = 1e-3 +- 1% by measure",
        )
        assert test.program.strip() == TEXT.strip()
        test.measure(seconds=5)
        assert test.confirmed
        assert "Every WHILE says itself when it gives up" in rows(test)["A failure is"]
        assert "= 0.9990. Without noise it is 1" in rows(test)["ℙ[kept]"]
    assert Test("Tree", dynamic(parse(TEXT))).program == str(parse(TEXT)).rstrip()


def test_a_program_without_a_source():
    exec("def f(c):\n    c.observable(0, c('X_ERROR(0.1) 0\\nM 0'))", made := {})
    assert Test("Made", dynamic(made["f"])).program == "<dynamic program f>"


def test_what_a_circuit_cannot_tell(test):
    test.measure(seconds=5)
    assert test.claim("P[given up] <= 1").why == "without if and while, nothing can give up"
    assert test.claim("E[turns] <= 1").why == "the program counts nothing"
    del test.found["ℙ[kept]"]
    assert test.claim("P[kept] >= 0").why == "exact does not tell this"
    test.answer = None
    assert test.outcomes[-1].why == "the measurement does not tell this"


def test_a_decoder_for_every_path():
    @dynamic
    def twice(c):
        a = c("R 0 1 2 3 4\nX_ERROR(0.05) 0 1 2\nCX 0 3 1 3 1 4 2 4\nMR 3 4")
        c.syndrome(*a)
        if a[0]:
            c.syndrome(*c("X_ERROR(0.05) 0 1 2\nCX 0 3 1 3 1 4 2 4\nMR 3 4"))
        c.observable(0, c("M 0 1 2")[0])

    test = Test("Twice", twice)
    test.measure(seconds=5)
    review = rows(test)
    assert "PyMatching 2" in review["The decoder"] and "Compared" in review


def test_other_workers(memory):
    test = Test("Memory", stim.Circuit(str(memory)), SD6NoiseModel(0.01))
    first = test.experiment()
    assert test.experiment() is first and test.experiment(2) is not first
    assert test.experiment(2) is test.experiment(2) and test.experiment(2).workers == 2
