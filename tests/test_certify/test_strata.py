"""Runs with many faults, compared with all runs of small circuits."""

import itertools
import json
import shutil
from fractions import Fraction

import numpy as np
import pymatching
import pytest
import stim
from scipy.stats import chisquare

from scalerqec.certify import Certificate, ContractBroken, LeanError, Unsupported, certify, lean
from scalerqec.certify.__main__ import main
from scalerqec.certify.certificate import bounds_in
from scalerqec.certify.codes import capacity
from scalerqec.certify.model import effects, read_circuit
from scalerqec.certify.sampled import upper_limit
from scalerqec.certify.strata import Noise, sample

BITS = """
    DETECTOR rec[-3] rec[-2]
    DETECTOR rec[-2] rec[-1]
    OBSERVABLE_INCLUDE(0) rec[-3]
"""
"""Three bits that should be equal."""

THREE = stim.Circuit("R 0 1 2\nX_ERROR(0.01) 0 1 2\nM 0 1 2" + BITS)

CHANNELS = stim.Circuit(
    """
    R 0 1 2
    PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0
    DEPOLARIZE2(0.15) 0 1
    Y_ERROR(1) 1
    CX 0 2
    X_ERROR(0.02) 1 2
    PAULI_CHANNEL_1(0.25, 0, 0.75) 2
    M(0.05) 0 1 2
    """
    + BITS
)
"""Up to fifteen exclusive faults at one operation, and two operations at which one of the faults
always occurs.
"""


EXCLUSIVE = stim.Circuit(
    """
    R 0 1 2
    PAULI_CHANNEL_1(0.1, 0.2, 0.3) 0
    Y_ERROR(1) 1
    CX 0 2
    PAULI_CHANNEL_1(0.25, 0, 0.7) 2
    M(0.05) 0
    M 1 2
"""
    + BITS
)
"""A smaller circuit of this kind: the kernel of Lean needs seconds for its 48 runs, and minutes for
those of ``CHANNELS``.
"""


def surface(rounds, p=1e-3, distance=3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def all_runs(circuit, number=float):
    """Entry ``[j, e]`` is the probability of exactly ``j`` faults that have the effect ``e``
    together, which has one bit for each detector and then one for each observable. This is exact if
    ``number`` is ``Fraction``.
    """
    program = read_circuit(circuit)
    size = 2 ** (len(program.detectors) + len(program.observables))
    each = effects(program, [1 << i for i in range(size.bit_length() - 1)])
    chance = np.zeros((1, size), dtype=object if number is Fraction else float)
    chance[0, 0] = number(1)
    for op in reversed(program.ops):
        if op[0] == "noise":
            faults = [(number(p), effect) for p, effect in (next(each) for _ in op[1])]
            none = np.zeros((1, size), dtype=chance.dtype)
            after = np.vstack([chance * (1 - sum(p for p, _ in faults)), none])
            for p, effect in faults:
                after[1:] += p * chance[:, np.arange(size) ^ effect]
            chance = after
    return chance


def exact_rates(circuit, answers, number=float):
    """Entry ``t`` of the first list is the probability of ``t`` faults or more, and entry ``t`` of
    the second one the failure rate of the decoder in such runs. ``answers`` has its answer for each
    syndrome.
    """
    runs = np.cumsum(all_runs(circuit, number)[::-1], axis=0)[::-1]
    many = runs.sum(1)
    # first the runs that do not flip the observable
    wrong = np.concatenate([answers, 1 - np.asarray(answers)])
    failed = (runs * wrong).sum(1)
    return many.tolist(), [f / c if c else number(0) for f, c in zip(failed, many)]


def every_syndrome(circuit):
    return np.array(list(itertools.product((0, 1), repeat=circuit.num_detectors)), dtype=np.uint8)[
        :, ::-1
    ]


def matching(circuit):
    """PyMatching's answer for each syndrome, as a list, and as a decoder that looks them up."""
    model = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    answers = pymatching.Matching.from_detector_error_model(model).decode_batch(
        every_syndrome(circuit)
    )[:, 0]
    powers = 1 << np.arange(circuit.num_detectors)
    return answers.tolist(), lambda x: (answers[x @ powers][:, None], np.ones(len(x), dtype=bool))


class TestNoise:
    """Random patterns of faults."""

    @pytest.mark.parametrize("circuit", [THREE, CHANNELS, surface(1)])
    def test_number_of_faults(self, circuit):
        noise = Noise(read_circuit(circuit))
        many, _ = exact_rates(circuit, [0] * 2**circuit.num_detectors)
        assert len(noise.total) + 1 == len(many)
        assert [noise.many(t) for t in range(len(many))] == pytest.approx(many, abs=1e-15)
        assert noise.many(len(many)) == 0
        exactly = -np.diff([*many, 0])
        assert [noise.possible(j) for j in range(len(many))] == [p > 1e-300 for p in exactly]
        assert not noise.possible(len(many))

    @staticmethod
    def frequencies(noise, patterns, chance):
        """The effects of the patterns have the probabilities ``chance``, up to a common factor."""
        seen, flips = noise.outcomes(patterns)
        both = np.c_[seen, flips]
        count = np.bincount(both @ (1 << np.arange(both.shape[1])), minlength=2 ** both.shape[1])
        assert not count[chance == 0].any()
        return count, len(patterns) * chance / chance.sum()

    @staticmethod
    def agree(count, expected):
        rare = expected < 10  # these are counted together
        some = [np.r_[x[~rare], x[rare].sum()] for x in (count, expected)]
        some = [x[some[1] > 0] for x in some]
        assert chisquare(*some).pvalue > 1e-4

    @pytest.mark.parametrize(
        "circuit, faults",
        [(CHANNELS, j) for j in (2, 3, 5, 9)] + [(surface(1), j) for j in (1, 2, 6)],
    )
    def test_fixed_number(self, circuit, faults):
        """The effects of the patterns have the frequencies that the enumeration of all runs
        gives.
        """
        noise = Noise(read_circuit(circuit))
        shots = 200_000
        patterns = noise.draw(faults, shots, np.random.default_rng(faults))
        assert patterns.shape == (shots, faults)
        operations = np.searchsorted(noise.first, patterns, side="right")
        assert (np.diff(np.sort(operations)) > 0).all()  # no operation has two faults
        self.agree(*self.frequencies(noise, patterns, all_runs(circuit)[faults]))

    @pytest.mark.parametrize(
        "circuit, least",
        [(CHANNELS, 0), (CHANNELS, 4), (surface(1, 0.02), 1), (surface(1, 0.02), 3)],
    )
    def test_many_faults(self, circuit, least):
        """The same if only the least number of faults is given."""
        noise, runs, shots = Noise(read_circuit(circuit)), all_runs(circuit), 200_000
        groups = noise.draw_many(least, shots, np.random.default_rng(least))
        numbers = [g.shape[1] for g in groups]
        assert (
            numbers == sorted(set(numbers))
            and numbers[0] >= least
            and sum(map(len, groups)) == shots
        )
        chance = runs.sum(1)
        chance[:least] = 0
        count = np.zeros(len(chance))
        count[numbers] = [len(g) for g in groups]
        self.agree(count, shots * chance / chance.sum())
        found = [self.frequencies(noise, g, runs[j])[0] for g, j in zip(groups, numbers)]
        self.agree(np.sum(found, axis=0), shots * runs[least:].sum(0) / chance.sum())

    def test_every_operation(self):
        """The members of a pattern, for operations with very different probabilities."""
        p = [0.01, 0.4, 0.3, 0.05, 0.2]
        noise = Noise(
            read_circuit(
                stim.Circuit(
                    "".join(f"X_ERROR({x}) {i}\n" for i, x in enumerate(p))
                    + "M 0\nDETECTOR rec[-1]"
                )
            )
        )
        sets = list(itertools.combinations(range(5), 3))
        weight = np.array(
            [np.prod([x if i in some else 1 - x for i, x in enumerate(p)]) for some in sets]
        )
        # the last operation comes first
        rows = 4 - np.sort(noise.draw(3, 100_000, np.random.default_rng(1)), axis=1)[:, ::-1]
        count = [int((rows == some).all(1).sum()) for some in sets]
        assert sum(count) == 100_000
        assert chisquare(count, 100_000 * weight / weight.sum()).pvalue > 1e-4

    def test_impossible_numbers(self):
        noise = Noise(read_circuit(CHANNELS))
        for faults in (0, 1, 10):
            with pytest.raises(ValueError, match="no run has exactly"):
                noise.draw(faults, 10, np.random.default_rng(1))
        assert noise.draw(2, 0, np.random.default_rng(1)).shape == (0, 2)

    def test_no_noise(self):
        noise = Noise(read_circuit(stim.Circuit("R 0 1 2\nM 0 1 2" + BITS)))
        assert noise.weight.tolist() == [1] and noise.many(1) == 0
        events, flips = noise.outcomes(noise.draw(0, 3, np.random.default_rng(1)))
        assert (
            events.shape == (3, 2)
            and flips.shape == (3, 1)
            and not events.any()
            and not flips.any()
        )


class TestProduct:
    """If few faults are harmless, then the logical error rate is the probability of many faults
    times the failure rate.
    """

    def test_by_hand(self):
        answers, _ = matching(THREE)
        assert answers == [0, 1, 0, 0]
        many, rates = exact_rates(THREE, answers, Fraction)
        p = Fraction(1, 100)
        assert many == [1, 1 - (1 - p) ** 3, 3 * p**2 * (1 - p) + p**3, p**3]
        assert (
            many[0] * rates[0]
            == many[1] * rates[1]
            == many[2] * rates[2]
            == 3 * p**2 * (1 - p) + p**3
        )
        assert rates[2:] == [1, 1]

    @pytest.mark.parametrize("p", [1e-2, 1e-3])
    def test_surface_code(self, p):
        """Stim's error model has independent mechanisms instead of exclusive faults, with the same
        distribution.
        """
        circuit = surface(1, p)
        answers, _ = matching(circuit)
        out = np.zeros(2 ** (circuit.num_detectors + 1))
        out[0] = 1
        for e in circuit.detector_error_model().flattened():
            if e.type == "error":
                names = (
                    t.val + circuit.num_detectors * t.is_logical_observable_id()
                    for t in e.targets_copy()
                )
                q, flips = e.args_copy()[0], sum(1 << i for i in names)
                out = (1 - q) * out + q * out[np.arange(len(out)) ^ flips]
        wrong = out.reshape(2, -1)[1 - np.array(answers), np.arange(len(answers))].sum()
        many, rates = exact_rates(circuit, answers)
        for t in range(3):
            assert many[t] * rates[t] == pytest.approx(wrong)
        assert many[3] * rates[3] < 0.5 * wrong


class TestSample:
    def test_counts(self):
        """The failure rates for each number of faults are close to the exact ones, and the kept
        syndromes are real.
        """
        circuit = surface(1, 1e-2)
        answers, decoder = matching(circuit)
        noise = Noise(read_circuit(circuit))
        out = sample(noise, 2, decoder, 25_000, np.random.default_rng(1), keep=300)
        assert out.shots == 25_000 == sum(n for n, _ in out.numbers.values())
        assert out.failures == sum(k for _, k in out.numbers.values()) and not out.silent
        many, rates = exact_rates(circuit, answers)
        assert out.failures == pytest.approx(25_000 * rates[2], abs=5 * (25_000 * rates[2]) ** 0.5)
        for j in (2, 3):
            each = (many[j] * rates[j] - many[j + 1] * rates[j + 1]) / (many[j] - many[j + 1])
            n, k = out.numbers[j]
            assert k == pytest.approx(n * each, abs=5 * (n * each) ** 0.5)
        for kept in (out.wrong, out.right):
            seen, said = (np.concatenate(x) for x in zip(*kept))
            assert len(seen) == 300
            assert (
                said[:, 0] == np.array(answers)[seen @ (1 << np.arange(circuit.num_detectors))]
            ).all()

    def test_no_answer(self):
        """A run without an answer is a failure, and its syndrome is not kept."""
        _, decoder = matching(surface(1, 1e-2))
        noise = Noise(read_circuit(surface(1, 1e-2)))
        out = sample(
            noise,
            2,
            lambda x: (decoder(x)[0], x.sum(1) < 3),
            5000,
            np.random.default_rng(1),
            keep=5000,
        )
        assert 0 < out.silent < out.failures < 5000
        kept = [np.concatenate([x for x, _ in some]) for some in (out.wrong, out.right)]
        assert sum(map(len, kept)) == 5000 - out.silent and max(x.sum(1).max() for x in kept) < 3


class TestCalibration:
    """The limit is too low with a probability of at most 1/10."""

    @pytest.mark.parametrize(
        "circuit, least", [(CHANNELS, 0), (surface(1, 1e-3), 2), (surface(1, 2e-2), 2)]
    )
    def test_coverage(self, circuit, least):
        answers, decoder = matching(circuit)
        many, rates = exact_rates(circuit, answers)
        noise, rng, shots, true = (
            Noise(read_circuit(circuit)),
            np.random.default_rng(1),
            1000,
            many[0] * rates[0],
        )
        failures = [sample(noise, least, decoder, shots, rng).failures for _ in range(200)]
        limits = noise.many(least) * np.array([upper_limit(shots, k, 0.9) for k in failures])
        # at most 20 are expected, and 32 are three standard deviations more
        assert (limits < true).sum() <= 32
        assert np.median(limits) < 1.5 * true


class TestRefused:
    """Requests that fail before Lean runs."""

    @staticmethod
    def base(folder, circuit, **options):
        (folder / "circuit.stim").write_text(str(circuit))
        return Certificate(
            **{"route": "chain", "claims": [], "directory": folder, "faults": 2, **options}
        )

    def test_broken_contract(self, tmp_path):
        base = self.base(tmp_path, surface(2))
        with pytest.raises(ContractBroken):
            base.stratified(
                decoder=lambda model: lambda x: np.zeros((len(x), 1), dtype=np.uint8),
                shots=1000,
                seed=1,
            )
        assert not list(tmp_path.glob("Strata*"))

    @pytest.mark.parametrize(
        "options", [{"route": "exact"}, {"route": "sampled"}, {"faults": None}, {"faults": 0}]
    )
    def test_other_certificates(self, options, tmp_path):
        with pytest.raises(Unsupported):
            self.base(tmp_path, surface(2), **options).stratified()

    @pytest.mark.parametrize(
        "options", [{"confidence": 1}, {"confidence": "0"}, {"shots": 0}, {"tested": -1}]
    )
    def test_nonsense(self, options, tmp_path):
        with pytest.raises(ValueError):
            self.base(tmp_path, surface(2)).stratified(**options)

    def test_too_little_noise(self, tmp_path):
        """A circuit with a single noisy operation cannot have two faults, so there is nothing to
        sample.
        """
        one = surface(1).without_noise()
        one.insert(
            next(k for k, i in enumerate(one) if i.name == "R") + 1, stim.Circuit("X_ERROR(0.5) 1")
        )
        with pytest.raises(Unsupported, match="no run of this circuit has 2 faults"):
            self.base(tmp_path, surface(1)).stratified(one)

    @pytest.mark.parametrize(
        "circuit, reason",
        [
            (surface(3), "differ at operation"),
            (surface(2).without_noise(), ""),
            (stim.Circuit("X_ERROR(0.1) 1") + surface(2), "differ at operation 0"),
            (surface(2) + stim.Circuit("H 1"), "one of them ends"),
            (surface(2)[:-1], "different detectors or observables"),
        ],
    )
    def test_other_circuits(self, circuit, reason, tmp_path):
        base = self.base(tmp_path, surface(2))
        if reason:
            with pytest.raises(Unsupported, match=reason):
                base.stratified(circuit)
        else:  # faults may be left out: then this is only about what the decoder does
            with pytest.raises(ContractBroken):
                base.stratified(surface(2, 3e-3), lambda model: lambda x: 1 - x[:, :1], shots=1000)


@pytest.fixture(scope="module")
def proof(library, tmp_path_factory):
    """A certificate of the chain route."""
    folder = tmp_path_factory.mktemp("proof")
    certify(surface(1), route="chain", directory=folder, shots=0)
    return folder


@pytest.fixture
def base(proof, tmp_path):
    """A copy of this certificate, to which the tests can add files."""
    shutil.copytree(proof, tmp_path / "proof")
    return Certificate.load(tmp_path / "proof")


def true_rate(p):
    """The exact logical error rate of the decoder that PyMatching makes for the certified noise, on
    other noise.
    """
    return exact_rates(surface(1, p), matching(surface(1))[0])[1][0]


class TestWithLean:
    def test_surface_code(self, base):
        """One certificate, and samples for the same noise and for noise that is far too strong for
        the proved bound.
        """
        for k, p in enumerate((1e-3, 2e-2), 1):
            out = base.stratified(None if k == 1 else surface(1, p), shots=20_000, seed=k)
            assert true_rate(p) < out.limit < 1.25 * true_rate(p)
            assert (out.route, out.faults, out.confidence) == ("strata", 2, "0.999")
            assert out.axioms == sorted(lean.AXIOMS)
            assert [c.theorem for c in out.claims] == ["stratified_limit", "stratified_same"]
            assert f"on the circuit Strata{k}.stim were larger than" in out.claims[0].text
            assert any("Lean cannot check this" in n for n in out.notes)
            with pytest.raises(Unsupported, match="no upper bound"):
                assert out.bound
            assert json.loads((base.directory / f"Strata{k}summary.json").read_text())[
                "limit"
            ] == str(out.limit)
            # the runs were drawn from it
            seen = stim.Circuit.from_file(base.directory / f"Strata{k}visible.stim")
            many, _ = exact_rates(seen, matching(surface(1))[0])
            said = lean.compile_file(base.directory, f"Strata{k}Proof").messages
            x, _, y = bounds_in(
                [m[m.index("so many") :] for m in said if "so many" in m],
                "so many faults have a probability",
            )
            assert many[2] <= x / y < 1.0002 * many[2]
        self.spoil(base.directory)

    @staticmethod
    def spoil(folder):
        """Lean refuses other numbers and other circuits."""
        path = folder / "Strata1Proof.lean"
        good = path.read_text()
        start = 'from run "circuit.stim" '
        numbers = good[good.index(start) + len(start) :].split("\n")[0]
        for other, reason in [
            ('2 10 11 "0.001"', "11 failures are more than 10 shots"),
            ('2 10 10 "0.001"', "10 failures in 10 shots exclude no failure rate"),
            (
                '3 10 1 "0.001"',
                "the runs have 3 faults or more, but run.corrects is only about 1 faults",
            ),
            ('0 10 1 "0.001"', "every run has zero faults or more"),
            ('2 10 1 "1"', "is not a probability between zero and one"),
            ('2 10 1 "0"', "is not a probability between zero and one"),
        ]:
            path.write_text(good.replace(numbers, other))
            with pytest.raises(LeanError, match=reason):
                lean.compile_file(folder, "Strata1Proof")
        path.write_text(good)
        (folder / "Strata1.stim").write_text(str(surface(2)))
        with pytest.raises(LeanError, match="the circuits differ at operation"):
            lean.compile_file(folder, "Strata1Proof")

    def test_guard(self, base):
        """A decoder that breaks the contract does not break the theorem if the guard corrects
        it.
        """

        def careless(model):
            predict = pymatching.Matching.from_detector_error_model(model).decode_batch
            return lambda x: np.where(x.sum(1, keepdims=True) > 3, 0, predict(x))

        # Among 10,000 runs, of which 2000 are tested, only a handful of syndromes show it, and for
        # some seeds none. Among 100,000 runs that are all tested there are dozens, for every seed.
        with pytest.raises(ContractBroken):
            base.stratified(decoder=careless, shots=100_000, tested=100_000, seed=1)
        out = base.stratified(decoder=careless, guard=True, shots=10_000, seed=1)
        assert any("guarded decoder" in n for n in out.notes)
        assert out.conformance.kept and out.conformance.shots > 1000
        assert true_rate(1e-3) < out.limit < 1.4 * true_rate(1e-3)

    def test_symptoms(self, library, tmp_path):
        """The cluster route, for a code whose faults flip up to three detectors, and noise that is
        fifty times as strong.
        """
        check = np.array(
            [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8
        )
        weak, strong = (
            capacity(check, check, np.ones((1, 7), dtype=np.uint8), p) for p in (0.001, 0.05)
        )
        certify(weak, "lightest", route="cluster", directory=tmp_path, shots=0)
        out = Certificate.load(tmp_path).stratified(strong, shots=5000, seed=1)
        assert out.faults == 2
        # each syndrome but the empty one has a single fault as its lightest explanation, and this
        # flips the observable
        true = exact_rates(strong, [0] + [1] * 7)[1][0]
        assert true < out.limit < 1.2 * true

    def test_rates_in_lean(self, library, tmp_path):
        """The definitions in Lean give the exact numbers of the enumeration, for exclusive and for
        certain faults.
        """

        def listed(numbers):
            return (
                "[" + ", ".join(f"({x.numerator} : Rat) / {x.denominator}" for x in numbers) + "]"
            )

        for name, circuit in (("Three", THREE), ("Exclusive", EXCLUSIVE)):
            answers, _ = matching(circuit)
            many, rates = exact_rates(circuit, answers, Fraction)
            (tmp_path / f"{name}.stim").write_text(str(circuit))
            decoder = (
                "(fun s => "
                + "".join(f"if s = {s} then {a} else " for s, a in enumerate(answers))
                + "0)"
            )
            all_ = f"(List.range {len(many)})"
            (tmp_path / f"{name}.lean").write_text(
                f"""import LerProof.LoadStrata
open DecoderProof LerProof
sampled_certificate {name} "{name}.stim" 10 0 "0.1"
theorem many : {all_}.map {name}.circuit.many = {listed(many)} := by decide +kernel
theorem rates : {all_}.map ({name}.circuit.rateFrom {decoder}) = {listed(rates)} := by decide +kernel
theorem total : [{name}.circuit.ler {decoder}] = {listed([many[0] * rates[0]])} := by decide +kernel
#print axioms rates
""",
                encoding="utf8",
            )
            result = lean.compile_file(tmp_path, name)
            assert lean.axioms_of(result.messages, "rates") <= lean.AXIOMS

    def test_command_line(self, base, tmp_path, capsys):
        """Here with weaker noise."""
        folder, other = str(base.directory), tmp_path / "other.stim"
        other.write_text(str(surface(1, 1e-4)))
        assert (
            main(
                [
                    "strata",
                    folder,
                    str(other),
                    "--shots",
                    "5000",
                    "--confidence",
                    "0.99",
                    "--seed",
                    "1",
                ]
            )
            == 0
        )
        said = capsys.readouterr().out
        assert "if its logical error rate on the circuit Strata1.stim were larger than" in said
        assert "Tested, not proved:\n  the decoder kept the contract" in said
        out = Certificate.load(base.directory)  # still the first certificate
        assert out.route == "chain"
        limit = json.loads((base.directory / "Strata1summary.json").read_text())["limit"]
        assert true_rate(1e-4) < Fraction(limit) < 1.4 * true_rate(1e-4)
        other.write_text(str(surface(2)))
        assert main(["strata", folder, str(other)]) == 2
        assert "the circuits differ at operation" in capsys.readouterr().err
